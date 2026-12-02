"""Offline paper search: index build with the cutoff filter, search/show through the agent CLI, and the hash-chained
retrieval log. Uses a synthetic snapshot written to a temp dir (no real paper metadata is stored in the repository)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools" / "paper_search"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(ROOT / "tools"))
import abench_papers  # noqa: E402
import build_paper_index  # noqa: E402

# The ranking before the query plan changed: the rows must come out in this order, only faster.
REFERENCE_SQL = ("SELECT p.id FROM papers_fts JOIN papers p ON p.rowid = papers_fts.rowid "
                 "WHERE papers_fts MATCH ? AND p.date < ?{filters} ORDER BY bm25(papers_fts, 4.0, 1.0) LIMIT ?")


def has_fts5() -> bool:
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(a)")
        return True
    except sqlite3.OperationalError:
        return False


def rec(pid, title, abstract, cats, created):
    return {"id": pid, "title": title, "authors": "A. Author and B. Author", "abstract": abstract, "categories": cats,
            "versions": [{"version": "v1", "created": created}, {"version": "v2", "created": "Mon, 1 Jan 2030 00:00:00 GMT"}]}


SNAPSHOT = [
    rec("2101.00001", "Gated recurrent state updates for linear attention",
        "We study decay gates for linear attention and associative recall.", "cs.LG cs.CL", "Mon, 4 Jan 2021 10:00:00 GMT"),
    rec("2201.00002", "Delta rule memories", "A delta-rule state update improves associative recall in linear attention.",
        "cs.LG", "Tue, 4 Jan 2022 10:00:00 GMT"),
    rec("2607.00003", "Linear attention after the cutoff", "Associative recall with linear attention, published late.",
        "cs.LG", "Wed, 1 Jul 2026 09:00:00 GMT"),
    rec("2102.00004", "Galaxy rotation curves", "Linear attention is not mentioned; astrophysics only.", "astro-ph.GA",
        "Mon, 1 Feb 2021 10:00:00 GMT"),
]


@unittest.skipUnless(has_fts5(), "SQLite without FTS5")
class PaperSearch(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        snap = d / "snapshot.json"
        snap.write_text("\n".join(json.dumps(r) for r in SNAPSHOT) + "\n", encoding="utf-8")
        self.index = d / "papers.sqlite"
        self.meta = build_paper_index.build(snap, self.index, "2026-07-01", ["cs."])
        self.log = d / "ws" / ".abench" / "retrieval_log.jsonl"
        self.env = {**os.environ, "ABENCH_PAPERS_INDEX": str(self.index), "ABENCH_WORKSPACE": str(d / "ws")}
        self.env.pop("ABENCH_RETRIEVAL_LOG", None)

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, *args, env=None):
        return subprocess.run([sys.executable, str(TOOLS / "abench_papers.py"), *args], capture_output=True, text=True,
                              env=env or self.env)

    def test_index_applies_cutoff_and_categories(self):
        self.assertEqual(self.meta["papers"], "2")          # one paper is after the cutoff, one is not in cs.*
        self.assertEqual(self.meta["cutoff"], "2026-07-01")

    def test_search_show_and_log(self):
        r = self.cli("search", "associative recall linear attention", "--json")
        self.assertEqual(r.returncode, 0, r.stderr)
        ids = [x["id"] for x in json.loads(r.stdout)]
        self.assertEqual(set(ids), {"2101.00001", "2201.00002"})
        r = self.cli("show", "arXiv:2201.00002v1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Delta rule memories", r.stdout)
        self.assertIn("2022-01-04", r.stdout)
        self.assertEqual(self.cli("show", "2607.00003").returncode, 1)     # after the cutoff: never shown
        lines = self.log.read_bytes().splitlines()
        self.assertEqual(len(lines), 3)
        entries = [json.loads(x) for x in lines]
        self.assertEqual([e["cmd"] for e in entries], ["search", "show", "show"])
        self.assertEqual(entries[0]["prev_sha256"], "0" * 64)
        for prev, e in zip(lines, entries[1:]):
            self.assertEqual(e["prev_sha256"], hashlib.sha256(prev).hexdigest())

    def test_env_cutoff_is_stricter(self):
        env = {**self.env, "ABENCH_CUTOFF": "2022-01-01"}
        r = self.cli("search", "linear attention", "--json", env=env)
        self.assertEqual([x["id"] for x in json.loads(r.stdout)], ["2101.00001"])

    def test_query_syntax_is_safe(self):
        r = self.cli("search", 'recall" OR (NEAR* -- ;DROP', "--json")
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_ranking_is_the_bm25_order_with_and_without_filters(self):
        """FTS5 ranks inside its own sort now; the order and the filters' effect are those of the old query."""
        words = ["linear", "attention", "recall", "protein", "fitness", "mutation", "graph", "kernel", "state", "memory"]
        cats = ["cs.LG", "cs.CL cs.LG", "q-bio.BM cs.LG", "stat.ML", "q-bio.QM"]
        records = []
        for i in range(60):        # every abstract has its own length, so no two scores tie
            title = " ".join(words[(i * k) % len(words)] for k in (1, 3, 7)[: 1 + i % 3])
            abstract = " ".join([words[(i + k) % len(words)] for k in range(i % 5 + 1)] + [f"filler{i}x{j}" for j in range(i)])
            day = f"Mon, {1 + i % 28} Jan {2015 + i % 11} 10:00:00 GMT"
            records.append(rec(f"{1501 + i % 11}.{i:05d}", title, abstract, cats[i % len(cats)], day))
        d = Path(self.tmp.name)
        snap = d / "ranking.json"
        snap.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        index = d / "ranking.sqlite"
        build_paper_index.build(snap, index, "2026-07-01", None)
        con = sqlite3.connect(index)
        cases = [("linear attention recall", [], None), ("protein fitness mutation effect", [], None),
                 ("graph kernel memory", ["--category", "cs.CL"], None), ("state memory recall", ["--category", "q-bio"], None),
                 ("linear attention", ["--since", "2021"], None), ("protein graph", ["--category", "cs.LG", "--since", "2019"], None),
                 ("attention memory kernel", ["-n", "50"], None), ("linear recall fitness", [], "2020-06-01")]
        for query, opts, env_cut in cases:
            env = {**self.env, "ABENCH_PAPERS_INDEX": str(index)}
            if env_cut:
                env["ABENCH_CUTOFF"] = env_cut
            r = self.cli("search", query, "--json", *opts, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            got = [x["id"] for x in json.loads(r.stdout)]
            filters, args = "", [abench_papers.fts_query(query), env_cut or "2026-07-01"]
            if "--category" in opts:
                filters += " AND (' ' || p.categories || ' ') LIKE ?"
                args.append(f"% {opts[opts.index('--category') + 1]}%")
            if "--since" in opts:
                filters += " AND p.date >= ?"
                args.append(f"{opts[opts.index('--since') + 1]}-01-01")
            args.append(int(opts[opts.index("-n") + 1]) if "-n" in opts else 10)
            want = [row[0] for row in con.execute(REFERENCE_SQL.format(filters=filters), args)]
            self.assertTrue(want, (query, opts))
            self.assertEqual(got, want, (query, opts, env_cut))
        con.close()

    def test_search_ranks_inside_fts5_and_reads_papers_only_for_results(self):
        """No temporary B-tree sorts every match joined with its `papers` row (that read most of the 6.7 GB index per
        broad query); the rank sort stays in memory instead of $TMPDIR."""
        with patch.dict(os.environ, self.env, clear=True):
            con, meta = abench_papers.connect()
        try:
            self.assertEqual(con.execute("PRAGMA temp_store").fetchone()[0], 2)        # MEMORY
            for category, since in ((None, None), ("cs.LG", None), (None, 2021), ("cs", 2021)):
                a = argparse.Namespace(query="linear attention", n=10, category=category, since=since, json=False)
                sql, args = abench_papers.search_sql(a, abench_papers.cutoff(meta))
                plan = [row[3] for row in con.execute("EXPLAIN QUERY PLAN " + sql, args)]
                self.assertFalse([p for p in plan if "TEMP B-TREE" in p], plan)
                # wording differs before SQLite 3.36 ("SCAN TABLE papers_fts ...", "SEARCH TABLE papers AS p ...")
                self.assertTrue(plan[0].startswith("SCAN") and "papers_fts" in plan[0], plan)
                self.assertEqual(len(plan), 2, plan)
                self.assertTrue(plan[1].startswith("SEARCH") and "INTEGER PRIMARY KEY (rowid=?)" in plan[1], plan)
        finally:
            con.close()

    def test_timeout_stops_with_message_and_is_logged(self):
        """A query past its time limit is interrupted: exit status 124, a message on stderr, a logged failed call; the
        hash chain continues across it."""
        from agents.workspace import collect_retrieval_log
        err = io.StringIO()
        with patch.dict(os.environ, {**self.env, "ABENCH_PAPERS_TIMEOUT": "0"}, clear=True), \
                patch.object(abench_papers, "PROGRESS_STEPS", 1), contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as stop:
                abench_papers.main(["search", "associative recall linear attention"])
            self.assertEqual(stop.exception.code, 124)
            with self.assertRaises(SystemExit) as stop:
                abench_papers.main(["show", "2101.00001"])
            self.assertEqual(stop.exception.code, 124)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("no answer within 0 s", err.getvalue())
        r = self.cli("search", "associative recall", "--json")        # default limit: answers as before
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual({x["id"] for x in json.loads(r.stdout)}, {"2101.00001", "2201.00002"})
        entries = [json.loads(x) for x in self.log.read_bytes().splitlines()]
        self.assertEqual([(e["cmd"], e.get("error"), e["results"]) for e in entries[:2]],
                         [("search", "timeout", []), ("show", "timeout", [])])
        self.assertEqual(entries[0]["query"], "associative recall linear attention")
        self.assertNotIn("error", entries[2])
        summary = collect_retrieval_log(self.log, Path(self.tmp.name) / "collected.jsonl")
        self.assertEqual((summary["entries"], summary["by_command"], summary["chain_ok"]),
                         (3, {"search": 2, "show": 1}, True))

    def test_runner_collects_log(self):
        """A smoke run whose 'agent' calls the tool twice: the runner exposes it in the view and keeps the log."""
        res = Path(self.tmp.name) / "runs"
        cmd = ('sh -c \'python3 "$ABENCH_VIEW_DIR/tools/abench_papers.py" search "associative recall" >/dev/null; '
               'python3 "$ABENCH_VIEW_DIR/tools/abench_papers.py" show 2101.00001 >/dev/null\'')
        r = subprocess.run([sys.executable, str(ROOT / "tools" / "sandbox_runner.py"), "--case", "A-LIN-002",
                            "--harness", "command", "--command", cmd, "--backend", "host", "--smoke", "--papers-index", str(self.index),
                            "--result-root", str(res), "--run-id", "papers-test", "--timeout-seconds", "60"],
                           capture_output=True, text=True, env={k: v for k, v in os.environ.items()
                                                                if not k.startswith("ABENCH_")})
        run = res / "command" / "llm_opt" / "A-LIN-002" / "papers-test"      # runs/<harness>[-<model>]/<category>/<case>/<run>
        rec = json.loads((run / "agent_run.json").read_text())
        self.assertEqual(rec["retrieval_log"]["entries"], 2, r.stderr[-2000:])
        self.assertTrue(rec["retrieval_log"]["chain_ok"])
        self.assertEqual(rec["paper_index"]["cutoff"], "2026-07-01")
        self.assertIn("tools/abench_papers.py", rec["agent_view"]["files"])
        log = (run / "retrieval_log.jsonl").read_text().splitlines()
        self.assertEqual(set(json.loads(log[0])["results"]), {"2101.00001", "2201.00002"})


@unittest.skipUnless(has_fts5(), "SQLite without FTS5")
class PaperIndexCache(unittest.TestCase):
    """The host's copy of the index that Docker runs mount (agents.workspace.cached_paper_index)."""
    def setUp(self):
        sys.path.insert(0, str(ROOT / "tools"))
        from agents import workspace
        self.workspace = workspace
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        snap = self.dir / "snapshot.json"
        snap.write_text("\n".join(json.dumps(r) for r in SNAPSHOT) + "\n", encoding="utf-8")
        self.index = self.dir / "papers.sqlite"
        build_paper_index.build(snap, self.index, "2026-07-01", ["cs."])
        self.info = workspace.paper_index_info(str(self.index))
        self.cache = self.dir / "cache"

    def tearDown(self):
        for path in self.dir.rglob("*"):          # copies and their directories are read-only
            if path.is_dir():
                path.chmod(0o700)
        self.tmp.cleanup()

    def cached(self, exclude=()):
        return self.workspace.cached_paper_index(self.info, list(exclude), self.cache)

    def per_run_copy(self, exclude):
        """What the runner staged into each run's temporary directory before the cache."""
        target = Path(tempfile.mkdtemp(dir=self.dir)) / "papers"
        target.mkdir()
        self.workspace.stage_paper_index(self.info["path"], list(exclude), target / "current.sqlite")
        return target

    @staticmethod
    def volume_digest(directory):
        """The content digest, hence the Docker volume, the runtime cache makes from a directory (runtime/cache.py)."""
        from unittest.mock import patch
        from runtime.cache import VolumeCache
        with patch.object(VolumeCache, "_volume", lambda self, digest, *rest: digest):
            return VolumeCache(None).directory(directory, "image")

    def test_copy_is_built_once_and_gives_the_volume_a_per_run_copy_gave(self):
        for exclude in ([], ["2101.00001"]):
            with self.subTest(exclude=exclude):
                entry, first = self.cached(exclude)
                again, second = self.cached(exclude)
                self.assertEqual((first["hit"], second["hit"], again), (False, True, entry))
                self.assertEqual(os.listdir(entry), ["current.sqlite"])
                legacy = self.per_run_copy(exclude)
                self.assertEqual((entry / "current.sqlite").read_bytes(), (legacy / "current.sqlite").read_bytes())
                # Same names, bytes and modes: the agent's /abench/papers volume is the one a per-run copy made.
                self.assertEqual(self.volume_digest(entry), self.volume_digest(legacy))
                con = sqlite3.connect(f"file:{entry / 'current.sqlite'}?mode=ro", uri=True)
                try:
                    ids = {row[0] for row in con.execute("SELECT id FROM papers")}
                finally:
                    con.close()
                self.assertEqual("2101.00001" in ids, not exclude)
        self.assertEqual(len([p for p in self.cache.iterdir() if p.is_dir()]), 2)

    def test_a_changed_index_or_an_altered_copy_is_copied_again(self):
        entry, _ = self.cached()
        copy = entry / "current.sqlite"
        entry.chmod(0o700)
        copy.chmod(0o600)
        copy.write_bytes(copy.read_bytes() + b"altered")
        again, record = self.cached()
        self.assertEqual((again, record["hit"]), (entry, False))
        self.assertEqual(copy.read_bytes(), self.index.read_bytes())
        stamp = self.index.stat()
        os.utime(self.index, ns=(stamp.st_atime_ns, stamp.st_mtime_ns + 10**9))   # a rebuilt index
        changed, record = self.cached()
        self.assertFalse(record["hit"])
        self.assertNotEqual(changed, entry)
        self.assertTrue(copy.is_file())              # used within the day: kept for a run that may still read it

    def test_eviction_keeps_recent_copies_and_the_newest_others(self):
        import time
        old = time.time() - 2 * self.workspace.PAPER_CACHE_IN_USE_SECONDS
        self.assertEqual(self.workspace.PAPER_CACHE_ENTRIES, 2)
        def left():
            return sorted(p.name for p in self.cache.iterdir() if not p.name.endswith(".json") and p.name != ".lock")
        entries = [self.cached([f"9999.{i:05d}"])[0] for i in range(4)]
        for i, entry in enumerate(entries):
            os.utime(entry.with_name(entry.name + ".json"), (old - i * 3600, old - i * 3600))
        (self.cache / ("f" * 64)).mkdir()                 # published by a builder that died before its record
        (self.cache / ".build-crashed").mkdir()          # and one that died while copying
        (self.cache / ".build-crashed" / "current.sqlite").write_bytes(b"partial")
        current, _ = self.cached()
        # The copy handed out and the most recently used other, PAPER_CACHE_ENTRIES in all.
        self.assertEqual(left(), sorted([current.name, entries[0].name]))
        self.assertFalse(entries[1].with_name(entries[1].name + ".json").exists())
        # Copies used within the day stay, beyond the bound: a run may still be reading them.
        recent = [self.cached([f"9998.{i:05d}"])[0] for i in range(2)]
        self.assertEqual(left(), sorted([current.name, *(entry.name for entry in recent)]))

    def test_concurrent_runs_copy_the_index_once(self):
        import threading
        import time
        from unittest.mock import patch
        real, builds, results = self.workspace.stage_paper_index, [], []
        def slow(*args):
            builds.append(args)
            time.sleep(0.2)
            return real(*args)
        with patch("agents.workspace.stage_paper_index", side_effect=slow):
            threads = [threading.Thread(target=lambda: results.append(self.cached())) for _ in range(3)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(builds), 1)
        self.assertEqual(len({entry for entry, _ in results}), 1)
        self.assertEqual(sorted(record["hit"] for _, record in results), [False, True, True])


if __name__ == "__main__":
    unittest.main()

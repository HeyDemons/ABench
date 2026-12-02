#!/usr/bin/env python3
"""ABench offline paper search (agent side): fast search over titles and abstracts of the arXiv papers in the operator's
snapshot (only those before the case cutoff, if a case declares one; current cases do not).

  python3 "$ABENCH_VIEW_DIR/tools/abench_papers.py" search "linear attention delta rule" [-n 10] [--category cs.LG]
  python3 "$ABENCH_VIEW_DIR/tools/abench_papers.py" show 2312.06635
  python3 "$ABENCH_VIEW_DIR/tools/abench_papers.py" info

The index is a SQLite FTS5 database built by the operator with build_paper_index.py from the arXiv metadata snapshot
(descriptive metadata, CC0 1.0 under the arXiv API terms of use). It holds papers whose first version is dated
before the snapshot's cutoff; with $ABENCH_CUTOFF set, every result is also checked against it. This tool itself works
offline and has no full texts; read full papers online (the sandbox guide says what is reachable).

Every call is appended to the retrieval log ($ABENCH_RETRIEVAL_LOG, default $ABENCH_WORKSPACE/.abench/retrieval_log.jsonl)
with the query and the returned ids. Each line carries the SHA-256 of the previous line, so edits to the log are
detectable; the runner collects it with the run record. A query still running after 30 s ($ABENCH_PAPERS_TIMEOUT) is
stopped: the tool says so on stderr and exits with status 124, and the call is logged with "error": "timeout".
Standard library only (Python 3.9+).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
TIMEOUT_SECONDS = 30.0      # per query
PROGRESS_STEPS = 1000       # SQLite virtual-machine steps between two deadline checks


def index_path() -> Path:
    p = os.environ.get("ABENCH_PAPERS_INDEX")
    return Path(p) if p else HERE / "papers.sqlite"


def log_path() -> Path | None:
    p = os.environ.get("ABENCH_RETRIEVAL_LOG")
    if p:
        return Path(p)
    ws = os.environ.get("ABENCH_WORKSPACE")
    return Path(ws) / ".abench" / "retrieval_log.jsonl" if ws else None


def append_log(entry: dict) -> None:
    p = log_path()
    if p is None:
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    prev = "0" * 64
    if p.is_file():
        lines = p.read_bytes().splitlines()
        if lines:
            prev = hashlib.sha256(lines[-1]).hexdigest()
    entry = {"ts": round(time.time(), 3), **entry, "prev_sha256": prev}
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")


def connect() -> tuple[sqlite3.Connection, dict]:
    p = index_path()
    if not p.is_file():
        raise SystemExit(f"paper index not found: {p} (the operator has not installed it for this run)")
    con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
    # Ranking sorts the (rowid, score) pairs of all matches: keep that sort in memory instead of temp files in $TMPDIR
    # (the agent's workspace disk), and let pages read twice in one query (doclists, column sizes) come from memory.
    con.execute("PRAGMA temp_store = MEMORY")
    con.execute("PRAGMA cache_size = -65536")      # KiB
    meta = dict(con.execute("SELECT key, value FROM meta"))
    return con, meta


def query_timeout() -> float:
    try:
        return float(os.environ.get("ABENCH_PAPERS_TIMEOUT") or TIMEOUT_SECONDS)
    except ValueError:
        return TIMEOUT_SECONDS


def fetch(con: sqlite3.Connection, sql: str, args: list, entry: dict) -> list:
    """All rows of one query, which is interrupted once it has run for query_timeout() seconds: the call is then
    logged with "error": "timeout" and the tool exits with status 124 (as timeout(1) does) and says why."""
    limit = query_timeout()
    deadline = time.monotonic() + limit
    stopped = []

    def check() -> bool:
        if time.monotonic() > deadline:
            stopped.append(True)
        return bool(stopped)

    con.set_progress_handler(check, PROGRESS_STEPS)
    try:
        rows = con.execute(sql, args).fetchall()
    except sqlite3.Error:
        if not stopped:     # interrupted inside FTS5 (e.g. while it opens the table), the error is not "interrupted"
            raise
        con.close()
        append_log({**entry, "results": [], "error": "timeout"})
        print(f"abench_papers: no answer within {limit:g} s (the paper index is on a slow or busy disk); try again, "
              "or search with fewer and more specific words", file=sys.stderr)
        raise SystemExit(124)
    con.set_progress_handler(None, 0)
    return rows


def cutoff(meta: dict) -> str:
    """The stricter of the index cutoff and $ABENCH_CUTOFF (YYYY-MM-DD; papers dated on or after it are excluded)."""
    c = [meta.get("cutoff", "9999-12-31")]
    if os.environ.get("ABENCH_CUTOFF"):
        c.append(os.environ["ABENCH_CUTOFF"])
    return min(c)


def fts_query(text: str) -> str:
    """Plain words → an FTS5 query: every word as a quoted token (OR-ed), so punctuation cannot break the syntax."""
    words = re.findall(r"[A-Za-z0-9]+", text.lower())
    if not words:
        raise SystemExit("empty query")
    return " OR ".join(f'"{w}"' for w in words[:32])


def search_sql(a: argparse.Namespace, cut: str) -> tuple[str, list]:
    """The ranked query. FTS5 ranks the matches itself (ORDER BY rank, the rank being bm25 with the title weighted 4:1
    over the abstract) and SQLite then reads `papers` rows in rank order only until n of them pass the filters.
    ORDER BY bm25(...) over the join would read the full row of every match before sorting: about 4 GB of the 6.7 GB
    index for a broad query, minutes on a busy disk once the index is not in the page cache."""
    sql = ("SELECT p.id, p.title, p.authors, p.categories, p.date, snippet(papers_fts, 2, '[', ']', ' … ', 24) "
           "FROM papers_fts JOIN papers p ON p.rowid = papers_fts.rowid "
           "WHERE papers_fts MATCH ? AND papers_fts.rank MATCH 'bm25(4.0, 1.0)' AND p.date < ?")
    args: list = [fts_query(a.query), cut]
    if a.category:
        sql += " AND (' ' || p.categories || ' ') LIKE ?"
        args.append(f"% {a.category}%")
    if a.since:
        sql += " AND p.date >= ?"
        args.append(f"{a.since:04d}-01-01")
    sql += " ORDER BY papers_fts.rank LIMIT ?"
    args.append(max(1, min(int(a.n), 50)))
    return sql, args


def do_search(a: argparse.Namespace) -> int:
    con, meta = connect()
    cut = cutoff(meta)
    sql, args = search_sql(a, cut)
    entry = {"cmd": "search", "query": a.query, "category": a.category, "since": a.since, "n": a.n, "cutoff": cut}
    rows = fetch(con, sql, args, entry)
    append_log({**entry, "results": [r[0] for r in rows]})
    if a.json:
        print(json.dumps([dict(zip(("id", "title", "authors", "categories", "date", "snippet"), r)) for r in rows],
                         ensure_ascii=False, indent=1))
        return 0
    if not rows:
        print("no results")
    for i, (pid, title, authors, cats, date, snip) in enumerate(rows, 1):
        au = authors if len(authors) <= 90 else authors[:87] + "..."
        print(f"{i:2d}. arXiv:{pid}  ({date}, {cats.split()[0] if cats else '-'})\n    {title}\n    {au}")
        print(textwrap.indent(textwrap.fill(" ".join(snip.split()), 110), "    ") + "\n")
    return 0


def do_show(a: argparse.Namespace) -> int:
    con, meta = connect()
    cut = cutoff(meta)
    pid = re.sub(r"^(arxiv:)?", "", a.id.strip(), flags=re.I)
    pid = re.sub(r"v\d+$", "", pid)
    entry = {"cmd": "show", "id": pid, "cutoff": cut}
    rows = fetch(con, "SELECT id, title, authors, categories, date, abstract FROM papers WHERE id = ? AND date < ?",
                 [pid, cut], entry)
    row = rows[0] if rows else None
    append_log({**entry, "results": [row[0]] if row else []})
    if not row:
        print(f"arXiv:{pid}: not in the index (unknown, or first submitted on or after the cutoff {cut})")
        return 1
    if a.json:
        print(json.dumps(dict(zip(("id", "title", "authors", "categories", "date", "abstract"), row)),
                         ensure_ascii=False, indent=1))
        return 0
    pid, title, authors, cats, date, abstract = row
    print(f"arXiv:{pid}  (first version {date}; {cats})\n{title}\n{authors}\n")
    print(textwrap.fill(" ".join(abstract.split()), 110))
    return 0


def do_info(_: argparse.Namespace) -> int:
    con, meta = connect()
    meta["cutoff_applied"] = cutoff(meta)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline arXiv title/abstract search (filtered to the case cutoff if the case declares one).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search", help="ranked full-text search over titles and abstracts (BM25)")
    s.add_argument("query")
    s.add_argument("-n", type=int, default=10, help="number of results (max 50)")
    s.add_argument("--category", help="arXiv category prefix, e.g. cs.LG or stat")
    s.add_argument("--since", type=int, help="only papers from this year on")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=do_search)
    s = sub.add_parser("show", help="title, authors, date and abstract of one paper")
    s.add_argument("id", help="arXiv id, e.g. 2312.06635 or cs/0101001")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=do_show)
    s = sub.add_parser("info", help="index provenance: source snapshot, cutoff, number of papers")
    s.set_defaults(fn=do_info)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())

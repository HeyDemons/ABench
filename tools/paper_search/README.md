# Offline paper search

The agent-side tool `abench_papers.py` is copied into every agent view as `tools/abench_papers.py`. It searches
titles and abstracts of arXiv papers in the operator's index (fast and offline; since 2026-10-23 the sandbox is also
online for research, see `spec/egress_policy.yaml`, and there is no literature cutoff by default), and logs every call (hash-chained JSON lines) to `$ABENCH_RETRIEVAL_LOG`. The runner
(`tools/sandbox_runner.py`) sets `ABENCH_PAPERS_INDEX`, `ABENCH_CUTOFF` (only if a case declares `knowledge_cutoff` in `case/oj.yaml`)
and `ABENCH_RETRIEVAL_LOG`, copies the log into the run record as `retrieval_log.jsonl`, and records its hash,
entry count and chain check in `agent_run.json` together with the index provenance.

## Building the index (operator; rebuild from a fresh snapshot to keep it current)

1. Obtain the arXiv metadata snapshot as JSON lines (one object per paper with `id`, `title`, `authors`,
   `abstract`, `categories` and `versions[].created`), for example `arxiv-metadata-oai-snapshot.json` from the
   arXiv dataset that Cornell University publishes on Kaggle (linked from https://info.arxiv.org/help/bulk_data.html).
   arXiv descriptive metadata may be retrieved, stored, transformed and shared under CC0 1.0
   (https://info.arxiv.org/help/api/tou.html); no full texts are used.
2. Build:

   ```
   python3 tools/paper_search/build_paper_index.py --snapshot arxiv-metadata-oai-snapshot.json \
       --cutoff 2026-07-01 --out ~/.abench/papers/papers-2026-07-01.sqlite
   ln -s papers-2026-07-01.sqlite ~/.abench/papers/current.sqlite
   ```

   The default category filter keeps cs.*, stat.*, eess.*, q-bio.*, q-fin.*, econ.*, nlin.* and a few math and
   physics categories used by the tracks; pass `--categories` with no values to keep everything. The builder refuses
   to overwrite an existing index and stops if the input does not have the expected schema.
3. Check: `ABENCH_PAPERS_INDEX=~/.abench/papers/current.sqlite python3 tools/paper_search/abench_papers.py info`,
   then `./abench doctor`, whose paper-index check must pass before formal runs.

`--cutoff` is the snapshot date (or later). A case that declares `knowledge_cutoff` gets it applied on every query
through `ABENCH_CUTOFF`; no current case does.

The index ABench runs use keeps every category (`--categories` with no values) and holds all 3,148,792 papers first
submitted through 2026-08-31 (6.7 GB). It was built from the snapshot published on 2026-08-31 (Hugging Face mirror
`librarian-bots/arxiv-metadata-snapshot`, revision `47141d6`, JSON-lines SHA256 `ee93401a…`) with
`--cutoff 2026-09-01 --categories --out ~/.abench/papers/arxiv-full-20260831.sqlite`, and linked as
`~/.abench/papers/current.sqlite`. Keep one copy per server on local disk.

The runner takes the index from `--papers-index` (a missing path is refused), else the host's `ABENCH_PAPERS_INDEX`,
else `~/.abench/papers/current.sqlite`. A model harness run refuses to start without one: only
`--allow-no-papers` lets a development run go on (with a warning, and `run_config.paper_index_waived` in its
record), and `ABENCH_STRICT=1` refuses that too; offline adapters (`mock`, `oracle`, `command`), smoke runs and dry
runs do not need an index. A handful of papers makes a test index. The index has no full texts; online research
goes through the proxy.

A Docker run mounts the index read-only at `/abench/papers/current.sqlite`. The copy it mounts (filtered by a
case's `paper_exclude`) is made once per host under `$ABENCH_CACHE_DIR/papers/` (default
`~/.abench/cache/papers/`) and reused, instead of a 6.7 GB copy per run; host smoke runs still copy it into their
temporary directory. A copy is keyed by the index file's identity (path, device, inode, size, mtime and ctime, so a
rebuilt or replaced index gets a new one), its meta table, the exclude list and the file mode a copy gets; it has
the bytes and mode a per-run copy had, so the content-addressed Docker volume is the same. A lock serializes
builds; copies used within the last day are kept, others beyond two in all are deleted when a run takes one.

## Search

`search` lets FTS5 rank the matches itself (`ORDER BY rank`, the rank being `bm25(4.0, 1.0)`: title weighted over
abstract) and reads `papers` rows only in rank order, until `-n` of them pass the cutoff and the `--category` and
`--since` filters. A query thus reads its words' doclists and the document lengths, about 50 MB of the full index in
some 13k page reads, nearly all of them sequential (a few hundred seeks), and stays fast when the index is not in the
page cache. Until 2026-12 the query ranked with `ORDER BY bm25(...)`
over the join, which read the row of every match first: 4 GB for a broad query, so searches hung for minutes on a
busy disk. The rank sort stays in memory (`temp_store`), not in `$TMPDIR` on the agent's workspace disk.

A query still running after 30 s (`ABENCH_PAPERS_TIMEOUT`, which the runner does not set) is stopped: the tool says so
on stderr and exits with status 124, and the call is logged with `"error": "timeout"` and no results.

## Limits

- The log is written by a process the agent controls; under `host_soft` isolation the agent could edit it. The hash
  chain makes edits detectable but not impossible; benchmark runs rely on the wrapper's isolation.
- Only arXiv is covered. Papers published elsewhere (journals, conference proceedings without an arXiv version) are
  not searchable; the agent can read them online.
- Words are OR-ed and every match is scored. A query of very common words (`a`, `of`, `the`, ...) reads those words'
  long doclists (hundreds of MB) and can reach the time limit on a slow, busy disk; a filter that few top-ranked
  matches pass (a rare `--category`, an early `ABENCH_CUTOFF`) reads one `papers` row per match it skips, each a
  seek of its own: thousands of seeks for a category few matches are in, enough to reach the time limit on a cold
  rotational disk.

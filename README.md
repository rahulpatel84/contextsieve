# ContextSieve

Document context API + MCP server for AI agents. Upload PDF, DOCX, Markdown, HTML or .og files; agents get back only
the passages/sections they need, with exact citations and measured token telemetry. Ranking is server-side
(BM25 + local dense vectors fused with RRF) — no router-LLM call on lookup.

Platform, comparative benchmarks and research paper.

## Headline benchmark results

All numbers are measured and come from [`benchmarks/results/latest.json`](benchmarks/results/latest.json)
(generated 2026-12-11; 5 warm timings per query; tokens counted with tiktoken cl100k_base). Accuracy is deterministic
gold evidence-span containment, not LLM-graded QA (no LLM judge was run).

**Track B: multi-format benchmark** (77 questions over 14 Markdown, HTML, DOCX and PDF documents)

| Method | Evidence accuracy | Two-section accuracy | Mean tokens / query | Reduction vs full file | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 13,350 | 0.0% | 0.041 / 0.469 ms |
| **ContextSieve (full config, passage)** | **96.1%** | **85.7%** | **1,042** | **92.2%** | **3.404 / 4.783 ms** |
| ContextSieve (section-level) | 90.9% | 64.3% | 946 | 92.9% | 3.274 / 4.632 ms |
| BM25 (section, top-3) | 92.2% | 71.4% | 797 | 94.0% | 0.023 / 0.195 ms |
| Hachi engine (3-pass, top-3) | 76.6% | 35.7% | 989 | 92.6% | 0.046 / 0.122 ms |
| Hachi engine (3-pass, top-1) | 59.7% | 0.0% | 597 | 95.5% | 0.046 / 0.122 ms |
| PageIndex tree, structural-only (top-3) | 58.4% | 28.6% | 484 | 96.4% | 0.044 / 0.767 ms |

By length, ContextSieve (full) reduces tokens by 96.4% on long documents (93.3% accuracy) and 66.2% on medium
documents (96.3% accuracy); short documents (< 1,200 tokens) fall back to the whole file (100% accuracy).

**Multi-turn** (10 sessions x 5 turns, cumulative billed input tokens)

| Method | 5-turn cumulative tokens | Reduction vs full file | Turns with answer in context |
|---|---:|---:|---:|
| Full file | 82,311 | 0.0% | n/a |
| ContextSieve, no dedup | 15,702 | 80.9% | 98% |
| **ContextSieve, session dedup** | **12,921** | **84.3%** | **98%** |
| Hachi engine (top-1), no dedup | 9,793 | 88.1% | 56% |

ContextSieve prompt prefixes were byte-identical across reruns on 100% of 50 turns.

**Track A: Hachi's own skill benchmark** (35 .og files, 72 nodes, 36 probes)

| Method | P@1 | P@5 | MRR | Out-of-scope FPR | Mean tokens | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| ContextSieve (passage-level) | 93.5% | 96.8% | 0.953 | 100% | 1,638 | 6.52 ms |
| ContextSieve (section-level) | 90.3% | 100% | 0.942 | 100% | 1,125 | 5.46 ms |
| Hachi engine (3-pass) | 87.1% | 100% | 0.935 | 20% | 488 | 0.030 ms |
| Plain BM25 | 74.2% | 83.9% | 0.798 | 40% | 147 | 0.017 ms |

Known limitation: ContextSieve has no abstention threshold yet, so it answers all out-of-scope probes (100% FPR).

**Security checks:** 0 of 22 adversarial `.og` `::assertion` payloads executed (all stored inert);
28 of 30 routing-keyword prompt injections blocked, with 0 false positives on 30 benign strings.

Full methodology, ablations and limitations: [`paper/ContextSieve_Research_Paper.md`](paper/ContextSieve_Research_Paper.md).

## Reproduce the benchmarks and paper

```bash
python3 -m venv venv && ./venv/bin/pip install -e '.[dev]' matplotlib weasyprint markdown python-docx
./venv/bin/python benchmarks/build_corpus.py      # rebuild benchmarks/corpus (incl. the PDF/DOCX files)
./venv/bin/python benchmarks/build_dataset.py     # rebuild benchmarks/datasets/multiformat_qa.json
./venv/bin/python benchmarks/run_benchmarks.py    # writes benchmarks/results/latest.json + benchmarks/results_raw/details.json
./venv/bin/python paper/make_figures.py           # rebuild paper/figures/*.png
./venv/bin/python paper/make_paper.py             # rebuild paper/ContextSieve_Research_Paper.{md,html,pdf}
```

Notes:

- `build_corpus.py` reads its source documents from a local Hachi checkout at `/workspace/reel-ogi/hachi`
  (Apache-2.0, commit `a1bdf7a`) and `/workspace/reel-ogi/og.html`; adjust the paths in the script if yours differ.
- The Hachi and PageIndex baselines run from `benchmarks/vendor/` and separate virtualenvs
  (`benchmarks/.hachi_venv`, `benchmarks/.pageindex_venv`), which are not committed.
- **Binary artefacts not in this repository** (the GitHub upload path used here accepts text only): the paper PDF
  `paper/ContextSieve_Research_Paper.pdf`, the figures `paper/figures/fig1_accuracy_vs_tokens.png`,
  `fig2_multiturn_cumulative.png`, `fig3_latency_p50_p95.png`, `fig4_ablations.png`, and the corpus files
  `benchmarks/corpus/benchmark-reference.pdf`, `engineering-api.pdf`, `tui-spec.pdf`, `decisions-log.docx`,
  `engineering-structure.docx`, `engineering-testing.docx`. Regenerate them with the commands above; their
  SHA-256 checksums are recorded in `benchmarks/corpus/manifest.json`.

## Layout

    backend/contextsieve/      Python package (FastAPI app, engine, ingestion, security)
      api.py                   REST API + static dashboard serving
      engine.py                ingest, pre-index, hybrid rank, prerequisites, fallback, dedup, packing, telemetry
      index.py                 BM25 (Okapi) + Reciprocal Rank Fusion
      embed.py                 fastembed (ONNX, CPU) — BAAI/bge-small-en-v1.5, 384-d
      store.py                 SQLite schema, WAL mode
      security.py              prompt-injection guard, keyword caps, inert ::assertion parsing
      tokens.py                tiktoken cl100k_base
      ingest/                  formats.py (PDF/DOCX/HTML), sectionize.py (MD → nodes/passages/edges), og.py (.og read/write)
    backend/static_ui/         built dashboard (output of web/, rebuildable)
    mcp_server/server.py       MCP server (official SDK v2 MCPServer): search, resolve, read_section, list_documents
    web/                       React 19 + TypeScript + Tailwind v4 dashboard (Vite)
    tests/                     pytest suite (+ .og conformance fixtures)
    benchmarks/results/        Phase 2 JSON results (served at /api/benchmarks)
    scripts/                   serve.sh, mcp_stdio.sh, build_ui.sh
    docs/PHASE2_RECON.md       benchmark reconnaissance

## Run

    ./scripts/serve.sh                 # API + dashboard on http://127.0.0.1:8000
    ./scripts/mcp_stdio.sh             # MCP over stdio  (or: --sse --port 8765)
    ./venv/bin/python -m pytest -q     # tests
    ./scripts/build_ui.sh              # rebuild dashboard  (dev: cd web && npm run dev, proxies /api to :8000)

Environment: CONTEXTSIEVE_DB (default data/contextsieve.db), CONTEXTSIEVE_MODEL_DIR (default models/),
CONTEXTSIEVE_EMBEDDINGS=0 (BM25 only), CONTEXTSIEVE_BENCHMARKS_DIR.

## REST API

| Method | Path | |
|---|---|---|
| POST | /api/documents | multipart upload (file, optional title); idempotent by SHA-256 |
| GET / DELETE | /api/documents, /api/documents/{id} | list / get / delete |
| GET | /api/documents/{id}/nodes, /passages?node_id=, /edges, /warnings, /text | inspection |
| GET | /api/documents/{id}/nodes/{node_id}?session_id= | read one section |
| GET | /api/documents/{id}/export.og | .og export |
| POST | /api/search | ranked candidates (no delivery) |
| POST | /api/resolve | deliver context (session dedup, prerequisites, fallback, packing) |
| POST | /api/read_section | read one node by id |
| GET / DELETE | /api/sessions, /api/sessions/{id} | session state |
| GET | /api/metrics | live p50/p95 latency, token reduction, dedup savings |
| GET | /api/benchmarks | Phase 2 results JSON, or status "pending" |

resolve parameters: mode (passage|section), top_k, token_budget, dedup, include_prereqs, prereq_depth, fallback,
short_doc_tokens (default 1200), coverage_threshold (default 0.70), role, bm25_weight, dense_weight, rrf_k (60),
heading_boost (0.5), min_score_ratio (0.5, adaptive cut-off relative to the best fused score).

Response metrics: tokens_delivered (tiktoken cl100k_base of the packed context), whole_doc_tokens, reduction_pct,
latency_ms, retrieval_ms, dedup_tokens_saved, already_delivered_ids, fallback_reason. Every item carries a citation:
doc_id, node_id, passage_id, heading path, page_start/page_end, line_start/line_end, char_start/char_end.

## Design notes

- **Pre-index on upload**: parse → sections (heading hierarchy) → passages (~120 tokens target, 240 max; code fences
  kept whole) → terms + 384-d embeddings persisted in SQLite; warm in-memory index per document.
- **Hybrid ranking**: BM25 and cosine rank lists fused with RRF (weights configurable) plus a heading-overlap boost.
- **Prerequisites**: explicit .og requires edges, markdown anchor links / "see Section 2.1" / "requires X" mentions,
  and structural "Prerequisites" sections are followed (depth configurable).
- **Whole-file fallback**: documents ≤ 1200 tokens, or when the selection covers ≥ 70 % of the document.
- **Session dedup**: delivered passage/node/document ids are stored per session_id; covered items are skipped,
  partially covered sections deliver only their missing passages.
- **Prompt-cache packing**: documents sorted by id, items in document order, immutable per-document header line.
- **Security**: ::assertion blocks are stored as inert records (assertion_blocked: true, executed: false) — the code
  base contains no eval/exec/subprocess (enforced by a test). Routing keywords and metadata are scanned for
  injection patterns, hidden/zero-width characters, role tags, keyword stuffing; offenders are dropped and logged
  as structured warnings. Body content is flagged, never silently altered. Hidden HTML and HTML comments are removed.

See NOTICE for .og format attribution.

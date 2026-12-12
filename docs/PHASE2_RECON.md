# Phase 2 reconnaissance (checked 11 Dec 2026, UK time)

## Reference repository (read-only clone at /workspace/reel-ogi/hachi, commit a1bdf7a, git status clean)

Benchmark assets actually present:

| Path | What it is |
|---|---|
| benchmarks/og_bench/metrics.py | Engine-only metrics: M1 retrieval (P@1, P@5, R@5, MRR, FPR on negative probes), M2 token cost model (Anthropic $3/Mtok uncached), M4 engine latency + modelled 800 ms/pass RTT, M7 pass-depth distribution. No LLM calls. |
| benchmarks/og_bench/s_real_probes.json | Corpus "S-real" v1.0.0: 36 probes (16 keyword K, 10 procedural P, 5 instructional I, 5 negative N), each {id, type, query, expected node ids}. |
| benchmarks/og_bench/data/s_real_results_v1.json | Their recorded 2026-07-05 run: 60 nodes, baseline 12,150 tok vs 3-pass 248 tok (97.96%), P@1 0.871, P@5 1.0, MRR 0.9355, FPR 0. |
| src/hachi/default_skills/**/*.og | The probe corpus: 35 .og skill files (~117 KB). |
| tests/test_og_benchmark.py | Unit-test form (fails if savings < 80%). |
| src/hachi/cli/commands/skill/_benchmark.py | CLI: uv run hachi skill benchmark [--suite fast/full] [--json]. |
| benchmarks/memory_bench/ | Memory-recall benchmark (corpus.json: about/facts/queries) — not document retrieval. |
| benchmarks/COST_BASELINE.json | A cost/latency audit of one chat turn — not a retrieval benchmark. |
| docs/reference/benchmark.md | Methodology for the above. |

Not present: the arXiv v2 paper's corpus (295 Markdown docs from 90 repos, 914 questions, per-question results).
The paper says it is released under Apache-2.0, but the OpenGigantic GitHub org lists only hachi, onesuperbrain
and .github, and the clone has no such data. Phase 2 must either find the release or build an equivalent,
licence-clean corpus with its own manifest.

Running their engine: hachi.og_engine imports pydantic, platformdirs and other runtime deps. Use an isolated
copy (e.g. cp -r to /workspace/contextsieve-bench/hachi-copy, then uv sync there; uv is at /usr/local/bin/uv) so the
read-only clone is never modified. Load probes with load_probes(Path(...)) (it expects a Path, not a str).

## Model / API availability on the box

- LLM/embedding provider env vars set: none (checked OPENAI, ANTHROPIC, GEMINI/GOOGLE, OPENROUTER, GROQ, MISTRAL,
  COHERE, TOGETHER, XAI/GROK, DEEPSEEK, HF, VOYAGE, JINA, AZURE, AWS, FIREWORKS, PERPLEXITY, *_API_KEY). No .env
  files with keys found in the checked locations. No local Ollama server on :11434.
- Local models available: BAAI/bge-small-en-v1.5 via fastembed/ONNX (in models/). CPU: 8 cores, 15 GB RAM.
- Consequence: retrieval metrics (evidence recall@k, MRR, tokens delivered, reduction %, latency, multi-turn
  cumulative tokens) can be measured fully offline. End-to-end answer accuracy needs an answering/grading LLM —
  an API key (or a local LLM) must be provided before Phase 2 accuracy runs.

## PageIndex

- PyPI: pageindex 0.8.11 (MIT), GitHub VectifyAI/PageIndex (MIT, ~41k stars, pushed 11 Dec 2026).
- Dependencies include litellm, openai, openai-agents, PyPDF2, pypdfium2, mcp (<3). Use a separate venv (our app
  uses mcp 2.x).
- Markdown tree building (page_index_md.md_to_tree) works without an LLM when node summaries are off.
  PDF tree building (TOC detection) and its reasoning-based retrieval call an LLM via LiteLLM (default OpenAI
  models), so PageIndex retrieval is only runnable once an API key is available. Without one, only its
  structure-only tree (no LLM node selection) can be compared, which must be labelled as such.

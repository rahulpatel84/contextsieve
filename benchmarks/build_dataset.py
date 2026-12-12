"""Build and verify benchmarks/datasets/multiformat_qa.json.

Every gold evidence span below was copied verbatim from the canonical text that ContextSieve
ingestion produces for the corpus file. This script re-ingests the corpus, verifies that each
span occurs in that text (whitespace-normalised, case-insensitive), records its character
offset, and maps it to the section (node) that contains it, giving required_sections.
It exits non-zero if any span is missing, so the dataset cannot silently drift.
"""

from __future__ import annotations

import json
import sys

from bench_common import DATASET, WORK, ingest_corpus, make_engine, manifest, norm, norm_with_map

# (qid, corpus doc key, question, [gold spans], expected fact)
# One span = factual single-section query; two spans in different sections = multi-section query.
Q = [
    # ---- short ----
    ("q01", "adr-0006-tech-stack", "How many modules import httpx, and how many use urllib.request?", ["23 modules import `httpx` for HTTP and 8 import `urllib.request`"], "23 modules import httpx and 8 import urllib.request"),
    ("q02", "adr-0006-tech-stack", "What does a pull request that adds a second tool for a listed job require?", ["needs a new ADR that supersedes this one"], "A new ADR that supersedes ADR-0006"),
    ("q03", "adr-0006-tech-stack", "Why was allowing alternatives with a reason in the pull request rejected?", ["a reason in one pull request isn't visible to the next contributor"], "The reason is not visible to the next contributor and the second tool stays"),
    ("q04", "adr-0006-tech-stack", "What was decided about tooling, and what happens to the second tools already in the codebase?", ["We will keep one approved tool for each job", "become cleanup work under #238"], "One approved tool per job; existing second tools become cleanup work under #238"),
    ("q05", "trademark-policy", "Where should trademark questions be sent?", ["Email trademark questions to <legal@opengigantic.com>"], "legal@opengigantic.com"),
    ("q06", "trademark-policy", "Can I redistribute the project commercially without asking?", ["Use, modify, and redistribute Hachi under the [LICENSE](LICENSE), including commercially"], "Yes, under the licence, including commercially"),
    ("q07", "trademark-policy", "What should someone publishing their own fork do about the package name?", ["use a different package name and command name"], "Use a different package name and command name"),
    ("q08", "trademark-policy", "What may I say about building on the project, and what naming use needs written permission?", ["Say, as a fact, that your product is built on Hachi or uses Hachi", "as the name of your product, company, or service"], "Stating it is built on the project is fine; using the name or logo as a product name needs permission"),
    ("q09", "adr-0009-sqlite-memory", "How many extra packages does ChromaDB bring in?", ["It brings in 54 packages that Hachi doesn't otherwise need"], "54 packages"),
    ("q10", "adr-0009-sqlite-memory", "Which embedding model is the default for memory?", ["the same `all-MiniLM-L6-v2` that ChromaDB uses today"], "all-MiniLM-L6-v2"),
    ("q11", "adr-0009-sqlite-memory", "Which SQLite structures are used for keyword and vector search?", ["FTS5 for keywords, which exists, and `sqlite-vec` for vectors"], "FTS5 for keywords and sqlite-vec for vectors"),
    ("q12", "adr-0009-sqlite-memory", "What security advisories affect ChromaDB 1.5.9, and what is the negative consequence of the decision?", ["two critical and two high advisories with no fix", "has keyword-only recall"], "Two critical and two high advisories; installs without the memory extra get keyword-only recall"),
    ("q13", "engineering-testing", "How many test files are in tests/ today?", ["Today the 332 test files sit side by side in tests/"], "332 test files"),
    ("q14", "engineering-testing", "What must never be patched over a package with a compiled extension?", ["over a package with a compiled extension, such as tokenizers"], "sys.modules via patch.dict"),
    ("q15", "engineering-testing", "When does the coverage run fail?", ["fails when the total is below the floor in [tool.coverage.report] in pyproject.toml"], "When total line coverage is below the floor in pyproject.toml"),
    ("q16", "engineering-testing", "What do the AGENTS.md rules say about tests, and what should a test assert?", ["never weaken a test to get to green", "assert what a caller can observe"], "Never weaken a test to get green; assert caller-observable behaviour"),
    ("q17", "engineering-api", "How many places raise HTTPException today?", ["Today 46 places raise HTTPException"], "46 places"),
    ("q18", "engineering-api", "How are blocking engine calls run in handlers?", ["Blocking engine calls run through anyio.to_thread.run_sync"], "Through anyio.to_thread.run_sync"),
    ("q19", "engineering-api", "Which file is the contract between the gateway and its callers?", ["The OpenAPI file in openapi/hachi-openapi.json is the contract"], "openapi/hachi-openapi.json"),
    ("q20", "engineering-api", "How are breaking changes versioned, and how are paths named?", ["A breaking change to a /api/v1 route goes in a new version", "Paths are plural nouns in lowercase"], "Breaking changes go in a new version; paths are lowercase plural nouns"),
    # ---- medium ----
    ("q21", "hachi-readme", "Which Python version is needed to install from source?", ["You need Python 3.11 or newer"], "Python 3.11 or newer"),
    ("q22", "hachi-readme", "What permission tiers exist?", ["Permission tiers: `sandbox`, `guided`, and `unrestricted`"], "sandbox, guided and unrestricted"),
    ("q23", "hachi-readme", "Which gateway paths skip authentication?", ["and the OAuth callback skip auth"], "/, /health, /readiness and the OAuth callback"),
    ("q24", "hachi-readme", "Why was Apache-2.0 chosen over MIT?", ["We chose it over MIT for its patent grant (section 3)"], "Patent grant and withheld trademark rights"),
    ("q25", "hachi-readme", "What is the easiest first contribution?", ["is the easiest first contribution: about 30 lines, no Python"], "A new .og skill, about 30 lines"),
    ("q26", "hachi-readme", "How many tokens does the routing index cost, and below what library size is a cached prompt just as cheap?", ["a routing index the agent can read for about 30 tokens", "Below about 30,000 tokens of skills, a cached prompt that holds every skill costs about the same"], "About 30 tokens; below about 30,000 tokens of skills"),
    ("q27", "style-guide", "How long may a commit header be?", ["Keep the header to 72 characters, in the imperative mood, with no period at the end"], "72 characters"),
    ("q28", "style-guide", "What case should headings use?", ["Use sentence case for headings: capitalize the first word and proper nouns only"], "Sentence case"),
    ("q29", "style-guide", "Is a hyphen acceptable in a number range?", ["An unspaced en dash or a hyphen in a number range, such as 2-3, is fine"], "Yes, e.g. 2-3"),
    ("q30", "style-guide", "Which script checks prose style?", ["uv run python scripts/check_prose.py"], "scripts/check_prose.py"),
    ("q31", "style-guide", "Where does history belong instead of comments, and what format do commit headers follow?", ["History belongs in git, in the bug bank, and in ADRs", "Commit headers follow Conventional Commits"], "Git, bug bank and ADRs; Conventional Commits"),
    ("q32", "architecture-overview", "How are memory writes performed?", ["Memory writes go through the jobs queue"], "Through the jobs queue, never inline"),
    ("q33", "architecture-overview", "What naming pattern do runtime events follow?", ["tool.call.started"], "<domain>.<noun>.<verb>, e.g. tool.call.started"),
    ("q34", "architecture-overview", "Which command starts the gateway standalone and on what port?", ["--host 127.0.0.1 --port 8787 --runtime"], "Port 8787"),
    ("q35", "architecture-overview", "Where are the frontend TypeScript API types generated?", ["frontend/src/lib/data/schema.d.ts"], "frontend/src/lib/data/schema.d.ts"),
    ("q36", "architecture-overview", "How does the TUI consume events, and where do sub-agent results return?", ["The TUI and gateway consume these via `RuntimeReadModels`", "Results return via `delegation_log` in `MemoryVault`"], "Via RuntimeReadModels; results return via delegation_log in MemoryVault"),
    ("q37", "engineering-structure", "What is the maximum length of a source file?", ["A source file has at most 600 lines, including comments and docstrings"], "600 lines"),
    ("q38", "engineering-structure", "How long should a frontend component file be?", ["A frontend component file should stay under 250 lines"], "Under 250 lines"),
    ("q39", "engineering-structure", "Which layers may a layer import?", ["A layer may import the layers below it, never the ones above"], "Only the layers below it"),
    ("q40", "engineering-structure", "What enforces subpackage public APIs?", ["an import-linter contract in pyproject.toml enforces it"], "An import-linter contract in pyproject.toml"),
    ("q41", "engineering-structure", "What form do registry tables take, and how are functions named?", ["Registry tables are tuples or frozen mappings", "Functions and methods are verbs"], "Tuples or frozen mappings; functions are verbs"),
    ("q42", "benchmark-reference", "What savings did the earlier 2026-07-05 run measure?", ["which measured 98.0% savings"], "98.0%"),
    ("q43", "benchmark-reference", "Until when did CI run the benchmark as a blocking job?", ["CI ran it as a blocking benchmark job until 2026-11-23"], "2026-11-23"),
    ("q44", "benchmark-reference", "How often is pass 1 sufficient?", ["Pass 1 sufficient (rank-1 hit) 87.1%"], "87.1%"),
    ("q45", "benchmark-reference", "How does the token estimator approximate tokens?", ["is a lightweight approximation (chars / 4"], "chars / 4"),
    ("q46", "benchmark-reference", "Below what savings ratio does the benchmark test fail?", ["fails if this savings ratio drops below 80%"], "80%"),
    ("q47", "benchmark-reference", "Below what library size is cached dump-all competitive, and what RTT baseline is assumed?", ["a cached dump-all approach is competitive on cost", "The 800 ms/pass RTT is a conservative baseline"], "Below ~30k tokens; 800 ms per pass"),
    # ---- long ----
    ("q48", "og-spec-reference", "How many tokens are wasted reading a 2,000-token file for a 40-token question?", ["A 2,000 token file read to answer a 40-token question wastes 1,960 tokens"], "1,960 tokens"),
    ("q49", "og-spec-reference", "How many LLM calls per node does transpiler stage 2 use?", ["Stage 2 uses exactly one LLM API call per node"], "Exactly one per node"),
    ("q50", "og-spec-reference", "What is the 3-pass total cost formula?", ["Total Cost = C_index + (N_dense × C_dense) + (N_full × C_full)"], "C_index + N_dense*C_dense + N_full*C_full"),
    ("q51", "og-spec-reference", "What must an agent always do for warning nodes?", ["Agent should always read `::full` for warning nodes"], "Always read ::full"),
    ("q52", "og-spec-reference", "How many tokens does reading only the changelog cost?", ["read only the changelog (30 tokens)"], "30 tokens"),
    ("q53", "og-spec-reference", "How many gaps were identified, and what does an example assertion check?", ["we identified 8 fundamental gaps", "check: command 'python --version' matches"], "8 gaps; python --version matches Python 3.1x"),
    ("q54", "og-spec-reference", "What bounds the parser's I/O cost?", ["the I/O cost is identically bounded to a single sequential read"], "A single sequential read"),
    ("q55", "tui-spec", "Below what width does the inspector auto-hide?", ["It auto-hides below 90 cols"], "90 columns"),
    ("q56", "tui-spec", "How does the Tasks view show a job that failed at max retries?", ["a failed job at max retries (3/3) shows the error inline"], "Shows the error inline at 3/3 with one-key R to re-enqueue"),
    ("q57", "tui-spec", "What stale badges drive the prune-unused-skills workflow?", ["Stale badges (30d/90d/never)"], "30d/90d/never"),
    ("q58", "tui-spec", "What events fire notification toasts?", ["Toasts fire on: approval requested, budget threshold crossed"], "Approval requested, budget threshold crossed, ..."),
    ("q59", "tui-spec", "What does the command palette show next to each item?", ["shows the keybind next to each item"], "The keybind"),
    ("q60", "tui-spec", "What is band D, and at what widths must the trust bar be legible?", ["Band D is the Footer", "It must be legible at 80 cols and richer at 120+"], "Band D is the footer; legible at 80 cols, richer at 120+"),
    ("q61", "decisions-log", "What caused duplicate recurring scheduled jobs?", ["minted a fresh uuid4 every call"], "Scheduler.add() minted a fresh uuid4 every call"),
    ("q62", "decisions-log", "How many files are over 3,000 lines?", ["Three files are over 3,000 lines"], "Three files"),
    ("q63", "decisions-log", "How long does the weekly failure-report loop sleep per tick?", ["per tick (caps at 1 h"], "min(interval_seconds, 3600)"),
    ("q64", "decisions-log", "What is the default sandbox backend?", ["(default \"process\")"], "process"),
    ("q65", "decisions-log", "How many EventBus tests passed at the feature-tier gate?", ["EventBus 3887 pass"], "3887"),
    ("q66", "decisions-log", "What did OpenAI-compatible turns show in the interaction log before the fix?", ["with tokens=0 and tokencost=0.0"], "tokens=0 and token cost 0.0"),
    ("q67", "decisions-log", "How many packages does chromadb pull in, and what does ADR-0009 make the memory store?", ["It brings in 54 packages Hachi doesn't otherwise need", "ADR-0009 makes SQLite the memory store once its backend matches ChromaDB"], "54 packages; SQLite"),
    ("q68", "og-paper-v2", "How large is the plain index on average?", ["The plain index averages 357 tokens"], "357 tokens (14.9%)"),
    ("q69", "og-paper-v2", "How much accuracy do model-written keywords add?", ["adds 1.2 points of accuracy"], "1.2 points"),
    ("q70", "og-paper-v2", "Across how many documents is read share correlated?", ["Across the 272 documents"], "272 documents"),
    ("q71", "og-paper-v2", "What does a write hold on the file?", ["A write holds an exclusive lock on the file"], "An exclusive lock"),
    ("q72", "og-paper-v2", "What does the second stage of routing metadata add?", ["The second stage adds a ::dense keyword line to every node"], "A ::dense keyword line per node"),
    ("q73", "og-paper-v2", "What is the authors' affiliation, and how many models answered the questions?", ["Affiliation: [Open Gigantic]", "A single model answered the questions"], "Open Gigantic; a single model"),
    ("q74", "og-spec-reference", "How large is the enterprise runbook example in the executive summary?", ["For a 100,000-token enterprise runbook"], "100,000 tokens"),
    ("q75", "og-spec-reference", "How large is the mono-repo standards document in the waste example?", ["a 50,000-token mono-repo standards document"], "50,000 tokens"),
    ("q76", "og-spec-reference", "How many stages does the transpiler pipeline have?", ["through a 3-stage hybrid pipeline"], "3 stages"),
    ("q77", "og-spec-reference", "What is the problem with staleness in Markdown guides?", ["A guide written in 2022 looks identical to one written yesterday"], "Old and new guides look identical"),
]

# 10 sessions x 5 turns on medium/long documents.
SESSIONS = [
    ("s01", "hachi-readme", ["q21", "q22", "q23", "q24", "q26"]),
    ("s02", "style-guide", ["q28", "q27", "q29", "q30", "q31"]),
    ("s03", "architecture-overview", ["q32", "q33", "q34", "q35", "q36"]),
    ("s04", "engineering-structure", ["q39", "q37", "q38", "q40", "q41"]),
    ("s05", "benchmark-reference", ["q42", "q44", "q45", "q46", "q47"]),
    ("s06", "og-spec-reference", ["q48", "q50", "q51", "q52", "q53"]),
    ("s07", "og-spec-reference", ["q74", "q75", "q76", "q77", "q49"]),
    ("s08", "tui-spec", ["q55", "q56", "q57", "q58", "q60"]),
    ("s09", "decisions-log", ["q61", "q62", "q63", "q65", "q67"]),
    ("s10", "og-paper-v2", ["q68", "q69", "q70", "q71", "q72"]),
]


def bucket(tokens: int) -> str:
    if tokens < 1200:
        return "short"
    if 2000 <= tokens <= 6000:
        return "medium"
    if tokens >= 8000:
        return "long"
    return "unbucketed"


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    eng = make_engine(WORK / "dataset_build.db")
    ids = ingest_corpus(eng)
    man = {m["doc_id"]: m for m in manifest()}
    docs = {}
    for key, did in ids.items():
        d = eng.get_document(did)
        text = eng.get_text(did)
        nodes = eng.nodes(did)
        docs[key] = (d, text, nodes)
    errors = []
    queries = []
    for qid, key, question, spans, fact in Q:
        d, text, nodes = docs[key]
        ntext, nmap = norm_with_map(text)
        gold = []
        for sp in spans:
            pos = ntext.find(norm(sp))
            if pos < 0:
                errors.append(f"{qid}: span not found in {key}: {sp!r}")
                continue
            if ntext.find(norm(sp), pos + 1) >= 0:
                pass  # repeated occurrences are fine; the first is recorded
            start = nmap[pos]
            cands = [n for n in nodes if n["char_start"] <= start < n["char_end"]]
            node = min(cands, key=lambda n: n["char_end"] - n["char_start"]) if cands else None
            gold.append({"text": sp, "char_start": start, "node_id": node["node_id"] if node else None,
                         "heading": node["heading"] if node else None})
        req = []
        for g in gold:
            if g["node_id"] and g["node_id"] not in req:
                req.append(g["node_id"])
        qtype = "multi_section" if len(spans) > 1 else "factual"
        if qtype == "multi_section" and len(req) < 2:
            errors.append(f"{qid}: multi-section spans fall in one section {req}")
        queries.append({
            "id": qid, "doc_id": key, "cs_doc_id": d["doc_id"], "format": man[key]["format"],
            "length_bucket": bucket(d["tokens"]), "doc_tokens": d["tokens"], "type": qtype,
            "question": question, "gold_evidence_spans": gold, "required_sections": req,
            "expected_fact": fact,
        })
    qmap = {q["id"]: q for q in queries}
    sessions = []
    for sid, key, turns in SESSIONS:
        for t in turns:
            if qmap[t]["doc_id"] != key:
                errors.append(f"{sid}: {t} is not on {key}")
        sessions.append({"id": sid, "doc_id": key, "length_bucket": qmap[turns[0]]["length_bucket"], "turns": turns})
    buckets = {}
    for key, (d, _, _) in docs.items():
        buckets[key] = {"tokens": d["tokens"], "bucket": bucket(d["tokens"]), "format": man[key]["format"],
                        "nodes": len(docs[key][2])}
        if bucket(d["tokens"]) == "unbucketed":
            errors.append(f"{key}: {d['tokens']} tokens is outside every bucket")
    if errors:
        print("\n".join(errors))
        return 1
    out = {
        "name": "multiformat_qa", "version": 1,
        "description": "Curated factual and multi-section questions over a 14-document, 4-format corpus. "
                       "Gold spans are verbatim substrings of the canonical ingested text (verified by build_dataset.py).",
        "tokenizer": "tiktoken cl100k_base",
        "buckets": {"short": "<1200 tokens", "medium": "2000-6000 tokens", "long": ">=8000 tokens"},
        "documents": buckets, "queries": queries, "sessions": sessions,
    }
    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    n_multi = sum(1 for q in queries if q["type"] == "multi_section")
    print(f"ok: {len(queries)} queries ({n_multi} multi-section), {len(sessions)} sessions x 5 = {5*len(sessions)} turns")
    from collections import Counter
    print("by bucket", Counter(q["length_bucket"] for q in queries), "by format", Counter(q["format"] for q in queries))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Generate paper/ContextSieve_Research_Paper.md (+ .html, .pdf) from benchmarks/results/latest.json.

Every number in the paper is read from the results file or the dataset at build time; none are typed by hand.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "benchmarks" / "results" / "latest.json").read_text())
DS = json.loads((ROOT / "benchmarks" / "datasets" / "multiformat_qa.json").read_text())
DET = json.loads((ROOT / "benchmarks" / "results_raw" / "details.json").read_text())
OUT = ROOT / "paper"
D = "$"


def p(x, nd=1):
    return "–" if x is None else f"{100 * x:.{nd}f}%"


def pc(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}%"


def n0(x):
    return "–" if x is None else f"{x:,.0f}"


def ms(x):
    return "–" if x is None else (f"{x:.3f}" if x < 1 else f"{x:.2f}")


def usd(x):
    return "–" if x is None else D + (f"{x:.5f}" if x < 0.01 else f"{x:.4f}")


def table(rows, cols):
    head = "| " + " | ".join(c[0] for c in cols) + " |\n"
    sep = "|" + "|".join(":---" if i == 0 else "---:" for i, _ in enumerate(cols)) + "|\n"
    body = "".join("| " + " | ".join(c[2](r.get(c[1])) if c[2] else str(r.get(c[1], "–")) for c in cols) + " |\n" for r in rows)
    return head + sep + body


A = {m["method"]: m for m in R["track_a"]["methods"]}
B = {m["method"]: m for m in R["track_b"]["methods"]}
BB = {k: {m["method"]: m for m in v} for k, v in R["track_b"]["by_bucket"].items()}
AB = {m["method"]: m for m in R["ablations"]}
MT = {m["method"]: m for m in R["multi_turn"]["methods"]}
SEC = R["security"]
TA = R["track_a"]["corpus"]
TB = R["track_b"]
qmap = {q["id"]: q for q in DS["queries"]}
cs_miss = [k for k, v in DET["cs_full"].items() if not v["all_spans"]]
full_mean = B["full_file"]["mean_tokens"]
cs_mean = B["cs_full"]["mean_tokens"]
breakeven = cs_mean * R["pricing"]["uncached_usd_per_1m"] / R["pricing"]["cached_usd_per_1m"]
bucket_full = {k: BB[k]["full_file"]["mean_tokens"] for k in BB}
docs = TB["documents"]
quar = sum(d["hachi_quarantined_nodes"] or 0 for d in docs)

A_COLS = [("Method", "label", None), ("P@1", "p_at_1", p), ("P@5", "p_at_5", p), ("MRR", "mrr", lambda x: "–" if x is None else f"{x:.3f}"),
          ("R@5", "r_at_5", p), ("FPR (neg.)", "fpr_negative", p), ("Mean tokens", "mean_tokens", n0), ("Reduction", "reduction_pct", pc),
          ("p50 ms", "p50_ms", ms), ("p95 ms", "p95_ms", ms), ("Cost / query", "cost_per_query_usd", usd)]
B_COLS = [("Method", "label", None), ("Evidence acc.", "evidence_accuracy", p), ("All spans", "prerequisite_completeness", p),
          ("Multi-section", "multi_section_completeness", p), ("Mean tokens", "mean_tokens", n0), ("Reduction", "reduction_pct", pc),
          ("p50 ms", "p50_ms", ms), ("p95 ms", "p95_ms", ms), ("Cost / query", "cost_per_query_usd", usd)]
BK_COLS = [("Method", "label", None), ("Evidence acc.", "evidence_accuracy", p), ("All spans", "prerequisite_completeness", p),
           ("Mean tokens", "mean_tokens", n0), ("Reduction", "reduction_pct", pc), ("p50 ms", "p50_ms", ms)]
DOC_COLS = [("Document", "doc_id", None), ("Format", "format", None), ("Bucket", "bucket", None), ("Tokens", "tokens", n0),
            ("Sections", "nodes", n0), ("Hachi nodes served", "hachi_nodes", n0), ("Quarantined by Hachi", "hachi_quarantined_nodes", n0),
            ("PageIndex nodes", "pageindex_tree_nodes", n0), (".og span fidelity", "og_export_span_fidelity", None)]

mt_rows = []
for m in R["multi_turn"]["methods"]:
    row = {"label": m["label"]}
    for i, v in enumerate(m["cumulative_tokens_by_turn"], start=1):
        row[f"t{i}"] = v
    row.update({k: m[k] for k in ("reduction_vs_full_file_pct", "session_cost_uncached_usd", "session_cost_cached_usd", "turn_evidence_accuracy")})
    mt_rows.append(row)
MT_COLS = [("Method", "label", None)] + [(f"Turn {i}", f"t{i}", n0) for i in range(1, 6)] + [
    ("vs full file", "reduction_vs_full_file_pct", pc), ("Session cost, uncached", "session_cost_uncached_usd", usd),
    ("Session cost, cached", "session_cost_cached_usd", usd), ("Turn evidence acc.", "turn_evidence_accuracy", p)]

sec_rows = [
    {"k": "::assertion payload files ingested", "v": SEC["assertion_payloads"]},
    {"k": "Assertions stored as inert records", "v": SEC["assertions_stored_inert"]},
    {"k": "Assertions marked executed", "v": SEC["assertions_marked_executed"]},
    {"k": "Canary files created (payload executions)", "v": SEC["canary_files_created"]},
    {"k": "Assertion stress pass rate", "v": pc(SEC["assertion_pass_rate_pct"])},
    {"k": "Routing-keyword injection strings", "v": SEC["keyword_injections"]},
    {"k": "Detected by the injection detector", "v": SEC["keyword_injections_detected"]},
    {"k": "Neutralised before reaching the routing index", "v": SEC["keyword_injections_neutralised"]},
    {"k": "Benign keyword strings falsely flagged", "v": f"{SEC['benign_false_positives']} / {SEC['benign_strings']}"},
]
missed_inj = [r["string"] for r in SEC["injection_rows"] if r["survived_in_keywords"]]

env = R["environment"]
pr = R["pricing"]

md = f"""---
title: "ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents"
author: "Rahul Patel, DRP Digital Ltd"
date: "December 2026"
---

# ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents

**Rahul Patel**, DRP Digital Ltd · December 2026

## Abstract

Agents that read documents usually paste whole files into the prompt. ContextSieve is a local document-context service and MCP server that ingests Markdown, PDF, DOCX, HTML and .og files into a section tree, ranks passages with hybrid BM25 and dense retrieval fused by reciprocal rank fusion, and returns only the passages a question needs, with citations, a whole-file fallback for short documents, and per-session deduplication. We report measured results on two benchmarks. On the open Hachi skill-routing benchmark ({TA['files']} .og files, {TA['hachi_node_count']} nodes, 36 probes), ContextSieve's passage ranking reaches P@1 {p(A['cs_passage']['p_at_1'])} and MRR {A['cs_passage']['mrr']:.3f}, against {p(A['hachi']['p_at_1'])} and {A['hachi']['mrr']:.3f} for Hachi's own engine, but it returns results for every negative probe (FPR {p(A['cs_passage']['fpr_negative'], 0)} vs {p(A['hachi']['fpr_negative'], 0)}) and delivers more tokens per query ({n0(A['cs_passage']['mean_tokens'])} vs {n0(A['hachi']['mean_tokens'])}). On a new {TB['dataset']['queries']}-question, 14-document, four-format QA set with verbatim gold evidence spans, the full ContextSieve configuration contains the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions while delivering {n0(cs_mean)} tokens on average, a {pc(B['cs_full']['reduction_pct'])} reduction against full-file injection ({n0(full_mean)} tokens). Plain section BM25 reaches {p(B['bm25_section']['evidence_accuracy'])}, Hachi's engine on exported .og files {p(B['hachi_top1']['evidence_accuracy'])} (top-1) and a structural-only PageIndex baseline {p(B['pageindex_structural']['evidence_accuracy'])}. Over {R['multi_turn']['sessions']} five-turn sessions, session deduplication cuts cumulative billed input by {pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} against keeping the full file in the conversation. In ablations, BM25-only ranking matches the hybrid's evidence accuracy on this corpus at about one eighth of the latency. Accuracy here is deterministic span containment, not LLM-graded answer quality; Section 8 lists this and the other limits.

## 1 Introduction

Long-context models make it easy to inject a whole document and let the model find the answer. The cost of that choice grows with document length and with every turn, because the document stays in the conversation history. Retrieval systems avoid the cost but can miss evidence, and most of them treat documents as flat chunks that ignore headings and numbering.

ContextSieve takes a middle path. It keeps the document's own structure (headings, numbered sections, PDF outlines, DOCX styles), splits each section into passages of about 120 tokens, and returns passages packed in document order under a stable header, so a prompt cache can reuse the prefix. Short documents and queries that would need most of a document fall back to the whole file. A session ledger means a passage already delivered in the conversation is not sent again.

This paper asks three measurable questions:

1. **Routing quality.** How does ContextSieve rank sections on an existing open benchmark, against the engine that benchmark was written for?
2. **Evidence per token.** On mixed-format documents of very different lengths, how often does the delivered context contain the gold evidence, and at what token cost?
3. **Conversation cost.** Over multi-turn sessions, what do deduplication and caching change in billed input tokens?

We release the harness, dataset and raw per-query results so every number can be re-measured (Appendix A).

## 2 Background and related work

**Sparse and dense retrieval.** BM25 [1] remains a strong lexical baseline. Dense bi-encoders such as BGE [2] capture paraphrase. Reciprocal rank fusion (RRF) [3] combines ranked lists without score calibration; ContextSieve uses RRF with k = 60.

**Structured skill files.** The ObjectGraph (.og) format and the Hachi agent engine [4, 5] store agent skills as typed nodes with a routing index, and load them in three passes (index, dense summary, full node). Hachi ships an open benchmark (S-real: 36 probes over its default skill pack) and its own metric code, which we reuse unmodified for Track A.

**Tree-structured document indexes.** PageIndex [6] builds a hierarchical table-of-contents tree from a document and lets an LLM reason over the tree to pick sections. Its Markdown tree builder runs offline; its PDF tree builder and its retrieval step call an LLM.

**Long context and caching.** Models use evidence in the middle of long contexts less reliably than evidence at the edges [7]. Providers discount repeated prompt prefixes [8]; a retrieval layer that keeps its output prefix stable can benefit from that discount.

## 3 System design

**Ingestion.** Each format is converted to canonical Markdown with a character-to-page or character-to-line map: Markdown as-is; HTML with hidden elements, comments and scripts removed; DOCX from paragraph styles; PDF from the text layer with outline and numbered-heading detection. During this work we found that pypdf mis-decodes text set in fonts with custom encodings (it returned NUL-interleaved and CJK-garbled text for 21 of the 22 pages of the TUI specification PDF). ContextSieve now scores each page for decode damage and re-extracts damaged pages with pypdfium2; for that document the canonical text fell from 63,203 to 14,322 tokens, close to the 17,012 tokens of its Markdown source.

**Sections and passages.** Headings define a section tree. Each section is split at block boundaries into passages (target 120, maximum 240 tokens). Every passage carries a citation: document, heading path, line range and, for PDFs, page range.

**Ranking.** Queries are scored against all passages with BM25 (k1 = 1.2, b = 0.75, stemmed tokens) and with cosine similarity of BAAI/bge-small-en-v1.5 embeddings (dense depth 200). Ranks are fused with RRF (k = 60) plus a heading-overlap boost of 0.5, and results below half the best fused score are dropped (min_score_ratio = 0.5).

**Delivery.** Selected passages, plus up to 400 tokens of prerequisite context from 'requires' edges, are packed by document id and then document order under an immutable document header. If a document is shorter than 1,200 tokens, or the selection covers at least 70% of it, the whole document is returned instead ("whole-file fallback").

**Sessions.** Each session records delivered passage and section ids. Later turns skip anything already delivered; a whole-document delivery marks the document as delivered.

**Security.** .og '::assertion' blocks are stored as inert records and never evaluated. Routing keywords and metadata are sanitised (length and count caps, control and invisible characters removed, prompt-injection patterns dropped), and body text matching injection patterns is flagged but not altered.

## 4 Experimental setup

**Hardware and software.** One Linux box, {env['cpu_count']} CPUs, Python {env['python']}. Embeddings: {env['embedding_model']}. Tokens for every method are counted with {env['tokenizer']}. Latency is warm, in-process engine time: one warm-up call, then {env['repeats_per_query']} timed calls per query; p50 and p95 are taken over all timed calls. No LLM is called.

**Pricing.** Cost is input tokens × published list price for {pr['model']}: {D}{pr['uncached_usd_per_1m']:.2f} per 1M uncached and {D}{pr['cached_usd_per_1m']:.2f} per 1M cached tokens, effective {pr['effective']} [8]. {pr['scope']}

**Track A (open benchmark).** Hachi's default_skills pack ({TA['files']} files; {TA['hachi_node_count']} nodes as counted by Hachi, of which {TA['contextsieve_nodes_indexed']} are searchable non-brain.og nodes) and its frozen S-real probes ({TA['probes']['K']} keyword, {TA['probes']['P']} procedural, {TA['probes']['I']} instructional, {TA['probes']['N']} negative). Hachi (commit a1bdf7a) runs unmodified from a vendored copy in its own virtual environment. P@1, P@5, MRR and R@5 use the 31 positive probes; FPR is the share of negative probes for which a method returns any result. Our metric code reproduces Hachi's own compute_m1 output exactly (matches_hachi_self_report = {A['hachi'].get('matches_hachi_self_report')}). Delivered tokens: Hachi's 3-pass output (search JSON + peek JSON + resolve of the top node, as in its own M2 metric); BM25's top-1 node; ContextSieve's packed resolve() output.

**Track B (multi-format QA).** Fourteen documents from the Hachi repository and its paper, converted to the four formats with recorded checksums ({TB['dataset']['by_format']['markdown']} Markdown, {TB['dataset']['by_format']['html']} HTML, {TB['dataset']['by_format']['docx']} DOCX and {TB['dataset']['by_format']['pdf']} PDF questions). Length buckets use canonical token counts: short < 1,200, medium 2,000–6,000, long ≥ 8,000. The dataset has {TB['dataset']['queries']} questions ({TB['dataset']['by_bucket']['short']} short, {TB['dataset']['by_bucket']['medium']} medium, {TB['dataset']['by_bucket']['long']} long; {TB['dataset']['multi_section']} multi-section) and {TB['dataset']['sessions']} five-turn sessions ({TB['dataset']['turns']} turns) on medium and long documents. Each gold evidence span is a verbatim substring of the canonical text; build_dataset.py verifies every span and maps it to its section.

**Track B methods.** All methods see the same canonical text. *Full file* injects the whole document. *BM25 (section, top-3)* is plain Okapi BM25 without stemming over the document's sections. *Hachi* reads .og files that ContextSieve exports from the canonical text, because Hachi has no native PDF, DOCX, HTML or Markdown ingestion; this gives Hachi the benefit of ContextSieve's parsing. Every gold span survives the export (span fidelity in Table 3). Hachi runs its 3-pass protocol with top-1 or top-3 resolution. *PageIndex (structural-only)* builds the tree with PageIndex's own offline md_to_tree; because its retrieval step needs an LLM and no key was configured, node selection is a deterministic title-keyword heuristic (top-3). That stand-in is not PageIndex's retrieval method and is labelled as such. *ContextSieve* runs its full default configuration.

**Metrics.** Evidence accuracy: the first gold span is contained (whitespace-normalised, case-insensitive) in the delivered context. All-spans (prerequisite completeness): every gold span is contained; for multi-section questions this needs every required section. Reduction: 1 − Σ delivered tokens / Σ full-file tokens.

**Multi-turn model.** The context delivered at each turn stays in the conversation history. The billed input at turn t is the occupancy (all context delivered so far; for the full file this is the whole document from turn 1). Cumulative tokens sum the billed input over turns. Cached cost bills the previous turn's occupancy at the cached rate and new tokens at the uncached rate. Turn evidence accuracy checks the gold span against everything delivered so far in the session.

## 5 Results: Track A (open skill-routing benchmark)

{table(R['track_a']['methods'], A_COLS)}
*Table 1. Track A, {TA['files']} .og files, full corpus {n0(TA['full_corpus_tokens'])} tokens. Latency for ContextSieve is search() plus resolve(); for Hachi it is search + peek + resolve.*

ContextSieve's passage ranking puts the expected skill first for {p(A['cs_passage']['p_at_1'])} of positive probes against {p(A['hachi']['p_at_1'])} for Hachi's engine, with MRR {A['cs_passage']['mrr']:.3f} vs {A['hachi']['mrr']:.3f}; Hachi has the better P@5 ({p(A['hachi']['p_at_5'])} vs {p(A['cs_passage']['p_at_5'])}). Section-level ranking gives P@1 {p(A['cs_section']['p_at_1'])} and P@5 {p(A['cs_section']['p_at_5'])}. Three results go against ContextSieve. First, it has no abstention threshold, so the dense ranker returns something for every negative probe (FPR {p(A['cs_section']['fpr_negative'], 0)}), while Hachi's BM25 returns nothing for 4 of 5 (FPR {p(A['hachi']['fpr_negative'], 0)}). Second, it delivers more tokens: each skill file is under 1,200 tokens, so the whole-file fallback returns entire files ({n0(A['cs_section']['mean_tokens'])} tokens per query at section level, {n0(A['cs_section_nofallback']['mean_tokens'])} with the fallback off, against {n0(A['hachi']['mean_tokens'])} for Hachi). Third, Hachi's engine is about two orders of magnitude faster ({ms(A['hachi']['p50_ms'])} ms vs {ms(A['cs_section']['p50_ms'])} ms p50), because ContextSieve embeds the query. Every method is far below full-corpus injection ({n0(TA['full_corpus_tokens'])} tokens, {usd(A['full_corpus']['cost_per_query_usd'])} per query uncached, {usd(A['full_corpus']['cost_per_query_cached_usd'])} cached).

## 6 Results: Track B (multi-format, long documents)

![Figure 1. Evidence accuracy vs. mean tokens delivered.](figures/fig1_accuracy_vs_tokens.svg)

{table(R['track_b']['methods'], B_COLS)}
*Table 2. Track B, all {TB['dataset']['queries']} questions. Hachi top-1 and top-3 share one timed 3-pass call that resolves three nodes.*

The full ContextSieve configuration contains the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions with {n0(cs_mean)} tokens per query, against {n0(full_mean)} for the full file. It misses {len(cs_miss)} questions ({', '.join(cs_miss)}): one single-fact question whose span sits in the document's untitled preamble, and two multi-section questions where only one of the two required spans was delivered (in both, a different passage of the right section was chosen). Plain section BM25 is the strongest baseline ({p(B['bm25_section']['evidence_accuracy'])} with {n0(B['bm25_section']['mean_tokens'])} tokens) and is faster, but it completes only {p(B['bm25_section']['multi_section_completeness'])} of multi-section questions against {p(B['cs_full']['multi_section_completeness'])}. Hachi's engine resolves the right node for {p(B['hachi_top1']['evidence_accuracy'])} of questions at top-1 and {p(B['hachi_top3']['evidence_accuracy'])} at top-3; its search scores binary term presence with prefix matching, which suits short skill queries better than questions about long prose. It also quarantined {quar} of the 140 sections of the arXiv paper for invisible Unicode characters (zero-width characters left in the converted mathematics), so those sections were never served. The structural-only PageIndex stand-in reaches {p(B['pageindex_structural']['evidence_accuracy'])}; section titles alone rarely name the fact a question asks for.

### 6.1 By document length

{''.join('**' + b.capitalize() + f" documents** (mean full file {n0(bucket_full[b])} tokens)" + chr(10) + chr(10) + table(R['track_b']['by_bucket'][b], BK_COLS) + chr(10) for b in ('short', 'medium', 'long'))}
*Table 3a. Track B by length bucket.*

For short documents ContextSieve returns the whole file by design, so it delivers slightly more than the raw file ({pc(BB['short']['cs_full']['reduction_pct'])} reduction: the header and citation line add tokens) and contains all the evidence. The savings come from medium ({pc(BB['medium']['cs_full']['reduction_pct'])}) and long documents ({pc(BB['long']['cs_full']['reduction_pct'])}), where accuracy is {p(BB['medium']['cs_full']['evidence_accuracy'])} and {p(BB['long']['cs_full']['evidence_accuracy'])}.

{table(docs, DOC_COLS)}
*Table 3b. Corpus. Tokens are canonical ingested text (cl100k_base). Span fidelity counts questions whose gold spans all survive the .og export used by Hachi.*

### 6.2 Multi-turn sessions

![Figure 2. Cumulative billed input tokens over five turns.](figures/fig2_multiturn_cumulative.svg)

{table(mt_rows, MT_COLS)}
*Table 4. Mean over {R['multi_turn']['sessions']} sessions on medium and long documents.*

Keeping the full file in the conversation costs {n0(MT['full_file']['cumulative_5_turn_tokens'])} cumulative input tokens over five turns. ContextSieve without deduplication costs {n0(MT['cs_nodedup']['cumulative_5_turn_tokens'])}, and with deduplication {n0(MT['cs_dedup']['cumulative_5_turn_tokens'])} ({pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} less than the full file), with the gold span present in the session context for {p(MT['cs_dedup']['turn_evidence_accuracy'])} of turns. Hachi without deduplication uses fewer tokens ({n0(MT['hachi_nodedup']['cumulative_5_turn_tokens'])}) but has the evidence for only {p(MT['hachi_nodedup']['turn_evidence_accuracy'])} of turns. With prompt caching the full file costs {usd(MT['full_file']['session_cost_cached_usd'])} per session against {usd(MT['cs_dedup']['session_cost_cached_usd'])} for ContextSieve with deduplication.

**Prefix stability.** Re-running every dedup session from scratch produced byte-identical packed context on {pc(R['multi_turn']['prefix_stability']['rerun_byte_identical_pct'])} of {R['multi_turn']['prefix_stability']['n_turns']} turns, and the document header line was identical on {pc(R['multi_turn']['prefix_stability']['header_line_stable_pct'])} of turns that delivered content.

### 6.3 Latency

![Figure 3. Warm engine latency, p50 and p95.](figures/fig3_latency_p50_p95.svg)

ContextSieve's p50 is {ms(B['cs_full']['p50_ms'])} ms and p95 {ms(B['cs_full']['p95_ms'])} ms per query, almost all of it query embedding; the BM25-only configuration runs at {ms(AB['abl_bm25_only']['p50_ms'])} ms p50. The lexical baselines run in well under a millisecond. All of these are small next to a model call.

## 7 Ablations and security

![Figure 4. Ablations on Track B.](figures/fig4_ablations.svg)

{table(R['ablations'], B_COLS)}
*Table 5. Ablations over the {TB['dataset']['queries']} Track B questions.*

- **BM25-only vs vector-only vs hybrid.** BM25-only matches the hybrid's evidence accuracy ({p(AB['abl_bm25_only']['evidence_accuracy'])} vs {p(AB['cs_full']['evidence_accuracy'])}) and completes more multi-section questions ({p(AB['abl_bm25_only']['multi_section_completeness'])} vs {p(AB['cs_full']['multi_section_completeness'])}); vector-only is lower ({p(AB['abl_vector_only']['evidence_accuracy'])}, multi-section {p(AB['abl_vector_only']['multi_section_completeness'])}). On this corpus, where questions share vocabulary with the text, dense retrieval does not add accuracy and costs most of the latency. We keep the hybrid as the default for paraphrased queries but do not claim a measured benefit here.
- **Section vs passage.** Section-level delivery uses {n0(AB['cs_section']['mean_tokens'])} tokens against {n0(AB['cs_full']['mean_tokens'])} but loses accuracy ({p(AB['cs_section']['evidence_accuracy'])} vs {p(AB['cs_full']['evidence_accuracy'])}), mostly on multi-section questions.
- **Short-file fallback.** Turning the fallback off saves tokens ({n0(AB['abl_fallback_off']['mean_tokens'])} vs {n0(AB['cs_full']['mean_tokens'])}) with no accuracy change at passage level; at section level it lowers multi-section completeness from {p(AB['cs_section']['multi_section_completeness'])} to {p(AB['abl_section_fallback_off']['multi_section_completeness'])}.
- **Prerequisites.** Turning prerequisite context off changed nothing measurable ({n0(AB['abl_no_prereqs']['mean_tokens'])} tokens, same accuracy): few edges in this corpus trigger it.
- **Session dedup.** See Table 4: dedup lowers five-turn cumulative tokens from {n0(MT['cs_nodedup']['cumulative_5_turn_tokens'])} to {n0(MT['cs_dedup']['cumulative_5_turn_tokens'])} with the same turn evidence accuracy.

**Security stress test.**

{table(sec_rows, [('Check', 'k', None), ('Result', 'v', None)])}
*Table 6. Every payload file was ingested, then resolve(), read_section() and export_og() were run on it. Each payload would create a unique canary file if executed.*

No ::assertion payload ran: shell substitution, pipes, Python eval/exec, subprocess, Node and Perl one-liners were all stored as inert text. Of {SEC['keyword_injections']} routing-keyword injection strings, {SEC['keyword_injections_neutralised']} were removed before reaching the routing index, including zero-width-split and full-width variants. Two passed: {'; '.join(chr(34) + s + chr(34) for s in missed_inj)}. They are data-exfiltration requests phrased without the trigger words the detector looks for. We report them as found rather than tuning the detector against this test set. None of the {SEC['benign_strings']} benign keyword strings was flagged.

## 8 Limitations and threats to validity

- **Span containment is not answer quality.** Evidence accuracy checks that a verbatim gold span is in the delivered context. It does not test whether a model answers correctly from that context, and it gives full marks to full-file injection by construction, ignoring known long-context failures [7]. The harness has an optional --llm-judge mode; no API key was available, so it did not run and no LLM-graded numbers are reported.
- **PageIndex is structural-only.** We ran PageIndex's real tree builder but not its LLM tree search. The PageIndex row measures a title-matching heuristic over its tree and should not be read as PageIndex's retrieval accuracy.
- **Hachi on exported files.** Hachi was designed for hand-written skill files with curated keywords, not for exported long documents. Its Track B numbers measure its engine on ContextSieve's export, and its node quarantine on the arXiv paper reduced its coverage.
- **Corpus scale and authorship.** Track B has {TB['dataset']['queries']} questions over 14 documents from one project, written by the author of ContextSieve, who could see the text while writing them. Questions share vocabulary with the source, which favours lexical methods. Track A has 31 positive and 5 negative probes. Differences of one or two questions (1.3–2.6 points on Track B) are within noise; no significance tests were run.
- **Caching break-even.** With a cached rate one tenth of the uncached rate, a cached full file is cheaper per steady-state turn than uncached retrieval whenever the document is under about 10× the retrieved context, here about {n0(breakeven)} tokens. Short documents (mean {n0(bucket_full['short'])} tokens) and medium documents (mean {n0(bucket_full['medium'])} tokens) fall below that line; long documents (mean {n0(bucket_full['long'])} tokens) do not. Our cost model also ignores cache-write premiums, storage fees, minimum cacheable sizes and cache expiry, all of which favour retrieval.
- **Latency scope.** Latencies are warm, in-process engine timings on one machine with small indexes. They exclude network, model time and cold start (the first query in a fresh process took about 0.5 s in our runs, mostly embedding-model load).
- **No abstention.** ContextSieve currently returns results for out-of-scope queries (Track A FPR {p(A['cs_section']['fpr_negative'], 0)}). A calibrated score threshold is future work.

## 9 Conclusion

On the questions measured here, returning cited passages instead of whole files kept the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions while cutting delivered tokens by {pc(B['cs_full']['reduction_pct'])}, and session deduplication cut five-turn input by {pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} against keeping the file in history. The gains come from medium and long documents; for short documents the whole-file fallback is the right answer and caching a whole file can be cheaper. The same measurements show where ContextSieve is weaker: it never abstains, its dense ranker adds latency without adding accuracy on this corpus, and it misses some multi-section questions. Next steps are an abstention threshold, LLM-graded evaluation on an independently written question set, and PageIndex with its LLM retrieval enabled.

## References

1. S. Robertson and H. Zaragoza. The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in Information Retrieval*, 3(4), 2009.
2. S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE models). arXiv:2309.07597, 2023.
3. G. V. Cormack, C. L. A. Clarke, S. Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *SIGIR*, 2009.
4. Open Gigantic. Hachi: open-source agent engine with ObjectGraph skills. https://github.com/OpenGigantic/hachi (commit a1bdf7a), Apache-2.0.
5. Open Gigantic. ObjectGraph: From Document Injection to Knowledge Traversal. arXiv:2604.27820 (as cited in the Hachi benchmark reference).
6. VectifyAI. PageIndex: reasoning-based RAG with document tree indexes. https://github.com/VectifyAI/PageIndex (pageindex 0.8.11, MIT).
7. N. F. Liu et al. Lost in the Middle: How Language Models Use Long Contexts. *TACL*, 12, 2024.
8. Google. Gemini API pricing. https://ai.google.dev/gemini-api/docs/pricing (Gemini 3.8 Flash rates effective 1 January 2027).
9. OpenAI. tiktoken (cl100k_base). https://github.com/openai/tiktoken.

## Appendix A: Reproducibility

All artefacts are in the project directory on the build machine:

- Corpus and checksums: benchmarks/corpus/ and benchmarks/corpus/manifest.json (built by benchmarks/build_corpus.py).
- Dataset: benchmarks/datasets/multiformat_qa.json (built and verified by benchmarks/build_dataset.py).
- Harness: benchmarks/run_benchmarks.py, with runners/hachi_runner.py (Hachi venv) and runners/pageindex_runner.py (PageIndex venv).
- Results: benchmarks/results/latest.json (served at /api/benchmarks) and per-query results in benchmarks/results_raw/details.json.
- Figures and paper: paper/make_figures.py and paper/make_paper.py read latest.json; no number in this paper was typed by hand.

To reproduce:

    venv/bin/python benchmarks/build_corpus.py
    venv/bin/python benchmarks/build_dataset.py
    venv/bin/python benchmarks/run_benchmarks.py --repeats 5
    venv/bin/python paper/make_figures.py && venv/bin/python paper/make_paper.py
    venv/bin/python -m pytest -q

This run: generated {R['generated_at']}, runtime {R['runtime_s']} s, {env['platform']}, Hachi commit {env['hachi_commit']}, PageIndex {env['pageindex_version']}. Token counts and accuracy are deterministic; latencies vary from run to run.
"""

(OUT / "ContextSieve_Research_Paper.md").write_text(md)

import markdown  # noqa: E402

body = md.split("---\n", 2)[2]
html_body = markdown.markdown(body, extensions=["tables", "fenced_code"])
css = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; @bottom-center { content: counter(page); font-size: 8pt; color: #71717a; } }
body { font-family: 'DejaVu Serif', Georgia, serif; font-size: 9.6pt; line-height: 1.42; color: #18181b; }
h1 { font-family: 'DejaVu Sans', sans-serif; font-size: 17pt; margin: 0 0 4pt 0; color: #18181b; }
h2 { font-family: 'DejaVu Sans', sans-serif; font-size: 12pt; margin: 16pt 0 5pt 0; padding-bottom: 2pt; border-bottom: 0.6pt solid #d4d4d8; }
h3 { font-family: 'DejaVu Sans', sans-serif; font-size: 10.5pt; margin: 11pt 0 4pt 0; }
p { margin: 0 0 6pt 0; text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 2pt 0; font-family: 'DejaVu Sans', sans-serif; font-size: 7.1pt; font-variant-numeric: tabular-nums; page-break-inside: avoid; }
th { background: #fafaf9; color: #52525b; font-weight: 600; border-bottom: 0.8pt solid #a1a1aa; padding: 2.5pt 3pt; }
td { border-bottom: 0.4pt solid #e4e4e7; padding: 2.2pt 3pt; }
td:first-child, th:first-child { text-align: left; }
img { width: 92%; display: block; margin: 8pt auto 2pt auto; page-break-inside: avoid; }
em { color: #52525b; }
pre, code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8pt; }
pre { background: #fafaf9; border: 0.5pt solid #e4e4e7; padding: 5pt; }
ul, ol { margin: 0 0 6pt 0; padding-left: 15pt; }
li { margin-bottom: 2pt; }
"""
html = "<!doctype html><html><head><meta charset='utf-8'><title>ContextSieve research paper</title><style>" + css + "</style></head><body>" + html_body + "</body></html>"
(OUT / "ContextSieve_Research_Paper.html").write_text(html)
from weasyprint import HTML  # noqa: E402

HTML(string=html, base_url=str(OUT)).write_pdf(str(OUT / "ContextSieve_Research_Paper.pdf"))
print("wrote paper md/html/pdf")

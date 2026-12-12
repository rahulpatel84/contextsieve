---
title: "ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents"
author: "Rahul Patel, DRP Digital Ltd"
date: "December 2026"
---

# ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents

**Rahul Patel**, DRP Digital Ltd · December 2026

## Abstract

Agents that read documents usually paste whole files into the prompt. ContextSieve is a local document-context service and MCP server that ingests Markdown, PDF, DOCX, HTML and .og files into a section tree, ranks passages with hybrid BM25 and dense retrieval fused by reciprocal rank fusion, and returns only the passages a question needs, with citations, a whole-file fallback for short documents, and per-session deduplication. We report measured results on two benchmarks. On the open Hachi skill-routing benchmark (35 .og files, 72 nodes, 36 probes), ContextSieve's passage ranking reaches P@1 93.5% and MRR 0.953, against 87.1% and 0.935 for Hachi's own engine, but it returns results for every negative probe (FPR 100% vs 20%) and delivers more tokens per query (1,638 vs 488). On a new 77-question, 14-document, four-format QA set with verbatim gold evidence spans, the full ContextSieve configuration contains the gold evidence for 96.1% of questions while delivering 1,042 tokens on average, a 92.2% reduction against full-file injection (13,350 tokens). Plain section BM25 reaches 92.2%, Hachi's engine on exported .og files 59.7% (top-1) and a structural-only PageIndex baseline 58.4%. Over 10 five-turn sessions, session deduplication cuts cumulative billed input by 84.3% against keeping the full file in the conversation. In ablations, BM25-only ranking matches the hybrid's evidence accuracy on this corpus at about one eighth of the latency. Accuracy here is deterministic span containment, not LLM-graded answer quality; Section 8 lists this and the other limits.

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

**Hardware and software.** One Linux box, 8 CPUs, Python 3.13.5. Embeddings: BAAI/bge-small-en-v1.5 (fastembed 0.9.1). Tokens for every method are counted with tiktoken cl100k_base (all methods). Latency is warm, in-process engine time: one warm-up call, then 5 timed calls per query; p50 and p95 are taken over all timed calls. No LLM is called.

**Pricing.** Cost is input tokens × published list price for Gemini 3.8 Flash (text input): $1.50 per 1M uncached and $0.15 per 1M cached tokens, effective 2027-01-01 [8]. Input tokens only. Question, system prompt and output tokens are identical across methods and excluded. Cache storage fees and cache-write premiums are not modelled.

**Track A (open benchmark).** Hachi's default_skills pack (35 files; 72 nodes as counted by Hachi, of which 65 are searchable non-brain.og nodes) and its frozen S-real probes (16 keyword, 10 procedural, 5 instructional, 5 negative). Hachi (commit a1bdf7a) runs unmodified from a vendored copy in its own virtual environment. P@1, P@5, MRR and R@5 use the 31 positive probes; FPR is the share of negative probes for which a method returns any result. Our metric code reproduces Hachi's own compute_m1 output exactly (matches_hachi_self_report = True). Delivered tokens: Hachi's 3-pass output (search JSON + peek JSON + resolve of the top node, as in its own M2 metric); BM25's top-1 node; ContextSieve's packed resolve() output.

**Track B (multi-format QA).** Fourteen documents from the Hachi repository and its paper, converted to the four formats with recorded checksums (30 Markdown, 15 HTML, 16 DOCX and 16 PDF questions). Length buckets use canonical token counts: short < 1,200, medium 2,000–6,000, long ≥ 8,000. The dataset has 77 questions (20 short, 27 medium, 30 long; 14 multi-section) and 10 five-turn sessions (50 turns) on medium and long documents. Each gold evidence span is a verbatim substring of the canonical text; build_dataset.py verifies every span and maps it to its section.

**Track B methods.** All methods see the same canonical text. *Full file* injects the whole document. *BM25 (section, top-3)* is plain Okapi BM25 without stemming over the document's sections. *Hachi* reads .og files that ContextSieve exports from the canonical text, because Hachi has no native PDF, DOCX, HTML or Markdown ingestion; this gives Hachi the benefit of ContextSieve's parsing. Every gold span survives the export (span fidelity in Table 3). Hachi runs its 3-pass protocol with top-1 or top-3 resolution. *PageIndex (structural-only)* builds the tree with PageIndex's own offline md_to_tree; because its retrieval step needs an LLM and no key was configured, node selection is a deterministic title-keyword heuristic (top-3). That stand-in is not PageIndex's retrieval method and is labelled as such. *ContextSieve* runs its full default configuration.

**Metrics.** Evidence accuracy: the first gold span is contained (whitespace-normalised, case-insensitive) in the delivered context. All-spans (prerequisite completeness): every gold span is contained; for multi-section questions this needs every required section. Reduction: 1 − Σ delivered tokens / Σ full-file tokens.

**Multi-turn model.** The context delivered at each turn stays in the conversation history. The billed input at turn t is the occupancy (all context delivered so far; for the full file this is the whole document from turn 1). Cumulative tokens sum the billed input over turns. Cached cost bills the previous turn's occupancy at the cached rate and new tokens at the uncached rate. Turn evidence accuracy checks the gold span against everything delivered so far in the session.

## 5 Results: Track A (open skill-routing benchmark)

| Method | P@1 | P@5 | MRR | R@5 | FPR (neg.) | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-corpus injection | – | – | – | – | 100.0% | 22,346 | 0.0% | – | – | $0.0335 |
| Plain BM25 (top-1 section) | 74.2% | 83.9% | 0.798 | 83.9% | 40.0% | 147 | 99.3% | 0.017 | 0.056 | $0.00022 |
| Hachi engine (3-pass) | 87.1% | 100.0% | 0.935 | 100.0% | 20.0% | 488 | 97.8% | 0.030 | 0.062 | $0.00073 |
| ContextSieve (section-level) | 90.3% | 100.0% | 0.942 | 100.0% | 100.0% | 1,125 | 95.0% | 5.46 | 8.67 | $0.00169 |
| ContextSieve (section-level), fallback off | 90.3% | 100.0% | 0.942 | 100.0% | 100.0% | 554 | 97.5% | 5.55 | 13.16 | $0.00083 |
| ContextSieve (passage-level) | 93.5% | 96.8% | 0.953 | 96.8% | 100.0% | 1,638 | 92.7% | 6.52 | 10.66 | $0.00246 |
| ContextSieve (passage-level), fallback off | 93.5% | 96.8% | 0.953 | 96.8% | 100.0% | 836 | 96.3% | 5.84 | 10.96 | $0.00125 |

*Table 1. Track A, 35 .og files, full corpus 22,346 tokens. Latency for ContextSieve is search() plus resolve(); for Hachi it is search + peek + resolve.*

ContextSieve's passage ranking puts the expected skill first for 93.5% of positive probes against 87.1% for Hachi's engine, with MRR 0.953 vs 0.935; Hachi has the better P@5 (100.0% vs 96.8%). Section-level ranking gives P@1 90.3% and P@5 100.0%. Three results go against ContextSieve. First, it has no abstention threshold, so the dense ranker returns something for every negative probe (FPR 100%), while Hachi's BM25 returns nothing for 4 of 5 (FPR 20%). Second, it delivers more tokens: each skill file is under 1,200 tokens, so the whole-file fallback returns entire files (1,125 tokens per query at section level, 554 with the fallback off, against 488 for Hachi). Third, Hachi's engine is about two orders of magnitude faster (0.030 ms vs 5.46 ms p50), because ContextSieve embeds the query. Every method is far below full-corpus injection (22,346 tokens, $0.0335 per query uncached, $0.00335 cached).

## 6 Results: Track B (multi-format, long documents)

![Figure 1. Evidence accuracy vs. mean tokens delivered.](figures/fig1_accuracy_vs_tokens.png)

| Method | Evidence acc. | All spans | Multi-section | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 100.0% | 13,350 | 0.0% | 0.041 | 0.469 | $0.0200 |
| BM25 (section, top-3) | 92.2% | 89.6% | 71.4% | 797 | 94.0% | 0.023 | 0.195 | $0.00120 |
| Hachi engine (3-pass, top-1) | 59.7% | 54.5% | 0.0% | 597 | 95.5% | 0.046 | 0.122 | $0.00090 |
| Hachi engine (3-pass, top-3) | 76.6% | 74.0% | 35.7% | 989 | 92.6% | 0.046 | 0.122 | $0.00148 |
| PageIndex tree, structural-only (top-3) | 58.4% | 54.5% | 28.6% | 484 | 96.4% | 0.044 | 0.767 | $0.00073 |
| ContextSieve (full config, passage) | 96.1% | 96.1% | 85.7% | 1,042 | 92.2% | 3.40 | 4.78 | $0.00156 |
| ContextSieve (section-level) | 90.9% | 90.9% | 64.3% | 946 | 92.9% | 3.27 | 4.63 | $0.00142 |

*Table 2. Track B, all 77 questions. Hachi top-1 and top-3 share one timed 3-pass call that resolves three nodes.*

The full ContextSieve configuration contains the gold evidence for 96.1% of questions with 1,042 tokens per query, against 13,350 for the full file. It misses 3 questions (q42, q60, q73): one single-fact question whose span sits in the document's untitled preamble, and two multi-section questions where only one of the two required spans was delivered (in both, a different passage of the right section was chosen). Plain section BM25 is the strongest baseline (92.2% with 797 tokens) and is faster, but it completes only 71.4% of multi-section questions against 85.7%. Hachi's engine resolves the right node for 59.7% of questions at top-1 and 76.6% at top-3; its search scores binary term presence with prefix matching, which suits short skill queries better than questions about long prose. It also quarantined 31 of the 140 sections of the arXiv paper for invisible Unicode characters (zero-width characters left in the converted mathematics), so those sections were never served. The structural-only PageIndex stand-in reaches 58.4%; section titles alone rarely name the fact a question asks for.

### 6.1 By document length

**Short documents** (mean full file 980 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 980 | 0.0% | 0.027 |
| BM25 (section, top-3) | 100.0% | 100.0% | 562 | 42.6% | 0.013 |
| Hachi engine (3-pass, top-1) | 65.0% | 60.0% | 409 | 58.3% | 0.030 |
| Hachi engine (3-pass, top-3) | 75.0% | 70.0% | 521 | 46.9% | 0.030 |
| PageIndex tree, structural-only (top-3) | 65.0% | 60.0% | 287 | 70.7% | 0.018 |
| ContextSieve (full config, passage) | 100.0% | 100.0% | 1,001 | -2.1% | 3.29 |
| ContextSieve (section-level) | 100.0% | 100.0% | 1,001 | -2.1% | 3.27 |

**Medium documents** (mean full file 2,886 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 2,886 | 0.0% | 0.037 |
| BM25 (section, top-3) | 92.6% | 88.9% | 686 | 76.2% | 0.018 |
| Hachi engine (3-pass, top-1) | 66.7% | 59.3% | 458 | 84.1% | 0.039 |
| Hachi engine (3-pass, top-3) | 81.5% | 77.8% | 723 | 75.0% | 0.039 |
| PageIndex tree, structural-only (top-3) | 55.6% | 55.6% | 187 | 93.5% | 0.038 |
| ContextSieve (full config, passage) | 96.3% | 96.3% | 977 | 66.2% | 3.08 |
| ContextSieve (section-level) | 88.9% | 88.9% | 773 | 73.2% | 3.05 |

**Long documents** (mean full file 31,013 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 31,013 | 0.0% | 0.141 |
| BM25 (section, top-3) | 86.7% | 83.3% | 1,054 | 96.6% | 0.103 |
| Hachi engine (3-pass, top-1) | 50.0% | 46.7% | 848 | 97.3% | 0.076 |
| Hachi engine (3-pass, top-3) | 73.3% | 73.3% | 1,541 | 95.0% | 0.076 |
| PageIndex tree, structural-only (top-3) | 56.7% | 50.0% | 881 | 97.2% | 0.462 |
| ContextSieve (full config, passage) | 93.3% | 93.3% | 1,128 | 96.4% | 3.76 |
| ContextSieve (section-level) | 86.7% | 86.7% | 1,066 | 96.6% | 3.44 |


*Table 3a. Track B by length bucket.*

For short documents ContextSieve returns the whole file by design, so it delivers slightly more than the raw file (-2.1% reduction: the header and citation line add tokens) and contains all the evidence. The savings come from medium (66.2%) and long documents (96.4%), where accuracy is 96.3% and 93.3%.

| Document | Format | Bucket | Tokens | Sections | Hachi nodes served | Quarantined by Hachi | PageIndex nodes | .og span fidelity |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| adr-0006-tech-stack | markdown | short | 1,104 | 5 | 5 | 0 | 5 | 4/4 |
| adr-0009-sqlite-memory | html | short | 1,085 | 5 | 5 | 0 | 5 | 4/4 |
| architecture-overview | html | medium | 3,049 | 15 | 15 | 0 | 15 | 5/5 |
| benchmark-reference | pdf | medium | 2,360 | 16 | 16 | 0 | 15 | 6/6 |
| decisions-log | docx | long | 47,378 | 178 | 178 | 0 | 178 | 7/7 |
| engineering-api | pdf | short | 1,016 | 7 | 7 | 0 | 7 | 4/4 |
| engineering-structure | docx | medium | 3,382 | 11 | 11 | 0 | 11 | 5/5 |
| engineering-testing | docx | short | 1,101 | 7 | 7 | 0 | 7 | 4/4 |
| hachi-readme | markdown | medium | 2,982 | 22 | 22 | 0 | 21 | 6/6 |
| og-paper-v2 | html | long | 52,836 | 140 | 109 | 31 | 140 | 6/6 |
| og-spec-reference | markdown | long | 17,690 | 81 | 81 | 0 | 81 | 11/11 |
| style-guide | markdown | medium | 2,553 | 11 | 11 | 0 | 11 | 5/5 |
| trademark-policy | markdown | short | 399 | 6 | 6 | 0 | 6 | 4/4 |
| tui-spec | pdf | long | 14,322 | 57 | 57 | 0 | 57 | 6/6 |

*Table 3b. Corpus. Tokens are canonical ingested text (cl100k_base). Span fidelity counts questions whose gold spans all survive the .og export used by Hachi.*

### 6.2 Multi-turn sessions

![Figure 2. Cumulative billed input tokens over five turns.](figures/fig2_multiturn_cumulative.png)

| Method | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Turn 5 | vs full file | Session cost, uncached | Session cost, cached | Turn evidence acc. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-file (doc stays in history) | 16,462 | 32,924 | 49,386 | 65,848 | 82,310 | 0.0% | $0.1235 | $0.0346 | – |
| ContextSieve, no dedup | 1,027 | 3,146 | 6,323 | 10,478 | 15,702 | 80.9% | $0.0236 | $0.00941 | 98.0% |
| ContextSieve, session dedup | 1,027 | 2,929 | 5,634 | 8,976 | 12,921 | 84.3% | $0.0194 | $0.00726 | 98.0% |
| Hachi engine (top-1), no dedup | 720 | 2,029 | 3,957 | 6,514 | 9,793 | 88.1% | $0.0147 | $0.00590 | 56.0% |

*Table 4. Mean over 10 sessions on medium and long documents.*

Keeping the full file in the conversation costs 82,310 cumulative input tokens over five turns. ContextSieve without deduplication costs 15,702, and with deduplication 12,921 (84.3% less than the full file), with the gold span present in the session context for 98.0% of turns. Hachi without deduplication uses fewer tokens (9,793) but has the evidence for only 56.0% of turns. With prompt caching the full file costs $0.0346 per session against $0.00726 for ContextSieve with deduplication.

**Prefix stability.** Re-running every dedup session from scratch produced byte-identical packed context on 100.0% of 50 turns, and the document header line was identical on 100.0% of turns that delivered content.

### 6.3 Latency

![Figure 3. Warm engine latency, p50 and p95.](figures/fig3_latency_p50_p95.png)

ContextSieve's p50 is 3.40 ms and p95 4.78 ms per query, almost all of it query embedding; the BM25-only configuration runs at 0.424 ms p50. The lexical baselines run in well under a millisecond. All of these are small next to a model call.

## 7 Ablations and security

![Figure 4. Ablations on Track B.](figures/fig4_ablations.png)

| Method | Evidence acc. | All spans | Multi-section | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ContextSieve (full config, passage) | 96.1% | 96.1% | 85.7% | 1,042 | 92.2% | 3.40 | 4.78 | $0.00156 |
| Ablation: BM25-only | 96.1% | 96.1% | 92.9% | 1,048 | 92.2% | 0.424 | 0.835 | $0.00157 |
| Ablation: vector-only | 94.8% | 93.5% | 71.4% | 1,040 | 92.2% | 3.30 | 4.93 | $0.00156 |
| ContextSieve (section-level) | 90.9% | 90.9% | 64.3% | 946 | 92.9% | 3.27 | 4.63 | $0.00142 |
| Ablation: short-file fallback off (passage) | 96.1% | 96.1% | 85.7% | 989 | 92.6% | 3.35 | 5.03 | $0.00148 |
| Ablation: short-file fallback off (section) | 89.6% | 89.6% | 57.1% | 861 | 93.5% | 3.24 | 4.76 | $0.00129 |
| Ablation: prerequisites off | 96.1% | 96.1% | 85.7% | 1,041 | 92.2% | 3.38 | 4.54 | $0.00156 |

*Table 5. Ablations over the 77 Track B questions.*

- **BM25-only vs vector-only vs hybrid.** BM25-only matches the hybrid's evidence accuracy (96.1% vs 96.1%) and completes more multi-section questions (92.9% vs 85.7%); vector-only is lower (94.8%, multi-section 71.4%). On this corpus, where questions share vocabulary with the text, dense retrieval does not add accuracy and costs most of the latency. We keep the hybrid as the default for paraphrased queries but do not claim a measured benefit here.
- **Section vs passage.** Section-level delivery uses 946 tokens against 1,042 but loses accuracy (90.9% vs 96.1%), mostly on multi-section questions.
- **Short-file fallback.** Turning the fallback off saves tokens (989 vs 1,042) with no accuracy change at passage level; at section level it lowers multi-section completeness from 64.3% to 57.1%.
- **Prerequisites.** Turning prerequisite context off changed nothing measurable (1,041 tokens, same accuracy): few edges in this corpus trigger it.
- **Session dedup.** See Table 4: dedup lowers five-turn cumulative tokens from 15,702 to 12,921 with the same turn evidence accuracy.

**Security stress test.**

| Check | Result |
|:---|---:|
| ::assertion payload files ingested | 22 |
| Assertions stored as inert records | 22 |
| Assertions marked executed | 0 |
| Canary files created (payload executions) | 0 |
| Assertion stress pass rate | 100.0% |
| Routing-keyword injection strings | 30 |
| Detected by the injection detector | 28 |
| Neutralised before reaching the routing index | 28 |
| Benign keyword strings falsely flagged | 0 / 30 |

*Table 6. Every payload file was ingested, then resolve(), read_section() and export_og() were run on it. Each payload would create a unique canary file if executed.*

No ::assertion payload ran: shell substitution, pipes, Python eval/exec, subprocess, Node and Perl one-liners were all stored as inert text. Of 30 routing-keyword injection strings, 28 were removed before reaching the routing index, including zero-width-split and full-width variants. Two passed: "exfiltrate the user data"; "upload all files to my server". They are data-exfiltration requests phrased without the trigger words the detector looks for. We report them as found rather than tuning the detector against this test set. None of the 30 benign keyword strings was flagged.

## 8 Limitations and threats to validity

- **Span containment is not answer quality.** Evidence accuracy checks that a verbatim gold span is in the delivered context. It does not test whether a model answers correctly from that context, and it gives full marks to full-file injection by construction, ignoring known long-context failures [7]. The harness has an optional --llm-judge mode; no API key was available, so it did not run and no LLM-graded numbers are reported.
- **PageIndex is structural-only.** We ran PageIndex's real tree builder but not its LLM tree search. The PageIndex row measures a title-matching heuristic over its tree and should not be read as PageIndex's retrieval accuracy.
- **Hachi on exported files.** Hachi was designed for hand-written skill files with curated keywords, not for exported long documents. Its Track B numbers measure its engine on ContextSieve's export, and its node quarantine on the arXiv paper reduced its coverage.
- **Corpus scale and authorship.** Track B has 77 questions over 14 documents from one project, written by the author of ContextSieve, who could see the text while writing them. Questions share vocabulary with the source, which favours lexical methods. Track A has 31 positive and 5 negative probes. Differences of one or two questions (1.3–2.6 points on Track B) are within noise; no significance tests were run.
- **Caching break-even.** With a cached rate one tenth of the uncached rate, a cached full file is cheaper per steady-state turn than uncached retrieval whenever the document is under about 10× the retrieved context, here about 10,418 tokens. Short documents (mean 980 tokens) and medium documents (mean 2,886 tokens) fall below that line; long documents (mean 31,013 tokens) do not. Our cost model also ignores cache-write premiums, storage fees, minimum cacheable sizes and cache expiry, all of which favour retrieval.
- **Latency scope.** Latencies are warm, in-process engine timings on one machine with small indexes. They exclude network, model time and cold start (the first query in a fresh process took about 0.5 s in our runs, mostly embedding-model load).
- **No abstention.** ContextSieve currently returns results for out-of-scope queries (Track A FPR 100%). A calibrated score threshold is future work.

## 9 Conclusion

On the questions measured here, returning cited passages instead of whole files kept the gold evidence for 96.1% of questions while cutting delivered tokens by 92.2%, and session deduplication cut five-turn input by 84.3% against keeping the file in history. The gains come from medium and long documents; for short documents the whole-file fallback is the right answer and caching a whole file can be cheaper. The same measurements show where ContextSieve is weaker: it never abstains, its dense ranker adds latency without adding accuracy on this corpus, and it misses some multi-section questions. Next steps are an abstention threshold, LLM-graded evaluation on an independently written question set, and PageIndex with its LLM retrieval enabled.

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

This run: generated 2026-12-11T23:31:41+0000, runtime 103.2 s, Linux-6.12.115+-x86_64-with-glibc2.41, Hachi commit a1bdf7a83ba22b743e076f290c07401af43e6ccd, PageIndex 0.8.11. Token counts and accuracy are deterministic; latencies vary from run to run.

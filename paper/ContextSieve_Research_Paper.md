---
title: "ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents"
author: "Rahul Patel, DRP Digital Ltd"
date: "December 2026"
---

# ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents

**Rahul Patel**, DRP Digital Ltd · December 2026

## Abstract

Agents that read documents usually paste whole files into the prompt. ContextSieve is a local document-context service and MCP server that ingests Markdown, PDF, DOCX, HTML and .og files into a section tree, ranks passages with hybrid BM25 and dense retrieval fused by reciprocal rank fusion, and returns only the passages a question needs, with citations, a whole-file fallback for short documents, and per-session deduplication. We report measured results on two benchmarks. On the open Hachi skill-routing benchmark (35 .og files, 72 nodes, 36 probes), ContextSieve's passage ranking reaches P@1 93.5% and MRR 0.953, against 87.1% and 0.935 for Hachi's own engine, but it returns results for every negative probe (FPR 100% vs 20%) and delivers more tokens per query (1,638 vs 488). On a new 82-question QA set over 14 independent, openly licensed public documents (six domains, four formats) with verbatim gold evidence spans, the full ContextSieve configuration contains the gold evidence for 96.3% of questions while delivering 923 tokens on average, a 83.6% reduction against full-file injection (5,621 tokens). Plain section BM25 reaches 90.2%, Hachi's engine on exported .og files 45.1% (top-1) and a structural-only PageIndex baseline 61.0%. Over 10 five-turn sessions, session deduplication cuts cumulative billed input by 63.8% against keeping the full file in the conversation. In ablations, hybrid ranking is ahead of BM25-only and vector-only ranking on evidence accuracy (96.3% vs 95.1% and 95.1%) and on multi-section completeness (92.9% vs 85.7% and 78.6%), but these differences are not statistically significant, and BM25-only runs about 10 times faster. We also state and test three formal results: a multi-turn token bound for deduplicated delivery (it held in 10 of 10 measured sessions), a prompt-cache break-even law (ContextSieve is the cheaper option in 8 of 10 sessions with caching, at a break-even document size of 3,164 tokens for five turns), and an untrusted-document security model (0 of 22 payloads executed (95% upper bound 15.4%), 28 of 30 keyword injections neutralised (95% interval 77.9% to 99.2%)). Accuracy here is deterministic span containment, not LLM-graded answer quality; Section 9 lists this and the other limits.

## 1 Introduction

Long-context models make it easy to inject a whole document and let the model find the answer. The cost of that choice grows with document length and with every turn, because the document stays in the conversation history. Retrieval systems avoid the cost but can miss evidence, and most of them treat documents as flat chunks that ignore headings and numbering.

ContextSieve takes a middle path. It keeps the document's own structure (headings, numbered sections, PDF outlines, DOCX styles), splits each section into passages of about 120 tokens, and returns passages packed in document order under a stable header, so a prompt cache can reuse the prefix. Short documents and queries that would need most of a document fall back to the whole file. A session ledger means a passage already delivered in the conversation is not sent again.

This paper asks three measurable questions:

1. **Routing quality.** How does ContextSieve rank sections on an existing open benchmark, against the engine that benchmark was written for?
2. **Evidence per token.** On mixed-format documents of very different lengths, how often does the delivered context contain the gold evidence, and at what token cost?
3. **Conversation cost.** Over multi-turn sessions, what do deduplication and caching change in billed input tokens?

We release the harness, dataset and raw per-query results so every number can be re-measured (Appendix A).

**Contributions.** Beyond the system and its benchmarks, the paper makes three claims. Each is stated formally in Section 4 and checked against the measured sessions.

1. **A multi-turn token bound (Theorem 1).** With session deduplication, the content delivered over $K$ turns is at most the document's passage mass, $T_{\mathrm{dedup}}(K)\leq\tau_P(D)$, for every $K$ and every query sequence; without deduplication delivery grows without bound. The bound held in 10 of 10 measured sessions.
2. **A prompt-cache break-even law (Proposition 2).** Retrieval is cheaper than a cached full file exactly when $\tau(D)>\tau^{*}(K)$, a closed form in the delivery profile and the cache price ratio. The measured profile gives $\tau^{*}(5)$ = 3,164 tokens, and ContextSieve is the cheaper option in 8 of 10 sessions with caching (10 of 10 without). The law is an exact consequence of the harness's cost model.
3. **An untrusted-document security model (Section 4.3).** Two invariants (inert assertions, a sanitised routing index) with an explicit threat model, residual risks, and exact binomial bounds on the measured failure rates: 0 of 22 payloads executed (95% upper bound 15.4%), 28 of 30 keyword injections neutralised (95% interval 77.9% to 99.2%).

Section 3 gives the system and its formal model, Section 4 the three results, Section 5 the experimental setup and metric definitions, Sections 6 to 8 the measurements, and Section 9 the limits.

## 2 Background and related work

**Sparse and dense retrieval.** BM25 [1] remains a strong lexical baseline. Dense bi-encoders such as BGE [2] capture paraphrase. Reciprocal rank fusion (RRF) [3] combines ranked lists without score calibration; ContextSieve uses RRF with k = 60.

**Structured skill files.** The ObjectGraph (.og) format and the Hachi agent engine [4, 5] store agent skills as typed nodes with a routing index, and load them in three passes (index, dense summary, full node). Hachi ships an open benchmark (S-real: 36 probes over its default skill pack) and its own metric code, which we reuse unmodified for Track A.

**Tree-structured document indexes.** PageIndex [6] builds a hierarchical table-of-contents tree from a document and lets an LLM reason over the tree to pick sections. Its Markdown tree builder runs offline; its PDF tree builder and its retrieval step call an LLM.

**Long context and caching.** Models use evidence in the middle of long contexts less reliably than evidence at the edges [7]. Providers discount repeated prompt prefixes [8]; a retrieval layer that keeps its output prefix stable can benefit from that discount.

## 3 System design and formal model

ContextSieve is a pipeline with five stages (Figure 1): documents in five formats are converted to canonical text, screened by a security gate, indexed twice (lexically and densely, plus a section/passage graph), resolved per query by a retrieval engine, and exposed through three surfaces. This section gives the formal model of each stage; the constants are collected in Table 1.

![Figure 1. ContextSieve architecture: from multi-format input to the cache-friendly resolve() output.](figures/fig0_architecture_design.svg)

*Figure 1. ContextSieve architecture: from multi-format input to the cache-friendly resolve() output.*

### 3.1 Document model

**Ingestion.** Each format is converted to canonical Markdown with a character-to-page or character-to-line map: Markdown as-is; HTML with hidden elements, comments and scripts removed; DOCX from paragraph styles; PDF from the text layer with outline and numbered-heading detection. During development we found that pypdf can mis-decode text set in fonts with custom encodings (returning NUL-interleaved or CJK-garbled text). ContextSieve therefore scores each page for decode damage and re-extracts damaged pages with pypdfium2.

The result is a document graph

$$
D=(V_S,\,V_P,\,E_{\mathrm{struct}},\,E_{\mathrm{req}},\,\tau)\qquad (1)
$$

where $V_S$ is the set of sections (the heading tree), $V_P$ the set of passages, and $\pi:V_P\to V_S$ assigns every passage to exactly one section. $E_{\mathrm{struct}}\subseteq V_S\times V_S$ holds the parent-child heading edges, and $E_{\mathrm{req}}\subseteq V_S\times V_S$ holds prerequisite edges: explicit requires edges in .og files, plus cross-references such as "see Section 2.1" and anchor links. The function $\tau$ counts tokens (cl100k_base) of a passage, a section or a document. Sections are cut at block boundaries into passages of about 120 and at most 240 tokens, with code fences kept whole. We write $\tau_P(D)=\sum_{p\in V_P}\tau(p)$ for the total passage mass; on the benchmark documents it is 85% to 98% of $\tau(D)$, the size of the whole-file delivery (canonical text plus document header), because the header and any text outside passages are not counted in it.

### 3.2 Hybrid ranking

Retrieval units $u$ are passages (or sections in section mode). For a query $q$ with term set $Q$, every unit receives two scores. The lexical score is Okapi BM25 [1] over stemmed terms,

$$
s_{\mathrm{BM25}}(q,u)=\sum_{t\in Q}\mathrm{qtf}(t)\cdot\mathrm{idf}(t)\cdot\frac{f(t,u)\,(k_1+1)}{f(t,u)+k_1\left(1-b+b\,\frac{\ell(u)}{\mathrm{avgdl}}\right)}\qquad (2)
$$

$$
\mathrm{idf}(t)=\ln\left(1+\frac{N-n_t+0.5}{n_t+0.5}\right)\qquad (3)
$$

where $f(t,u)$ is the frequency of $t$ in $u$, $\ell(u)$ its length in terms, $\mathrm{avgdl}$ the mean unit length, $N$ the number of units, $n_t$ the number of units containing $t$, and $\mathrm{qtf}(t)$ the frequency of $t$ in the query. The dense score is the cosine similarity of L2-normalised BGE embeddings [2], which is a plain dot product:

$$
s_{\mathrm{vec}}(q,u)=\langle\hat{e}_q,\hat{e}_u\rangle,\qquad \hat{e}_x=\frac{e_x}{\Vert e_x\Vert_2},\quad e_x\in\mathbb{R}^{384}\qquad (4)
$$

Let $r_b(u)$ be the rank of $u$ by $s_{\mathrm{BM25}}$ among units with a positive score, and $r_v(u)$ its rank by $s_{\mathrm{vec}}$ among the top $m$ units; a unit absent from a list contributes nothing from that list. The lists are fused by reciprocal rank fusion [3] with a small heading boost:

$$
R(q,u)=\frac{\lambda_b}{k+r_b(u)}+\frac{\lambda_v}{k+r_v(u)}+\beta\,\frac{o(q,u)}{k+1},\qquad o(q,u)=\frac{|Q\cap H(u)|}{|Q|}\qquad (5)
$$

$H(u)$ is the set of terms in the heading path of $u$, so $o(q,u)\in[0,1]$ is the share of query terms that appear in the unit's headings. Ties are broken by unit id, so ranking is deterministic.

### 3.3 Selection, prerequisites and whole-file fallback

Sort the units by $R$ in descending order as $u_{(1)},u_{(2)},\dots$. The adaptive cut-off keeps at most $K_{\mathrm{top}}$ units and stops at the first one that scores below a fraction $\alpha$ of the best:

$$
P^{*}=\left\{u_{(i)}\ :\ i\leq K_{\mathrm{top}}\ \wedge\ R\left(q,u_{(i)}\right)\geq\alpha\,R\left(q,u_{(1)}\right)\right\}\qquad (6)
$$

Selected units may rely on earlier sections. The prerequisite closure adds the sections reachable over $E_{\mathrm{req}}$ within depth $d$, each capped at $B$ tokens (a section is taken whole if it fits, otherwise by its leading passages):

$$
C(P^{*})=P^{*}\ \cup\ \bigcup_{u\in P^{*}}\mathrm{Req}_{d}\left(\pi(u)\right)\qquad (7)
$$

Finally, per document $d$ with selected mass $C_d=C\cap d$, the whole file replaces the selection when the document is short or the selection already covers most of it:

$$
F(d)=\left[\tau(d)\leq\tau_{\mathrm{short}}\right]\ \vee\ \left[\frac{\tau(C_d)}{\tau(d)}\geq\rho\right]\qquad (8)
$$

| Symbol | Meaning | Value |
|:---|:---|:---|
| $\tau(\cdot)$ | token count (cl100k_base) of a passage, section or document | – |
| $k_1,\ b$ | BM25 term saturation and length normalisation | 1.2, 0.75 |
| $m$ | depth of the dense candidate list | 200 |
| $k$ | RRF rank constant | 60 |
| $\lambda_b,\ \lambda_v$ | weights of the BM25 and dense lists | 1, 1 |
| $\beta$ | heading-overlap boost | 0.5 |
| $K_{\mathrm{top}}$ | maximum units returned | 6 (passage), 3 (section) |
| $\alpha$ | adaptive cut-off ratio (min_score_ratio) | 0.5 |
| $d$ | prerequisite closure depth | 1 |
| $B$ | token cap per prerequisite section | 400 |
| $\tau_{\mathrm{short}}$ | short-document threshold | 1,200 tokens |
| $\rho$ | coverage threshold of the whole-file fallback | 0.70 |
| $p_u,\ p_c$ | uncached and cached input price per 1M tokens | \$1.50, \$0.15 |
| $r$ | cache price ratio $p_c/p_u$ | 0.1 |

*Table 1. Constants of the model and the values used in every experiment.*

### 3.4 Sessions and canonical packing

A session keeps a ledger $S$ of delivered units. At turn $t$ the retrieved and closed set is $C_t$ (after fallback); only the unseen part is delivered:

$$
\Delta_t=C_t\setminus S_{t-1}=C_t\setminus\bigcup_{i=1}^{t-1}\Delta_i,\qquad S_t=\bigcup_{i=1}^{t}\Delta_i\qquad (9)
$$

A section that was partly delivered contributes only its missing passages, and a whole-document delivery marks the entire document as delivered. The packer is canonical: documents are ordered by id, units by their position in the document, all under an immutable header of the form document id, title, format and token count, and each unit carries a citation line (heading path, unit id, page or line range). Equal inputs therefore give equal bytes. Because $\Delta_t$ is appended to the conversation and never rewritten, the prompt at turn $t$ starts with the byte-identical prompt of turn $t-1$, which is exactly what a provider's prefix cache needs (Figure 2).

![Figure 2. Multi-turn delivery: the ledger removes already-delivered passages, and the packed prefix stays byte-stable.](figures/fig5_multiturn_cache_flow.svg)

*Figure 2. Multi-turn delivery: the ledger removes already-delivered passages, and the packed prefix stays byte-stable.*

### 3.5 Algorithm

```
Algorithm 1: ContextSieve resolve(q, documents, S)
Input:  query q; documents in scope; session ledger S (empty set if stateless)
Output: packed context M, citations, telemetry

 1  U  <- units of the documents in scope (passages; sections in section mode)
 2  for u in U with s_BM25(q,u) > 0:   r_b(u) <- rank by s_BM25            [Eq. 2]
 3  for u in top m of U by s_vec(q,u): r_v(u) <- rank by s_vec             [Eq. 4]
 4  for u in U: R(u) <- lambda_b/(k+r_b(u)) + lambda_v/(k+r_v(u))
 5                       + beta * o(q,u)/(k+1)                             [Eq. 5]
 6  (u_1, u_2, ...) <- U sorted by R descending, ties by unit id
 7  P* <- empty set
 8  for i = 1, 2, ... while i <= K_top:
 9      if i > 1 and R(u_i) < alpha * R(u_1): break                        [Eq. 6]
10      P* <- P* + {u_i}
11  C <- P* + prerequisites of P* (depth d, at most B tokens each)         [Eq. 7]
12  for each document d touched by C:
13      if tau(d) <= tau_short or tau(C_d)/tau(d) >= rho:                  [Eq. 8]
14          C <- (C minus C_d) + {d}                                       whole-file fallback
15  Delta <- C minus S                                                     [Eq. 9]
16  M <- pack(Delta): documents by id, units in document order,
17       immutable document header, one citation line per unit
18  S <- S + Delta
19  return M, citations(Delta), telemetry(tau(M), tau(documents), savings, latency)
```

*Algorithm 1. Retrieval, session deduplication and canonical cache packing in one call. Lines 2–6 rank, 7–10 cut off, 11 closes over prerequisites, 12–14 apply the fallback, 15 deduplicates, 16–18 pack and record.*

Cost per query is one pass over the query terms' postings for BM25, one embedding of the query and one matrix-vector product over at most the stored passage vectors for the dense list; no language model is called to route. On the benchmark corpus this takes 4.11 ms at p50 (Section 7.5).

## 4 Three results

This section states the three results the paper contributes. Each is stated formally here and tested against measured runs in Sections 7 and 8.

### 4.1 Result 1: a multi-turn token bound

**Theorem 1 (bounded delivery).** For any query sequence $q_1,\dots,q_K$ in one session over one document $D$ with deduplication on, the delivered sets $\Delta_1,\dots,\Delta_K$ are pairwise disjoint and

$$
T_{\mathrm{dedup}}(K)=\sum_{t=1}^{K}\tau(\Delta_t)=\tau(S_K)\leq\tau_P(D)\leq\tau(D)\qquad (10)
$$

*Proof.* By (9), $\Delta_t\cap S_{t-1}=\emptyset$ while $\Delta_i\subseteq S_{t-1}$ for every $i\leq t-1$, so $\Delta_t\cap\Delta_i=\emptyset$. Token counts are additive over disjoint sets of units, so the sum equals $\tau(S_K)$. Every delivered unit is a passage of $D$ (a section stands for its passages; a whole-file delivery adds all of them), hence $S_K\subseteq V_P$ and $\tau(S_K)\leq\tau_P(D)$. ∎

The bound does not depend on $K$ or on the queries. Without deduplication the delivered sets overlap and $T_{\mathrm{nodedup}}(K)=\sum_t\tau(C_t)$ is unbounded in $K$. The theorem is about content; what is billed also includes the formatting the packer adds.

**Corollary 1 (billed input).** Let $\omega_t\geq 0$ be the formatting overhead of turn $t$ (document header and citation lines), $\Omega_K=\sum_{t\leq K}\omega_t$, and let $O_t=\sum_{i\leq t}(\tau(\Delta_i)+\omega_i)$ be the prompt occupancy after turn $t$ when all deliveries stay in the history. Then

$$
B_{\mathrm{dedup}}(K)=\sum_{t=1}^{K}O_t\leq K\left(\tau_P(D)+\Omega_K\right)\qquad (11)
$$

*Proof.* $O_t\leq\tau(S_t)+\Omega_t\leq\tau_P(D)+\Omega_K$ by Theorem 1, and the sum has $K$ terms. ∎

Keeping the whole document in the history bills exactly $K\tau(D)$ in the same units, so (11) is a worst-case guarantee that is tight only if every turn adds new material up to the full passage mass.

**Measured check.** benchmarks/verify_bound.py replays the ten multi-turn sessions through the real engine with deduplication on and off and records the exact unit ids delivered (Table 9, benchmarks/results/bound_check.json). In 10 of 10 sessions the delivered unit sets are pairwise distinct, and in 10 of 10 the content total satisfies (10); the largest ratio of content to $\tau_P(D)$ is 95.2%. Without deduplication the same queries deliver up to 1.76 times of $\tau_P(D)$ and exceed it in 3 of 10 sessions within five turns, all on the short-to-medium documents where five queries can cover the whole text. On the long documents the bound is slack (dedup content is at most 32% of $\tau_P(D)$), so there it is a safety property rather than the binding constraint. Formatting overhead is not covered by Theorem 1: $\Omega_5$ is 724 to 1,609 tokens per session, and the packed total exceeds $\tau(D)$ in 3 of 10 sessions (all on documents of at most 2,792 tokens). This is why Table 9 reports packed totals separately.

### 4.2 Result 2: the prompt-cache break-even law

Let $p_u$ be the price of an uncached input token, $p_c$ of a cached one, and $r=p_c/p_u$ (here $r$ = 0.1 from the list prices in Section 5.1). Under an append-only history, a provider that caches the previous prompt bills the previous occupancy at $p_c$ and the new tokens at $p_u$. Summing over $K$ turns (the new-token terms telescope) gives the cost of keeping the full document in the conversation and the cost of delivering it through ContextSieve:

$$
\mathrm{Cost}_{\mathrm{full}}(K)=p_u\,\tau(D)+(K-1)\,p_c\,\tau(D)\qquad (12)
$$

$$
\mathrm{Cost}_{\mathrm{sieve}}(K)=p_u\,O_K+p_c\sum_{t=1}^{K-1}O_t\qquad (13)
$$

**Proposition 2 (break-even document size).** For a fixed delivery profile $(O_t)$, $\mathrm{Cost}_{\mathrm{sieve}}(K)<\mathrm{Cost}_{\mathrm{full}}(K)$ if and only if $\tau(D)>\tau^{*}(K)$, where

$$
\tau^{*}(K)=\frac{O_K+r\sum_{t=1}^{K-1}O_t}{1+(K-1)\,r}\qquad (14)
$$

*Proof.* Divide both costs by $p_u$ and solve the linear inequality $O_K+r\sum_{t=1}^{K-1}O_t<\tau(D)\,(1+(K-1)r)$ for $\tau(D)$. ∎

For $K=1$ the threshold is the first delivery, $O_1$, and it rises with $K$ because every extra turn adds delivered passages to the sieve's cached prefix while the full file's prefix is already complete. When retrieved context cannot be cached (a stateless call that sends fresh passages every turn), the comparison is between an uncached mean delivery $\bar{m}$ and a cached full file per steady-state turn, and the threshold is

$$
\tau^{\dagger}=\frac{\bar{m}}{r}\qquad (15)
$$

**Evaluation.** Table 2 evaluates (14) on the measured mean delivery profile of the deduplicated sessions, and (15) with $\bar{m}$ = 923 tokens (the mean tokens per query in Track B).

| $K$ | $O_K$ (mean) | $\sum_{t=1}^{K-1} O_t$ | Break-even $\tau^{*}(K)$ |
|:---|---:|---:|---:|
| 1 | 954 | 0 | 954 |
| 2 | 1,756 | 954 | 1,684 |
| 3 | 2,322 | 2,711 | 2,161 |
| 4 | 3,056 | 5,033 | 2,738 |
| 5 | 3,621 | 8,089 | 3,164 |
| stateless, Eq. 15 | – | – | 9,232 |

*Table 2. Break-even document size from the measured mean profile (deduplicated sessions, mean over 10 sessions). Above the threshold, delivery through ContextSieve is cheaper than keeping the cached full file in the conversation.*

As a consistency check, plugging the measured mean profile into (12) and (13) reproduces the harness's reported five-turn session cost exactly at its reported precision: \$0.013594 against \$0.013594 for the cached full file and \$0.006645 against \$0.006645 for ContextSieve with deduplication. The law is an algebraic consequence of that cost model, not a new measurement; what the data add is the profile $(O_t)$, the document sizes and the prefix stability (byte-identical packed prefixes on 100% of 50 turns), which together decide on which side of $\tau^{*}$ each session falls (Table 10). No provider's cache hit rate was measured.

### 4.3 Result 3: an untrusted-document security model

Documents are attacker-controlled input to an agent. The threat model is as follows. The adversary controls the content of any uploaded document, in any format (including .og assertion blocks, routing keywords and metadata, hidden text) and the queries. The host, the ContextSieve code and the model weights are trusted. The assets are the host (code execution, files), the routing index and the agent's context. Two invariants are enforced:

- **I1, inertness.** No document content is ever evaluated. Each .og '::assertion' block is stored as a record with an executed flag that is always false, and no ingest, resolve, read_section or export path calls a shell, an interpreter or eval. For every ingested document and every assertion in it, the set of side effects of an ingest-query-export run is empty.
- **I2, index hygiene.** Routing keywords and metadata are normalised before indexing: control and invisible characters are removed, length and count are capped, and strings matching injection patterns are dropped rather than stored. Body text is indexed unchanged but flagged when it matches the patterns.

An empirical test cannot prove an invariant, but it can bound the rate at which it fails. For $k$ failures in $n$ independent trials the exact (Clopper–Pearson) two-sided 95% upper bound is

$$
p_{\mathrm{up}}(k,n)=\sup\left\{p\ :\ \mathrm{P}\left[\mathrm{Bin}(n,p)\leq k\right]\geq 0.025\right\}\qquad (16)
$$

- Assertion payloads executed (I1 failures): 0 of 22, exact 95% interval 0.0% to 15.4%.
- Routing-keyword injections neutralised (I2 successes): 28 of 30, exact 95% interval 77.9% to 99.2%.
- Benign keyword strings falsely flagged: 0 of 30, exact 95% interval 0.0% to 11.6%.

Zero executions in 22 payloads therefore supports an execution rate of at most 15.4% per payload of this kind at 95% confidence; a test this small bounds the failure rate, it does not certify safety.


**Residual risk.** (i) Detection of injection strings is pattern-based; 2 of 30 test strings were not caught, and a determined adversary can phrase around any fixed list. (ii) Injection text inside ordinary body text is flagged, not removed, so the delivered context is still untrusted input to the downstream model. (iii) The PDF, DOCX and HTML parsers are third-party code and are not sandboxed. (iv) The payload set (22 files) was written by us. The measured results are in Table 12.
## 5 Experimental setup

### 5.1 Setup

**Hardware and software.** One Linux box, 8 CPUs, Python 3.13.5. Embeddings: BAAI/bge-small-en-v1.5 (fastembed 0.9.1). Tokens for every method are counted with tiktoken cl100k_base (all methods). Latency is warm, in-process engine time: one warm-up call, then 5 timed calls per query; p50 and p95 are taken over all timed calls. No LLM is called.

**Pricing.** Cost is input tokens × published list price for Gemini 3.8 Flash (text input): \$1.50 per 1M uncached and \$0.15 per 1M cached tokens, effective 2027-01-01 [8]. Input tokens only. Question, system prompt and output tokens are identical across methods and excluded. Cache storage fees and cache-write premiums are not modelled.

**Track A (open benchmark).** Hachi's default_skills pack (35 files; 72 nodes as counted by Hachi, of which 65 are searchable non-brain.og nodes) and its frozen S-real probes (16 keyword, 10 procedural, 5 instructional, 5 negative). Hachi (commit a1bdf7a) runs unmodified from a vendored copy in its own virtual environment. P@1, P@5, MRR and R@5 use the 31 positive probes; FPR is the share of negative probes for which a method returns any result. Our metric code reproduces Hachi's own compute_m1 output exactly (matches_hachi_self_report = True). Delivered tokens: Hachi's 3-pass output (search JSON + peek JSON + resolve of the top node, as in its own M2 metric); BM25's top-1 node; ContextSieve's packed resolve() output.

**Track B (multi-format QA).** Fourteen independent public documents, none from Hachi or Open Gigantic, chosen to span six domains under open licences: cloud software methodology (The Twelve-Factor App, MIT), release engineering (Semantic Versioning 2.0.0 and Conventional Commits 1.0.0, CC BY 3.0), Python language standards (PEPs 8, 20, 257, 518 and 572, public domain), database engineering (three SQLite documentation pages, public domain) and UK business and tax guidance (two GOV.UK guides and HMRC VAT Notice 700/22, Open Government Licence v3.0). benchmarks/build_corpus.py fetches each source URL, removes site navigation, stores a text snapshot and converts it to the target format, recording source URL, licence and SHA-256 checksums in benchmarks/corpus/manifest.json (24 Markdown, 23 HTML, 18 DOCX and 17 PDF questions). Length buckets use canonical token counts: short < 1,200, medium 2,000–6,000, long ≥ 8,000. The dataset has 82 questions (17 short, 36 medium, 29 long; 14 multi-section) and 10 five-turn sessions (50 turns) on medium and long documents. Each gold evidence span is a verbatim substring of the canonical text; build_dataset.py verifies every span and maps it to its section.

**Track B methods.** All methods see the same canonical text. *Full file* injects the whole document. *BM25 (section, top-3)* is plain Okapi BM25 without stemming over the document's sections. *Hachi* reads .og files that ContextSieve exports from the canonical text, because Hachi has no native PDF, DOCX, HTML or Markdown ingestion; this gives Hachi the benefit of ContextSieve's parsing. Every gold span survives the export (span fidelity in Table 6). Hachi runs its 3-pass protocol with top-1 or top-3 resolution. *PageIndex (structural-only)* builds the tree with PageIndex's own offline md_to_tree; because its retrieval step needs an LLM and no key was configured, node selection is a deterministic title-keyword heuristic (top-3). That stand-in is not PageIndex's retrieval method and is labelled as such. *ContextSieve* runs its full default configuration.

**Metrics.** Defined formally in Section 5.2.

**Multi-turn model.** The context delivered at each turn stays in the conversation history. The billed input at turn t is the occupancy (all context delivered so far; for the full file this is the whole document from turn 1). Cumulative tokens sum the billed input over turns. Cached cost bills the previous turn's occupancy at the cached rate and new tokens at the uncached rate. Turn evidence accuracy checks the gold span against everything delivered so far in the session.

### 5.2 Formal metric definitions

Let $Q$ be the question set of Track B ($N=|Q|$), $G_q=\{g_{q,1},\dots,g_{q,m_q}\}$ the verbatim gold evidence spans of question $q$, $X_q$ the context a method delivers for it, and $\mathrm{contains}(X,g)$ true when $g$ occurs in $X$ after whitespace normalisation and case folding. For Track A, $Q^{+}$ and $Q^{-}$ are the positive and negative probes, $\mathrm{rel}_q(i)=1$ if the $i$-th returned skill for $q$ is a gold skill, and $\mathrm{rk}_q$ is the rank of the first gold skill in the full returned list.

$$
\mathrm{P@}k=\frac{1}{|Q^{+}|}\sum_{q\in Q^{+}}\left[\exists\,i\leq k:\ \mathrm{rel}_q(i)=1\right]\qquad (17)
$$

$$
\mathrm{MRR}=\frac{1}{|Q^{+}|}\sum_{q\in Q^{+}}\frac{1}{\mathrm{rk}_q},\qquad \frac{1}{\mathrm{rk}_q}=0\ \text{if no gold skill is returned}\qquad (18)
$$

$$
\mathrm{FPR}_{\mathrm{neg}}=\frac{1}{|Q^{-}|}\sum_{q\in Q^{-}}\left[\,\text{the method returns any skill for }q\,\right]\qquad (19)
$$

Square brackets are Iverson brackets (1 if true, 0 if false). Under (17), P@5 is a hit rate, which is why the harness's R@5 column equals its P@5 column. The Track B measures are evidence-span containment, prerequisite completeness and token reduction:

$$
\mathrm{E}=\frac{1}{N}\sum_{q\in Q}\left[\mathrm{contains}\left(X_q,g_{q,1}\right)\right]\qquad (20)
$$

$$
\mathrm{A}=\frac{1}{N}\sum_{q\in Q}\ \ \prod_{j=1}^{m_q}\left[\mathrm{contains}\left(X_q,g_{q,j}\right)\right]\qquad (21)
$$

$$
\mathrm{Red}=1-\frac{\sum_{q}\tau(X_q)}{\sum_{q}\tau(D_q)}\qquad (22)
$$

$\mathrm{E}$ is the "evidence accuracy" column and $\mathrm{A}$ the "all spans" column; restricted to multi-section questions, $\mathrm{A}$ is the "multi-section" column. $D_q$ is the document the question is about. The measures score whether evidence is present, not whether a model answers correctly from it.

## 6 Results: Track A (open skill-routing benchmark)

| Method | P@1 | P@5 | MRR | R@5 | FPR (neg.) | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-corpus injection | – | – | – | – | 100.0% | 22,346 | 0.0% | – | – | \$0.0335 |
| Plain BM25 (top-1 section) | 74.2% | 83.9% | 0.798 | 83.9% | 40.0% | 147 | 99.3% | 0.017 | 0.056 | \$0.00022 |
| Hachi engine (3-pass) | 87.1% | 100.0% | 0.935 | 100.0% | 20.0% | 488 | 97.8% | 0.030 | 0.062 | \$0.00073 |
| ContextSieve (section-level) | 90.3% | 100.0% | 0.942 | 100.0% | 100.0% | 1,125 | 95.0% | 5.15 | 12.53 | \$0.00169 |
| ContextSieve (section-level), fallback off | 90.3% | 100.0% | 0.942 | 100.0% | 100.0% | 554 | 97.5% | 4.77 | 9.18 | \$0.00083 |
| ContextSieve (passage-level) | 93.5% | 96.8% | 0.953 | 96.8% | 100.0% | 1,638 | 92.7% | 5.51 | 8.33 | \$0.00246 |
| ContextSieve (passage-level), fallback off | 93.5% | 96.8% | 0.953 | 96.8% | 100.0% | 836 | 96.3% | 5.26 | 9.94 | \$0.00125 |

*Table 3. Track A, 35 .og files, full corpus 22,346 tokens. Latency for ContextSieve is search() plus resolve(); for Hachi it is search + peek + resolve.*

ContextSieve's passage ranking puts the expected skill first for 93.5% of positive probes against 87.1% for Hachi's engine, with MRR 0.953 vs 0.935; Hachi has the better P@5 (100.0% vs 96.8%). Section-level ranking gives P@1 90.3% and P@5 100.0%. Three results go against ContextSieve. First, it has no abstention threshold, so the dense ranker returns something for every negative probe (FPR 100%), while Hachi's BM25 returns nothing for 4 of 5 (FPR 20%). Second, it delivers more tokens: each skill file is under 1,200 tokens, so the whole-file fallback returns entire files (1,125 tokens per query at section level, 554 with the fallback off, against 488 for Hachi). Third, Hachi's engine is about two orders of magnitude faster (0.030 ms vs 5.15 ms p50), because ContextSieve embeds the query. Every method is far below full-corpus injection (22,346 tokens, \$0.0335 per query uncached, \$0.00335 cached).

## 7 Results: Track B (multi-format, long documents)

![Figure 3. Evidence accuracy vs. mean tokens delivered.](figures/fig1_accuracy_vs_tokens.svg)

*Figure 3. Evidence accuracy vs. mean tokens delivered.*

| Method | Evidence acc. | All spans | Multi-section | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 100.0% | 5,621 | 0.0% | 0.044 | 0.090 | \$0.00843 |
| BM25 (section, top-3) | 90.2% | 87.8% | 50.0% | 986 | 82.5% | 0.036 | 0.132 | \$0.00148 |
| Hachi engine (3-pass, top-1) | 45.1% | 41.5% | 0.0% | 767 | 86.3% | 0.070 | 0.166 | \$0.00115 |
| Hachi engine (3-pass, top-3) | 73.2% | 67.1% | 35.7% | 1,408 | 75.0% | 0.070 | 0.166 | \$0.00211 |
| PageIndex tree, structural-only (top-3) | 61.0% | 56.1% | 28.6% | 613 | 89.1% | 0.106 | 0.341 | \$0.00092 |
| ContextSieve (full config, passage) | 96.3% | 95.1% | 92.9% | 923 | 83.6% | 4.11 | 8.95 | \$0.00138 |
| ContextSieve (section-level) | 97.6% | 95.1% | 85.7% | 1,072 | 80.9% | 4.12 | 8.77 | \$0.00161 |

*Table 4. Track B, all 82 questions. Hachi top-1 and top-3 share one timed 3-pass call that resolves three nodes.*

The full ContextSieve configuration contains the gold evidence for 96.3% of questions with 923 tokens per query, against 5,621 for the full file. It misses 4 questions (q37, q62, q74, q81): in 3 of them no gold span was delivered, and in 1 a multi-section question received only its first span. Plain section BM25 is the strongest baseline (90.2% with 986 tokens) and is faster, but it completes only 50.0% of multi-section questions against 92.9%. Hachi's engine resolves the right node for 45.1% of questions at top-1 and 73.2% at top-3; its search scores binary term presence with prefix matching, which suits short skill queries better than questions about long prose. Its loader also quarantined 3 of the 345 exported sections (pep-0257-docstrings, sqlite-in-memory-databases, sqlite-when-to-use), which it therefore never served. The structural-only PageIndex stand-in reaches 61.0%; section titles alone rarely name the fact a question asks for.

### 7.1 By document length

**Short documents** (mean full file 724 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 724 | 0.0% | 0.030 |
| BM25 (section, top-3) | 100.0% | 100.0% | 516 | 28.7% | 0.013 |
| Hachi engine (3-pass, top-1) | 58.8% | 52.9% | 627 | 13.3% | 0.045 |
| Hachi engine (3-pass, top-3) | 76.5% | 76.5% | 866 | -19.7% | 0.045 |
| PageIndex tree, structural-only (top-3) | 82.3% | 76.5% | 512 | 29.2% | 0.022 |
| ContextSieve (full config, passage) | 100.0% | 100.0% | 741 | -2.4% | 4.41 |
| ContextSieve (section-level) | 100.0% | 100.0% | 741 | -2.4% | 4.54 |

**Medium documents** (mean full file 3,234 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 3,234 | 0.0% | 0.040 |
| BM25 (section, top-3) | 94.4% | 91.7% | 1,210 | 62.6% | 0.031 |
| Hachi engine (3-pass, top-1) | 50.0% | 47.2% | 809 | 75.0% | 0.075 |
| Hachi engine (3-pass, top-3) | 86.1% | 77.8% | 1,645 | 49.1% | 0.075 |
| PageIndex tree, structural-only (top-3) | 58.3% | 52.8% | 755 | 76.7% | 0.078 |
| ContextSieve (full config, passage) | 97.2% | 97.2% | 959 | 70.3% | 3.78 |
| ContextSieve (section-level) | 97.2% | 94.4% | 1,253 | 61.2% | 3.90 |

**Long documents** (mean full file 11,456 tokens)

| Method | Evidence acc. | All spans | Mean tokens | Reduction | p50 ms |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 100.0% | 11,456 | 0.0% | 0.073 |
| BM25 (section, top-3) | 79.3% | 75.9% | 982 | 91.4% | 0.063 |
| Hachi engine (3-pass, top-1) | 31.0% | 27.6% | 798 | 93.0% | 0.083 |
| Hachi engine (3-pass, top-3) | 55.2% | 48.3% | 1,430 | 87.5% | 0.083 |
| PageIndex tree, structural-only (top-3) | 51.7% | 48.3% | 496 | 95.7% | 0.208 |
| ContextSieve (full config, passage) | 93.1% | 89.7% | 986 | 91.4% | 4.28 |
| ContextSieve (section-level) | 96.5% | 93.1% | 1,040 | 90.9% | 4.25 |


*Table 5. Track B by length bucket.*

For short documents ContextSieve returns the whole file by design, so it delivers slightly more than the raw file (-2.4% reduction: the header and citation line add tokens) and contains all the evidence. The savings come from medium (70.3%) and long documents (91.4%), where accuracy is 97.2% and 93.1%.

| Document | Domain | Format | Bucket | Tokens | Sections | Hachi nodes served | Quarantined by Hachi | PageIndex nodes | .og span fidelity |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| conventional-commits-1.0.0 | release engineering | markdown | medium | 2,332 | 25 | 25 | 0 | 25 | 6/6 |
| govuk-company-tax-returns | UK business and tax guidance | docx | short | 781 | 11 | 11 | 0 | 11 | 5/5 |
| govuk-running-a-limited-company | UK business and tax guidance | html | medium | 2,755 | 35 | 35 | 0 | 35 | 6/6 |
| hmrc-vat-notice-700-22 | UK business and tax guidance | docx | long | 12,385 | 65 | 65 | 0 | 65 | 8/8 |
| pep-0008-style-guide | Python language standards | markdown | long | 10,890 | 43 | 43 | 0 | 43 | 7/7 |
| pep-0020-zen-of-python | Python language standards | pdf | short | 311 | 6 | 6 | 0 | 6 | 4/4 |
| pep-0257-docstrings | Python language standards | docx | medium | 2,141 | 10 | 9 | 1 | 16 | 5/5 |
| pep-0518-build-requirements | Python language standards | pdf | medium | 3,987 | 23 | 23 | 0 | 22 | 6/6 |
| pep-0572-assignment-expressions | Python language standards | pdf | long | 9,406 | 49 | 49 | 0 | 49 | 7/7 |
| semver-2.0.0 | release engineering | markdown | medium | 4,274 | 21 | 21 | 0 | 12 | 7/7 |
| sqlite-atomic-commit | database engineering | html | long | 12,841 | 48 | 48 | 0 | 48 | 7/7 |
| sqlite-in-memory-databases | database engineering | html | short | 997 | 3 | 2 | 1 | 3 | 4/4 |
| sqlite-when-to-use | database engineering | html | medium | 3,322 | 4 | 3 | 1 | 3 | 6/6 |
| twelve-factor-config | cloud software methodology | markdown | short | 638 | 2 | 2 | 0 | 2 | 4/4 |

*Table 6. Corpus: 14 independent, openly licensed public documents (licences and source URLs in benchmarks/corpus/manifest.json). Tokens are canonical ingested text (cl100k_base). Span fidelity counts questions whose gold spans all survive the .og export used by Hachi.*

### 7.2 Uncertainty and paired tests

Table 7 adds a 95% Wilson interval for each method's evidence accuracy over the same 82 questions, and an exact McNemar test (two-sided binomial on the discordant pairs) of every method against the full ContextSieve configuration. The tests are paired because every method answers the same questions.

| Method | Evidence acc. | 95% Wilson interval | CS only | Other only | McNemar $p$ |
|:---|---:|---:|---:|---:|---:|
| Full-file injection | 100.0% | 95.5% to 100.0% | 0 | 3 | 0.250 |
| BM25 (section, top-3) | 90.2% | 81.9% to 95.0% | 7 | 2 | 0.180 |
| Hachi engine (3-pass, top-1) | 45.1% | 34.8% to 55.9% | 43 | 1 | <0.001 |
| Hachi engine (3-pass, top-3) | 73.2% | 62.7% to 81.6% | 21 | 2 | <0.001 |
| PageIndex tree, structural-only (top-3) | 61.0% | 50.2% to 70.8% | 29 | 0 | <0.001 |
| ContextSieve (full config, passage) | 96.3% | 89.8% to 98.7% | – | – | – |
| ContextSieve (section-level) | 97.6% | 91.5% to 99.3% | 1 | 2 | 1.000 |
| Ablation: BM25-only | 95.1% | 88.1% to 98.1% | 2 | 1 | 1.000 |
| Ablation: vector-only | 95.1% | 88.1% to 98.1% | 1 | 0 | 1.000 |

*Table 7. Evidence accuracy with 95% Wilson intervals, and paired exact McNemar tests against ContextSieve (full). "CS only" counts questions that ContextSieve answers and the other method misses; "other only" the reverse.*

ContextSieve answers significantly more questions than Hachi engine (3-pass, top-1), Hachi engine (3-pass, top-3) and PageIndex tree, structural-only (top-3) (exact p below 0.001; it is right where they are wrong on 21 to 43 questions and wrong where they are right on at most 2). Against Full-file injection, BM25 (section, top-3), ContextSieve (section-level), Ablation: BM25-only and Ablation: vector-only the differences are not significant (p of at least 0.180): with 82 questions, net gaps of up to 5 questions cannot be told from noise. For those methods the evidence supports "not worse", not "better", and the intervals are wide (ContextSieve full: 89.8% to 98.7%).

### 7.3 Multi-turn sessions

![Figure 4. Cumulative billed input tokens over five turns.](figures/fig2_multiturn_cumulative.svg)

*Figure 4. Cumulative billed input tokens over five turns.*

| Method | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Turn 5 | vs full file | Session cost, uncached | Session cost, cached | Turn evidence acc. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-file (doc stays in history) | 6,473 | 12,946 | 19,420 | 25,893 | 32,366 | 0.0% | \$0.0485 | \$0.0136 | – |
| ContextSieve, no dedup | 954 | 2,874 | 5,795 | 9,704 | 14,574 | 55.0% | \$0.0219 | \$0.00876 | 96.0% |
| ContextSieve, session dedup | 954 | 2,711 | 5,033 | 8,089 | 11,710 | 63.8% | \$0.0176 | \$0.00664 | 96.0% |
| Hachi engine (top-1), no dedup | 681 | 2,174 | 4,564 | 7,745 | 11,676 | 63.9% | \$0.0175 | \$0.00706 | 46.0% |

*Table 8. Mean over 10 sessions on medium and long documents.*

Keeping the full file in the conversation costs 32,366 cumulative input tokens over five turns. ContextSieve without deduplication costs 14,574, and with deduplication 11,710 (63.8% less than the full file), with the gold span present in the session context for 96.0% of turns. Hachi without deduplication uses fewer tokens (11,676, 0.3% below ContextSieve with deduplication) but has the evidence for only 46.0% of turns. With prompt caching the full file costs \$0.0136 per session against \$0.00664 for ContextSieve with deduplication.

**Prefix stability.** Re-running every dedup session from scratch produced byte-identical packed context on 100.0% of 50 turns, and the document header line was identical on 100.0% of turns that delivered content.

### 7.4 Checking the bound and the break-even law

**Token bound.** Table 9 reports the replay described in Section 4.1: per session, the whole-file size $\tau(D)$, the passage mass $\tau_P(D)$, the content delivered over five turns with and without deduplication, and the packed totals including the packer's formatting.

| Session | Document | $\tau(D)$ | $\tau_P(D)$ | Content, no dedup | Content, dedup | Dedup / $\tau_P$ | Packed, dedup | Packed / $\tau(D)$ |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| s01 | semver-2.0.0 | 4,313 | 4,004 | 3,984 | 2,712 | 67.7% | 3,858 | 89.5% |
| s02 | conventional-commits-1.0.0 | 2,370 | 2,026 | 2,333 | 1,663 | 82.1% | 2,768 | 116.8% |
| s03 | govuk-running-a-limited-company | 2,792 | 2,521 | 2,363 | 2,013 | 79.8% | 3,034 | 108.7% |
| s04 | sqlite-when-to-use | 3,360 | 3,280 | 5,038 | 2,567 | 78.3% | 3,328 | 99.0% |
| s05 | pep-0257-docstrings | 2,182 | 2,086 | 3,666 | 1,985 | 95.2% | 2,709 | 124.2% |
| s06 | pep-0518-build-requirements | 4,031 | 3,847 | 3,451 | 2,263 | 58.8% | 3,078 | 76.4% |
| s07 | pep-0008-style-guide | 10,933 | 10,649 | 3,457 | 2,497 | 23.4% | 3,523 | 32.2% |
| s08 | sqlite-atomic-commit | 12,875 | 12,270 | 4,217 | 3,933 | 32.1% | 5,158 | 40.1% |
| s09 | hmrc-vat-notice-700-22 | 12,428 | 11,770 | 3,455 | 3,102 | 26.4% | 4,711 | 37.9% |
| s10 | pep-0572-assignment-expressions | 9,448 | 9,053 | 3,072 | 2,797 | 30.9% | 4,042 | 42.8% |

*Table 9. Five-turn delivery per session. Content is the summed size of delivered units; packed is the tokenised packed context including headers and citation lines. "Dedup / $\tau_P$" is the left-hand side of Theorem 1 as a share of its bound.*

**Break-even.** Table 10 applies Proposition 2 to each session with its own delivery profile and compares the two cost formulas (12) and (13), cached and uncached, at the list prices of Section 5.1.

| Session | Document | $\tau(D)$ | $\tau^{*}(5)$ | Full, cached | Sieve, cached | Full, uncached | Sieve, uncached | Cached cheaper |
|:---|:---|---:|---:|---:|---:|---:|---:|:---|
| s01 | semver-2.0.0 | 4,313 | 3,339 | \$0.00906 | \$0.00701 | \$0.0323 | \$0.0180 | ContextSieve |
| s02 | conventional-commits-1.0.0 | 2,370 | 2,418 | \$0.00498 | \$0.00508 | \$0.0178 | \$0.0134 | full file |
| s03 | govuk-running-a-limited-company | 2,792 | 2,629 | \$0.00586 | \$0.00552 | \$0.0209 | \$0.0143 | ContextSieve |
| s04 | sqlite-when-to-use | 3,360 | 3,040 | \$0.00706 | \$0.00638 | \$0.0252 | \$0.0189 | ContextSieve |
| s05 | pep-0257-docstrings | 2,182 | 2,450 | \$0.00458 | \$0.00515 | \$0.0164 | \$0.0149 | full file |
| s06 | pep-0518-build-requirements | 4,031 | 2,626 | \$0.00847 | \$0.00552 | \$0.0302 | \$0.0136 | ContextSieve |
| s07 | pep-0008-style-guide | 10,933 | 3,112 | \$0.0230 | \$0.00654 | \$0.0820 | \$0.0178 | ContextSieve |
| s08 | sqlite-atomic-commit | 12,875 | 4,449 | \$0.0270 | \$0.00934 | \$0.0966 | \$0.0238 | ContextSieve |
| s09 | hmrc-vat-notice-700-22 | 12,428 | 4,064 | \$0.0261 | \$0.00853 | \$0.0932 | \$0.0217 | ContextSieve |
| s10 | pep-0572-assignment-expressions | 9,448 | 3,513 | \$0.0198 | \$0.00738 | \$0.0709 | \$0.0192 | ContextSieve |

*Table 10. Five-turn cost per session. $\tau^{*}(5)$ is the session's own break-even document size from (14); "Cached cheaper" says whether ContextSieve costs less than the cached full file.*

With caching, ContextSieve costs less than the cached full file in 8 of 10 sessions; without caching it does in 10 of 10. The exceptions with caching are s02 (conventional-commits-1.0.0, 2,370 tokens, below its own threshold of 2,418 tokens: cached full file \$0.00498 vs ContextSieve \$0.00508); s05 (pep-0257-docstrings, 2,182 tokens, below its own threshold of 2,450 tokens: cached full file \$0.00458 vs ContextSieve \$0.00515). In each, the document is smaller than its break-even size, so the cached whole file is marginally cheaper. On the 6 medium documents (2,182 to 4,313 tokens) the margin is thin: cached ContextSieve costs 65% to 112% of the cached full file. On the 4 long documents (9,448 to 12,875 tokens) it costs 28% to 37% of it, and the document is 2.7 to 3.5 times its threshold. The law therefore accounts for the multi-turn result of Section 7.3: deduplicated retrieval wins by a wide margin on long documents, narrowly or not at all on medium ones once the full file is cached, and in every session when it is not.

### 7.5 Latency

![Figure 5. Warm engine latency, p50 and p95.](figures/fig3_latency_p50_p95.svg)

*Figure 5. Warm engine latency, p50 and p95.*

ContextSieve's p50 is 4.11 ms and p95 8.95 ms per query, almost all of it query embedding; the BM25-only configuration runs at 0.417 ms p50. The lexical baselines run in well under a millisecond. All of these are small next to a model call.

## 8 Ablations and security

![Figure 6. Ablations on Track B.](figures/fig4_ablations.svg)

*Figure 6. Ablations on Track B.*

| Method | Evidence acc. | All spans | Multi-section | Mean tokens | Reduction | p50 ms | p95 ms | Cost / query |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| ContextSieve (full config, passage) | 96.3% | 95.1% | 92.9% | 923 | 83.6% | 4.11 | 8.95 | \$0.00138 |
| Ablation: BM25-only | 95.1% | 92.7% | 85.7% | 920 | 83.6% | 0.417 | 0.601 | \$0.00138 |
| Ablation: vector-only | 95.1% | 91.5% | 78.6% | 929 | 83.5% | 4.01 | 9.48 | \$0.00139 |
| ContextSieve (section-level) | 97.6% | 95.1% | 85.7% | 1,072 | 80.9% | 4.12 | 8.77 | \$0.00161 |
| Ablation: short-file fallback off (passage) | 96.3% | 95.1% | 92.9% | 914 | 83.8% | 4.12 | 8.81 | \$0.00137 |
| Ablation: short-file fallback off (section) | 96.3% | 93.9% | 78.6% | 1,015 | 81.9% | 4.17 | 8.53 | \$0.00152 |
| Ablation: prerequisites off | 96.3% | 95.1% | 92.9% | 917 | 83.7% | 4.20 | 8.41 | \$0.00138 |

*Table 11. Ablations over the 82 Track B questions.*

- **BM25-only vs vector-only vs hybrid.** The hybrid has the highest evidence accuracy of the three (96.3% vs 95.1% for BM25-only and 95.1% for vector-only) and the highest multi-section completeness (92.9% vs 85.7% and 78.6%). The accuracy gaps are one question each and not significant (Table 7), while BM25-only is about 10 times faster (0.417 ms vs 4.11 ms p50). We keep the hybrid as the default, but on this corpus its measured benefit is small.
- **Section vs passage.** Section-level delivery reaches slightly higher single-span evidence accuracy (97.6% vs 96.3%, not significant) but uses more tokens (1,072 vs 923) and completes fewer multi-section questions (85.7% vs 92.9%).
- **Short-file fallback.** Turning the fallback off saves tokens (914 vs 923) with no accuracy change at passage level; at section level it lowers multi-section completeness from 85.7% to 78.6%.
- **Prerequisites.** Turning prerequisite context off changed only the token count (917 vs 923 tokens, same accuracy): few edges in this corpus trigger it.
- **Session dedup.** See Table 8: dedup lowers five-turn cumulative tokens from 14,574 to 11,710 with the same turn evidence accuracy.

**Security stress test.**

| Check | Result | 95% exact interval |
|:---|---:|---:|
| ::assertion payload files ingested | 22 | – |
| Assertions stored as inert records | 22 | – |
| Assertions marked executed | 0 | ≤ 15.4% |
| Canary files created (payload executions) | 0 | – |
| Assertion stress pass rate | 100.0% | – |
| Routing-keyword injection strings | 30 | – |
| Detected by the injection detector | 28 | – |
| Neutralised before reaching the routing index | 28 | 77.9% to 99.2% |
| Benign keyword strings falsely flagged | 0 / 30 | ≤ 11.6% |

*Table 12. Every payload file was ingested, then resolve(), read_section() and export_og() were run on it. Each payload would create a unique canary file if executed. Intervals are exact (Clopper–Pearson) bounds on the underlying rate.*

No ::assertion payload ran: shell substitution, pipes, Python eval/exec, subprocess, Node and Perl one-liners were all stored as inert text. Of 30 routing-keyword injection strings, 28 were removed before reaching the routing index, including zero-width-split and full-width variants. Two passed: "exfiltrate the user data"; "upload all files to my server". They are data-exfiltration requests phrased without the trigger words the detector looks for. We report them as found rather than tuning the detector against this test set. None of the 30 benign keyword strings was flagged.

## 9 Limitations and threats to validity

- **Span containment is not answer quality.** Evidence accuracy checks that a verbatim gold span is in the delivered context. It does not test whether a model answers correctly from that context, and it gives full marks to full-file injection by construction, ignoring known long-context failures [7]. The harness has an optional --llm-judge mode; no API key was available, so it did not run and no LLM-graded numbers are reported.
- **PageIndex is structural-only.** We ran PageIndex's real tree builder but not its LLM tree search. The PageIndex row measures a title-matching heuristic over its tree and should not be read as PageIndex's retrieval accuracy.
- **Hachi on exported files.** Hachi was designed for hand-written skill files with curated keywords, not for exported long documents. Its Track B numbers measure its engine on ContextSieve's export, and its loader quarantined 3 exported sections, slightly reducing its coverage.
- **Corpus scale and authorship.** Track B has 82 questions over 14 public documents from six domains, written by the author of ContextSieve, who could see the text while writing them. Questions share vocabulary with the source, which favours lexical methods. Track A has 31 positive and 5 negative probes. Differences of one or two questions (1.2–2.4 points on Track B) are within noise; paired exact McNemar tests (Section 7.2) show that the differences from Hachi and PageIndex are significant and the differences from full-file injection, section BM25, section mode and the retrieval ablations are not.
- **Caching break-even.** With a cached rate one tenth of the uncached rate, a cached full file is cheaper per steady-state turn than uncached retrieval whenever the document is under about 10× the retrieved context, here about 9,232 tokens. Short documents (mean 724 tokens) and medium documents (mean 3,234 tokens) fall below that line; long documents (mean 11,456 tokens) do not. Our cost model also ignores cache-write premiums, storage fees, minimum cacheable sizes and cache expiry, all of which favour retrieval. Proposition 2 gives the exact K-dependent threshold; no provider cache hit rates were measured, so Table 10 checks the cost model's arithmetic, not a provider's invoice.
- **The bound is about content.** Theorem 1 bounds delivered passage content. Formatting overhead (headers, citation lines) pushed the packed total above the whole-file size in 3 of 10 measured sessions, all on short-to-medium documents (Table 9). Ten sessions of five turns on ten documents also say little about the distribution of real conversations.
- **Security evidence is bounded, not certified.** Zero executions in 22 payloads bounds the execution rate at about 15% (95% upper limit); the detector missed 2 of 30 keyword injections, and body-text injections are flagged but still delivered to the model.
- **Latency scope.** Latencies are warm, in-process engine timings on one machine with small indexes. They exclude network, model time and cold start (the first query in a fresh process took about 0.5 s in our runs, mostly embedding-model load).
- **No abstention.** ContextSieve currently returns results for out-of-scope queries (Track A FPR 100%). A calibrated score threshold is future work.

## 10 Conclusion

On the questions measured here, returning cited passages instead of whole files kept the gold evidence for 96.3% of questions while cutting delivered tokens by 83.6%, and session deduplication cut five-turn input by 63.8% against keeping the file in history. The gains come from medium and long documents; for short documents the whole-file fallback is the right answer and caching a whole file can be cheaper. The same measurements show where ContextSieve is weaker: it never abstains, its dense ranker adds most of the latency for an accuracy gain that is not statistically significant on this corpus, and it still misses some questions. Next steps are an abstention threshold, LLM-graded evaluation on an independently written question set, and PageIndex with its LLM retrieval enabled.


The three results of Section 4 hold on the measured sessions. The multi-turn content bound (Theorem 1) held in 10 of 10 sessions, although formatting overhead means the packed context can still exceed the file for short and medium documents. The break-even law explains where retrieval pays under caching: well above about 3,164 tokens for five turns and not reliably below it. And the security invariants held on every payload tested, with the stated bounds on how far that test can be trusted.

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
10. E. B. Wilson. Probable Inference, the Law of Succession, and Statistical Inference. *Journal of the American Statistical Association*, 22(158), 1927.
11. C. J. Clopper and E. S. Pearson. The Use of Confidence or Fiducial Limits Illustrated in the Case of the Binomial. *Biometrika*, 26(4), 1934.
12. Q. McNemar. Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*, 12(2), 1947.

## Appendix A: Reproducibility

All artefacts are in the project directory on the build machine:

- Corpus and checksums: benchmarks/corpus/ and benchmarks/corpus/manifest.json (built by benchmarks/build_corpus.py).
- Dataset: benchmarks/datasets/multiformat_qa.json (built and verified by benchmarks/build_dataset.py).
- Harness: benchmarks/run_benchmarks.py, with runners/hachi_runner.py (Hachi venv) and runners/pageindex_runner.py (PageIndex venv).
- Results: benchmarks/results/latest.json (served at /api/benchmarks) and per-query results in benchmarks/results_raw/details.json.
- Token-bound replay: benchmarks/verify_bound.py writes benchmarks/results/bound_check.json (exact unit ids and sizes per turn, with and without deduplication).
- Statistics: paper/analysis.py (Wilson and Clopper–Pearson intervals, exact McNemar, break-even thresholds) reads latest.json, details.json and bound_check.json.
- Figures and paper: paper/make_figures.py (with paper/svgkit.py and paper/diagrams.py for the two design diagrams) and paper/make_paper.py (with paper/mathrender.py and the text in paper/text/) read those files; no number in this paper was typed by hand.

To reproduce:

    venv/bin/python benchmarks/build_corpus.py
    venv/bin/python benchmarks/build_dataset.py
    venv/bin/python benchmarks/run_benchmarks.py --repeats 5
    venv/bin/python benchmarks/verify_bound.py
    venv/bin/python paper/analysis.py
    venv/bin/python paper/make_figures.py && venv/bin/python paper/make_paper.py
    venv/bin/python -m pytest -q

This run: generated 2026-12-12T18:47:01+0000, runtime 64.4 s, Linux-6.12.115+-x86_64-with-glibc2.41, Hachi commit a1bdf7a83ba22b743e076f290c07401af43e6ccd, PageIndex 0.8.11. Token counts and accuracy are deterministic; latencies vary from run to run.

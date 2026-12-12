"""Regenerate the measured-results part of README.md from benchmarks/results/*.json.

Everything between the markers <!-- results:start --> and <!-- results:end --> is rewritten from
benchmarks/results/latest.json, benchmarks/results/bound_check.json, benchmarks/results_raw/details.json and
benchmarks/corpus/manifest.json (via paper/analysis.py for intervals, McNemar tests and break-even values).

    ./venv/bin/python paper/make_readme.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "paper"))
import analysis as AN  # noqa: E402

R = json.loads((ROOT / "benchmarks/results/latest.json").read_text())
BC = json.loads((ROOT / "benchmarks/results/bound_check.json").read_text())
MAN = json.loads((ROOT / "benchmarks/corpus/manifest.json").read_text())["documents"]
README = ROOT / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
BT = chr(96)
DL = chr(36)


def p(x, d=1):
    return "n/a" if x is None else f"{100 * x:.{d}f}%"


def pc(x, d=1):
    return "n/a" if x is None else f"{x:.{d}f}%"


def n0(x):
    return "n/a" if x is None else f"{x:,.0f}"


def ms(x):
    return "n/a" if x is None else f"{x:.3f}"


def usd(x):
    return "\\" + DL + f"{x:.4f}"


def code(x):
    return BT + x + BT


def lat(m):
    return "n/a" if m.get("p50_ms") is None else f"{ms(m['p50_ms'])} / {ms(m['p95_ms'])} ms"


def row(cells, bold=False):
    if bold:
        cells = [f"**{c}**" for c in cells]
    return "| " + " | ".join(str(c) for c in cells) + " |\n"


def tb_table(methods):
    out = ("| Method | Evidence accuracy | Two-section accuracy | Mean tokens / query | Reduction vs full file | p50 / p95 latency |\n"
           "|---|---:|---:|---:|---:|---:|\n")
    for m in methods:
        out += row([m["label"], p(m["evidence_accuracy"]), p(m.get("multi_section_completeness")), n0(m["mean_tokens"]),
                    pc(m["reduction_pct"]), lat(m)], m["method"] == "cs_full")
    return out


def fill(t):
    return t.replace("@BT@", BT).replace("@D@", DL)


A = {m["method"]: m for m in R["track_a"]["methods"]}
AB = {m["method"]: m for m in R["ablations"]}
MT = {m["method"]: m for m in R["multi_turn"]["methods"]}
TB = R["track_b"]
DS = TB["dataset"]
SEC = R["security"]
PR = R["pricing"]
SES = AN.session_table()
PROF = AN.mean_profile()
UNC = AN.track_b_uncertainty()
NS = len(SES)
tstar5 = PROF["tau_star"][5]
exc = [s for s in SES if not s["sieve_cheaper_cached"]]
n_c = sum(s["sieve_cheaper_cached"] for s in SES)
n_u = sum(s["sieve_cheaper_uncached"] for s in SES)
bc = BC["sessions"]
n_ok = sum(s["dedup"]["content_total"] <= s["tau_passages"] for s in bc)
pack_exc = [s for s in bc if s["dedup"]["packed_total"] > s["tau_doc"]]
sig = [u for u in UNC if u["method"] != "cs_full" and u["p"] < 0.05]
nsig = [u for u in UNC if u["method"] != "cs_full" and u["p"] >= 0.05]
cp = AN.clopper_pearson
n_pay, n_exec = SEC["assertion_payloads"], SEC["assertions_marked_executed"]
n_inj, n_neut = SEC["keyword_injections"], SEC["keyword_injections_neutralised"]
n_ben, n_fp = SEC["benign_strings"], SEC["benign_false_positives"]
missed = [r["string"] for r in SEC["injection_rows"] if r["survived_in_keywords"]]
BKN = {"short": "Short documents (< 1,200 tokens)", "medium": "Medium documents (2,000 to 6,000 tokens)", "long": "Long documents (8,000+ tokens)"}
FMT = {"markdown": "Markdown", "html": "HTML", "docx": "DOCX", "pdf": "PDF"}


def latex_num(x):
    return n0(x).replace(",", "{,}")


s = []
s.append(fill(f"""Three results, each checked against the measured data (all numbers are in @BT@benchmarks/results/@BT@):

1. **Multi-turn token bound.** With deduplication, @D@T_{{\\mathrm{{dedup}}}}(K)=\\sum_{{t=1}}^{{K}}\\tau(\\Delta_t)=\\tau(S_K)\\leq\\tau_P(D)\\leq\\tau(D)@D@
   for every @D@K@D@ and every query sequence (Theorem 1). Replaying the {NS} five-turn sessions through the real engine
   ([@BT@benchmarks/verify_bound.py@BT@](benchmarks/verify_bound.py)), the bound held in **{n_ok} of {NS}** sessions. Packer formatting
   overhead is outside the theorem and pushed the packed total above the file size in {len(pack_exc)} of {NS} sessions"""))
s.append(f" (all on documents of at most {n0(max(x['tau_doc'] for x in pack_exc))} tokens).\n" if pack_exc else ".\n")
s.append(fill(f"""2. **Prompt-cache break-even law.** With cached price ratio @D@r=p_c/p_u={AN.RATIO:.1f}@D@ and occupancy @D@O_t@D@ after turn @D@t@D@, retrieval is cheaper than keeping a
   cached full file for @D@K@D@ turns exactly when
   @D@\\tau(D)>\\tau^{{*}}(K)=\\frac{{O_K+r\\sum_{{t=1}}^{{K-1}}O_t}}{{1+(K-1)\\,r}}@D@
   On the measured mean profile @D@\\tau^{{*}}(5)={latex_num(tstar5)}@D@ tokens. ContextSieve was cheaper with caching in **{n_c} of {NS}** sessions"""))
if exc:
    s.append(" (the exceptions, " + " and ".join(f"{x['doc']} at {n0(x['tau'])} tokens" for x in exc) + ", sit just under their own thresholds)")
s.append(fill(f""" and in {n_u} of {NS} without caching. For stateless retrieval the threshold is
   @D@\\tau^{{\\dagger}}=\\bar{{m}}/r={latex_num(AN.stateless_breakeven())}@D@ tokens.
3. **Untrusted-document security model.** Two invariants: inertness of @BT@.og@BT@ assertions and a sanitised routing index.
   Measured with exact (Clopper–Pearson) 95% intervals: **{n_exec} of {n_pay}** payloads executed (upper bound {p(cp(n_exec, n_pay)[1])}), **{n_neut} of {n_inj}**
   routing-keyword injections neutralised ({p(cp(n_neut, n_inj)[0])} to {p(cp(n_neut, n_inj)[1])}), {n_fp} of {n_ben} benign strings flagged (upper bound {p(cp(n_fp, n_ben)[1])}).

Paired exact McNemar tests on the {DS['queries']} Track B questions show ContextSieve is significantly better than {', '.join(u['label'] for u in sig)}
(p < {max(0.001, max(u['p'] for u in sig)):.3f}) and statistically indistinguishable from {', '.join(u['label'] for u in nsig)}
(p ≥ {min(u['p'] for u in nsig):.3f}). The paper ([Section 7.2](paper/ContextSieve_Research_Paper.md#72-uncertainty-and-paired-tests)) has the full table with Wilson intervals.

## Track B: independent multi-format benchmark

{DS['queries']} questions ({DS['multi_section']} needing two sections) over 14 independent, openly licensed public documents in six domains
({', '.join(f"{v} {FMT[k]}" for k, v in DS['by_format'].items())} questions; {DS['by_bucket']['short']} short, {DS['by_bucket']['medium']} medium, {DS['by_bucket']['long']} long).
No document comes from Open Gigantic, Hachi or ObjectGraph.

![Accuracy vs Tokens](paper/figures/fig1_accuracy_vs_tokens.svg)

{tb_table(TB['methods'])}
### By document length

"""))
for b in ("short", "medium", "long"):
    s.append(f"**{BKN[b]}**\n\n" + tb_table(TB["by_bucket"][b]) + "\n")
s.append("""ContextSieve falls back to the whole file on short documents, which is why its short-bucket token count is about the
same as full-file injection. The savings come from medium and long documents.

### Corpus

| Document | Domain | Format | Tokens | Sections | Licence | Source |
|---|---|---|---:|---:|---|---|
""")
for m in MAN:
    s.append(row([code(m["doc_id"]), m["domain"], FMT[m["format"]], n0(m["tokens"]), m["sections"], m["licence"], f"[link]({m['source_url'].replace('www.gov.uk/api/content/', 'www.gov.uk/')})"]))
s.append(fill("""
Source snapshots are in @BT@benchmarks/corpus_sources/@BT@; @BT@benchmarks/corpus/manifest.json@BT@ records the source URL, licence and
SHA-256 of every source, snapshot and output file. Licences and attributions are listed in [NOTICE](NOTICE).

"""))
mt = R["multi_turn"]
s.append(fill(f"""## Multi-turn sessions: deduplication and prompt-cache cost

{mt['sessions']} sessions x 5 turns on medium and long documents. Cumulative values are billed input tokens summed over turns (the retrieved context of
each turn stays in the conversation history). Cost uses {PR['model']}: {usd(PR['uncached_usd_per_1m'])[:-2]} per 1M uncached input tokens, {usd(PR['cached_usd_per_1m'])[:-2]} per 1M cached; input tokens only.

![Multi-Turn Cumulative Tokens](paper/figures/fig2_multiturn_cumulative.svg)

| Method | Turn 1 | Turn 2 | Turn 3 | Turn 4 | Turn 5 | Reduction vs full file | Turns with answer in context | Session cost, uncached | Session cost, cached |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""))
for m in mt["methods"]:
    acc = "n/a (all evidence)" if m.get("turn_evidence_accuracy") is None else p(m["turn_evidence_accuracy"], 0)
    s.append(row([m["label"]] + [n0(v) for v in m["cumulative_tokens_by_turn"]] + [pc(m["reduction_vs_full_file_pct"]), acc,
                 usd(m["session_cost_uncached_usd"]), usd(m["session_cost_cached_usd"])], m["method"] == "cs_dedup"))
s.append(fill(f"""
ContextSieve prompt prefixes were byte-identical across reruns on {pc(mt['prefix_stability']['rerun_byte_identical_pct'], 0)} of {mt['prefix_stability']['n_turns']} turns.
Hachi's engine (top-1, no dedup) delivers a similar number of tokens but has the answer in context on only {p(MT['hachi_nodedup']['turn_evidence_accuracy'], 0)} of turns.

![Retrieval Latency p50 & p95](paper/figures/fig3_latency_p50_p95.svg)

Latencies are warm, in-process engine timings and exclude network, model time and cold start. ContextSieve is slower
than the pure-lexical baselines mainly because of local embedding inference.

## Track A: Hachi skill benchmark (prior-work comparison)

{R['track_a']['corpus']['files']} @BT@.og@BT@ files, {R['track_a']['corpus']['hachi_node_count']} nodes, 36 probes (31 positive, 5 out-of-scope), run unmodified from Hachi's published benchmark
(commit @BT@a1bdf7a@BT@, read at run time from a local checkout; not redistributed here).

| Method | P@1 | P@5 | MRR | Out-of-scope FPR | Mean tokens | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
"""))
for m in R["track_a"]["methods"]:
    s.append(row([m["label"], p(m.get("p_at_1")), p(m.get("p_at_5")), "n/a" if m.get("mrr") is None else f"{m['mrr']:.3f}",
                  p(m.get("fpr_negative"), 0), n0(m["mean_tokens"]), lat(m)], m["method"] == "cs_passage"))
s.append("""
## Track C: ablations

![Ablation Study](paper/figures/fig4_ablations.svg)

| Configuration | Evidence accuracy | Prerequisite completeness | Two-section accuracy | Mean tokens | Reduction vs full file | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|---:|
""")
for m in R["ablations"]:
    s.append(row([m["label"], p(m["evidence_accuracy"]), p(m["prerequisite_completeness"]), p(m["multi_section_completeness"]),
                  n0(m["mean_tokens"]), pc(m["reduction_pct"]), lat(m)], m["method"] == "cs_full"))
s.append(fill(f"""
Hybrid RRF has the highest evidence accuracy ({p(AB['cs_full']['evidence_accuracy'])} vs {p(AB['abl_bm25_only']['evidence_accuracy'])} BM25-only and {p(AB['abl_vector_only']['evidence_accuracy'])} vector-only)
and two-section accuracy ({p(AB['cs_full']['multi_section_completeness'])} vs {p(AB['abl_bm25_only']['multi_section_completeness'])} and {p(AB['abl_vector_only']['multi_section_completeness'])}); the gaps are small and not statistically significant,
and BM25-only is about {AB['cs_full']['p50_ms'] / AB['abl_bm25_only']['p50_ms']:.0f}x faster. Section-level delivery has slightly higher single-span accuracy
({p(AB['cs_section']['evidence_accuracy'])}) but uses more tokens ({n0(AB['cs_section']['mean_tokens'])} vs {n0(AB['cs_full']['mean_tokens'])}) and has lower two-section accuracy ({p(AB['cs_section']['multi_section_completeness'])}).

## Security stress test

| Check | Result |
|---|---:|
| Adversarial @BT@.og@BT@ @BT@::assertion@BT@ payloads executed | **{n_exec} / {n_pay}** ({SEC['assertions_stored_inert']} stored inert, {SEC['canary_files_created']} canary files created) |
| Routing-keyword prompt injections blocked | **{n_neut} / {n_inj}** ({pc(SEC['keyword_injection_block_rate_pct'])}) |
| Benign routing strings wrongly blocked | **{n_fp} / {n_ben}** |

Exact 95% intervals (Clopper–Pearson): payload execution rate at most {p(cp(n_exec, n_pay)[1])}; keyword neutralisation rate {p(cp(n_neut, n_inj)[0])} to {p(cp(n_neut, n_inj)[1])}; false-positive rate at most {p(cp(n_fp, n_ben)[1])}.

The keyword injections that were not blocked: {', '.join(chr(34) + x + chr(34) for x in missed) or 'none'}.

## Limitations

- **Span containment is not answer quality.** Evidence accuracy checks that a verbatim gold span is in the delivered
  context; it does not test whether a model answers correctly. Full-file injection scores 100% by construction.
- **No LLM grading.** The harness has an optional @BT@--llm-judge@BT@ mode, but no API key was available, so it was not run.
- **PageIndex is structural-only.** Its real tree builder ran, but node selection is a title-keyword stand-in for its
  LLM tree search, so that row is not PageIndex's retrieval accuracy.
- **Hachi on exported files.** Hachi reads @BT@.og@BT@ files exported by ContextSieve; it was designed for hand-written skill
  files with curated keywords.
- **Small, author-written question set.** Track B has {DS['queries']} questions over 14 public documents, written by the author while
  reading the text, so questions share vocabulary with the source. Differences of one or two questions are within noise; paired exact
  McNemar tests (paper, Section 7.2) show the differences from Hachi and PageIndex are significant and those from full-file injection,
  section BM25 and the ablations are not.
- **No abstention.** ContextSieve returns results for out-of-scope queries (Track A FPR {p(A['cs_passage']['fpr_negative'], 0)}, vs {p(A['hachi']['fpr_negative'], 0)} for Hachi).
- **Caching break-even.** With cached input priced at {AN.RATIO:.1f}x uncached, a cached full file is cheaper per turn than
  uncached retrieval for documents under about {n0(AN.stateless_breakeven())} tokens. The exact threshold for cached retrieval is @D@\\tau^{{*}}(K)@D@ ({n0(tstar5)} tokens at @D@K=5@D@ on the measured profile); {NS - n_c} of {NS} sessions fall below their own threshold.
- **The bound is about content.** Theorem 1 bounds delivered passage content, not packer formatting; {len(pack_exc)} of {NS} sessions exceeded the file size once headers and citations were added.
- **Security evidence is bounded, not certified.** {n_exec} executions in {n_pay} payloads bounds the rate at about {p(cp(n_exec, n_pay)[1], 0)} (95% upper limit); {n_inj - n_neut} of {n_inj} keyword injections were not caught.
- **Latency scope.** Warm in-process timings on one machine with small indexes.

Full discussion: [paper, Section 9](paper/ContextSieve_Research_Paper.md#9-limitations-and-threats-to-validity).

## Reproduce the benchmarks and paper

@BT@@BT@@BT@bash
python3 -m venv venv && ./venv/bin/pip install -e '.[dev]' matplotlib weasyprint markdown python-docx
./venv/bin/python benchmarks/build_corpus.py      # rebuild benchmarks/corpus from the committed snapshots (add --fetch to re-download)
./venv/bin/python benchmarks/build_dataset.py     # rebuild and verify benchmarks/datasets/multiformat_qa.json
./venv/bin/python benchmarks/run_benchmarks.py    # writes benchmarks/results/latest.json + benchmarks/results_raw/details.json
./venv/bin/python benchmarks/verify_bound.py       # replay the {NS} sessions: benchmarks/results/bound_check.json
./venv/bin/python paper/analysis.py               # print the derived statistics (intervals, McNemar, break-even)
./venv/bin/python paper/make_figures.py           # rebuild paper/figures/fig0-fig5 (SVG; PNG for fig1-fig4)
./venv/bin/python paper/make_paper.py             # rebuild paper/ContextSieve_Research_Paper.{{md,html,pdf}}
./venv/bin/python paper/make_readme.py            # rebuild the results section of this README
@BT@@BT@@BT@

Notes:

- Track B sources are public URLs listed in @BT@benchmarks/corpus/manifest.json@BT@; normalised text snapshots are committed in
  @BT@benchmarks/corpus_sources/@BT@, so @BT@build_corpus.py@BT@ runs offline. Re-fetching may pick up upstream edits (the manifest
  records the SHA-256 of the version used here).
- Track A and the Hachi/PageIndex baselines run from @BT@benchmarks/vendor/@BT@ and separate virtualenvs
  (@BT@benchmarks/.hachi_venv@BT@, @BT@benchmarks/.pageindex_venv@BT@), which are not committed.
- **Binary artefacts not in this repository** (the GitHub upload path used accepts text only): the paper PDF
  @BT@paper/ContextSieve_Research_Paper.pdf@BT@, the PNG figures @BT@paper/figures/*.png@BT@, and the DOCX/PDF corpus files
  ({', '.join(code(m['file']) for m in MAN if m['format'] in ('docx', 'pdf'))}). The charts on this page are the
  committed SVG versions in @BT@paper/figures/@BT@. Regenerate the binaries with the commands above.

## Licence

ContextSieve is licensed under the [Apache License, Version 2.0](LICENSE). You may use, modify and redistribute it,
including commercially, provided you keep the licence and the attribution notices in [NOTICE](NOTICE)
("This product includes ContextSieve, developed by Rahul Patel / DRP Digital Ltd") in any redistribution or derivative work.
The Track B corpus documents and the @BT@.og@BT@ conformance fixtures keep their own licences, listed in NOTICE.

"""))
body = "".join(s)
txt = README.read_text()
txt = re.sub(r"\(generated \d{4}-\d{2}-\d{2};", f"(generated {R['generated_at'][:10]};", txt)
if START not in txt:
    a = txt.index("Three results, each checked against")
    b = txt.index("## Layout")
    txt = txt[:a] + START + "\n" + END + "\n\n" + txt[b:]
a = txt.index(START) + len(START)
b = txt.index(END)
txt = txt[:a] + "\n" + body + txt[b:]
txt = txt.replace("See NOTICE for .og format attribution.", "Licensed under Apache-2.0; see LICENSE and NOTICE (attribution, .og format and corpus licences).")
README.write_text(txt)
print("README updated:", len(txt), "chars")

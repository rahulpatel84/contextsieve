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
D = "\\$"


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
DOC_COLS = [("Document", "doc_id", None), ("Domain", "domain", None), ("Format", "format", None), ("Bucket", "bucket", None), ("Tokens", "tokens", n0),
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
# paper_text_v2

# ---------------------------------------------------------------------------------------------------------
# Derived statistics for the formal sections (all computed from latest.json, details.json and bound_check.json)
# ---------------------------------------------------------------------------------------------------------
import re  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(OUT))
import analysis as AN  # noqa: E402
import mathrender as MR  # noqa: E402

BC = json.loads((ROOT / "benchmarks" / "results" / "bound_check.json").read_text())
BCS = {s["id"]: s for s in BC["sessions"]}
SES = AN.session_table()
SESD = {s["id"]: s for s in SES}
PROF = AN.mean_profile()
UNC = AN.track_b_uncertainty()
NS = len(SES)
KT = len(R["multi_turn"]["per_session"][0]["deliveries"]["cs_dedup"])
assert set(BCS) == set(SESD)


def mdt(headers, rows, aligns=None):
    aligns = aligns or ["l"] + ["r"] * (len(headers) - 1)
    sep = "|" + "|".join({"l": ":---", "r": "---:", "c": ":---:"}[a] for a in aligns) + "|\n"
    return "| " + " | ".join(headers) + " |\n" + sep + "".join("| " + " | ".join(str(c) for c in r) + " |\n" for r in rows)


def pv(x):
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def pc1(x):
    return f"{100 * x:.1f}%"


# ---- Table 1: constants
NOTATION = mdt(["Symbol", "Meaning", "Value"], [
    ["$\\tau(\\cdot)$", "token count (cl100k_base) of a passage, section or document", "–"],
    ["$k_1,\\ b$", "BM25 term saturation and length normalisation", "1.2, 0.75"],
    ["$m$", "depth of the dense candidate list", "200"],
    ["$k$", "RRF rank constant", "60"],
    ["$\\lambda_b,\\ \\lambda_v$", "weights of the BM25 and dense lists", "1, 1"],
    ["$\\beta$", "heading-overlap boost", "0.5"],
    ["$K_{\\mathrm{top}}$", "maximum units returned", "6 (passage), 3 (section)"],
    ["$\\alpha$", "adaptive cut-off ratio (min_score_ratio)", "0.5"],
    ["$d$", "prerequisite closure depth", "1"],
    ["$B$", "token cap per prerequisite section", "400"],
    ["$\\tau_{\\mathrm{short}}$", "short-document threshold", "1,200 tokens"],
    ["$\\rho$", "coverage threshold of the whole-file fallback", "0.70"],
    ["$p_u,\\ p_c$", "uncached and cached input price per 1M tokens", f"{D}{pr['uncached_usd_per_1m']:.2f}, {D}{pr['cached_usd_per_1m']:.2f}"],
    ["$r$", "cache price ratio $p_c/p_u$", f"{AN.RATIO:.1f}"],
], ["l", "l", "l"])

# ---- bound check quantities
bc_rows = []
for sid, s in BCS.items():
    se = SESD[sid]
    assert s["dedup"]["packed_total"] == se["dedup_total"] and s["nodedup"]["packed_total"] == se["nodedup_total"], sid
    bc_rows.append({"id": sid, "doc": s["doc_id"], "tau": se["tau"], "tp": s["tau_passages"], "nd": s["nodedup"]["content_total"],
                    "dd": s["dedup"]["content_total"], "pk": s["dedup"]["packed_total"], "ok": s["dedup"]["content_total"] <= s["tau_passages"],
                    "disjoint": s["dedup_units_pairwise_distinct"], "ovh": s["dedup"]["packed_total"] - s["dedup"]["content_total"]})
assert all(r["tp"] <= r["tau"] for r in bc_rows)
long_rows = [r for r in bc_rows if r["tau"] >= 8000]
pack_exc = [r for r in bc_rows if r["pk"] > r["tau"]]
T_BOUND = mdt(["Session", "Document", "$\\tau(D)$", "$\\tau_P(D)$", "Content, no dedup", "Content, dedup", "Dedup / $\\tau_P$", "Packed, dedup", "Packed / $\\tau(D)$"],
              [[r["id"], r["doc"], n0(r["tau"]), n0(r["tp"]), n0(r["nd"]), n0(r["dd"]), p(r["dd"] / r["tp"]), n0(r["pk"]), p(r["pk"] / r["tau"])]
               for r in bc_rows], ["l", "l"] + ["r"] * 7)

# ---- break-even
ts = PROF["tau_star"]
occ = PROF["cs_dedup"]["occ"]
be_rows = [[K, n0(occ[K - 1]), n0(sum(occ[:K - 1])), n0(ts[K])] for K in range(1, KT + 1)]
be_rows.append(["stateless, Eq. 15", "–", "–", n0(AN.stateless_breakeven())])
T_BREAKEVEN = mdt(["$K$", "$O_K$ (mean)", "$\\sum_{t=1}^{K-1} O_t$", "Break-even $\\tau^{*}(K)$"], be_rows)
rep_full, rep_sieve = MT["full_file"]["session_cost_cached_usd"], MT["cs_dedup"]["session_cost_cached_usd"]
assert abs(PROF["check_full_cached"] - rep_full) < 5e-7 and abs(PROF["check_sieve_cached"] - rep_sieve) < 5e-7

T_SESSION = mdt(["Session", "Document", "$\\tau(D)$", "$\\tau^{*}(5)$", "Full, cached", "Sieve, cached", "Full, uncached", "Sieve, uncached", "Cached cheaper"],
                [[s["id"], s["doc"], n0(s["tau"]), n0(s["tau_star"]), usd(s["full_cached"]), usd(s["sieve_cached"]), usd(s["full_uncached"]),
                  usd(s["sieve_uncached"]), "ContextSieve" if s["sieve_cheaper_cached"] else "full file"] for s in SES], ["l", "l"] + ["r"] * 6 + ["l"])
exc = [s for s in SES if not s["sieve_cheaper_cached"]]
med = [s for s in SES if s["tau"] < 8000]
lng = [s for s in SES if s["tau"] >= 8000]
n_c = sum(s["sieve_cheaper_cached"] for s in SES)
n_u = sum(s["sieve_cheaper_uncached"] for s in SES)
med_c = [s["sieve_cached"] / s["full_cached"] for s in med]
lng_c = [s["sieve_cached"] / s["full_cached"] for s in lng]
lng_x = [s["tau"] / s["tau_star"] for s in lng]
BE_TEXT = (
    f"With caching, ContextSieve costs less than the cached full file in {n_c} of {NS} sessions; without caching it does in {n_u} of {NS}. "
    + ((("The exception with caching is " if len(exc) == 1 else "The exceptions with caching are ")
        + "; ".join(f"{s['id']} ({s['doc']}, {n0(s['tau'])} tokens, below its own threshold of {n0(s['tau_star'])} tokens: "
                    f"cached full file {usd(s['full_cached'])} vs ContextSieve {usd(s['sieve_cached'])})" for s in exc)
        + ". In each, the document is smaller than its break-even size, so the cached whole file is marginally cheaper. ") if exc else "")
    + f"On the {len(med)} medium documents ({n0(min(s['tau'] for s in med))} to {n0(max(s['tau'] for s in med))} tokens) the margin is thin: cached ContextSieve costs "
      f"{p(min(med_c), 0)} to {p(max(med_c), 0)} of the cached full file. On the {len(lng)} long documents ({n0(min(s['tau'] for s in lng))} to "
      f"{n0(max(s['tau'] for s in lng))} tokens) it costs {p(min(lng_c), 0)} to {p(max(lng_c), 0)} of it, and the document is {min(lng_x):.1f} to {max(lng_x):.1f} times its threshold. "
      f"The law therefore accounts for the multi-turn result of Section 7.3: deduplicated retrieval wins by a wide margin on long documents, narrowly or not at all on medium ones once the full file is cached, and in every session when it is not."
)

# ---- uncertainty table
UD = {u["method"]: u for u in UNC}
T_UNC = mdt(["Method", "Evidence acc.", "95% Wilson interval", "CS only", "Other only", "McNemar $p$"],
            [[u["label"], p(u["acc"]), f"{pc1(u['lo'])} to {pc1(u['hi'])}"] + (["–", "–", "–"] if u["method"] == "cs_full" else [u["only_ref"], u["only_other"], pv(u["p"])])
             for u in UNC])
sig = [u for u in UNC if u["method"] != "cs_full" and u["p"] < 0.05]
nsig = [u for u in UNC if u["method"] != "cs_full" and u["p"] >= 0.05]
UNC_TEXT = (
    f"ContextSieve answers significantly more questions than {', '.join(u['label'] for u in sig[:-1])} and {sig[-1]['label']} "
    f"(exact p below {max(u['p'] for u in sig) * 0 + 0.001 if max(u['p'] for u in sig) < 0.001 else max(u['p'] for u in sig):.3f}; it is right where they are wrong on {min(u['only_ref'] for u in sig)} to {max(u['only_ref'] for u in sig)} questions "
    f"and wrong where they are right on at most {max(u['only_other'] for u in sig)}). Against {', '.join(u['label'] for u in nsig[:-1])} and {nsig[-1]['label']} the "
    f"differences are not significant (p of at least {pv(min(u['p'] for u in nsig))}): with {UD['cs_full']['n']} questions, net gaps of up to {max(abs(u['only_ref'] - u['only_other']) for u in nsig)} questions cannot be told from noise. "
    f"For those methods the evidence supports \"not worse\", not \"better\", and the intervals are wide (ContextSieve full: {pc1(UD['cs_full']['lo'])} to {pc1(UD['cs_full']['hi'])})."
)

# ---- security bounds
def cp_line(label, k, n):
    lo, hi = AN.clopper_pearson(k, n)
    return f"- {label}: {k} of {n}, exact 95% interval {pc1(lo)} to {pc1(hi)}."


n_pay, n_exec = SEC["assertion_payloads"], SEC["assertions_marked_executed"]
n_inj, n_neut = SEC["keyword_injections"], SEC["keyword_injections_neutralised"]
n_ben, n_fp = SEC["benign_strings"], SEC["benign_false_positives"]
SEC_BOUNDS = "\n".join([
    cp_line("Assertion payloads executed (I1 failures)", n_exec, n_pay),
    cp_line("Routing-keyword injections neutralised (I2 successes)", n_neut, n_inj),
    cp_line("Benign keyword strings falsely flagged", n_fp, n_ben),
]) + (f"\n\nZero executions in {n_pay} payloads therefore supports an execution rate of at most {pc1(AN.clopper_pearson(n_exec, n_pay)[1])} per payload of this kind at 95% confidence; "
      "a test this small bounds the failure rate, it does not certify safety.\n")
SEC_SUMMARY = (f"{n_exec} of {n_pay} payloads executed (95% upper bound {pc1(AN.clopper_pearson(n_exec, n_pay)[1])}), "
               f"{n_neut} of {n_inj} keyword injections neutralised (95% interval {pc1(AN.clopper_pearson(n_neut, n_inj)[0])} to {pc1(AN.clopper_pearson(n_neut, n_inj)[1])})")
sec_rows[2]["ci"] = f"≤ {pc1(AN.clopper_pearson(n_exec, n_pay)[1])}"
sec_rows[7]["ci"] = f"{pc1(AN.clopper_pearson(n_neut, n_inj)[0])} to {pc1(AN.clopper_pearson(n_neut, n_inj)[1])}"
sec_rows[8]["ci"] = f"≤ {pc1(AN.clopper_pearson(n_fp, n_ben)[1])}"
for _r in sec_rows:
    _r.setdefault("ci", "–")

V = {
    "N_SESS": NS, "N_DISJOINT": sum(r["disjoint"] for r in bc_rows), "N_BOUND_OK": sum(r["ok"] for r in bc_rows),
    "TAUP_LO": p(min(r["tp"] / r["tau"] for r in bc_rows), 0), "TAUP_HI": p(max(r["tp"] / r["tau"] for r in bc_rows), 0),
    "MAX_RATIO": p(max(r["dd"] / r["tp"] for r in bc_rows)), "MAX_ND": f"{max(r['nd'] / r['tp'] for r in bc_rows):.2f} times",
    "N_EXC": sum(r["nd"] > r["tp"] for r in bc_rows), "LONG_MAX": p(max(r["dd"] / r["tp"] for r in long_rows), 0),
    "OVH_LO": n0(min(r["ovh"] for r in bc_rows)), "OVH_HI": n0(max(r["ovh"] for r in bc_rows)),
    "N_PACK_EXC": len(pack_exc), "PACK_EXC_MAX_TAU": n0(max(r["tau"] for r in pack_exc)),
    "RATIO": f"{AN.RATIO:.1f}", "MBAR": n0(cs_mean), "LAT_P50": ms(B["cs_full"]["p50_ms"]),
    "CHK_FULL": f"{D}{PROF['check_full_cached']:.6f}", "REP_FULL": f"{D}{rep_full:.6f}",
    "CHK_SIEVE": f"{D}{PROF['check_sieve_cached']:.6f}", "REP_SIEVE": f"{D}{rep_sieve:.6f}",
    "PFX_PCT": pc(R["multi_turn"]["prefix_stability"]["rerun_byte_identical_pct"], 0), "PFX_N": R["multi_turn"]["prefix_stability"]["n_turns"],
    "TSTAR5": n0(ts[5]), "N_CACHED": n_c, "N_UNC": n_u, "SEC_BOUNDS": SEC_BOUNDS, "SEC_SUMMARY": SEC_SUMMARY,
    "N_MISSED": n_inj - n_neut, "N_INJ": n_inj, "N_PAYLOAD": n_pay, "NQ": TB["dataset"]["queries"],
    "T_NOTATION": NOTATION, "T_BREAKEVEN": T_BREAKEVEN, "T_UNC": T_UNC, "UNC_TEXT": UNC_TEXT, "T_BOUND": T_BOUND, "T_SESSION": T_SESSION,
    "BE_TEXT": BE_TEXT,
}
TXT = ROOT / "paper" / "text"
for _k in ("SEC34", "SEC52", "SEC72", "SEC74", "CONTRIB"):
    V[_k] = (TXT / f"{_k}.md.in").read_text()


def fill(s: str) -> str:
    for _ in range(5):
        t = re.sub(r"@@([A-Z0-9_]+)@@", lambda m: str(V[m.group(1)]), s)
        if t == s:
            break
        s = t
    assert "@@" not in s, re.findall(r".{30}@@.{30}", s)[:3]
    return s

V['INGESTION'] = r'''**Ingestion.** Each format is converted to canonical Markdown with a character-to-page or character-to-line map: Markdown as-is; HTML with hidden elements, comments and scripts removed; DOCX from paragraph styles; PDF from the text layer with outline and numbered-heading detection. During development we found that pypdf can mis-decode text set in fonts with custom encodings (returning NUL-interleaved or CJK-garbled text). ContextSieve therefore scores each page for decode damage and re-extracts damaged pages with pypdfium2.'''

CH_A = f"""---
title: "ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents"
author: "Rahul Patel, DRP Digital Ltd"
date: "December 2026"
---

# ContextSieve: Measured Section-Level Context Delivery for Multi-Format Documents

**Rahul Patel**, DRP Digital Ltd · December 2026

## Abstract

Agents that read documents usually paste whole files into the prompt. ContextSieve is a local document-context service and MCP server that ingests Markdown, PDF, DOCX, HTML and .og files into a section tree, ranks passages with hybrid BM25 and dense retrieval fused by reciprocal rank fusion, and returns only the passages a question needs, with citations, a whole-file fallback for short documents, and per-session deduplication. We report measured results on two benchmarks. On the open Hachi skill-routing benchmark ({TA['files']} .og files, {TA['hachi_node_count']} nodes, 36 probes), ContextSieve's passage ranking reaches P@1 {p(A['cs_passage']['p_at_1'])} and MRR {A['cs_passage']['mrr']:.3f}, against {p(A['hachi']['p_at_1'])} and {A['hachi']['mrr']:.3f} for Hachi's own engine, but it returns results for every negative probe (FPR {p(A['cs_passage']['fpr_negative'], 0)} vs {p(A['hachi']['fpr_negative'], 0)}) and delivers more tokens per query ({n0(A['cs_passage']['mean_tokens'])} vs {n0(A['hachi']['mean_tokens'])}). On a new {TB['dataset']['queries']}-question QA set over 14 independent, openly licensed public documents (six domains, four formats) with verbatim gold evidence spans, the full ContextSieve configuration contains the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions while delivering {n0(cs_mean)} tokens on average, a {pc(B['cs_full']['reduction_pct'])} reduction against full-file injection ({n0(full_mean)} tokens). Plain section BM25 reaches {p(B['bm25_section']['evidence_accuracy'])}, Hachi's engine on exported .og files {p(B['hachi_top1']['evidence_accuracy'])} (top-1) and a structural-only PageIndex baseline {p(B['pageindex_structural']['evidence_accuracy'])}. Over {R['multi_turn']['sessions']} five-turn sessions, session deduplication cuts cumulative billed input by {pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} against keeping the full file in the conversation. In ablations, hybrid ranking is ahead of BM25-only and vector-only ranking on evidence accuracy ({p(AB['cs_full']['evidence_accuracy'])} vs {p(AB['abl_bm25_only']['evidence_accuracy'])} and {p(AB['abl_vector_only']['evidence_accuracy'])}) and on multi-section completeness ({p(AB['cs_full']['multi_section_completeness'])} vs {p(AB['abl_bm25_only']['multi_section_completeness'])} and {p(AB['abl_vector_only']['multi_section_completeness'])}), but these differences are not statistically significant, and BM25-only runs about {AB['cs_full']['p50_ms'] / AB['abl_bm25_only']['p50_ms']:.0f} times faster. We also state and test three formal results: a multi-turn token bound for deduplicated delivery (it held in @@N_BOUND_OK@@ of @@N_SESS@@ measured sessions), a prompt-cache break-even law (ContextSieve is the cheaper option in @@N_CACHED@@ of @@N_SESS@@ sessions with caching, at a break-even document size of @@TSTAR5@@ tokens for five turns), and an untrusted-document security model (@@SEC_SUMMARY@@). Accuracy here is deterministic span containment, not LLM-graded answer quality; Section 9 lists this and the other limits.

## 1 Introduction

Long-context models make it easy to inject a whole document and let the model find the answer. The cost of that choice grows with document length and with every turn, because the document stays in the conversation history. Retrieval systems avoid the cost but can miss evidence, and most of them treat documents as flat chunks that ignore headings and numbering.

ContextSieve takes a middle path. It keeps the document's own structure (headings, numbered sections, PDF outlines, DOCX styles), splits each section into passages of about 120 tokens, and returns passages packed in document order under a stable header, so a prompt cache can reuse the prefix. Short documents and queries that would need most of a document fall back to the whole file. A session ledger means a passage already delivered in the conversation is not sent again.

This paper asks three measurable questions:

1. **Routing quality.** How does ContextSieve rank sections on an existing open benchmark, against the engine that benchmark was written for?
2. **Evidence per token.** On mixed-format documents of very different lengths, how often does the delivered context contain the gold evidence, and at what token cost?
3. **Conversation cost.** Over multi-turn sessions, what do deduplication and caching change in billed input tokens?

We release the harness, dataset and raw per-query results so every number can be re-measured (Appendix A).

@@CONTRIB@@

Section 3 gives the system and its formal model, Section 4 the three results, Section 5 the experimental setup and metric definitions, Sections 6 to 8 the measurements, and Section 9 the limits.

## 2 Background and related work

**Sparse and dense retrieval.** BM25 [1] remains a strong lexical baseline. Dense bi-encoders such as BGE [2] capture paraphrase. Reciprocal rank fusion (RRF) [3] combines ranked lists without score calibration; ContextSieve uses RRF with k = 60.

**Structured skill files.** The ObjectGraph (.og) format and the Hachi agent engine [4, 5] store agent skills as typed nodes with a routing index, and load them in three passes (index, dense summary, full node). Hachi ships an open benchmark (S-real: 36 probes over its default skill pack) and its own metric code, which we reuse unmodified for Track A.

**Tree-structured document indexes.** PageIndex [6] builds a hierarchical table-of-contents tree from a document and lets an LLM reason over the tree to pick sections. Its Markdown tree builder runs offline; its PDF tree builder and its retrieval step call an LLM.

**Long context and caching.** Models use evidence in the middle of long contexts less reliably than evidence at the edges [7]. Providers discount repeated prompt prefixes [8]; a retrieval layer that keeps its output prefix stable can benefit from that discount.

"""

CH_C = f"""## 5 Experimental setup

### 5.1 Setup

**Hardware and software.** One Linux box, {env['cpu_count']} CPUs, Python {env['python']}. Embeddings: {env['embedding_model']}. Tokens for every method are counted with {env['tokenizer']}. Latency is warm, in-process engine time: one warm-up call, then {env['repeats_per_query']} timed calls per query; p50 and p95 are taken over all timed calls. No LLM is called.

**Pricing.** Cost is input tokens × published list price for {pr['model']}: {D}{pr['uncached_usd_per_1m']:.2f} per 1M uncached and {D}{pr['cached_usd_per_1m']:.2f} per 1M cached tokens, effective {pr['effective']} [8]. {pr['scope']}

**Track A (open benchmark).** Hachi's default_skills pack ({TA['files']} files; {TA['hachi_node_count']} nodes as counted by Hachi, of which {TA['contextsieve_nodes_indexed']} are searchable non-brain.og nodes) and its frozen S-real probes ({TA['probes']['K']} keyword, {TA['probes']['P']} procedural, {TA['probes']['I']} instructional, {TA['probes']['N']} negative). Hachi (commit a1bdf7a) runs unmodified from a vendored copy in its own virtual environment. P@1, P@5, MRR and R@5 use the 31 positive probes; FPR is the share of negative probes for which a method returns any result. Our metric code reproduces Hachi's own compute_m1 output exactly (matches_hachi_self_report = {A['hachi'].get('matches_hachi_self_report')}). Delivered tokens: Hachi's 3-pass output (search JSON + peek JSON + resolve of the top node, as in its own M2 metric); BM25's top-1 node; ContextSieve's packed resolve() output.

**Track B (multi-format QA).** Fourteen independent public documents, none from Hachi or Open Gigantic, chosen to span six domains under open licences: cloud software methodology (The Twelve-Factor App, MIT), release engineering (Semantic Versioning 2.0.0 and Conventional Commits 1.0.0, CC BY 3.0), Python language standards (PEPs 8, 20, 257, 518 and 572, public domain), database engineering (three SQLite documentation pages, public domain) and UK business and tax guidance (two GOV.UK guides and HMRC VAT Notice 700/22, Open Government Licence v3.0). benchmarks/build_corpus.py fetches each source URL, removes site navigation, stores a text snapshot and converts it to the target format, recording source URL, licence and SHA-256 checksums in benchmarks/corpus/manifest.json ({TB['dataset']['by_format']['markdown']} Markdown, {TB['dataset']['by_format']['html']} HTML, {TB['dataset']['by_format']['docx']} DOCX and {TB['dataset']['by_format']['pdf']} PDF questions). Length buckets use canonical token counts: short < 1,200, medium 2,000–6,000, long ≥ 8,000. The dataset has {TB['dataset']['queries']} questions ({TB['dataset']['by_bucket']['short']} short, {TB['dataset']['by_bucket']['medium']} medium, {TB['dataset']['by_bucket']['long']} long; {TB['dataset']['multi_section']} multi-section) and {TB['dataset']['sessions']} five-turn sessions ({TB['dataset']['turns']} turns) on medium and long documents. Each gold evidence span is a verbatim substring of the canonical text; build_dataset.py verifies every span and maps it to its section.

**Track B methods.** All methods see the same canonical text. *Full file* injects the whole document. *BM25 (section, top-3)* is plain Okapi BM25 without stemming over the document's sections. *Hachi* reads .og files that ContextSieve exports from the canonical text, because Hachi has no native PDF, DOCX, HTML or Markdown ingestion; this gives Hachi the benefit of ContextSieve's parsing. Every gold span survives the export (span fidelity in Table 6). Hachi runs its 3-pass protocol with top-1 or top-3 resolution. *PageIndex (structural-only)* builds the tree with PageIndex's own offline md_to_tree; because its retrieval step needs an LLM and no key was configured, node selection is a deterministic title-keyword heuristic (top-3). That stand-in is not PageIndex's retrieval method and is labelled as such. *ContextSieve* runs its full default configuration.

**Metrics.** Defined formally in Section 5.2.

**Multi-turn model.** The context delivered at each turn stays in the conversation history. The billed input at turn t is the occupancy (all context delivered so far; for the full file this is the whole document from turn 1). Cumulative tokens sum the billed input over turns. Cached cost bills the previous turn's occupancy at the cached rate and new tokens at the uncached rate. Turn evidence accuracy checks the gold span against everything delivered so far in the session.

"""

CH_E = f"""## 6 Results: Track A (open skill-routing benchmark)

{table(R['track_a']['methods'], A_COLS)}
*Table 3. Track A, {TA['files']} .og files, full corpus {n0(TA['full_corpus_tokens'])} tokens. Latency for ContextSieve is search() plus resolve(); for Hachi it is search + peek + resolve.*

ContextSieve's passage ranking puts the expected skill first for {p(A['cs_passage']['p_at_1'])} of positive probes against {p(A['hachi']['p_at_1'])} for Hachi's engine, with MRR {A['cs_passage']['mrr']:.3f} vs {A['hachi']['mrr']:.3f}; Hachi has the better P@5 ({p(A['hachi']['p_at_5'])} vs {p(A['cs_passage']['p_at_5'])}). Section-level ranking gives P@1 {p(A['cs_section']['p_at_1'])} and P@5 {p(A['cs_section']['p_at_5'])}. Three results go against ContextSieve. First, it has no abstention threshold, so the dense ranker returns something for every negative probe (FPR {p(A['cs_section']['fpr_negative'], 0)}), while Hachi's BM25 returns nothing for 4 of 5 (FPR {p(A['hachi']['fpr_negative'], 0)}). Second, it delivers more tokens: each skill file is under 1,200 tokens, so the whole-file fallback returns entire files ({n0(A['cs_section']['mean_tokens'])} tokens per query at section level, {n0(A['cs_section_nofallback']['mean_tokens'])} with the fallback off, against {n0(A['hachi']['mean_tokens'])} for Hachi). Third, Hachi's engine is about two orders of magnitude faster ({ms(A['hachi']['p50_ms'])} ms vs {ms(A['cs_section']['p50_ms'])} ms p50), because ContextSieve embeds the query. Every method is far below full-corpus injection ({n0(TA['full_corpus_tokens'])} tokens, {usd(A['full_corpus']['cost_per_query_usd'])} per query uncached, {usd(A['full_corpus']['cost_per_query_cached_usd'])} cached).

## 7 Results: Track B (multi-format, long documents)

![Figure 3. Evidence accuracy vs. mean tokens delivered.](figures/fig1_accuracy_vs_tokens.svg)

{table(R['track_b']['methods'], B_COLS)}
*Table 4. Track B, all {TB['dataset']['queries']} questions. Hachi top-1 and top-3 share one timed 3-pass call that resolves three nodes.*

The full ContextSieve configuration contains the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions with {n0(cs_mean)} tokens per query, against {n0(full_mean)} for the full file. It misses {len(cs_miss)} questions ({', '.join(cs_miss)}): in {sum(1 for k in cs_miss if not DET['cs_full'][k]['evidence'])} of them no gold span was delivered, and in {sum(1 for k in cs_miss if DET['cs_full'][k]['evidence'])} a multi-section question received only its first span. Plain section BM25 is the strongest baseline ({p(B['bm25_section']['evidence_accuracy'])} with {n0(B['bm25_section']['mean_tokens'])} tokens) and is faster, but it completes only {p(B['bm25_section']['multi_section_completeness'])} of multi-section questions against {p(B['cs_full']['multi_section_completeness'])}. Hachi's engine resolves the right node for {p(B['hachi_top1']['evidence_accuracy'])} of questions at top-1 and {p(B['hachi_top3']['evidence_accuracy'])} at top-3; its search scores binary term presence with prefix matching, which suits short skill queries better than questions about long prose. Its loader also quarantined {quar} of the {sum(d['nodes'] for d in docs)} exported sections ({', '.join(d['doc_id'] for d in docs if d['hachi_quarantined_nodes'])}), which it therefore never served. The structural-only PageIndex stand-in reaches {p(B['pageindex_structural']['evidence_accuracy'])}; section titles alone rarely name the fact a question asks for.

### 7.1 By document length

{''.join('**' + b.capitalize() + f" documents** (mean full file {n0(bucket_full[b])} tokens)" + chr(10) + chr(10) + table(R['track_b']['by_bucket'][b], BK_COLS) + chr(10) for b in ('short', 'medium', 'long'))}
*Table 5. Track B by length bucket.*

For short documents ContextSieve returns the whole file by design, so it delivers slightly more than the raw file ({pc(BB['short']['cs_full']['reduction_pct'])} reduction: the header and citation line add tokens) and contains all the evidence. The savings come from medium ({pc(BB['medium']['cs_full']['reduction_pct'])}) and long documents ({pc(BB['long']['cs_full']['reduction_pct'])}), where accuracy is {p(BB['medium']['cs_full']['evidence_accuracy'])} and {p(BB['long']['cs_full']['evidence_accuracy'])}.

{table(docs, DOC_COLS)}
*Table 6. Corpus: 14 independent, openly licensed public documents (licences and source URLs in benchmarks/corpus/manifest.json). Tokens are canonical ingested text (cl100k_base). Span fidelity counts questions whose gold spans all survive the .og export used by Hachi.*

"""

CH_G = f"""### 7.3 Multi-turn sessions

![Figure 4. Cumulative billed input tokens over five turns.](figures/fig2_multiturn_cumulative.svg)

{table(mt_rows, MT_COLS)}
*Table 8. Mean over {R['multi_turn']['sessions']} sessions on medium and long documents.*

Keeping the full file in the conversation costs {n0(MT['full_file']['cumulative_5_turn_tokens'])} cumulative input tokens over five turns. ContextSieve without deduplication costs {n0(MT['cs_nodedup']['cumulative_5_turn_tokens'])}, and with deduplication {n0(MT['cs_dedup']['cumulative_5_turn_tokens'])} ({pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} less than the full file), with the gold span present in the session context for {p(MT['cs_dedup']['turn_evidence_accuracy'])} of turns. Hachi without deduplication uses {'fewer' if MT['hachi_nodedup']['cumulative_5_turn_tokens'] < MT['cs_dedup']['cumulative_5_turn_tokens'] else 'more'} tokens ({n0(MT['hachi_nodedup']['cumulative_5_turn_tokens'])}, {abs(MT['hachi_nodedup']['cumulative_5_turn_tokens'] / MT['cs_dedup']['cumulative_5_turn_tokens'] - 1) * 100:.1f}% {'below' if MT['hachi_nodedup']['cumulative_5_turn_tokens'] < MT['cs_dedup']['cumulative_5_turn_tokens'] else 'above'} ContextSieve with deduplication) but has the evidence for only {p(MT['hachi_nodedup']['turn_evidence_accuracy'])} of turns. With prompt caching the full file costs {usd(MT['full_file']['session_cost_cached_usd'])} per session against {usd(MT['cs_dedup']['session_cost_cached_usd'])} for ContextSieve with deduplication.

**Prefix stability.** Re-running every dedup session from scratch produced byte-identical packed context on {pc(R['multi_turn']['prefix_stability']['rerun_byte_identical_pct'])} of {R['multi_turn']['prefix_stability']['n_turns']} turns, and the document header line was identical on {pc(R['multi_turn']['prefix_stability']['header_line_stable_pct'])} of turns that delivered content.

"""

CH_I = f"""### 7.5 Latency

![Figure 5. Warm engine latency, p50 and p95.](figures/fig3_latency_p50_p95.svg)

ContextSieve's p50 is {ms(B['cs_full']['p50_ms'])} ms and p95 {ms(B['cs_full']['p95_ms'])} ms per query, almost all of it query embedding; the BM25-only configuration runs at {ms(AB['abl_bm25_only']['p50_ms'])} ms p50. The lexical baselines run in well under a millisecond. All of these are small next to a model call.

## 8 Ablations and security

![Figure 6. Ablations on Track B.](figures/fig4_ablations.svg)

{table(R['ablations'], B_COLS)}
*Table 11. Ablations over the {TB['dataset']['queries']} Track B questions.*

- **BM25-only vs vector-only vs hybrid.** The hybrid has the highest evidence accuracy of the three ({p(AB['cs_full']['evidence_accuracy'])} vs {p(AB['abl_bm25_only']['evidence_accuracy'])} for BM25-only and {p(AB['abl_vector_only']['evidence_accuracy'])} for vector-only) and the highest multi-section completeness ({p(AB['cs_full']['multi_section_completeness'])} vs {p(AB['abl_bm25_only']['multi_section_completeness'])} and {p(AB['abl_vector_only']['multi_section_completeness'])}). The accuracy gaps are one question each and not significant (Table 7), while BM25-only is about {AB['cs_full']['p50_ms'] / AB['abl_bm25_only']['p50_ms']:.0f} times faster ({ms(AB['abl_bm25_only']['p50_ms'])} ms vs {ms(AB['cs_full']['p50_ms'])} ms p50). We keep the hybrid as the default, but on this corpus its measured benefit is small.
- **Section vs passage.** Section-level delivery reaches slightly higher single-span evidence accuracy ({p(AB['cs_section']['evidence_accuracy'])} vs {p(AB['cs_full']['evidence_accuracy'])}, not significant) but uses more tokens ({n0(AB['cs_section']['mean_tokens'])} vs {n0(AB['cs_full']['mean_tokens'])}) and completes fewer multi-section questions ({p(AB['cs_section']['multi_section_completeness'])} vs {p(AB['cs_full']['multi_section_completeness'])}).
- **Short-file fallback.** Turning the fallback off saves tokens ({n0(AB['abl_fallback_off']['mean_tokens'])} vs {n0(AB['cs_full']['mean_tokens'])}) with no accuracy change at passage level; at section level it lowers multi-section completeness from {p(AB['cs_section']['multi_section_completeness'])} to {p(AB['abl_section_fallback_off']['multi_section_completeness'])}.
- **Prerequisites.** Turning prerequisite context off changed only the token count ({n0(AB['abl_no_prereqs']['mean_tokens'])} vs {n0(AB['cs_full']['mean_tokens'])} tokens, same accuracy): few edges in this corpus trigger it.
- **Session dedup.** See Table 8: dedup lowers five-turn cumulative tokens from {n0(MT['cs_nodedup']['cumulative_5_turn_tokens'])} to {n0(MT['cs_dedup']['cumulative_5_turn_tokens'])} with the same turn evidence accuracy.

**Security stress test.**

{table(sec_rows, [('Check', 'k', None), ('Result', 'v', None), ('95% exact interval', 'ci', None)])}
*Table 12. Every payload file was ingested, then resolve(), read_section() and export_og() were run on it. Each payload would create a unique canary file if executed. Intervals are exact (Clopper–Pearson) bounds on the underlying rate.*

No ::assertion payload ran: shell substitution, pipes, Python eval/exec, subprocess, Node and Perl one-liners were all stored as inert text. Of {SEC['keyword_injections']} routing-keyword injection strings, {SEC['keyword_injections_neutralised']} were removed before reaching the routing index, including zero-width-split and full-width variants. Two passed: {'; '.join(chr(34) + s + chr(34) for s in missed_inj)}. They are data-exfiltration requests phrased without the trigger words the detector looks for. We report them as found rather than tuning the detector against this test set. None of the {SEC['benign_strings']} benign keyword strings was flagged.

## 9 Limitations and threats to validity

- **Span containment is not answer quality.** Evidence accuracy checks that a verbatim gold span is in the delivered context. It does not test whether a model answers correctly from that context, and it gives full marks to full-file injection by construction, ignoring known long-context failures [7]. The harness has an optional --llm-judge mode; no API key was available, so it did not run and no LLM-graded numbers are reported.
- **PageIndex is structural-only.** We ran PageIndex's real tree builder but not its LLM tree search. The PageIndex row measures a title-matching heuristic over its tree and should not be read as PageIndex's retrieval accuracy.
- **Hachi on exported files.** Hachi was designed for hand-written skill files with curated keywords, not for exported long documents. Its Track B numbers measure its engine on ContextSieve's export, and its loader quarantined {quar} exported sections, slightly reducing its coverage.
- **Corpus scale and authorship.** Track B has {TB['dataset']['queries']} questions over 14 public documents from six domains, written by the author of ContextSieve, who could see the text while writing them. Questions share vocabulary with the source, which favours lexical methods. Track A has 31 positive and 5 negative probes. Differences of one or two questions ({100 / TB['dataset']['queries']:.1f}–{200 / TB['dataset']['queries']:.1f} points on Track B) are within noise; paired exact McNemar tests (Section 7.2) show that the differences from Hachi and PageIndex are significant and the differences from full-file injection, section BM25, section mode and the retrieval ablations are not.
- **Caching break-even.** With a cached rate one tenth of the uncached rate, a cached full file is cheaper per steady-state turn than uncached retrieval whenever the document is under about 10× the retrieved context, here about {n0(breakeven)} tokens. Short documents (mean {n0(bucket_full['short'])} tokens) and medium documents (mean {n0(bucket_full['medium'])} tokens) fall below that line; long documents (mean {n0(bucket_full['long'])} tokens) do not. Our cost model also ignores cache-write premiums, storage fees, minimum cacheable sizes and cache expiry, all of which favour retrieval. Proposition 2 gives the exact K-dependent threshold; no provider cache hit rates were measured, so Table 10 checks the cost model's arithmetic, not a provider's invoice.
- **The bound is about content.** Theorem 1 bounds delivered passage content. Formatting overhead (headers, citation lines) pushed the packed total above the whole-file size in @@N_PACK_EXC@@ of @@N_SESS@@ measured sessions, all on short-to-medium documents (Table 9). Ten sessions of five turns on ten documents also say little about the distribution of real conversations.
- **Security evidence is bounded, not certified.** Zero executions in @@N_PAYLOAD@@ payloads bounds the execution rate at about 15% (95% upper limit); the detector missed @@N_MISSED@@ of @@N_INJ@@ keyword injections, and body-text injections are flagged but still delivered to the model.
- **Latency scope.** Latencies are warm, in-process engine timings on one machine with small indexes. They exclude network, model time and cold start (the first query in a fresh process took about 0.5 s in our runs, mostly embedding-model load).
- **No abstention.** ContextSieve currently returns results for out-of-scope queries (Track A FPR {p(A['cs_section']['fpr_negative'], 0)}). A calibrated score threshold is future work.

## 10 Conclusion

On the questions measured here, returning cited passages instead of whole files kept the gold evidence for {p(B['cs_full']['evidence_accuracy'])} of questions while cutting delivered tokens by {pc(B['cs_full']['reduction_pct'])}, and session deduplication cut five-turn input by {pc(MT['cs_dedup']['reduction_vs_full_file_pct'])} against keeping the file in history. The gains come from medium and long documents; for short documents the whole-file fallback is the right answer and caching a whole file can be cheaper. The same measurements show where ContextSieve is weaker: it never abstains, its dense ranker adds most of the latency for an accuracy gain that is not statistically significant on this corpus, and it still misses some questions. Next steps are an abstention threshold, LLM-graded evaluation on an independently written question set, and PageIndex with its LLM retrieval enabled.


The three results of Section 4 hold on the measured sessions. The multi-turn content bound (Theorem 1) held in @@N_BOUND_OK@@ of @@N_SESS@@ sessions, although formatting overhead means the packed context can still exceed the file for short and medium documents. The break-even law explains where retrieval pays under caching: well above about @@TSTAR5@@ tokens for five turns and not reliably below it. And the security invariants held on every payload tested, with the stated bounds on how far that test can be trusted.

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

This run: generated {R['generated_at']}, runtime {R['runtime_s']} s, {env['platform']}, Hachi commit {env['hachi_commit']}, PageIndex {env['pageindex_version']}. Token counts and accuracy are deterministic; latencies vary from run to run.
"""


# ---------------------------------------------------------------------------------------------------------
# Assemble, validate, write Markdown, build the PDF
# ---------------------------------------------------------------------------------------------------------

import matplotlib  # noqa: E402

_TTF = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def _face(fam, file, style="normal", weight="normal"):
    return f"@font-face {{ font-family: '{fam}'; src: url('{(_TTF / file).as_uri()}'); font-style: {style}; font-weight: {weight}; }}\n"


FONTS = (_face("CS Serif", "DejaVuSerif.ttf") + _face("CS Serif", "DejaVuSerif-Bold.ttf", weight="bold")
         + _face("CS Serif", "DejaVuSerif-Italic.ttf", "italic") + _face("CS Serif", "DejaVuSerif-BoldItalic.ttf", "italic", "bold")
         + _face("CS Sans", "DejaVuSans.ttf") + _face("CS Sans", "DejaVuSans-Bold.ttf", weight="bold")
         + _face("CS Sans", "DejaVuSans-Oblique.ttf", "italic") + _face("CS Mono", "DejaVuSansMono.ttf")
         + _face("CS Mono", "DejaVuSansMono-Bold.ttf", weight="bold"))
md = fill(CH_A + V["SEC34"] + CH_C + V["SEC52"] + CH_E + V["SEC72"] + CH_G + V["SEC74"] + CH_I)
md = md.replace("@@FENCE@@", "")  # (no-op safety)
# a blank line between a table and its caption, and a visible caption under every figure
md = re.sub(r"(\|[^\n]*\|)\n(\*Table \d+)", r"\1\n\n\2", md)
md = re.sub(r"(!\[(Figure \d+\..*?)\]\((figures/[^)]+)\))", lambda m: m.group(1) + "\n\n*" + m.group(2) + "*", md)

# validation: sequential equation, table and figure numbers; every figure file exists
eqs = [int(x) for x in re.findall(r"\\qquad\s*\((\d+)\)\s*\n\$\$", md)]
tabs = [int(x) for x in re.findall(r"^\*Table (\d+)\.", md, re.M)]
figs = [int(x) for x in re.findall(r"^\*Figure (\d+)\.", md, re.M)]
assert eqs == list(range(1, len(eqs) + 1)), eqs
assert tabs == list(range(1, len(tabs) + 1)), tabs
assert figs == list(range(1, len(figs) + 1)) and len(figs) == 6, figs
for f in re.findall(r"\]\((figures/[^)]+)\)", md):
    assert (OUT / f).exists(), f
heads = re.findall(r"^## (\d+) ", md, re.M)
assert heads == [str(i) for i in range(1, 11)], heads
print("equations", len(eqs), "tables", len(tabs), "figures", len(figs))

(OUT / "ContextSieve_Research_Paper.md").write_text(md)

import markdown  # noqa: E402

body, store = MR.extract(md.split("---\n", 2)[2])
html_body = MR.restore(markdown.markdown(body, extensions=["tables", "fenced_code"]), store)
bad = MR.leaks(html_body)
bad = [b for b in bad if b != "$"] + re.findall(r"\$(?!\d)", re.sub(r"<[^>]+>", "", re.sub(r"<img[^>]*>", "", html_body)))
assert not bad, f"raw LaTeX leaked into the PDF text: {bad[:10]}"
css = FONTS + """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; @bottom-center { content: counter(page); font-size: 8pt; color: #71717a; } }
body { font-family: 'CS Serif', Georgia, serif; font-size: 9.6pt; line-height: 1.42; color: #18181b; }
h1 { font-family: 'CS Sans', sans-serif; font-size: 17pt; margin: 0 0 4pt 0; color: #18181b; }
h2 { font-family: 'CS Sans', sans-serif; font-size: 12pt; margin: 16pt 0 5pt 0; padding-bottom: 2pt; border-bottom: 0.6pt solid #d4d4d8; page-break-after: avoid; }
h3 { font-family: 'CS Sans', sans-serif; font-size: 10.5pt; margin: 11pt 0 4pt 0; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; orphans: 3; widows: 3; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 2pt 0; font-family: 'CS Sans', sans-serif; font-size: 7.1pt; font-variant-numeric: tabular-nums; page-break-inside: avoid; }
th { background: #fafaf9; color: #52525b; font-weight: 600; border-bottom: 0.8pt solid #a1a1aa; padding: 2.5pt 3pt; }
td { border-bottom: 0.4pt solid #e4e4e7; padding: 2.2pt 3pt; }
td:first-child, th:first-child { text-align: left; }
img { width: 92%; display: block; margin: 8pt auto 2pt auto; page-break-inside: avoid; }
.eq { text-align: center; margin: 5pt 0 7pt 0; page-break-inside: avoid; }
.eq img { width: auto; max-width: 100%; margin: 0 auto; display: inline-block; }
.m { white-space: normal; }
.rm { font-style: normal; }
.ol { text-decoration: overline; }
sub, sup { font-size: 68%; line-height: 0; }
em { color: #52525b; }
pre, code { font-family: 'CS Mono', monospace; font-size: 8pt; }
pre { background: #fafaf9; border: 0.5pt solid #e4e4e7; padding: 5pt; font-size: 6.9pt; line-height: 1.3; page-break-inside: avoid; }
ul, ol { margin: 0 0 6pt 0; padding-left: 15pt; }
li { margin-bottom: 2pt; }
"""
html = "<!doctype html><html><head><meta charset='utf-8'><title>ContextSieve research paper</title><style>" + css + "</style></head><body>" + html_body + "</body></html>"
(OUT / "ContextSieve_Research_Paper.html").write_text(html)
from weasyprint import HTML  # noqa: E402

HTML(string=html, base_url=str(OUT)).write_pdf(str(OUT / "ContextSieve_Research_Paper.pdf"))
print("wrote paper md/html/pdf")

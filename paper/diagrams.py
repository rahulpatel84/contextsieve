"""Bespoke architecture and design diagrams (fig0, fig5) built from paper/svgkit.py.

Numbers shown in the diagrams are read from benchmarks/results/latest.json and benchmarks/results/bound_check.json;
nothing is typed by hand. Passage ids in fig5 are schematic and labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path

from svgkit import (BG, CARD, CHIP, CHIP_LINE, FAINT, INK, LINE, MUTED, NULL, SLATE, SLATE_MID, SLATE_SOFT, Canvas, text_width, wrap)

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "benchmarks" / "results" / "latest.json").read_text())
BC = json.loads((ROOT / "benchmarks" / "results" / "bound_check.json").read_text())


def n0(x: float) -> str:
    return f"{int(x + 0.5):,}"


# ------------------------------------------------------------------------------ shared card layout

def card(c, x, y, w, badge, title, items, h=None, stroke=LINE, sw=1.2):
    """Titled card of (label, description) chips. Returns the card height; h forces a taller card."""
    pad, gap = 16, 8
    title_lines = wrap(title, 14, w - 2 * pad - 34, bold=True)
    need = pad + max(24, len(title_lines) * 18) + 12
    laid = []
    for label, desc in items:
        ll = wrap(label, 12, w - 2 * pad - 20, bold=True)
        dl = wrap(desc, 11, w - 2 * pad - 20) if desc else []
        ch = 9 + len(ll) * 15 + (4 if dl else 0) + len(dl) * 14.5 + 8
        laid.append((ll, dl, ch))
        need += ch + gap
    need += pad - gap
    if h is None:
        return need
    d = c if c is not None else NULL
    d.rect(x, y, w, h, CARD, stroke, 12, sw)
    d.circle(x + pad + 12, y + pad + 12, 12, SLATE)
    d.text(x + pad + 12, y + pad + 17, str(badge), 13, "#ffffff", True, "middle")
    d.lines(x + pad + 34, y + pad + 17, title_lines, 14, INK, True, 18)
    yy = y + pad + max(24, len(title_lines) * 18) + 4
    d.line(x + pad, yy, x + w - pad, yy, LINE, 1)
    yy += 8
    for ll, dl, ch in laid:
        d.rect(x + pad, yy, w - 2 * pad, ch, CHIP, CHIP_LINE, 8, 1)
        ty = yy + 9 + 11
        d.lines(x + pad + 10, ty, ll, 12, INK, True, 15)
        ty += (len(ll) - 1) * 15 + 4 + 11
        if dl:
            d.lines(x + pad + 10, ty, dl, 11, MUTED, False, 14.5)
        yy += ch + gap
    return h


# ------------------------------------------------------------------------------ fig0: architecture

def _build_fig0(H: int):
    W = 1000
    A = R["track_b"]["methods"]
    cs = next(m for m in A if m["method"] == "cs_full")
    sec = R["security"]
    c = Canvas(W, H, "ContextSieve architecture and security pipeline",
               "Multi-format inputs pass a security gate and a dual indexer, then a six-step retrieval engine, and are served through a REST API, an MCP server and a dashboard.")
    c.text(28, 42, "ContextSieve: end-to-end architecture and security pipeline", 20, INK, True)
    for i, ln in enumerate(wrap("Untrusted documents in, cited context out. Parse, gate and index once on upload; rank, bound, deduplicate and pack on every query.", 12, 944)):
        c.text(28, 64 + i * 16, ln, 12, MUTED)

    # Row A: inputs -> security gate -> dual indexer
    xa = [(28, 262), (340, 320), (710, 262)]
    A1 = [("PDF", "text layer and outline; damaged pages re-extracted with pypdfium2"),
          ("DOCX", "paragraph styles become the heading tree"),
          ("Markdown and HTML", "HTML: hidden elements, comments and scripts removed"),
          (".og", "typed nodes, requires edges, routing index")]
    A2 = [("Inert assertions", ".og ::assertion blocks are stored as records (executed: false). The code base has no eval, exec or subprocess, enforced by a test."),
          ("Keyword sanitizer", "length and count caps; control and zero-width characters removed; injection patterns dropped and logged"),
          ("Body text policy", "text matching injection patterns is flagged, never silently altered")]
    A3 = [("Section and passage graph", "heading tree E_{struct}, requires edges E_{req}, passages of about 120 tokens (max 240), each with a citation"),
          ("BM25 index", "in-memory Okapi (k1 = 1.2, b = 0.75) over stemmed terms persisted in SQLite"),
          ("Vector index", "BAAI/bge-small-en-v1.5 via ONNX (fastembed), 384-d, L2-normalised")]
    titles = [(1, "Multi-format inputs"), (2, "Security gate"), (3, "Dual indexer")]
    hs = [card(None, x, 0, w, b, t, it) for (x, w), (b, t), it in zip(xa, titles, [A1, A2, A3])]
    hA = max(hs)
    yA = 88
    for (x, w), (b, t), it in zip(xa, titles, [A1, A2, A3]):
        card(c, x, yA, w, b, t, it, h=hA, stroke=SLATE if b == 2 else LINE, sw=2.2 if b == 2 else 1.2)
    ym = yA + hA / 2
    for xs, xe, lab in [(290, 338, "bytes"), (660, 708, "units")]:
        c.arrow([(xs, ym), (xe, ym)])
        c.text((xs + xe) / 2, ym - 9, lab, 10.5, FAINT, False, "middle")

    # Row B: engine + surfaces
    yB = yA + hA + 76
    ex, ew = 28, 640
    inner = ew - 32
    cw = (inner - 2 * 24) / 3
    steps = [("Hybrid RRF ranking", "BM25 and cosine ranks fused: R(q,u), heading boost 0.5, k = 60"),
             ("Adaptive cut-off", "top 6 passages with R ≥ 0.5 of the best score"),
             ("Prerequisite closure", "follow E_{req} edges to depth 1, up to 400 tokens per prerequisite section"),
             ("Whole-file fallback", "if τ(D) ≤ 1200 or τ(C)/τ(D) ≥ 0.70, return the whole file"),
             ("Session dedup", "Δ_t = C_t ∖ S_{t-1}: skip units already delivered in this session"),
             ("Canonical cache packer", "documents by id, units in document order, immutable header")]
    chip = []
    for label, desc in steps:
        ll = wrap(label, 12, cw - 40, True)
        dl = wrap(desc, 11, cw - 20)
        chip.append((ll, dl, 9 + len(ll) * 15 + 4 + len(dl) * 14.5 + 8))
    r1 = max(ch[2] for ch in chip[:3])
    r2 = max(ch[2] for ch in chip[3:])
    out_ll = wrap("Output", 12, inner - 20, True)
    out_dl = wrap("packed context with a citation per unit (document, heading path, page and line range) and telemetry: tokens delivered, reduction, latency, dedup savings", 11, inner - 20)
    out_h = 9 + 15 + 4 + len(out_dl) * 14.5 + 8
    top = 16 + 24 + 12 + 4
    hB = top + r1 + 22 + r2 + 12 + out_h + 16
    sx, sw_ = 764, 208
    S = [("REST API", "/api/resolve, /api/search, sessions, metrics"),
         ("MCP server", "search, resolve, read_section, list_documents"),
         ("Zinc / stone dashboard", "upload, inspect sections, test queries, view token and latency telemetry")]
    hS = card(None, sx, 0, sw_, 5, "Surfaces", S)
    hB = max(hB, hS)
    # elbow from the indexer into the engine
    yE = yA + hA
    c.arrow([(841, yE), (841, yE + 40), (348, yE + 40), (348, yB - 1)])
    c.text(595, yE + 32, "indexes built once on upload", 11, FAINT, False, "middle")
    # engine card
    c.rect(ex, yB, ew, hB, CARD, LINE, 12, 1.2)
    c.circle(ex + 28, yB + 28, 12, SLATE)
    c.text(ex + 28, yB + 33, "4", 13, "#ffffff", True, "middle")
    c.text(ex + 50, yB + 33, "Retrieval engine: resolve(q, session)", 14, INK, True)
    c.line(ex + 16, yB + 48, ex + ew - 16, yB + 48, LINE, 1)
    xs_ = [ex + 16 + i * (cw + 24) for i in range(3)]
    y1, y2 = yB + 56, yB + 56 + r1 + 22
    for i, (ll, dl, ch) in enumerate(chip):
        x = xs_[i % 3]
        y = y1 if i < 3 else y2
        hh = r1 if i < 3 else r2
        c.rect(x, y, cw, hh, CHIP, CHIP_LINE, 8, 1)
        c.circle(x + 14, y + 15, 9, SLATE_SOFT)
        c.text(x + 14, y + 19, str(i + 1), 11, SLATE, True, "middle")
        c.lines(x + 30, y + 20, wrap(steps[i][0], 12, cw - 40, True), 12, INK, True, 15)
        nl = len(wrap(steps[i][0], 12, cw - 40, True))
        c.lines(x + 10, y + 20 + nl * 15 + 4, wrap(steps[i][1], 11, cw - 20), 11, MUTED, False, 14.5)
    for i in (0, 1, 3, 4):
        yy = (y1 if i < 3 else y2) + (r1 if i < 3 else r2) / 2
        c.arrow([(xs_[i % 3] + cw + 2, yy), (xs_[i % 3] + cw + 22, yy)], SLATE, 1.6, 6)
    mid = y1 + r1 + 11
    c.arrow([(xs_[2] + cw / 2, y1 + r1), (xs_[2] + cw / 2, mid), (xs_[0] + cw / 2, mid), (xs_[0] + cw / 2, y2 - 1)], SLATE, 1.6, 6)
    yo = yB + hB - 16 - out_h
    c.rect(ex + 16, yo, inner, out_h, SLATE_SOFT, SLATE_MID, 8, 1)
    c.lines(ex + 26, yo + 20, out_ll, 12, INK, True, 15)
    c.lines(ex + 26, yo + 20 + 4 + 15, out_dl, 11, MUTED, False, 14.5)
    # surfaces card
    card(c, sx, yB, sw_, 5, "Surfaces", S, h=hB)
    for dy, lab, direction in [(46, ("query q,", "session id"), -1), (108, ("cited context", "+ telemetry"), 1)]:
        c.text((ex + ew + sx) / 2, yB + dy, lab[0], 10.5, FAINT, False, "middle")
        c.text((ex + ew + sx) / 2, yB + dy + 12, lab[1], 10.5, FAINT, False, "middle")
        if direction < 0:
            c.arrow([(sx - 2, yB + dy + 22), (ex + ew + 2, yB + dy + 22)])
        else:
            c.arrow([(ex + ew + 2, yB + dy + 22), (sx - 2, yB + dy + 22)])

    # footer: measured facts
    yF = yB + hB + 22
    cols = [("Latency", f"warm engine p50 {cs['p50_ms']:.2f} ms, p95 {cs['p95_ms']:.2f} ms per query (Track B, {cs['n']} questions)"),
            ("Accuracy and tokens", f"gold evidence delivered for {100 * cs['evidence_accuracy']:.1f}% of questions with {cs['reduction_pct']:.1f}% fewer tokens than full-file injection"),
            ("Security", f"{sec['assertions_marked_executed']} / {sec['assertion_payloads']} assertion payloads executed; {sec['keyword_injections_neutralised']} / {sec['keyword_injections']} keyword injections neutralised; {sec['benign_false_positives']} / {sec['benign_strings']} benign strings flagged")]
    fw = (944 - 2 * 16 - 2 * 16) / 3
    fl = [wrap(t, 11, fw) for _, t in cols]
    hF = 24 + 22 + 15 + max(len(x) for x in fl) * 14.5 + 12
    c.rect(28, yF, 944, hF, CARD, LINE, 12, 1.2)
    c.text(44, yF + 24, "Measured on the benchmark corpus (benchmarks/results/latest.json)", 12, INK, True)
    for i, ((h, _), lines) in enumerate(zip(cols, fl)):
        x = 44 + i * (fw + 16)
        c.text(x, yF + 46, h, 11, SLATE, True)
        c.lines(x, yF + 61, lines, 11, MUTED, False, 14.5)
    return c, yF + hF + 8


def fig0() -> str:
    c, y_end = _build_fig0(3000)
    H = int(y_end + 20)
    c, _ = _build_fig0(H)
    return c.render()


# ------------------------------------------------------------------------------ fig5: multi-turn flow

def fig5() -> str:
    mt = {m["method"]: m for m in R["multi_turn"]["methods"]}
    cum = mt["cs_dedup"]["cumulative_tokens_by_turn"]
    occ = [cum[0]] + [cum[i] - cum[i - 1] for i in range(1, len(cum))]
    delta = [occ[0]] + [occ[i] - occ[i - 1] for i in range(1, len(occ))]
    ok_sessions = sum(1 for s in BC["sessions"] if s["dedup"]["content_total"] <= s["tau_passages"])
    n_sessions = len(BC["sessions"])
    prefix = R["multi_turn"]["prefix_stability"]
    W, H = 1000, 800
    c = Canvas(W, H, "Multi-turn session deduplication and prompt-cache prefix packing",
               "Three turns: each turn retrieves a set C_t, the ledger removes units already delivered, only the delta is appended to an append-only prompt history, so the cached prefix grows while total delivered content stays bounded by the document's passage tokens.")
    c.text(28, 42, "Multi-turn deduplication and prompt-cache prefix packing", 20, INK, True)
    for i, ln in enumerate(wrap("Each turn appends only Δ_t = C_t ∖ S_{t-1}. The prompt prefix is never rewritten, so it stays cacheable, and the delivered content is bounded by τ_P(D).", 12, 944)):
        c.text(28, 64 + i * 16, ln, 12, MUTED)
    c.text(28, 104, "Retrieved set C_t", 12, SLATE, True)
    c.text(318, 104, "Ledger and delta", 12, SLATE, True)
    c.text(588, 104, "Prompt history (widths to scale, mean of 10 sessions)", 12, SLATE, True)

    sets = [(["p3", "p7", "p8"], []), (["p7", "p8", "p12"], ["p7", "p8"]), (["p3", "p12", "p15"], ["p3", "p12"])]
    ledger = [("S_0 = ∅", "Δ_1 = {p3, p7, p8}", "skipped: none"),
              ("S_1 = {p3, p7, p8}", "Δ_2 = {p12}", "skipped: p7, p8"),
              ("S_2 = {p3, p7, p8, p12}", "Δ_3 = {p15}", "skipped: p3, p12")]
    caption = ["Query q_1 retrieves three passages; none were sent before.",
               "Query q_2 retrieves three passages; two were already sent.",
               "Query q_3 retrieves three passages; two were already sent."]
    k = 0.10  # px per token, same scale on every row
    hdr_w = 50
    for t in range(3):
        y = 116 + t * 164
        c.rect(20, y, 960, 150, CARD, LINE, 12, 1.2)
        c.text(36, y + 30, f"Turn {t + 1}", 15, INK, True)
        for i, pid in enumerate(sets[t][0]):
            x = 36 + i * 68
            skipped = pid in sets[t][1]
            c.rect(x, y + 44, 56, 28, CHIP if skipped else CARD, FAINT if skipped else SLATE, 8, 1.2 if skipped else 2, "4 3" if skipped else None)
            c.text(x + 28, y + 63, pid, 12, FAINT if skipped else INK, not skipped, "middle", strike=skipped)
        c.lines(36, y + 96, wrap(caption[t], 11, 232), 11, MUTED, False, 14.5)
        a, b_, d = ledger[t]
        c.text(318, y + 56, a, 12, MUTED)
        c.text(318, y + 82, b_, 12, SLATE, True)
        c.text(318, y + 106, d, 11, FAINT)
        c.arrow([(284, y + 60), (312, y + 60)], SLATE, 1.6, 6)
        c.arrow([(560, y + 60), (584, y + 60)], SLATE, 1.6, 6)
        # prompt bar
        bx, by = 596, y + 44
        c.rect(bx, by, hdr_w, 36, SLATE_MID, SLATE_MID, 6, 1)
        c.text(bx + hdr_w / 2, by + 23, "hdr", 11, INK, False, "middle")
        x = bx + hdr_w
        for i in range(t + 1):
            w = delta[i] * k
            new = i == t
            c.rect(x, by, w, 36, SLATE if new else SLATE_MID, SLATE if new else SLATE_MID, 6, 1)
            c.text(x + w / 2, by + 23, f"Δ_{i + 1}", 12, "#ffffff" if new else INK, new, "middle")
            x += w
        if t == 0:
            l1 = f"billed uncached: Δ_1 = {n0(delta[0])} tokens"
        else:
            l1 = f"cached prefix {n0(occ[t - 1])} tokens + new Δ_{t + 1} = {n0(delta[t])}"
        c.text(bx, y + 104, l1, 11, INK)
        c.text(bx, y + 122, "history is append-only: earlier turns are never rewritten", 11, MUTED)

    yl = 116 + 3 * 164 + 4
    lx = 36
    for fill, stroke, dash, label in [(SLATE_MID, SLATE_MID, None, "cached prefix (billed at the cached rate)"), (SLATE, SLATE, None, "new Δ_t (billed at the uncached rate)"),
                                      (CHIP, FAINT, "4 3", "retrieved but already delivered (skipped)")]:
        c.rect(lx, yl, 26, 16, fill, stroke, 4, 1.2, dash)
        w = c.text(lx + 36, yl + 13, label, 11, MUTED)
        lx += 36 + w + 28

    yi = yl + 34
    iw = (944 - 2 * 14) / 3
    inv = [("Canonical order", "Documents sorted by id, units in document order, immutable <document> header on every turn."),
           ("Append-only history", f"Turn t adds only Δ_t. Measured: re-running every session reproduced the packed context byte for byte on {prefix['rerun_byte_identical_pct']:.0f}% of {prefix['n_turns']} turns."),
           ("Bounded delivery", f"Σ_t τ(Δ_t) = τ(S_K) ≤ τ_P(D). Measured: {ok_sessions} of {n_sessions} sessions stayed within the bound (content tokens).")]
    laid = [(wrap(a, 12, iw - 24, True), wrap(b, 11, iw - 24)) for a, b in inv]
    hI = 10 + 15 + 6 + max(len(b) for _, b in laid) * 14.5 + 10
    for i, (ll, dl) in enumerate(laid):
        x = 28 + i * (iw + 14)
        c.rect(x, yi, iw, hI, CHIP, CHIP_LINE, 10, 1)
        c.lines(x + 12, yi + 22, ll, 12, INK, True, 15)
        c.lines(x + 12, yi + 22 + 6 + 14, dl, 11, MUTED, False, 14.5)
    yn = yi + hI + 24
    c.text(28, yn, "Passage ids are schematic. Token widths use the measured mean delta per turn (benchmarks/results/latest.json); bound check: benchmarks/results/bound_check.json.", 10.5, FAINT)
    c.h = int(yn + 18)
    return c.render()

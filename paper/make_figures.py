"""Render paper figures from benchmarks/results/latest.json (no numbers are typed in by hand)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "benchmarks" / "results" / "latest.json").read_text())
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#18181b"      # zinc-900
MUTED = "#71717a"    # zinc-500
GRID = "#e4e4e7"     # zinc-200
BG = "#fafaf9"      # stone-50 light background for PNG and SVG
PALETTE = ["#27272a", "#57534e", "#64748b", "#a8a29e", "#94a3b8", "#3f3f46", "#d6d3d1"]  # zinc/stone/slate
ACCENT = "#334155"   # slate-700 for ContextSieve

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#a1a1aa", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "legend.frameon": False,
    # Explicit light background so the charts stay legible in GitHub dark mode too.
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "svg.fonttype": "none",  # keep text as text: small, crisp, selectable SVGs
    "svg.hashsalt": "contextsieve",  # deterministic SVG ids
})


def save(fig, stem: str) -> None:
    """Write both the PNG (PDF build) and the SVG (GitHub Markdown) version of a figure."""
    fig.savefig(OUT / f"{stem}.png", facecolor=BG)
    fig.savefig(OUT / f"{stem}.svg", facecolor=BG, metadata={"Date": None})

SHORT = {"full_file": "Full file", "bm25_section": "BM25 top-3", "hachi_top1": "Hachi top-1", "hachi_top3": "Hachi top-3",
         "pageindex_structural": "PageIndex (struct.)", "cs_full": "ContextSieve", "cs_section": "ContextSieve (section)"}


def color(method: str, i: int) -> str:
    return ACCENT if method.startswith("cs_") else PALETTE[i % len(PALETTE)]


def fig1():
    ms = DATA["track_b"]["methods"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    for i, m in enumerate(ms):
        ax.scatter(m["mean_tokens"], 100 * m["evidence_accuracy"], s=46, color=color(m["method"], i), zorder=3,
                   marker="D" if m["method"].startswith("cs_") else "o")
        off = {"cs_full": (-64, 4), "cs_section": (7, 1), "hachi_top1": (7, 3), "pageindex_structural": (-10, -13), "bm25_section": (7, -9),
               "full_file": (-22, -13)}.get(m["method"], (7, -3))
        ax.annotate(SHORT[m["method"]], (m["mean_tokens"], 100 * m["evidence_accuracy"]), textcoords="offset points",
                    xytext=off, fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("Mean tokens delivered per query (log scale, tiktoken cl100k_base)")
    ax.set_ylabel("Evidence-span accuracy (%)")
    ax.set_title("Track B: accuracy vs. tokens delivered (" + str(DATA["track_b"]["dataset"]["queries"]) + " queries)")
    ax.set_ylim(40, 104)
    save(fig, "fig1_accuracy_vs_tokens")
    plt.close(fig)


def fig2():
    mt = DATA["multi_turn"]["methods"]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    styles = {"full_file": ("-", PALETTE[1]), "cs_nodedup": ("--", PALETTE[2]), "cs_dedup": ("-", ACCENT), "hachi_nodedup": (":", PALETTE[3])}
    for m in mt:
        ls, c = styles.get(m["method"], ("-", MUTED))
        ax.plot(range(1, 6), m["cumulative_tokens_by_turn"], ls, color=c, marker="o", ms=3.5, lw=1.6, label=m["label"])
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Turn")
    ax.set_ylabel("Cumulative billed input tokens")
    ax.set_title("Multi-turn sessions (" + str(DATA["multi_turn"]["sessions"]) + " sessions x 5 turns, mean)")
    ax.legend(fontsize=7.5, loc="upper left")
    save(fig, "fig2_multiturn_cumulative")
    plt.close(fig)


def fig3():
    ms = [m for m in DATA["track_b"]["methods"] if m["method"] != "full_file"]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    x = range(len(ms))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [m["p50_ms"] for m in ms], w, color="#52525b", label="p50")
    ax.bar([i + w / 2 for i in x], [m["p95_ms"] for m in ms], w, color="#a8a29e", label="p95")
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels([SHORT[m["method"]] for m in ms], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Warm in-process latency (ms, log scale)")
    ax.set_title("Track B retrieval latency (engine only, no LLM)")
    ax.legend(fontsize=8)
    save(fig, "fig3_latency_p50_p95")
    plt.close(fig)


def fig4():
    ab = DATA["ablations"]
    names = {"cs_full": "Hybrid RRF\n(full config)", "abl_bm25_only": "BM25-only", "abl_vector_only": "Vector-only",
             "cs_section": "Section-level", "abl_fallback_off": "Fallback off\n(passage)",
             "abl_section_fallback_off": "Fallback off\n(section)", "abl_no_prereqs": "Prereqs off"}
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    x = range(len(ab))
    w = 0.38
    ax.bar([i - w / 2 for i in x], [100 * m["evidence_accuracy"] for m in ab], w, color="#3f3f46", label="Evidence accuracy")
    ax.bar([i + w / 2 for i in x], [100 * (m["multi_section_completeness"] or 0) for m in ab], w, color="#94a3b8",
           label="Multi-section completeness")
    for i, m in enumerate(ab):
        ax.text(i, 2, str(int(round(m["mean_tokens"]))) + " tok", ha="center", fontsize=6.5, color="white")
    ax.set_xticks(list(x))
    ax.set_xticklabels([names[m["method"]] for m in ab], fontsize=7.5)
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title("Ablations on Track B (mean tokens shown at bar base)")
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    save(fig, "fig4_ablations")
    plt.close(fig)


def design_diagrams():
    """fig0 (architecture and security pipeline) and fig5 (multi-turn dedup and cache packing) as bespoke SVG."""
    import xml.dom.minidom

    from diagrams import fig0, fig5

    for name, build in (("fig0_architecture_design", fig0), ("fig5_multiturn_cache_flow", fig5)):
        svg = build()
        xml.dom.minidom.parseString(svg.encode("utf-8"))  # well-formedness check
        (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    design_diagrams(); fig1(); fig2(); fig3(); fig4()
    print("figures:", sorted(p.name for p in OUT.iterdir() if p.suffix in {".png", ".svg"}))

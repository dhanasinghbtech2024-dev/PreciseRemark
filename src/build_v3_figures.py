"""
build_v3_figures.py -- Generates publication-quality vector PDF + PNG figures
for the final v3 + 2-model paper (both Overleaf LaTeX IEEEtran and DOCX).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIRS = [ROOT / "results" / "figures_v3", ROOT / "paper_latex" / "figures"]
for d in OUT_DIRS:
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.6,
})

T = lambda x: str(x) == "True"


def save_both(fig, stem: str):
    for d in OUT_DIRS:
        fig.savefig(d / f"{stem}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_data():
    v2_all = list(csv.DictReader(open(ROOT / "results" / "results_hard46_v2.csv")))
    v3c = list(csv.DictReader(open(ROOT / "results" / "results_hard46_v3_comp.csv")))
    m31 = [
        r for r in csv.DictReader(open(ROOT / "results" / "results_hard46_31lite_v3.csv"))
        if r.get("model_used") == "gemini-3.1-flash-lite"
    ]
    manifest = {e["name"]: e for e in json.loads((ROOT / "data" / "loops_hard46_v3.json").read_text())}
    return v2_all, v3c, m31, manifest


def rate(rows, metric="pure"):
    n = len(rows)
    if not n:
        return 0.0
    if metric == "pure":
        return 100.0 * sum(T(r["pure_source_ok"]) for r in rows) / n
    if metric == "sem":
        return 100.0 * sum(T(r["compiled"]) and r["semantically_equivalent"] == "False" for r in rows) / n
    return 100.0 * sum(
        T(r["compiled"]) and T(r["vectorized"]) and r["semantically_equivalent"] == "True"
        for r in rows
    ) / n


def fig_main_two_models(v2_all, v3c, m31):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True)

    # Panel A: gemini-3.5-flash-lite (T = 0.2, 0.8, 1.2; n = 414 each)
    p1_labels = ["No\nRemarks", "Vague\n(Clang)", "Pass v2\n(93.5%)", "Pass v3\n(100%)"]
    p1_groups = [
        [r for r in v2_all if r["condition"] == "no_remarks"],
        [r for r in v2_all if r["condition"] == "vague_remarks"],
        [r for r in v2_all if r["condition"] == "compiler_remarks"],
        v3c,
    ]
    x1 = np.arange(len(p1_labels))
    w = 0.36
    co1 = [rate(g, "coarse") for g in p1_groups]
    pu1 = [rate(g, "pure") for g in p1_groups]
    ax = axes[0]
    b1 = ax.bar(x1 - w / 2, co1, w, color="#93B4D8", edgecolor="#1F2937", linewidth=0.6, label="COARSE (allows pragma/restrict)")
    b2 = ax.bar(x1 + w / 2, pu1, w, color="#1F6F43", edgecolor="#1F2937", linewidth=0.6, label="PURE_SOURCE (no pragma/restrict)")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax.set_xticks(x1)
    ax.set_xticklabels(p1_labels)
    ax.set_ylim(0, 62)
    ax.set_ylabel("Verified vectorization rate (%)")
    ax.set_title("(a) gemini-3.5-flash-lite (n=414/cond.)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

    # Panel B: unseen gemini-3.1-flash-lite (T = 0.2, 0.8; n = 260-267 each)
    p2_labels = ["No\nRemarks", "Vague\n(Clang)", "Pass v3\n(100%)"]
    p2_groups = [
        [r for r in m31 if r["condition"] == "no_remarks"],
        [r for r in m31 if r["condition"] == "vague_remarks"],
        [r for r in m31 if r["condition"] == "compiler_remarks"],
    ]
    x2 = np.arange(len(p2_labels))
    co2 = [rate(g, "coarse") for g in p2_groups]
    pu2 = [rate(g, "pure") for g in p2_groups]
    ax2 = axes[1]
    b3 = ax2.bar(x2 - w / 2, co2, w, color="#93B4D8", edgecolor="#1F2937", linewidth=0.6)
    b4 = ax2.bar(x2 + w / 2, pu2, w, color="#1F6F43", edgecolor="#1F2937", linewidth=0.6)
    for bars in (b3, b4):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p2_labels)
    ax2.set_title("(b) gemini-3.1-flash-lite [unseen] (n=276/cond.)")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax2.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.06))
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_both(fig, "fig_main_two_models")


def fig_pass_evolution():
    fig, ax1 = plt.subplots(figsize=(4.1, 2.55))
    stages = ["Extracted\nTSVC", "Unvec.\n-O3", "Live\nClean", "Pass v1\ncov.", "Pass v2\ncov.", "Pass v3\ncov."]
    counts = [78, 57, 46, 20, 43, 46]
    colors = ["#94A3B8", "#D98C55", "#3B74B8", "#64748B", "#2E7D32", "#1B5E20"]
    bars = ax1.bar(range(len(stages)), counts, color=colors, edgecolor="#1F2937", linewidth=0.6)
    for i, (b, v) in enumerate(zip(bars, counts)):
        lbl = f"{v}"
        if i == 3:
            lbl = "20\n(43.5%)"
        elif i == 4:
            lbl = "43\n(93.5%)"
        elif i == 5:
            lbl = "46\n(100%)"
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax1.set_xticks(range(len(stages)))
    ax1.set_xticklabels(stages, fontsize=6.6)
    ax1.set_ylim(0, 92)
    ax1.set_ylabel("TSVC Loops")
    ax1.set_title("Benchmark Hygiene & Pass Coverage (v1 → v3)", fontsize=8.8)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax1.set_axisbelow(True)
    plt.tight_layout()
    save_both(fig, "fig_pass_evolution")


def fig_blocker_deltas(v2_all, v3c, m31, manifest):
    kinds_order = [
        "cost-model-stride",
        "distributable-raw",
        "cost-model-branch",
        "fp-reorder",
        "write-after-read",
        "live-out-scalar",
        "read-after-write",
        "early-exit",
        "unknown-direction",
        "array-bounds",
    ]
    pretty = {
        "cost-model-stride": "stride (L=1)",
        "distributable-raw": "distrib-RAW (L=1)",
        "cost-model-branch": "branch/cost (L=13)",
        "fp-reorder": "fp-reorder (L=2)",
        "write-after-read": "WAR (L=6)",
        "live-out-scalar": "live-out (L=8)",
        "read-after-write": "RAW (L=9)",
        "early-exit": "early-exit (L=1)",
        "unknown-direction": "unknown-dir (L=4)",
        "array-bounds": "array-bounds (L=1)",
    }

    def deltas(no_rows, c3_rows):
        out = []
        for k in kinds_order:
            nr = [r for r in no_rows if manifest[r["loop"]]["dependence_kind"] == k]
            cr = [r for r in c3_rows if manifest[r["loop"]]["dependence_kind"] == k]
            out.append(rate(cr, "pure") - rate(nr, "pure"))
        return out

    d35 = deltas([r for r in v2_all if r["condition"] == "no_remarks"], v3c)
    d31 = deltas([r for r in m31 if r["condition"] == "no_remarks"], [r for r in m31 if r["condition"] == "compiler_remarks"])

    y = np.arange(len(kinds_order))
    h = 0.37
    fig, ax = plt.subplots(figsize=(3.65, 3.55))
    b1 = ax.barh(y + h / 2, d35, h, color="#2C6FB0", edgecolor="#1F2937", linewidth=0.5, label="gemini-3.5-flash-lite")
    b2 = ax.barh(y - h / 2, d31, h, color="#D97706", edgecolor="#1F2937", linewidth=0.5, label="gemini-3.1-flash-lite (unseen)")
    ax.axvline(0, color="#111827", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([pretty[k] for k in kinds_order], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(-18, 118)
    ax.set_xlabel("Δ PURE_SOURCE vs. no_remarks (pp)")
    ax.set_title("Blocker-Level Gain of PreciseRemarks v3", fontsize=8.8)
    ax.legend(fontsize=6.8, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    for bars in (b1, b2):
        for b in bars:
            val = b.get_width()
            if abs(val) >= 0.5:
                ax.text(val + (1.8 if val >= 0 else -1.8), b.get_y() + b.get_height() / 2,
                        f"{val:+.0f}", va="center", ha="left" if val >= 0 else "right", fontsize=5.8)
    plt.tight_layout()
    save_both(fig, "fig_blocker_deltas_v3")


def fig_layer1_vs_layer2_v3(v2_all, v3c):
    l1_loops = {r["loop"] for r in v2_all if r["condition"] == "precise_remarks"}
    groups = [
        ("No\nRemarks", [r for r in v2_all if r["condition"] == "no_remarks" and r["loop"] in l1_loops]),
        ("Vague\n(Clang)", [r for r in v2_all if r["condition"] == "vague_remarks" and r["loop"] in l1_loops]),
        ("Layer 1\n(Regex)", [r for r in v2_all if r["condition"] == "precise_remarks"]),
        ("Layer 2\n(LLVM v2)", [r for r in v2_all if r["condition"] == "compiler_remarks" and r["loop"] in l1_loops]),
        ("Layer 2\n(LLVM v3)", [r for r in v3c if r["loop"] in l1_loops]),
    ]
    labels = [g[0] for g in groups]
    pu = [rate(g[1], "pure") for g in groups]
    se = [rate(g[1], "sem") for g in groups]

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(3.6, 2.55))
    b1 = ax.bar(x - w / 2, pu, w, color="#1F6F43", edgecolor="#1F2937", linewidth=0.6, label="PURE_SOURCE (%) ↑")
    b2 = ax.bar(x + w / 2, se, w, color="#B91C1C", edgecolor="#1F2937", linewidth=0.6, label="SEM_ERR (%) ↓")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylim(0, 88)
    ax.set_ylabel("% of trials (n=117/cond.)")
    ax.set_title("Layer 1 vs. Layer 2 (13 Recurrence Loops)", fontsize=8.8)
    ax.legend(fontsize=6.8, loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    plt.tight_layout()
    save_both(fig, "fig_layer1_vs_layer2_v3")


def fig_heatmap_v3(v2_all, v3c, m31, manifest):
    loops = sorted(manifest.keys())
    cols = [
        ("3.5-lite\nNone", [r for r in v2_all if r["condition"] == "no_remarks"]),
        ("3.5-lite\nVague", [r for r in v2_all if r["condition"] == "vague_remarks"]),
        ("3.5-lite\nPass v2", [r for r in v2_all if r["condition"] == "compiler_remarks"]),
        ("3.5-lite\nPass v3", v3c),
        ("3.1-lite\nNone", [r for r in m31 if r["condition"] == "no_remarks"]),
        ("3.1-lite\nVague", [r for r in m31 if r["condition"] == "vague_remarks"]),
        ("3.1-lite\nPass v3", [r for r in m31 if r["condition"] == "compiler_remarks"]),
    ]
    grid = np.zeros((len(loops), len(cols)))
    for j, (_, rows) in enumerate(cols):
        by_l = defaultdict(list)
        for r in rows:
            by_l[r["loop"]].append(r)
        for i, lp in enumerate(loops):
            grid[i, j] = rate(by_l[lp], "pure") if by_l[lp] else np.nan

    fig, ax = plt.subplots(figsize=(4.0, 6.2))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c[0] for c in cols], fontsize=6.5)
    ax.set_yticks(range(len(loops)))
    ax.set_yticklabels(loops, fontsize=5.6)
    ax.axvline(3.5, color="black", linewidth=1.2)
    cbar = plt.colorbar(im, ax=ax, shrink=0.55, pad=0.03)
    cbar.set_label("PURE_SOURCE (%)", fontsize=7.5)
    cbar.ax.tick_params(labelsize=6.5)
    ax.set_title("Per-Loop PURE_SOURCE Heatmap (46 Hard TSVC Loops)", fontsize=8.8)
    plt.tight_layout()
    save_both(fig, "fig_heatmap_v3")


def main():
    v2_all, v3c, m31, manifest = load_data()
    fig_main_two_models(v2_all, v3c, m31)
    fig_pass_evolution()
    fig_blocker_deltas(v2_all, v3c, m31, manifest)
    fig_layer1_vs_layer2_v3(v2_all, v3c)
    fig_heatmap_v3(v2_all, v3c, m31, manifest)
    print("Generated 5 vector PDF + PNG figures in results/figures_v3/ and paper_latex/figures/.")


if __name__ == "__main__":
    main()

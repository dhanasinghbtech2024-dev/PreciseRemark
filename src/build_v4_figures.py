"""
build_v4_figures.py

Generates publication-grade vector PDF + 300-DPI PNG figures for the revised
IEEE paper (v4), saving into results/figures_v4/ and paper_latex/figures/.
"""

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "figures_v4"
LATEX_FIG = ROOT / "paper_latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
LATEX_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NATIVE14 = {"s124","s128","s253","s271","s273","s274","s276","s278","s279","s1279","s2711","s2712","s441","s443"}

def save_fig(fig, name: str):
    p_pdf = OUT / f"{name}.pdf"
    p_png = OUT / f"{name}.png"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=250, bbox_inches="tight")
    shutil.copy2(p_pdf, LATEX_FIG / f"{name}.pdf")
    shutil.copy2(p_png, LATEX_FIG / f"{name}.png")
    plt.close(fig)
    print("Saved", name)

def is_true(s):
    return s.astype(str).str.lower().isin(["true", "1"])

def fig_split_native14_hard32():
    v2 = pd.read_csv(ROOT / "results" / "results_hard46_v2.csv")
    v3 = pd.read_csv(ROOT / "results" / "results_hard46_v3_comp.csv")
    m31 = pd.read_csv(ROOT / "results" / "results_hard46_31lite_v3.csv")
    all46 = set(v3["loop"].unique())
    hard32 = all46 - NATIVE14

    def rate(df, loops):
        s = df[df["loop"].isin(loops)]
        return 100.0 * is_true(s["pure_source_ok"]).mean()

    groups = ["All 46", "Native-14\n(-march=native)", "Hard-32\n(still unvec.)"]
    lsets = [all46, NATIVE14, hard32]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    x = np.arange(len(groups))
    w = 0.25

    # Panel A: 3.5-lite
    d35 = [
        ("No Remarks", v2[v2["condition"] == "no_remarks"], "#7A869A"),
        ("Vague (Clang)", v2[v2["condition"] == "vague_remarks"], "#D95F02"),
        ("Pass v3", v3, "#1B7837"),
    ]
    for i, (lbl, df, col) in enumerate(d35):
        vals = [rate(df, ls) for ls in lsets]
        bars = axes[0].bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            axes[0].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)
    axes[0].set_title("gemini-3.5-flash-lite (T=0.2/0.8/1.2)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("PURE_SOURCE Success (%)")
    axes[0].set_ylim(0, 102)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: 3.1-lite
    d31 = [
        ("No Remarks", m31[m31["condition"] == "no_remarks"], "#7A869A"),
        ("Vague (Clang)", m31[m31["condition"] == "vague_remarks"], "#D95F02"),
        ("Pass v3", m31[m31["condition"] == "compiler_remarks"], "#1B7837"),
    ]
    for i, (lbl, df, col) in enumerate(d31):
        vals = [rate(df, ls) for ls in lsets]
        bars = axes[1].bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)
    axes[1].set_title("gemini-3.1-flash-lite (unseen, T=0.2/0.8)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(groups)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07), frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig_split_v4")


def fig_ablation():
    ab_p = ROOT / "results" / "results_ablation_v4.csv"
    if not ab_p.exists():
        return
    ab = pd.read_csv(ab_p)
    v2 = pd.read_csv(ROOT / "results" / "results_hard46_v2.csv")
    v3 = pd.read_csv(ROOT / "results" / "results_hard46_v3_comp.csv")
    dep4 = {"s3251", "s241", "s243", "s212"}

    conds = [
        ("Vague\n(Clang)", v2[(v2["condition"] == "vague_remarks") & (v2["temperature"].isin([0.2, 0.8]))], "#D95F02"),
        ("No\nRemarks", v2[(v2["condition"] == "no_remarks") & (v2["temperature"].isin([0.2, 0.8]))], "#7A869A"),
        ("Diag.\nOnly", ab[ab["condition"] == "compiler_diag_only"], "#4E79A7"),
        ("Generic\nMask Tip", ab[ab["condition"] == "generic_mask_tip"], "#E1A100"),
        ("Full\nPass v3", v3[v3["temperature"].isin([0.2, 0.8])], "#2CA02C"),
        ("Sug.\nOnly", ab[ab["condition"] == "compiler_sug_only"], "#0B5345"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, (title, lset) in zip(axes, [("Cost-Model Loops (L=14)", NATIVE14), ("Memory-Dependence Loops (L=4)", dep4)]):
        labels = [c[0] for c in conds]
        vals = [100.0 * is_true(c[1][c[1]["loop"].isin(lset)]["pure_source_ok"]).mean() for c in conds]
        cols = [c[2] for c in conds]
        bars = ax.bar(np.arange(len(conds)), vals, color=cols, edgecolor="white", linewidth=0.5, width=0.68)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels(labels, fontsize=7.0)
        ax.set_title(title)
        ax.set_ylim(0, 99)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    axes[0].set_ylabel("PURE_SOURCE Success (%)")
    fig.tight_layout()
    save_fig(fig, "fig_ablation_v4")


def fig_speedup():
    ss_p = ROOT / "results" / "strict_and_speedup_v3.csv"
    if not ss_p.exists():
        return
    ss = pd.read_csv(ss_p)
    sub = ss[ss["group"] == "3.5-lite_v3"].copy()
    sub["speedup_o3"] = pd.to_numeric(sub["speedup_o3"], errors="coerce")
    sub["speedup_nat"] = pd.to_numeric(sub["speedup_nat"], errors="coerce")
    sub = sub.dropna(subset=["speedup_o3"]).sort_values("speedup_o3", ascending=True)

    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    y = np.arange(len(sub))
    nan_ok = sub["nan_inf_ok"].astype(str).str.lower().eq("true").values
    colors_o3 = ["#1B7837" if ok else "#C0392B" for ok in nan_ok]
    ax.barh(y - 0.18, sub["speedup_o3"], height=0.36, color=colors_o3, label="-O3 (green=NaN/Inf OK, red=fail)")
    ax.barh(y + 0.18, sub["speedup_nat"], height=0.36, color="#3B6EA5", alpha=0.82, label="-O3 -march=native")
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9, label="1.0× (no speedup)")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["loop"].values, fontsize=7.0)
    ax.set_xlabel("Runtime Speedup over Original Loop (log scale, LEN=4096)")
    ax.set_title("Actual Speedup of Verified PURE_SOURCE Winners (gemini-3.5-flash-lite, Pass v3)")
    ax.grid(axis="x", alpha=0.25, linestyle="--", which="both")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    fig.tight_layout()
    save_fig(fig, "fig_speedup_v4")


def fig_extra_suite(csv_name: str, out_name: str, title: str):
    p = ROOT / "results" / csv_name
    if not p.exists():
        return
    df = pd.read_csv(p)
    if len(df) == 0:
        return
    conds = [("no_remarks", "No Remarks", "#7A869A"), ("vague_remarks", "Vague (Clang)", "#D95F02"), ("compiler_remarks", "PreciseRemarks", "#1B7837")]
    pure_vals, prag_vals, lbls, cols = [], [], [], []
    for k, lbl, col in conds:
        s = df[df["condition"] == k]
        if len(s) == 0:
            continue
        pure_vals.append(100.0 * is_true(s["pure_source_ok"]).mean())
        prag_vals.append(100.0 * is_true(s["used_pragma"]).mean())
        lbls.append(f"{lbl}\n(n={len(s)})")
        cols.append(col)
    if not lbls:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    x = np.arange(len(lbls))
    b1 = ax.bar(x - 0.17, pure_vals, width=0.34, color=cols, label="PURE_SOURCE (%)")
    b2 = ax.bar(x + 0.17, prag_vals, width=0.34, color="#BDBDBD", hatch="//", edgecolor="#555555", linewidth=0.5, label="#pragma rate (%)")
    for b, v in zip(b1, pure_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    for b, v in zip(b2, prag_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=7.1)
    ax.set_ylabel("Rate (%)")
    ax.set_title(title, fontsize=8.8)
    ax.set_ylim(0, max(max(pure_vals + prag_vals, default=20) + 12, 25))
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", fontsize=6.6, frameon=False)
    fig.tight_layout()
    save_fig(fig, out_name)


def main():
    fig_split_native14_hard32()
    fig_ablation()
    fig_speedup()
    fig_extra_suite("results_native43_v4.csv", "fig_native43_v4", "TSVC Native-Hard-43 (-O3 -march=native)")
    fig_extra_suite("results_heldout11_v4.csv", "fig_heldout11_v4", "Held-Out PolyBench/HPC-11 (-O3)")


if __name__ == "__main__":
    main()

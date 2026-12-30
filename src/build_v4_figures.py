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


def fig_qwen7b():
    p = ROOT / "results" / "results_qwen25_coder_7b.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    v3 = pd.read_csv(ROOT / "results" / "results_hard46_v3_comp.csv")
    hard46 = set(v3["loop"].unique())
    hard32 = hard46 - NATIVE14
    tsvc = df[df["suite"] == "loops_hard57"]
    rest11 = set(tsvc["loop"].unique()) - hard46
    held = df[df["suite"] == "loops_heldout_o3"]

    subsets = [
        ("All-57\nTSVC", tsvc),
        ("Hard-46\nTSVC", tsvc[tsvc["loop"].isin(hard46)]),
        ("Native-14\n(cost)", tsvc[tsvc["loop"].isin(NATIVE14)]),
        ("Hard-32\n(unvec.)", tsvc[tsvc["loop"].isin(hard32)]),
        ("Rest.-11", tsvc[tsvc["loop"].isin(rest11)]),
        ("Held-Out\nPoly/HPC", held),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.85), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # Panel A: PURE_SOURCE across all subsets
    x = np.arange(len(subsets))
    w = 0.26
    conds = [
        ("no_remarks", "No Remarks", "#7A869A"),
        ("vague_remarks", "Vague (Clang)", "#D95F02"),
        ("compiler_remarks", "PreciseRemarks v4", "#1B7837"),
    ]
    for i, (ck, lbl, col) in enumerate(conds):
        vals = [100.0 * is_true(sub[sub["condition"] == ck]["pure_source_ok"]).mean() for _, sub in subsets]
        bars = axes[0].bar(x + (i - 1) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.45)
        for b, v in zip(bars, vals):
            if v >= 0.05 or ck == "compiler_remarks":
                axes[0].text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold" if ck == "compiler_remarks" else "normal")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([s[0] for s in subsets], fontsize=6.9)
    axes[0].set_ylabel("PURE_SOURCE Success (%)")
    axes[0].set_title("(a) Qwen2.5-Coder-7B: PURE_SOURCE by Suite")
    axes[0].set_ylim(0, 60)
    axes[0].grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Strict safety breakdown for PreciseRemarks v4 vs No Remarks
    s_groups = [
        ("Hard-57", tsvc),
        ("Nat.-14", tsvc[tsvc["loop"].isin(NATIVE14)]),
        ("Hard-32", tsvc[tsvc["loop"].isin(hard32)]),
        ("Held-11", held),
    ]
    x2 = np.arange(len(s_groups))
    w2 = 0.22
    metrics = [
        ("PURE", lambda d: is_true(d["pure_source_ok"]), "#1B7837"),
        ("+NaN/Inf", lambda d: is_true(d["pure_source_ok"]) & is_true(d["nan_inf_ok"]), "#3B6EA5"),
        ("+Overlap", lambda d: is_true(d["pure_source_ok"]) & is_true(d["nan_inf_ok"]) & (d["overlap_ok"].isna() | (d["overlap_ok"].astype(str).str.strip() == "") | is_true(d["overlap_ok"])), "#6A51A3"),
    ]
    for i, (lbl, fn, col) in enumerate(metrics):
        vals = [100.0 * fn(sub[sub["condition"] == "compiler_remarks"]).mean() for _, sub in s_groups]
        bars = axes[1].bar(x2 + (i - 1.0) * (w2 + 0.03), vals, width=w2, color=col, label=f"v4 {lbl}", edgecolor="white", linewidth=0.45)
        for j, (b, v) in enumerate(zip(bars, vals)):
            base = 100.0 * is_true(s_groups[j][1][s_groups[j][1]["condition"] == "no_remarks"]["pure_source_ok"]).mean()
            ty = v + 1.0
            if v < base <= v + 3.2:
                ty = base + 0.9
            if j == 2 and i == 1:
                ty += 2.3  # avoid 22.2 / 22.2 collision on Hard-32
            axes[1].text(b.get_x() + b.get_width() / 2, ty, f"{v:.1f}", ha="center", va="bottom", fontsize=4.8)
    # Dashed horizontal ticks for no_remarks PURE baseline per group
    for j, (_, sub) in enumerate(s_groups):
        base = 100.0 * is_true(sub[sub["condition"] == "no_remarks"]["pure_source_ok"]).mean()
        axes[1].plot([j - 0.34, j + 0.34], [base, base], color="#222222", linestyle="--", linewidth=1.0, label="No-Rem. PURE" if j == 0 else None)

    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([s[0] for s in s_groups], fontsize=7.0)
    axes[1].set_title("(b) Strict-Safety Attrition (v4 vs. None)")
    axes[1].set_ylim(0, 60)
    axes[1].grid(axis="y", alpha=0.25, linestyle="--")

    h0, l0 = axes[0].get_legend_handles_labels()
    axes[0].legend(h0, l0, loc="upper left", frameon=False, fontsize=6.5, ncol=3, bbox_to_anchor=(-0.02, 1.01))
    h1, l1 = axes[1].get_legend_handles_labels()
    axes[1].legend(h1, l1, loc="upper right", frameon=False, fontsize=6.1, ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig_qwen7b_v5")


def fig_v5_strict():
    hv_p = ROOT / "results" / "results_heldout_v5_35lite.csv"
    h5_p = ROOT / "results" / "results_hard57_v5_35lite.csv"
    ho4_p = ROOT / "results" / "results_heldout11_v4.csv"
    if not (hv_p.exists() and h5_p.exists()):
        return
    hv = pd.read_csv(hv_p)
    h5 = pd.read_csv(h5_p)
    ho4 = pd.read_csv(ho4_p) if ho4_p.exists() else None

    def rates(df, cond):
        d = df[df["condition"] == cond]
        p = is_true(d["pure_source_ok"])
        ni = is_true(d["strict_no_ov_ok"]) if "strict_no_ov_ok" in d.columns else (p & is_true(d["nan_inf_ok"]) & is_true(d["multi_ok"]))
        if "strict_ok" in d.columns:
            st = is_true(d["strict_ok"])
        else:
            ov = d["overlap_ok"].isna() | (d["overlap_ok"].astype(str).str.strip() == "") | is_true(d["overlap_ok"])
            st = ni & ov
        return 100.0 * p.mean(), 100.0 * ni.mean(), 100.0 * st.mean()

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.75), sharey=True)
    panels = [
        (axes[0], hv, "(a) HELDOUT-V5 (L=35, v5)\n[frozen tag, interleaved]"),
        (axes[1], h5, "(b) TSVC HARD-57 (L=57, v5)\n[interleaved, -O3]"),
    ]
    conds = [("no_remarks", "No Rem.", "#7A869A"), ("vague_remarks", "Clang", "#D95F02"), ("compiler_remarks", "Precise v5", "#1B7837")]
    x = np.arange(3)
    w = 0.25
    for ax, df, title in panels:
        for i, (ck, lbl, col) in enumerate(conds):
            p, ni, st = rates(df, ck)
            vals = [p, ni, st]
            bars = ax.bar(x + (i - 1) * (w + 0.02), vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.45)
            for j, (b, v) in enumerate(zip(bars, vals)):
                ty = v + 1.0
                if ax is axes[0] and j == 2 and i == 1:
                    ty += 2.3  # avoid 21.9 / 21.4 collision on HELDOUT-V5 STRICT
                ax.text(b.get_x() + b.get_width() / 2, ty, f"{v:.1f}", ha="center", va="bottom", fontsize=5.1, fontweight="bold" if ck == "compiler_remarks" else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels(["PURE", "+NaN/Inf", "STRICT"], fontsize=7.0)
        ax.set_title(title, fontsize=7.8)
        ax.set_ylim(0, 66)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
    axes[0].set_ylabel("Success Rate (%)")

    # Panel C: v4 multiplicative masking vs v5 bit-blend -0.0 masking (STRICT & +NaN/Inf)
    if ho4 is not None:
        ax = axes[2]
        v4_p, v4_ni, v4_st = rates(ho4, "compiler_remarks")
        v5_p, v5_ni, v5_st = rates(hv, "compiler_remarks")
        x2 = np.arange(3)
        b1 = ax.bar(x2 - 0.18, [v4_p, v4_ni, v4_st], width=0.35, color="#C0392B", label="v4 (mult. 0*x, HO-11)", edgecolor="white", linewidth=0.45)
        b2 = ax.bar(x2 + 0.18, [v5_p, v5_ni, v5_st], width=0.35, color="#1B7837", label="v5 (bit-blend -0.0, HO-35)", edgecolor="white", linewidth=0.45)
        for b, v in zip(b1, [v4_p, v4_ni, v4_st]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8)
        for b, v in zip(b2, [v5_p, v5_ni, v5_st]):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
        ax.set_xticks(x2)
        ax.set_xticklabels(["PURE", "+NaN/Inf", "STRICT"], fontsize=7.0)
        ax.set_title("(c) Masking Fix: v4 vs. v5\n(Held-Out, PreciseRemarks)", fontsize=7.8)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        ax.legend(loc="upper right", frameon=False, fontsize=5.9)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=3, bbox_to_anchor=(0.36, 1.06), frameon=False, fontsize=7.0)
    fig.tight_layout()
    save_fig(fig, "fig_v5_strict")


def fig_qwen_v5():
    q5_p = ROOT / "results" / "results_qwen25_coder_7b_v5.csv"
    q4_p = ROOT / "results" / "results_qwen25_coder_7b.csv"
    if not (q5_p.exists() and q4_p.exists()):
        return
    q5 = pd.read_csv(q5_p)
    q4 = pd.read_csv(q4_p)
    hv = q5[q5["suite"] == "loops_heldout_v5"]
    h5 = q5[q5["suite"] == "loops_hard57"]
    h4 = q4[q4["suite"] == "loops_hard57"]

    def rates(df, cond):
        d = df[df["condition"] == cond]
        p = is_true(d["pure_source_ok"])
        ni = is_true(d["strict_no_ov_ok"]) if "strict_no_ov_ok" in d.columns else (p & is_true(d["nan_inf_ok"]) & is_true(d["multi_ok"]))
        if "strict_ok" in d.columns:
            st = is_true(d["strict_ok"])
        else:
            ov = d["overlap_ok"].isna() | (d["overlap_ok"].astype(str).str.strip() == "") | is_true(d["overlap_ok"])
            st = ni & ov
        return 100.0 * p.mean(), 100.0 * ni.mean(), 100.0 * st.mean()

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.85), gridspec_kw={"width_ratios": [1.0, 1.05, 1.25]})

    # Panel A: HELDOUT-V5 (L=35, Qwen v5)
    ax = axes[0]
    x = np.arange(3)
    w = 0.27
    conds = [("no_remarks", "No Rem.", "#7A869A"), ("vague_remarks", "Clang", "#D95F02"), ("compiler_remarks", "Precise v5", "#1B7837")]
    for i, (ck, lbl, col) in enumerate(conds):
        vals = list(rates(hv, ck))
        bars = ax.bar(x + (i - 1) * (w + 0.02), vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.45)
        for j, (b, v) in enumerate(zip(bars, vals)):
            ty = v + 0.8
            if j == 0 and i == 1:
                ty += 2.0  # avoid 10.0 / 10.0 collision on PURE
            ax.text(b.get_x() + b.get_width() / 2, ty, f"{v:.1f}", ha="center", va="bottom", fontsize=4.8, fontweight="bold" if ck == "compiler_remarks" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(["PURE", "+NaN/Inf", "STRICT"], fontsize=6.9)
    ax.set_ylabel("Success Rate (%)")
    ax.set_title("(a) Qwen-7B HELDOUT-V5\n(L=35, tag v5, Holm p<=0.005)", fontsize=7.5)
    ax.set_ylim(0, 44)
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Qwen-7B HARD-57 & NAT-14 v4 vs v5 trade-off
    ax = axes[1]
    groups = ["H57\nPURE", "H57\nSTRICT", "NAT14\nPURE", "NAT14\nSTRICT"]
    v4_h = rates(h4, "compiler_remarks")
    v5_h = rates(h5, "compiler_remarks")
    v4_n = rates(h4[h4["loop"].isin(NATIVE14)], "compiler_remarks")
    v5_n = rates(h5[h5["loop"].isin(NATIVE14)], "compiler_remarks")
    vals4 = [v4_h[0], v4_h[2], v4_n[0], v4_n[2]]
    vals5 = [v5_h[0], v5_h[2], v5_n[0], v5_n[2]]
    x2 = np.arange(4)
    w2 = 0.34
    b4 = ax.bar(x2 - w2 / 2, vals4, width=w2, color="#C0392B", label="v4 (mult. 0*x)", edgecolor="white", linewidth=0.45)
    b5 = ax.bar(x2 + w2 / 2, vals5, width=w2, color="#1B7837", label="v5 (bit-blend -0.0)", edgecolor="white", linewidth=0.45)
    for b, v in zip(b4, vals4):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2)
    for b, v in zip(b5, vals5):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(groups, fontsize=6.4)
    ax.set_title("(b) Qwen-7B: v4 vs. v5 Trade-Off\n(PURE drops, STRICT rises)", fontsize=7.5)
    ax.set_ylim(0, 68)
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper center", frameon=False, fontsize=5.7, ncol=1, bbox_to_anchor=(0.52, 1.01))

    # Panel C: Qwen v5 STRICT runtime median speedups (representative spread: all <1x + top 9)
    ax = axes[2]
    sc = q5[(q5["condition"] == "compiler_remarks") & is_true(q5["strict_ok"])].copy()
    sc["speedup"] = pd.to_numeric(sc["speedup"], errors="coerce")
    sc = sc.dropna(subset=["speedup"])
    med = sc.groupby("loop")["speedup"].median().sort_values()
    slow_lps = med[med < 1.0]
    fast_lps = med[med >= 1.0].tail(9)
    show = pd.concat([slow_lps, fast_lps])
    y = np.arange(len(show))
    cols = ["#C0392B" if v < 1.0 else "#2E6F9E" for v in show.values]
    bars = ax.barh(y, show.values, color=cols, height=0.68, edgecolor="white", linewidth=0.4)
    ax.axvline(1.0, color="#222222", linestyle="--", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([lp.replace("hv_", "") for lp in show.index], fontsize=5.9)
    ax.set_xlabel("Median Speedup (×, log)", fontsize=7.2)
    ax.set_xscale("log")
    ax.set_xlim(0.45, 14.5)
    ax.set_title("(c) Qwen-7B v5 STRICT Speedups\n(all <1× + top 9 winners)", fontsize=7.5)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for b, v in zip(bars, show.values):
        if v < 1.0:
            ax.text(v * 0.92, b.get_y() + b.get_height() / 2, f"{v:.2f}×", va="center", ha="right", fontsize=4.9, color="white", fontweight="bold")
        else:
            ax.text(v * 1.07, b.get_y() + b.get_height() / 2, f"{v:.2f}×", va="center", ha="left", fontsize=5.0)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="upper center", ncol=3, bbox_to_anchor=(0.18, 1.06), frameon=False, fontsize=6.6)
    fig.tight_layout()
    save_fig(fig, "fig_qwen_v5")


def main():
    fig_split_native14_hard32()
    fig_ablation()
    fig_speedup()
    fig_extra_suite("results_native43_v4.csv", "fig_native43_v4", "TSVC Native-Hard-43 (-O3 -march=native)")
    fig_qwen7b()
    fig_v5_strict()
    fig_qwen_v5()


if __name__ == "__main__":
    main()

"""
analyze_v4_stats.py

Publication-grade statistical analysis addressing all reviewer & teacher feedback:
  - Loop-level paired Wilcoxon signed-rank test (handles repeated trials per loop!)
  - Loop-level paired t-test + sign test (wins / losses / ties, matching NU-CS-2026-29)
  - Cluster-bootstrap 95% CI (resampling LOOPS, B=10,000)
  - Holm-Bonferroni multiple-comparison correction
  - Explicit NATIVE-14 vs HARD-32 split on existing 46-loop data
  - Ablation summary, strict correctness & runtime speedup summary, Alive2 summary
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel, binomtest

ROOT = Path(__file__).resolve().parent.parent
NATIVE14 = {"s124","s128","s253","s271","s273","s274","s276","s278","s279","s1279","s2711","s2712","s441","s443"}


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def cluster_bootstrap_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = diffs[idx].mean()
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare_pair(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str, label: str) -> dict:
    ga = df_a.groupby("loop")[col].apply(lambda s: s.astype(str).str.lower().isin(["true", "1"]).mean())
    gb = df_b.groupby("loop")[col].apply(lambda s: s.astype(str).str.lower().isin(["true", "1"]).mean())
    idx = sorted(set(ga.index) & set(gb.index))
    diffs = ga.loc[idx].values - gb.loc[idx].values
    wins = int((diffs > 1e-12).sum())
    losses = int((diffs < -1e-12).sum())
    ties = len(idx) - wins - losses
    p_wil = float(wilcoxon(diffs).pvalue) if (wins + losses) > 0 else 1.0
    p_tt = float(ttest_rel(ga.loc[idx].values, gb.loc[idx].values).pvalue) if np.std(diffs) > 0 else 1.0
    p_sign = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    ci_lo, ci_hi = cluster_bootstrap_ci(diffs)
    return {
        "label": label,
        "loops": len(idx),
        "a_mean": float(ga.loc[idx].mean()),
        "b_mean": float(gb.loc[idx].mean()),
        "delta": float(diffs.mean()),
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "p_wilcoxon": p_wil,
        "p_ttest": p_tt,
        "p_sign": p_sign,
    }


def print_comparisons(rows: list[dict], title: str):
    if not rows:
        return
    p_adj = holm_bonferroni([r["p_wilcoxon"] for r in rows])
    for r, pa in zip(rows, p_adj):
        r["p_wil_holm"] = pa
    print(f"\n=== {title} (Holm-Bonferroni adjusted Wilcoxon) ===")
    for r in rows:
        print(
            f"{r['label']:34s} | L={r['loops']:2d} | "
            f"{100*r['a_mean']:5.1f}% vs {100*r['b_mean']:5.1f}% "
            f"(Δ={100*r['delta']:+5.1f}pp, 95%CI [{100*r['ci95_lo']:+5.1f},{100*r['ci95_hi']:+5.1f}]) | "
            f"W/L/T={r['wins']}/{r['losses']}/{r['ties']} | "
            f"p_wil={r['p_wilcoxon']:.4g} (Holm={r['p_wil_holm']:.4g}) | "
            f"p_t={r['p_ttest']:.4g} | p_sgn={r['p_sign']:.4g}"
        )


def main():
    v2 = pd.read_csv(ROOT / "results" / "results_hard46_v2.csv")
    v3 = pd.read_csv(ROOT / "results" / "results_hard46_v3_comp.csv")
    m31 = pd.read_csv(ROOT / "results" / "results_hard46_31lite_v3.csv")

    all46 = set(v3["loop"].unique())
    hard32 = all46 - NATIVE14

    rows = [
        compare_pair(v3, v2[v2["condition"] == "no_remarks"], "pure_source_ok", "3.5 v3 vs none (ALL46)"),
        compare_pair(v3, v2[v2["condition"] == "vague_remarks"], "pure_source_ok", "3.5 v3 vs vague (ALL46)"),
        compare_pair(v3, v2[v2["condition"] == "compiler_remarks"], "pure_source_ok", "3.5 v3 vs v2 (ALL46)"),
        compare_pair(v3[v3["loop"].isin(NATIVE14)], v2[(v2["condition"] == "no_remarks") & (v2["loop"].isin(NATIVE14))], "pure_source_ok", "3.5 v3 vs none (NAT14)"),
        compare_pair(v3[v3["loop"].isin(hard32)], v2[(v2["condition"] == "no_remarks") & (v2["loop"].isin(hard32))], "pure_source_ok", "3.5 v3 vs none (HARD32)"),
        compare_pair(m31[m31["condition"] == "compiler_remarks"], m31[m31["condition"] == "no_remarks"], "pure_source_ok", "3.1 v3 vs none (ALL46)"),
        compare_pair(m31[m31["condition"] == "compiler_remarks"], m31[m31["condition"] == "vague_remarks"], "pure_source_ok", "3.1 v3 vs vague (ALL46)"),
        compare_pair(m31[(m31["condition"] == "compiler_remarks") & (m31["loop"].isin(NATIVE14))], m31[(m31["condition"] == "no_remarks") & (m31["loop"].isin(NATIVE14))], "pure_source_ok", "3.1 v3 vs none (NAT14)"),
        compare_pair(m31[(m31["condition"] == "compiler_remarks") & (m31["loop"].isin(hard32))], m31[(m31["condition"] == "no_remarks") & (m31["loop"].isin(hard32))], "pure_source_ok", "3.1 v3 vs none (HARD32)"),
    ]
    print_comparisons(rows, "EXISTING HARD-46 (-O3)")

    # Ablation
    ab_path = ROOT / "results" / "results_ablation_v4.csv"
    if ab_path.exists():
        ab = pd.read_csv(ab_path)
        ab_loops = set(ab["loop"].unique())
        print(f"\n=== ABLATION ({len(ab_loops)} loops, {len(ab)} rows, 3.5-lite, T=0.2/0.8) ===")
        v3_sub = v3[(v3["loop"].isin(ab_loops)) & (v3["temperature"].isin([0.2, 0.8]))]
        no_sub = v2[(v2["condition"] == "no_remarks") & (v2["loop"].isin(ab_loops)) & (v2["temperature"].isin([0.2, 0.8]))]
        vg_sub = v2[(v2["condition"] == "vague_remarks") & (v2["loop"].isin(ab_loops)) & (v2["temperature"].isin([0.2, 0.8]))]
        for nm, d in [
            ("no_remarks", no_sub),
            ("vague_remarks", vg_sub),
            ("compiler_diag_only", ab[ab["condition"] == "compiler_diag_only"]),
            ("compiler_sug_only", ab[ab["condition"] == "compiler_sug_only"]),
            ("generic_mask_tip", ab[ab["condition"] == "generic_mask_tip"]),
            ("compiler_remarks (full v3)", v3_sub),
        ]:
            pure = d["pure_source_ok"].astype(str).str.lower().isin(["true", "1"]).sum()
            prag = d["used_pragma"].astype(str).str.lower().isin(["true", "1"]).sum()
            print(f"  {nm:28s}: pure={pure:3d}/{len(d):3d} ({100*pure/max(len(d),1):5.1f}%), pragma={100*prag/max(len(d),1):4.1f}%")
        ab_rows = [
            compare_pair(v3_sub, ab[ab["condition"] == "compiler_diag_only"], "pure_source_ok", "Full v3 vs diag_only"),
            compare_pair(v3_sub, ab[ab["condition"] == "compiler_sug_only"], "pure_source_ok", "Full v3 vs sug_only"),
            compare_pair(v3_sub, ab[ab["condition"] == "generic_mask_tip"], "pure_source_ok", "Full v3 vs generic_mask_tip"),
            compare_pair(ab[ab["condition"] == "generic_mask_tip"], no_sub, "pure_source_ok", "generic_mask_tip vs none"),
        ]
        print_comparisons(ab_rows, "ABLATION PAIRWISE")

    # Strict diff & speedup
    ss_path = ROOT / "results" / "strict_and_speedup_v3.csv"
    if ss_path.exists():
        ss = pd.read_csv(ss_path)
        print(f"\n=== STRICT DIFF & RUNTIME SPEEDUP ({len(ss)} unique PURE_SOURCE winners) ===")
        for grp, g in ss.groupby("group"):
            mo = g["multi_ok"].astype(str).str.lower().eq("true").sum()
            ni = g["nan_inf_ok"].astype(str).str.lower().eq("true").sum()
            ov_df = g[g["overlap_ok"].notna() & (g["overlap_ok"].astype(str) != "")]
            ov = ov_df["overlap_ok"].astype(str).str.lower().eq("true").sum()
            sp3 = pd.to_numeric(g["speedup_o3"], errors="coerce").dropna()
            spn = pd.to_numeric(g["speedup_nat"], errors="coerce").dropna()
            print(
                f"  {grp:14s}: multi={mo}/{len(g)}, nan_inf={ni}/{len(g)}, overlap={ov}/{len(ov_df)} | "
                f"O3 median={sp3.median():.2f}x (min={sp3.min():.2f}x, max={sp3.max():.2f}x, <1x={(sp3<1).sum()}/{len(sp3)}) | "
                f"NAT median={spn.median():.2f}x (min={spn.min():.2f}x, max={spn.max():.2f}x, <1x={(spn<1).sum()}/{len(spn)})"
            )

    # Alive2
    a2_path = ROOT / "results" / "alive2_verification.csv"
    if a2_path.exists():
        a2 = pd.read_csv(a2_path)
        print(f"\n=== ALIVE2 FORMAL TRANSLATION VALIDATION ({len(a2)} unique winners, bounded LEN=3) ===")
        print("  noalias:", a2["noalias_status"].value_counts().to_dict())
        print("  aliasing:", a2["alias_status"].value_counts().to_dict())

    # Native-43
    nat_path = ROOT / "results" / "results_native43_v4.csv"
    if nat_path.exists():
        nt = pd.read_csv(nat_path)
        print(f"\n=== TSVC NATIVE-HARD-43 (-O3 -march=native, {len(nt)} rows) ===")
        for c in ["no_remarks", "vague_remarks", "compiler_remarks"]:
            sub = nt[nt["condition"] == c]
            if len(sub):
                pure = sub["pure_source_ok"].astype(str).str.lower().eq("true").sum()
                prag = sub["used_pragma"].astype(str).str.lower().eq("true").sum()
                print(f"  {c:20s}: pure={pure:3d}/{len(sub):3d} ({100*pure/len(sub):5.1f}%), pragma={100*prag/len(sub):4.1f}%")
        nat_rows = [
            compare_pair(nt[nt["condition"] == "compiler_remarks"], nt[nt["condition"] == "no_remarks"], "pure_source_ok", "NAT43 v3 vs none"),
            compare_pair(nt[nt["condition"] == "compiler_remarks"], nt[nt["condition"] == "vague_remarks"], "pure_source_ok", "NAT43 v3 vs vague"),
        ]
        print_comparisons(nat_rows, "NATIVE-HARD-43")

    # Held-out PolyBench/HPC
    ho_path = ROOT / "results" / "results_heldout11_v4.csv"
    if ho_path.exists():
        ho = pd.read_csv(ho_path)
        print(f"\n=== HELD-OUT POLYBENCH/HPC-11 (-O3, {len(ho)} rows) ===")
        for c in ["no_remarks", "vague_remarks", "compiler_remarks"]:
            sub = ho[ho["condition"] == c]
            if len(sub):
                pure = sub["pure_source_ok"].astype(str).str.lower().eq("true").sum()
                prag = sub["used_pragma"].astype(str).str.lower().eq("true").sum()
                print(f"  {c:20s}: pure={pure:3d}/{len(sub):3d} ({100*pure/len(sub):5.1f}%), pragma={100*prag/len(sub):4.1f}%")
        ho_rows = [
            compare_pair(ho[ho["condition"] == "compiler_remarks"], ho[ho["condition"] == "no_remarks"], "pure_source_ok", "HELDOUT11 v3 vs none"),
            compare_pair(ho[ho["condition"] == "compiler_remarks"], ho[ho["condition"] == "vague_remarks"], "pure_source_ok", "HELDOUT11 v3 vs vague"),
        ]
        print_comparisons(ho_rows, "HELDOUT-11")

    # Open-weight Qwen2.5-Coder-7B-Instruct
    q_path = ROOT / "results" / "results_qwen25_coder_7b.csv"
    if q_path.exists():
        qf = pd.read_csv(q_path)
        tsvc = qf[qf["suite"] == "loops_hard57"]
        qho = qf[qf["suite"] == "loops_heldout_o3"]
        rest11 = set(tsvc["loop"].unique()) - all46
        print(f"\n=== QWEN2.5-CODER-7B-INSTRUCT ({len(qf)} rows, {qf['model_used'].iloc[0]}) ===")
        for label, sub in [
            ("HARD-57", tsvc),
            ("HARD-46", tsvc[tsvc["loop"].isin(all46)]),
            ("NATIVE-14", tsvc[tsvc["loop"].isin(NATIVE14)]),
            ("HARD-32", tsvc[tsvc["loop"].isin(hard32)]),
            ("RESTORED-11", tsvc[tsvc["loop"].isin(rest11)]),
            ("HELDOUT-11", qho),
        ]:
            print(f"  [{label}]")
            for c in ["no_remarks", "vague_remarks", "compiler_remarks"]:
                d = sub[sub["condition"] == c]
                pure = d["pure_source_ok"].astype(str).str.lower().eq("true").sum()
                prag = d["used_pragma"].astype(str).str.lower().eq("true").sum()
                ni = (d["pure_source_ok"].astype(str).str.lower().eq("true") & d["nan_inf_ok"].astype(str).str.lower().eq("true")).sum()
                ov_ok = d["overlap_ok"].isna() | (d["overlap_ok"].astype(str).str.strip() == "") | d["overlap_ok"].astype(str).str.lower().eq("true")
                all_s = (d["pure_source_ok"].astype(str).str.lower().eq("true") & d["nan_inf_ok"].astype(str).str.lower().eq("true") & ov_ok).sum()
                print(f"    {c:17s}: PURE={pure:3d}/{len(d):3d} ({100*pure/len(d):5.1f}%) | +NI={ni:3d} ({100*ni/len(d):4.1f}%) | +NI+OV={all_s:3d} ({100*all_s/len(d):4.1f}%) | pragma={100*prag/len(d):4.1f}%")
        q_rows = [
            compare_pair(tsvc[tsvc["condition"] == "compiler_remarks"], tsvc[tsvc["condition"] == "no_remarks"], "pure_source_ok", "Q7B v4 vs none (HARD57)"),
            compare_pair(tsvc[tsvc["condition"] == "compiler_remarks"], tsvc[tsvc["condition"] == "vague_remarks"], "pure_source_ok", "Q7B v4 vs vague (HARD57)"),
            compare_pair(tsvc[(tsvc["condition"] == "compiler_remarks") & tsvc["loop"].isin(all46)], tsvc[(tsvc["condition"] == "no_remarks") & tsvc["loop"].isin(all46)], "pure_source_ok", "Q7B v4 vs none (HARD46)"),
            compare_pair(tsvc[(tsvc["condition"] == "compiler_remarks") & tsvc["loop"].isin(all46)], tsvc[(tsvc["condition"] == "vague_remarks") & tsvc["loop"].isin(all46)], "pure_source_ok", "Q7B v4 vs vague (HARD46)"),
            compare_pair(tsvc[(tsvc["condition"] == "compiler_remarks") & tsvc["loop"].isin(NATIVE14)], tsvc[(tsvc["condition"] == "no_remarks") & tsvc["loop"].isin(NATIVE14)], "pure_source_ok", "Q7B v4 vs none (NAT14)"),
            compare_pair(tsvc[(tsvc["condition"] == "compiler_remarks") & tsvc["loop"].isin(hard32)], tsvc[(tsvc["condition"] == "no_remarks") & tsvc["loop"].isin(hard32)], "pure_source_ok", "Q7B v4 vs none (HARD32)"),
            compare_pair(tsvc[(tsvc["condition"] == "compiler_remarks") & tsvc["loop"].isin(hard32)], tsvc[(tsvc["condition"] == "vague_remarks") & tsvc["loop"].isin(hard32)], "pure_source_ok", "Q7B v4 vs vague (HARD32)"),
            compare_pair(qho[qho["condition"] == "compiler_remarks"], qho[qho["condition"] == "no_remarks"], "pure_source_ok", "Q7B v4 vs none (HELDOUT11)"),
            compare_pair(qho[qho["condition"] == "compiler_remarks"], qho[qho["condition"] == "vague_remarks"], "pure_source_ok", "Q7B v4 vs vague (HELDOUT11)"),
        ]
        print_comparisons(q_rows, "QWEN2.5-CODER-7B-INSTRUCT (PURE_SOURCE)")


if __name__ == "__main__":
    main()

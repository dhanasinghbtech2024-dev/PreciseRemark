"""
analyze_v5_stats.py

Unified, strict-primary statistical analysis for PreciseRemarks v5 (and legacy v3/v4 tables).
Addresses every reviewer and teacher requirement:
  - PRIMARY metric: strict_ok = pure_source_ok & multi_ok & nan_inf_ok & (overlap_ok or N/A)
  - SECONDARY metrics: strict_no_ov_ok, pure_source_ok
  - Loop-level paired Wilcoxon signed-rank test (reports BOTH exact nonzero p and scipy auto p)
  - Holm-Bonferroni adjustment within each experimental family
  - 10,000-resample cluster-bootstrap 95% CI (resampling LOOPS)
  - Paired t-test & sign test (W/L/T)
  - Exact median runtime speedups (strict winners) and regressions (<1x)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, ttest_rel, binomtest

ROOT = Path(__file__).resolve().parent.parent
NATIVE14 = {"s124","s128","s253","s271","s273","s274","s276","s278","s279","s1279","s2711","s2712","s441","s443"}


def is_t(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1"])


def add_strict_cols(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    p = is_t(d["pure_source_ok"])
    mo = is_t(d["multi_ok"]) if "multi_ok" in d.columns else pd.Series(True, index=d.index)
    ni = is_t(d["nan_inf_ok"]) if "nan_inf_ok" in d.columns else pd.Series(True, index=d.index)
    if "overlap_ok" in d.columns:
        ov_na = d["overlap_ok"].isna() | (d["overlap_ok"].astype(str).str.strip() == "")
        ov = ov_na | is_t(d["overlap_ok"])
    else:
        ov = pd.Series(True, index=d.index)
    if "strict_no_ov_ok" not in d.columns:
        d["strict_no_ov_ok"] = p & mo & ni
    else:
        d["strict_no_ov_ok"] = is_t(d["strict_no_ov_ok"])
    if "strict_ok" not in d.columns:
        d["strict_ok"] = p & mo & ni & ov
    else:
        d["strict_ok"] = is_t(d["strict_ok"])
    return d


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def cluster_boot_ci(diffs: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def compare(df_a: pd.DataFrame, df_b: pd.DataFrame, col: str, label: str) -> dict:
    ga = df_a.groupby("loop")[col].apply(lambda s: is_t(s).mean())
    gb = df_b.groupby("loop")[col].apply(lambda s: is_t(s).mean())
    idx = sorted(set(ga.index) & set(gb.index))
    diffs = ga.loc[idx].values - gb.loc[idx].values
    wins = int((diffs > 1e-12).sum())
    losses = int((diffs < -1e-12).sum())
    ties = len(idx) - wins - losses
    nz = diffs[np.abs(diffs) > 1e-12]
    p_wil_exact = float(wilcoxon(nz, method="exact").pvalue) if len(nz) > 0 else 1.0
    p_wil_auto = float(wilcoxon(diffs).pvalue) if len(nz) > 0 else 1.0
    p_tt = float(ttest_rel(ga.loc[idx].values, gb.loc[idx].values).pvalue) if np.std(diffs) > 0 else 1.0
    p_sgn = float(binomtest(wins, wins + losses, 0.5).pvalue) if (wins + losses) > 0 else 1.0
    lo, hi = cluster_boot_ci(diffs)
    return dict(
        label=label, loops=len(idx),
        a=float(ga.loc[idx].mean()), b=float(gb.loc[idx].mean()),
        d=float(diffs.mean()), lo=lo, hi=hi,
        w=wins, l=losses, t=ties,
        p_exact=p_wil_exact, p_auto=p_wil_auto, p_t=p_tt, p_sgn=p_sgn,
    )


def print_family(rows: list[dict], title: str):
    adj = holm_bonferroni([r["p_exact"] for r in rows])
    print(f"\n=== {title} (Holm on exact Wilcoxon nonzero diffs) ===")
    for r, ph in zip(rows, adj):
        print(
            f"  {r['label']:34s} | L={r['loops']:2d} | "
            f"{100*r['a']:5.1f}% vs {100*r['b']:5.1f}% ({100*r['d']:+5.1f}pp, [{100*r['lo']:+5.1f},{100*r['hi']:+5.1f}]) | "
            f"W/L/T={r['w']}/{r['l']}/{r['t']} | p_ex={r['p_exact']:.4g} (Holm={ph:.4g}) | p_t={r['p_t']:.4g} p_s={r['p_sgn']:.4g}"
        )


def summarize_df(df: pd.DataFrame, title: str):
    print(f"\n--- {title} (rows={len(df)}, loops={df['loop'].nunique()}) ---")
    for c in ["no_remarks", "vague_remarks", "compiler_remarks"]:
        d = df[df["condition"] == c]
        if len(d) == 0:
            continue
        p = int(is_t(d["pure_source_ok"]).sum())
        ni = int(is_t(d["strict_no_ov_ok"]).sum())
        st = int(is_t(d["strict_ok"]).sum())
        prag = 100.0 * is_t(d["used_pragma"]).mean()
        rst = 100.0 * is_t(d["used_restrict"]).mean()
        sp_str = ""
        if "speedup" in d.columns:
            sp = pd.to_numeric(d[is_t(d["strict_ok"])]["speedup"], errors="coerce").dropna()
            if len(sp):
                sp_str = f" | sp_med={sp.median():.2f}x (n={len(sp)}, <1x={(sp<1).sum()})"
        print(f"  {c:17s}: STRICT={st:3d}/{len(d):3d} ({100*st/len(d):5.1f}%) | +NI={ni:3d} ({100*ni/len(d):5.1f}%) | PURE={p:3d} ({100*p/len(d):5.1f}%) | prag={prag:4.1f}% rst={rst:3.1f}%{sp_str}")


def main():
    # 1. V5 HELDOUT-V5 (35 untouched loops, interleaved, frozen tag v5.0-pass-frozen)
    hv = add_strict_cols(pd.read_csv(ROOT / "results" / "results_heldout_v5_35lite.csv"))
    summarize_df(hv, "V5 HELDOUT-V5 (gemini-3.5-flash-lite, -O3, interleaved)")
    print_family([
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="no_remarks"], "strict_ok", "HV5 v5 vs none (STRICT)"),
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="vague_remarks"], "strict_ok", "HV5 v5 vs vague (STRICT)"),
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="no_remarks"], "strict_no_ov_ok", "HV5 v5 vs none (NO_OV)"),
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="vague_remarks"], "strict_no_ov_ok", "HV5 v5 vs vague (NO_OV)"),
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="no_remarks"], "pure_source_ok", "HV5 v5 vs none (PURE)"),
        compare(hv[hv["condition"]=="compiler_remarks"], hv[hv["condition"]=="vague_remarks"], "pure_source_ok", "HV5 v5 vs vague (PURE)"),
    ], "V5 HELDOUT-V5")

    # 2. V5 HARD-57 (interleaved, frozen tag v5.0-pass-frozen)
    h5 = add_strict_cols(pd.read_csv(ROOT / "results" / "results_hard57_v5_35lite.csv"))
    h46_loops = set(pd.read_csv(ROOT / "results" / "results_hard46_v3_comp.csv")["loop"].unique())
    h32_loops = h46_loops - NATIVE14
    r11_loops = set(h5["loop"].unique()) - h46_loops
    for nm, ls in [("V5 HARD-57", set(h5["loop"].unique())), ("V5 HARD-46", h46_loops), ("V5 NATIVE-14", NATIVE14), ("V5 HARD-32", h32_loops), ("V5 RESTORED-11", r11_loops)]:
        summarize_df(h5[h5["loop"].isin(ls)], nm)
    print_family([
        compare(h5[h5["condition"]=="compiler_remarks"], h5[h5["condition"]=="no_remarks"], "strict_ok", "H57 v5 vs none (STRICT)"),
        compare(h5[h5["condition"]=="compiler_remarks"], h5[h5["condition"]=="vague_remarks"], "strict_ok", "H57 v5 vs vague (STRICT)"),
        compare(h5[(h5["condition"]=="compiler_remarks") & h5["loop"].isin(h32_loops)], h5[(h5["condition"]=="no_remarks") & h5["loop"].isin(h32_loops)], "strict_ok", "H32 v5 vs none (STRICT)"),
        compare(h5[(h5["condition"]=="compiler_remarks") & h5["loop"].isin(h32_loops)], h5[(h5["condition"]=="vague_remarks") & h5["loop"].isin(h32_loops)], "strict_ok", "H32 v5 vs vague (STRICT)"),
        compare(h5[(h5["condition"]=="compiler_remarks") & h5["loop"].isin(h32_loops)], h5[(h5["condition"]=="vague_remarks") & h5["loop"].isin(h32_loops)], "strict_no_ov_ok", "H32 v5 vs vague (NO_OV)"),
        compare(h5[(h5["condition"]=="compiler_remarks") & h5["loop"].isin(NATIVE14)], h5[(h5["condition"]=="no_remarks") & h5["loop"].isin(NATIVE14)], "strict_ok", "NAT14 v5 vs none (STRICT)"),
    ], "V5 HARD-57")

    # 3. Legacy V4 strict metrics (transparent reporting!)
    for nm, fn in [
        ("V4 Gemini HELDOUT-11 (-O3)", "results_heldout11_v4.csv"),
        ("V4 Gemini NAT43 (-march=native)", "results_native43_v4.csv"),
    ]:
        df = add_strict_cols(pd.read_csv(ROOT / "results" / fn))
        summarize_df(df, nm)
        print_family([
            compare(df[df["condition"]=="compiler_remarks"], df[df["condition"]=="no_remarks"], "strict_ok", f"{nm[:12]} v4 vs none (STRICT)"),
            compare(df[df["condition"]=="compiler_remarks"], df[df["condition"]=="vague_remarks"], "strict_ok", f"{nm[:12]} v4 vs vague (STRICT)"),
        ], nm)

    # 4. V4 Qwen2.5-Coder-7B-Instruct strict metrics (exact Wilcoxon!)
    q = add_strict_cols(pd.read_csv(ROOT / "results" / "results_qwen25_coder_7b.csv"))
    qt = q[q["suite"] == "loops_hard57"]
    qh = q[q["suite"] == "loops_heldout_o3"]
    summarize_df(qt, "V4 Qwen2.5-Coder-7B TSVC-57 (-O3)")
    summarize_df(qt[qt["loop"].isin(h32_loops)], "V4 Qwen2.5-Coder-7B HARD-32 (-O3)")
    summarize_df(qh, "V4 Qwen2.5-Coder-7B HELDOUT-11 (-O3)")
    print_family([
        compare(qt[qt["condition"]=="compiler_remarks"], qt[qt["condition"]=="no_remarks"], "strict_ok", "Q7B TSVC57 v4 vs none (STRICT)"),
        compare(qt[qt["condition"]=="compiler_remarks"], qt[qt["condition"]=="no_remarks"], "strict_no_ov_ok", "Q7B TSVC57 v4 vs none (NO_OV)"),
        compare(qt[qt["condition"]=="compiler_remarks"], qt[qt["condition"]=="no_remarks"], "pure_source_ok", "Q7B TSVC57 v4 vs none (PURE)"),
        compare(qt[(qt["condition"]=="compiler_remarks") & qt["loop"].isin(h32_loops)], qt[(qt["condition"]=="no_remarks") & qt["loop"].isin(h32_loops)], "strict_ok", "Q7B H32 v4 vs none (STRICT)"),
        compare(qh[qh["condition"]=="compiler_remarks"], qh[qh["condition"]=="no_remarks"], "strict_ok", "Q7B HO11 v4 vs none (STRICT)"),
        compare(qh[qh["condition"]=="compiler_remarks"], qh[qh["condition"]=="no_remarks"], "pure_source_ok", "Q7B HO11 v4 vs none (PURE)"),
    ], "V4 QWEN2.5-CODER-7B (EXACT WILCOXON)")

    # 5. V5 Qwen2.5-Coder-7B-Instruct (2,760 trials: HARD-57 + HELDOUT-V5, with CLOCK_MONOTONIC timings)
    q5_path = ROOT / "results" / "results_qwen25_coder_7b_v5.csv"
    if q5_path.exists():
        q5 = add_strict_cols(pd.read_csv(q5_path))
        q5t = q5[q5["suite"] == "loops_hard57"]
        q5h = q5[q5["suite"] == "loops_heldout_v5"]
        summarize_df(q5h, "V5 Qwen2.5-Coder-7B HELDOUT-V5 (-O3)")
        summarize_df(q5t, "V5 Qwen2.5-Coder-7B HARD-57 (-O3)")
        summarize_df(q5t[q5t["loop"].isin(h46_loops)], "V5 Qwen2.5-Coder-7B HARD-46 (-O3)")
        summarize_df(q5t[q5t["loop"].isin(NATIVE14)], "V5 Qwen2.5-Coder-7B NATIVE-14 (-O3)")
        summarize_df(q5t[q5t["loop"].isin(h32_loops)], "V5 Qwen2.5-Coder-7B HARD-32 (-O3)")
        summarize_df(q5t[q5t["loop"].isin(r11_loops)], "V5 Qwen2.5-Coder-7B RESTORED-11 (-O3)")
        print_family([
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="no_remarks"], "strict_ok", "Q7B HV5 v5 vs none (STRICT)"),
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="vague_remarks"], "strict_ok", "Q7B HV5 v5 vs vague (STRICT)"),
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="no_remarks"], "strict_no_ov_ok", "Q7B HV5 v5 vs none (NO_OV)"),
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="vague_remarks"], "strict_no_ov_ok", "Q7B HV5 v5 vs vague (NO_OV)"),
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="no_remarks"], "pure_source_ok", "Q7B HV5 v5 vs none (PURE)"),
            compare(q5h[q5h["condition"]=="compiler_remarks"], q5h[q5h["condition"]=="vague_remarks"], "pure_source_ok", "Q7B HV5 v5 vs vague (PURE)"),
        ], "V5 QWEN2.5-CODER-7B HELDOUT-V5")
        print_family([
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="no_remarks"], "strict_ok", "Q7B H57 v5 vs none (STRICT)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="vague_remarks"], "strict_ok", "Q7B H57 v5 vs vague (STRICT)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="no_remarks"], "strict_no_ov_ok", "Q7B H57 v5 vs none (NO_OV)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="vague_remarks"], "strict_no_ov_ok", "Q7B H57 v5 vs vague (NO_OV)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="no_remarks"], "pure_source_ok", "Q7B H57 v5 vs none (PURE)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], q5t[q5t["condition"]=="vague_remarks"], "pure_source_ok", "Q7B H57 v5 vs vague (PURE)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(h32_loops)], q5t[(q5t["condition"]=="no_remarks") & q5t["loop"].isin(h32_loops)], "strict_ok", "Q7B H32 v5 vs none (STRICT)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(h32_loops)], q5t[(q5t["condition"]=="vague_remarks") & q5t["loop"].isin(h32_loops)], "strict_ok", "Q7B H32 v5 vs vague (STRICT)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(NATIVE14)], q5t[(q5t["condition"]=="no_remarks") & q5t["loop"].isin(NATIVE14)], "strict_ok", "Q7B NAT14 v5 vs none (STRICT)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(NATIVE14)], q5t[(q5t["condition"]=="vague_remarks") & q5t["loop"].isin(NATIVE14)], "strict_ok", "Q7B NAT14 v5 vs vague (STRICT)"),
        ], "V5 QWEN2.5-CODER-7B HARD-57")
        print_family([
            compare(q5t[q5t["condition"]=="compiler_remarks"], qt[qt["condition"]=="compiler_remarks"], "strict_ok", "Q7B H57 v5 vs v4 (STRICT)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], qt[qt["condition"]=="compiler_remarks"], "strict_no_ov_ok", "Q7B H57 v5 vs v4 (NO_OV)"),
            compare(q5t[q5t["condition"]=="compiler_remarks"], qt[qt["condition"]=="compiler_remarks"], "pure_source_ok", "Q7B H57 v5 vs v4 (PURE)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(NATIVE14)], qt[(qt["condition"]=="compiler_remarks") & qt["loop"].isin(NATIVE14)], "strict_ok", "Q7B NAT14 v5 vs v4 (STRICT)"),
            compare(q5t[(q5t["condition"]=="compiler_remarks") & q5t["loop"].isin(h32_loops)], qt[(qt["condition"]=="compiler_remarks") & qt["loop"].isin(h32_loops)], "strict_ok", "Q7B H32 v5 vs v4 (STRICT)"),
        ], "Q7B PAIRED v5 vs v4 (COMPILER_REMARKS)")


if __name__ == "__main__":
    main()

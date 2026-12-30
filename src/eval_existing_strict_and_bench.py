"""
eval_existing_strict_and_bench.py

Runs our hardened differential test (multi-size/seed, NaN/Inf, overlapping
buffers) AND CLOCK_MONOTONIC runtime speedup microbenchmark on ALL unique
PURE_SOURCE-passing (loop, model, condition) winners from our existing v3 CSVs
(zero API calls!).

Outputs results/strict_and_speedup_v3.csv.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diff_test import run_strict_diff_test, benchmark_runtime_ns

ROOT = Path(__file__).resolve().parent.parent


def pick_unique_winners(csv_path: Path, gen_dir: Path, cond: str, label: str, manifest: dict):
    rows = []
    seen = set()
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["condition"] != cond:
                continue
            if r["pure_source_ok"].lower() != "true":
                continue
            lp = r["loop"]
            if lp in seen:
                continue
            cand = gen_dir / f"{lp}_{cond}_T{r['temperature']}_{r['trial']}.c"
            if not cand.exists():
                continue
            seen.add(lp)
            rows.append((label, lp, r["temperature"], r["trial"], cand, manifest[lp]))
    return rows


def main():
    h46 = {e["name"]: e for e in json.loads((ROOT / "data" / "loops_hard46_v3.json").read_text())}
    targets = []
    targets += pick_unique_winners(
        ROOT / "results" / "results_hard46_v3_comp.csv",
        ROOT / "results" / "generated_v3", "compiler_remarks", "3.5-lite_v3", h46
    )
    targets += pick_unique_winners(
        ROOT / "results" / "results_hard46_31lite_v3.csv",
        ROOT / "results" / "generated_31lite", "compiler_remarks", "3.1-lite_v3", h46
    )
    targets += pick_unique_winners(
        ROOT / "results" / "results_hard46_v2.csv",
        ROOT / "results" / "generated_v2", "no_remarks", "3.5-lite_none", h46
    )
    print(f"Testing {len(targets)} unique PURE_SOURCE winners (strict diff + runtime speedup)...")

    out_csv = ROOT / "results" / "strict_and_speedup_v3.csv"
    fields = [
        "group", "loop", "temperature", "trial",
        "standard_ok", "multi_ok", "nan_inf_ok", "overlap_ok",
        "orig_ns_o3", "new_ns_o3", "speedup_o3",
        "orig_ns_nat", "new_ns_nat", "speedup_nat",
        "detail",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for group, lp, temp, trial, cand, entry in targets:
            orig = ROOT / entry["file"]
            sres = run_strict_diff_test(orig, cand, entry["func"], entry["arrays"])
            sp_o3 = sp_nat = orig_o3 = new_o3 = orig_nat = new_nat = ""
            if sres["standard_ok"]:
                try:
                    t0 = benchmark_runtime_ns(orig, entry["func"], entry["arrays"], length=4096, reps=200, runs=5)
                    t1 = benchmark_runtime_ns(cand, entry["func"], entry["arrays"], length=4096, reps=200, runs=5)
                    orig_o3, new_o3, sp_o3 = f"{t0:.1f}", f"{t1:.1f}", f"{t0/max(t1,1e-6):.3f}"
                    tn0 = benchmark_runtime_ns(orig, entry["func"], entry["arrays"], length=4096, reps=200, runs=5, extra_flags=["-march=native"])
                    tn1 = benchmark_runtime_ns(cand, entry["func"], entry["arrays"], length=4096, reps=200, runs=5, extra_flags=["-march=native"])
                    orig_nat, new_nat, sp_nat = f"{tn0:.1f}", f"{tn1:.1f}", f"{tn0/max(tn1,1e-6):.3f}"
                except Exception as exc:
                    sres["detail"] += f"bench_err:{exc}"
            row = {
                "group": group, "loop": lp, "temperature": temp, "trial": trial,
                "standard_ok": sres["standard_ok"],
                "multi_ok": sres["multi_ok"],
                "nan_inf_ok": sres["nan_inf_ok"],
                "overlap_ok": "" if sres["overlap_ok"] is None else sres["overlap_ok"],
                "orig_ns_o3": orig_o3, "new_ns_o3": new_o3, "speedup_o3": sp_o3,
                "orig_ns_nat": orig_nat, "new_ns_nat": new_nat, "speedup_nat": sp_nat,
                "detail": sres["detail"].strip(),
            }
            w.writerow(row)
            f.flush()
            print(f"{group:14s} {lp:6s} | multi={str(sres['multi_ok']):5s} | nan={str(sres['nan_inf_ok']):5s} | ovlp={str(row['overlap_ok']):5s} | sp_O3={sp_o3:>6s}x | sp_NAT={sp_nat:>6s}x | {row['detail']}")

    print(f"Done -> {out_csv}")


if __name__ == "__main__":
    main()

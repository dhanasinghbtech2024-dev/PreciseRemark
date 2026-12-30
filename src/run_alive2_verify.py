"""
run_alive2_verify.py

Formal translation validation using Alive2 (alive-tv, built against LLVM 18.1.8
+ Z3 4.13.3) on unique verified PURE_SOURCE winners across our experiments.

Because SMT reasoning over unbounded IEEE-754 loops is undecidable/intractable,
we follow Alive2 / LLM-Vectorizer practice by validating bounded concrete
instances (LEN=3, non-aliasing via `noalias` wrapper option AND aliasing
default wrapper!) compiled with `clang-18 -O1 -fno-strict-aliasing` so TBAA
metadata does not block translation.

Outputs results/alive2_verification.csv and summarizes CORRECT / INCORRECT
(with counterexample reasons like NaN/Inf or aliasing!) / TIMEOUT / ERROR.
"""

import csv
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALIVE_TV = Path.home() / "src_deps" / "alive2" / "build" / "alive-tv"


def build_wrapper_ll(src_file: Path, func: str, arrays: list[str],
                     int_arrays: list[str], ret_type: str, wrap_name: str,
                     len_val: int, noalias: bool, out_ll: Path) -> bool:
    code = src_file.read_text()
    qual = "float *restrict " if noalias else "float *"
    params = [f"{qual}{a}" for a in arrays] + [f"int *{ia}" for ia in int_arrays]
    args = ", ".join(arrays + int_arrays)
    call = f"{func}({len_val}, {args});" if ret_type == "void" else f"return {func}({len_val}, {args});"
    wrapped = f"#include <math.h>\n{code}\n{ret_type} {wrap_name}({', '.join(params)}) {{ {call} }}\n"
    with tempfile.NamedTemporaryFile(suffix=".c", mode="w", delete=False) as tf:
        tf.write(wrapped)
        c_path = Path(tf.name)
    try:
        r = subprocess.run(
            ["clang-18", "-O1", "-fno-strict-aliasing", "-emit-llvm", "-S",
             "-ffp-contract=off", str(c_path), "-o", str(out_ll)],
            capture_output=True, text=True, timeout=20,
        )
        if r.returncode != 0:
            return False
        # Make original kernel internal so Alive2 checks only src <-> tgt
        txt = out_ll.read_text()
        txt = re.sub(rf"^define\s+([^@]+)@{re.escape(func)}\(", r"define internal \1@" + func + "(", txt, flags=re.M)
        # Drop any remaining metadata annotations Alive2 v18 rejects (e.g., !tbaa)
        txt = re.sub(r",\s*!tbaa\s+!\d+", "", txt)
        out_ll.write_text(txt)
        return True
    finally:
        c_path.unlink(missing_ok=True)


def run_alive2_pair(orig: Path, new: Path, func: str, arrays: list[str],
                    int_arrays: list[str], ret_type: str,
                    len_val: int = 3, noalias: bool = True, smt_to: int = 12000) -> dict:
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        ll1 = tdir / "orig.ll"
        ll2 = tdir / "new.ll"
        ok1 = build_wrapper_ll(orig, func, arrays, int_arrays, ret_type, "src", len_val, noalias, ll1)
        ok2 = build_wrapper_ll(new, func, arrays, int_arrays, ret_type, "tgt", len_val, noalias, ll2)
        if not (ok1 and ok2):
            return {"status": "COMPILE_ERR", "detail": "clang -emit-llvm failed"}
        # Combine into one LL module? No, alive-tv takes two files and pairs src<->tgt via --src-fn/--tgt-fn!
        try:
            r = subprocess.run(
                [
                    str(ALIVE_TV),
                    "--disable-undef-input",
                    "--disable-poison-input",
                    f"--smt-to={smt_to}",
                    f"--src-unroll={len_val + 1}",
                    f"--tgt-unroll={len_val + 1}",
                    "--quiet",
                    str(ll1), str(ll2),
                ],
                capture_output=True, text=True, timeout=30,
            )
            out = (r.stdout + "\n" + r.stderr).strip()
        except subprocess.TimeoutExpired:
            return {"status": "TIMEOUT", "detail": "wall timeout 30s"}

        if "1 correct transformations" in out:
            return {"status": "CORRECT", "detail": "bounded LEN=" + str(len_val) + (" noalias" if noalias else " aliasing")}
        if "1 incorrect transformations" in out:
            # Extract concise counterexample / reason
            reason = ""
            for ln in out.splitlines():
                if any(k in ln for k in ("ERROR:", "Mismatch", "Source is more defined", "Target is more poisonous", "Value mismatch")):
                    reason = ln.strip()[:140]
                    break
            return {"status": "INCORRECT", "detail": reason or "transformation unsound"}
        if "1 failed-to-prove" in out:
            return {"status": "TIMEOUT", "detail": "SMT timeout / failed-to-prove"}
        # Check error
        err_line = next((ln.strip() for ln in out.splitlines() if "ERROR:" in ln), out[:120].replace("\n", " "))
        return {"status": "ERROR", "detail": err_line[:140]}


def pick_unique_winners(csv_path: Path, gen_dir: Path, cond: str, label: str, manifest: dict):
    rows = []
    seen = set()
    if not csv_path.exists():
        return rows
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if r["condition"] != cond or r["pure_source_ok"].lower() != "true":
                continue
            lp = r["loop"]
            if lp in seen or lp not in manifest:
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
    # Deduplicate by loop on 3.5-lite_v3 first, test all winners
    print(f"Running Alive2 (bounded LEN=3) on {len(targets)} unique PURE_SOURCE winners...", flush=True)
    out_csv = ROOT / "results" / "alive2_verification.csv"
    fields = ["group", "loop", "temp", "trial", "noalias_status", "noalias_detail", "alias_status", "alias_detail"]
    counts_na, counts_al = {}, {}
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for group, lp, temp, trial, cand, entry in targets:
            orig = ROOT / entry["file"]
            na = run_alive2_pair(orig, cand, entry["func"], entry["arrays"], entry.get("int_arrays", []), entry.get("return_type", "void"), len_val=3, noalias=True)
            al = run_alive2_pair(orig, cand, entry["func"], entry["arrays"], entry.get("int_arrays", []), entry.get("return_type", "void"), len_val=3, noalias=False)
            counts_na[na["status"]] = counts_na.get(na["status"], 0) + 1
            counts_al[al["status"]] = counts_al.get(al["status"], 0) + 1
            w.writerow({
                "group": group, "loop": lp, "temp": temp, "trial": trial,
                "noalias_status": na["status"], "noalias_detail": na["detail"],
                "alias_status": al["status"], "alias_detail": al["detail"],
            })
            f.flush()
            print(f"{group:12s} {lp:6s} | noalias={na['status']:9s} ({na['detail'][:50]}) | alias={al['status']:9s} ({al['detail'][:40]})", flush=True)
    print("\nSUMMARY (noalias):", counts_na, flush=True)
    print("SUMMARY (aliasing):", counts_al, flush=True)


if __name__ == "__main__":
    main()

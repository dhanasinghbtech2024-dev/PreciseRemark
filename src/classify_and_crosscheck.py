"""
classify_and_crosscheck.py

For every extracted loop:
  1. checks whether Clang -O3 (unmodified) already vectorizes it -- same
     "baseline hard vs already-solved" check we did by hand for the
     original 5 loops, now automated for the full set.
  2. runs the Python generator (Layer 1) and the compiler pass (Layer 2)
     and records how many dependences each reports, as a coverage /
     agreement cross-check at scale.
Writes data/loops_large.json enriched with this metadata, and prints a
summary table.
"""
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "compiler" / "PreciseRemarks.so"


def baseline_vectorizes(path: str) -> bool:
    r = subprocess.run(
        ["clang", "-O3", "-c", "-Rpass=loop-vectorize", "-o", "/dev/null", path],
        capture_output=True, text=True,
    )
    return "vectorized loop" in (r.stdout + r.stderr)


def python_generator_count(path: str) -> int:
    r = subprocess.run(
        ["python3", str(ROOT / "src" / "remark_generator.py"), path],
        capture_output=True, text=True,
    )
    return r.stdout.count("assumed ")


def compiler_pass_count(path: str) -> int:
    r = subprocess.run(
        ["clang", "-O3", "-fno-discard-value-names", f"-fpass-plugin={PLUGIN}",
         "-Rpass-analysis=precise-remarks", "-c", "-o", "/dev/null", path],
        capture_output=True, text=True,
    )
    return (r.stdout + r.stderr).count("assumed ")


def main():
    manifest_path = ROOT / "data" / "loops_large.json"
    loops = json.loads(manifest_path.read_text())

    hard, solved = 0, 0
    py_only, pass_only, both, neither = 0, 0, 0, 0
    for entry in loops:
        path = str(ROOT / entry["file"]) if not entry["file"].startswith("data") else str(ROOT / entry["file"])
        path = entry["file"] if Path(entry["file"]).exists() else str(ROOT / entry["file"])
        bv = baseline_vectorizes(path)
        pc = python_generator_count(path)
        cc = compiler_pass_count(path)
        entry["baseline_vectorizes"] = bv
        entry["python_remark_count"] = pc
        entry["compiler_pass_remark_count"] = cc
        entry["role"] = "already_solved" if bv else "hard_evidence"
        hard += not bv; solved += bv
        if pc and cc: both += 1
        elif pc and not cc: py_only += 1
        elif cc and not pc: pass_only += 1
        else: neither += 1

    manifest_path.write_text(json.dumps(loops, indent=2))

    print(f"Total loops: {len(loops)}")
    print(f"  baseline already vectorizes (documented caveat): {solved}")
    print(f"  baseline FAILS to vectorize (real evidence loops): {hard}")
    print()
    print("Remark coverage agreement (of the loops the COMPILER PASS flags as hard,")
    print("how often does the narrower Python pattern-matcher also catch it):")
    print(f"  both tools found >=1 dependence : {both}")
    print(f"  only compiler pass found one    : {pass_only}")
    print(f"  only python generator found one : {py_only}")
    print(f"  neither found one                : {neither}")
    print()
    hard_loops = [e["name"] for e in loops if not e["baseline_vectorizes"]]
    print(f"Hard loops ({len(hard_loops)}): {', '.join(hard_loops)}")


if __name__ == "__main__":
    main()

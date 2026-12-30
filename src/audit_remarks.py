"""
audit_remarks.py

Dumps every PreciseRemarks emission across:
  - data/loops_hard46_v3.json (46 TSVC loops)
  - data/loops_restored11.json (11 restored TSVC loops)
  - data/loops_heldout_o3.json (11 held-out PolyBench/HPC kernels)
into results/remark_audit_dump.txt so every remark can be manually verified
for diagnostic accuracy (not merely coverage).
"""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "compiler" / "PreciseRemarks.so"


def get_remarks(c_file: Path, extra_flags=None):
    flags = list(extra_flags or [])
    r = subprocess.run(
        ["clang-18", "-O3", *flags, "-g", "-fno-discard-value-names",
         f"-fpass-plugin={PLUGIN}", "-Rpass-analysis=precise-remarks",
         "-c", "-o", os.devnull, str(c_file)],
        capture_output=True, text=True,
    )
    return [ln.split(" [-Rpass", 1)[0].strip()
            for ln in (r.stdout + r.stderr).splitlines() if "remark:" in ln]


def dump_manifest(out_f, title: str, path: Path, flags=None):
    data = json.loads(path.read_text())
    out_f.write(f"\n{'='*80}\n{title} ({len(data)} kernels)\n{'='*80}\n")
    covered = 0
    for e in data:
        rems = get_remarks(ROOT / e["file"], flags)
        if rems:
            covered += 1
        out_f.write(f"\n[{e['name']}] ({len(rems)} remark(s))\n")
        for r in rems:
            out_f.write(f"  {r}\n")
    out_f.write(f"\n>> Coverage: {covered}/{len(data)}\n")
    print(f"{title}: {covered}/{len(data)}")


def main():
    out = ROOT / "results" / "remark_audit_dump.txt"
    with open(out, "w") as f:
        dump_manifest(f, "TSVC HARD-46 (-O3)", ROOT / "data" / "loops_hard46_v3.json")
        dump_manifest(f, "TSVC RESTORED-11 (-O3)", ROOT / "data" / "loops_restored11.json")
        dump_manifest(f, "HELDOUT-11 (-O3)", ROOT / "data" / "loops_heldout_o3.json")
        dump_manifest(f, "TSVC NATIVE-HARD-43 (-O3 -march=native)", ROOT / "data" / "loops_native_hard43.json", ["-march=native"])
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

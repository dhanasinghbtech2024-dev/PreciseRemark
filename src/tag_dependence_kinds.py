"""
tag_dependence_kinds.py -- runs the compiler pass on every loop in a manifest
and records the PRIMARY dependence kind it reports (write-after-read /
read-after-write / write-after-write / unknown-direction), so
plot_results.py can group success rates by kind the way the paper's Table 2
groups by remark type. Loops with no dependence get kind = null and are
excluded from that figure, same as the paper implicitly does (it only
tabulates remark types that actually occur).
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

from compiler_config import get_cc

ROOT = Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "compiler" / "PreciseRemarks.so"
KIND_RE = re.compile(r"assumed ([\w-]+) (?:dependence|blocker)")


def primary_kind(path: str) -> str | None:
    r = subprocess.run(
        [get_cc(), "-O3", "-g", "-fno-discard-value-names", f"-fpass-plugin={PLUGIN}",
         "-Rpass-analysis=precise-remarks", "-c", "-o", "/dev/null", path],
        capture_output=True, text=True,
    )
    m = KIND_RE.search(r.stdout + r.stderr)
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/loops_hard46_clean.json")
    args = ap.parse_args()
    path = ROOT / args.manifest if not Path(args.manifest).exists() else Path(args.manifest)
    loops = json.loads(path.read_text())
    counts = {}
    for e in loops:
        k = primary_kind(e["file"])
        e["dependence_kind"] = k
        counts[k] = counts.get(k, 0) + 1
    path.write_text(json.dumps(loops, indent=2))
    print(f"Tagged {len(loops)} loops in {path}")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

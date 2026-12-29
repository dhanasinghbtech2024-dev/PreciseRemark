"""
vectorize_check.py

Determines whether Clang successfully auto-vectorized the rewritten loop,
by compiling with -O3 -Rpass=loop-vectorize (and SLP) and scanning the
diagnostic output for a "vectorized loop" success message. This mirrors
the paper's use of "optimization records" to check vectorization success.

Usage:
    python3 vectorize_check.py path/to/rewritten.c
"""

import os
import re
import subprocess
import sys
from pathlib import Path

from compiler_config import get_cc


VECTORIZED_PATTERNS = [
    r"vectorized loop",
    r"loop vectorized",
]


def check_vectorized(c_path: Path, extra_flags=None, cc: str | None = None) -> dict:
    flags = extra_flags or []
    compiler = get_cc(cc)
    # NOTE: passing -Rpass multiple times causes Clang to only honor the
    # LAST occurrence (it does not union them) -- confirmed empirically.
    # Combine into a single regex alternation instead.
    result = subprocess.run(
        [
            compiler, "-O3", "-c",
            "-Rpass=loop-vectorize|slp-vectorizer",
            "-Rpass-missed=loop-vectorize",
            *flags,
            "-o", os.devnull,
            str(c_path),
        ],
        capture_output=True, text=True,
    )
    combined = result.stdout + result.stderr
    vectorized = any(re.search(p, combined, re.IGNORECASE) for p in VECTORIZED_PATTERNS)
    compiled = result.returncode == 0
    return {
        "compiled": compiled,
        "vectorized": vectorized and compiled,
        "raw_output": combined,
    }


def main():
    if len(sys.argv) != 2:
        print("usage: python3 vectorize_check.py path/to/rewritten.c")
        sys.exit(1)
    res = check_vectorized(Path(sys.argv[1]))
    print(f"compiled={res['compiled']} vectorized={res['vectorized']}")
    if not res["vectorized"]:
        print("--- compiler output ---")
        print(res["raw_output"])


if __name__ == "__main__":
    main()

"""
diff_test.py

Differential testing: compiles the ORIGINAL loop and the AGENT-REWRITTEN
loop into standalone test drivers, runs both on the same randomized
inputs, and checks that outputs match (within a numeric tolerance). This
is how the paper validates that a "successful" vectorization did not
silently break program semantics (Section 3, footnote 1).

ASSUMPTIONS (for the 15-day scope):
  - Each loop is wrapped as a function with signature:
        void FUNC(int LEN, float *a, float *b, ...)
    matching TSVC's convention, with `a` as the primary output array.
  - You supply the function name and array argument count via CLI.
    For more complex TSVC kernels you will need to adapt the driver
    template below (marked TEMPLATE) to match the specific signature.

Usage:
    python3 diff_test.py --func s112 --original data/s000_sample.c \
        --rewritten out/s000_rewritten.c --len 1000 --arrays a b
"""

import argparse
import ctypes
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from compiler_config import get_cc


DRIVER_TEMPLATE = """
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern void {func}(int LEN, {array_params});

int main() {{
    int LEN = {length};
    {array_decls}
    {func}(LEN, {array_args});
    {array_dump}
    return 0;
}}
"""


def build_and_run(source_path: Path, func: str, arrays: list[str], length: int,
                   seed: int, workdir: Path, cc: str | None = None) -> list[float]:
    array_params = ", ".join(f"float *{a}" for a in arrays)
    array_args = ", ".join(arrays)
    array_decls_lines = []
    for idx, a in enumerate(arrays):
        array_decls_lines.append(f"float {a}[{length}];")
        array_decls_lines.append(
            f"for (int i = 0; i < {length}; i++) {a}[i] = "
            f"(float)(({seed} + i * {idx + 1}) % 97) / 7.0f;"
        )
    # Dump ALL float arrays so silent corruption of secondary output arrays
    # (e.g. b[i] in s1213/s221/s3251) is caught by differential testing.
    dump_path = workdir / "output.bin"
    dump_path_c = str(dump_path).replace("\\", "/")
    fwrite_lines = "\n    ".join(
        f'fwrite({a}, sizeof(float), {length}, fp);' for a in arrays
    )
    array_dump = (
        f'FILE *fp = fopen("{dump_path_c}", "wb");\n'
        f'    {fwrite_lines}\n'
        f'    fclose(fp);'
    )

    driver_src = DRIVER_TEMPLATE.format(
        func=func,
        array_params=array_params,
        array_args=array_args,
        length=length,
        array_decls="\n    ".join(array_decls_lines),
        array_dump=array_dump,
    )

    driver_path = workdir / "driver.c"
    driver_path.write_text(driver_src)

    binary_name = "test_bin.exe" if sys.platform == "win32" else "test_bin"
    binary_path = workdir / binary_name
    compiler = get_cc(cc)
    compile_cmd = [compiler, "-O3", str(source_path), str(driver_path), "-o", str(binary_path), "-lm"]
    result = subprocess.run(compile_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        # Fallback to gcc if clang cannot find standard libraries (e.g. MinGW environment on Windows)
        fallback_cmd = ["gcc", "-O3", str(source_path), str(driver_path), "-o", str(binary_path), "-lm"]
        result = subprocess.run(fallback_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Compile failed:\n{result.stderr}")

    try:
        run_result = subprocess.run([str(binary_path)], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Execution timed out after 20s (possible infinite loop in rewritten code)")
    if run_result.returncode != 0:
        raise RuntimeError(f"Execution failed:\n{run_result.stderr}")

    raw = dump_path.read_bytes()
    n = len(raw) // 4
    return list(ctypes.cast(raw, ctypes.POINTER(ctypes.c_float * n)).contents)


def compare(a: list[float], b: list[float], tol: float = 1e-3) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= tol * max(1.0, abs(x)) for x, y in zip(a, b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", required=True)
    parser.add_argument("--original", required=True)
    parser.add_argument("--rewritten", required=True)
    parser.add_argument("--arrays", nargs="+", required=True,
                         help="Array parameter names, primary output array FIRST")
    parser.add_argument("--len", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
        orig_out = build_and_run(Path(args.original), args.func, args.arrays,
                                  args.len, args.seed, Path(tmp1))
        rewritten_out = build_and_run(Path(args.rewritten), args.func, args.arrays,
                                       args.len, args.seed, Path(tmp2))

    matches = compare(orig_out, rewritten_out)
    print(f"semantically_equivalent={matches}")
    if not matches:
        print("Sample mismatch (first 10 elements):")
        print("original: ", orig_out[:10])
        print("rewritten:", rewritten_out[:10])
        sys.exit(1)


if __name__ == "__main__":
    main()

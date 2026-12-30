"""
diff_test.py

Hardened differential testing and runtime benchmarking for TSVC and PolyBench
kernels:
  - Compares ALL float array parameters (not just arrays[0])
  - Supports void AND float-returning reduction/search kernels
  - Supports int * index arrays (e.g. s442's indx[])
  - Always includes <math.h> (e.g. sinf/cosf in s451)
  - Hardened checks (--strict):
      1. Multi-seed & multi-size (LEN=127, 1000, 1024; seeds 42, 7, 1337)
      2. IEEE-754 NaN/Inf edge-case check (catches 0 * Inf = NaN masking bugs!)
      3. Overlapping/aliased buffer check (when >= 2 float arrays)
  - Runtime microbenchmarking via CLOCK_MONOTONIC (--bench)
"""

import argparse
import ctypes
import math
import subprocess
import sys
import tempfile
from pathlib import Path

from compiler_config import get_cc


def _c_sig(func: str, arrays: list[str], int_arrays: list[str], return_type: str) -> str:
    params = ["int LEN"] + [f"float *{a}" for a in arrays] + [f"int *{a}" for a in int_arrays]
    return f"extern {return_type} {func}({', '.join(params)});"


def _init_array_code(arrays: list[str], int_arrays: list[str], length: int,
                     seed: int, mode: str = "normal", overlap: bool = False) -> str:
    lines = []
    if overlap and len(arrays) >= 2:
        # Allocate one shared buffer and alias adjacent float arrays by offset +1.
        total = length + len(arrays) + 4
        lines.append(f"float _shared[{total}];")
        lines.append(
            f"for (int i = 0; i < {total}; i++) "
            f"_shared[i] = (float)(({seed} + i * 3) % 97 - 40) / 7.0f;"
        )
        for idx, a in enumerate(arrays):
            lines.append(f"float *{a} = _shared + {idx};")
    else:
        for idx, a in enumerate(arrays):
            lines.append(f"float {a}[{length}];")
            if mode == "nan_inf":
                lines.append(
                    f"for (int i = 0; i < {length}; i++) {{\n"
                    f"        int _m = ({seed} + i + {idx}) % 11;\n"
                    f"        if (_m == 0) {a}[i] = INFINITY;\n"
                    f"        else if (_m == 1) {a}[i] = -INFINITY;\n"
                    f"        else if (_m == 2) {a}[i] = NAN;\n"
                    f"        else if (_m == 3) {a}[i] = -0.0f;\n"
                    f"        else {a}[i] = (float)(({seed} + i * {idx + 1}) % 97 - 48) / 7.0f;\n"
                    f"    }}"
                )
            elif mode == "neg_pos":
                lines.append(
                    f"for (int i = 0; i < {length}; i++) {a}[i] = "
                    f"(float)(({seed} + i * {idx + 3}) % 97 - 48) / 7.0f;"
                )
            else:
                lines.append(
                    f"for (int i = 0; i < {length}; i++) {a}[i] = "
                    f"(float)(({seed} + i * {idx + 1}) % 97) / 7.0f;"
                )
    for idx, ia in enumerate(int_arrays):
        lines.append(f"int {ia}[{length}];")
        # s442 switch handles values 1..4; keep 1..4 deterministic range
        lines.append(
            f"for (int i = 0; i < {length}; i++) "
            f"{ia}[i] = (({seed} + i * {idx + 5}) % 4) + 1;"
        )
    return "\n    ".join(lines)


def _compile_driver(source_path: Path, driver_src: str, workdir: Path,
                    cc: str | None = None, extra_flags: list[str] | None = None) -> Path:
    driver_path = workdir / "driver.c"
    driver_path.write_text(driver_src)
    binary_name = "test_bin.exe" if sys.platform == "win32" else "test_bin"
    binary_path = workdir / binary_name
    compiler = get_cc(cc)
    flags = list(extra_flags or [])
    # Always pass -include math.h so standalone C files calling sinf/cosf compile cleanly
    cmd = [compiler, "-O3", *flags, "-include", "math.h",
           str(source_path), str(driver_path), "-o", str(binary_path), "-lm"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        fallback = ["gcc", "-O3", *flags, "-include", "math.h",
                    str(source_path), str(driver_path), "-o", str(binary_path), "-lm"]
        result = subprocess.run(fallback, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Compile failed:\n{result.stderr}")
    return binary_path


def build_and_run(source_path: Path, func: str, arrays: list[str], length: int,
                  seed: int, workdir: Path, cc: str | None = None,
                  int_arrays: list[str] | None = None,
                  return_type: str = "void",
                  mode: str = "normal",
                  overlap: bool = False,
                  extra_flags: list[str] | None = None) -> list[float]:
    int_arrays = list(int_arrays or [])
    all_args = ", ".join(arrays + int_arrays)
    dump_path = workdir / "output.bin"
    dump_path_c = str(dump_path).replace("\\", "/")

    call_stmt = (
        f"{func}(LEN, {all_args});"
        if return_type == "void"
        else f"float _ret = {func}(LEN, {all_args});"
    )
    ret_write = "" if return_type == "void" else "fwrite(&_ret, sizeof(float), 1, fp);\n    "
    if overlap and len(arrays) >= 2:
        total = length + len(arrays) + 4
        fwrite_lines = f'fwrite(_shared, sizeof(float), {total}, fp);'
    else:
        fwrite_lines = "\n    ".join(
            f'fwrite({a}, sizeof(float), {length}, fp);' for a in arrays
        )

    driver_src = f"""
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

{_c_sig(func, arrays, int_arrays, return_type)}

int main(void) {{
    int LEN = {length};
    {_init_array_code(arrays, int_arrays, length, seed, mode=mode, overlap=overlap)}
    {call_stmt}
    FILE *fp = fopen("{dump_path_c}", "wb");
    if (!fp) return 2;
    {ret_write}{fwrite_lines}
    fclose(fp);
    return 0;
}}
"""
    binary_path = _compile_driver(source_path, driver_src, workdir, cc=cc, extra_flags=extra_flags)
    try:
        run_result = subprocess.run([str(binary_path)], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        raise RuntimeError("Execution timed out after 20s (possible infinite loop in rewritten code)")
    if run_result.returncode != 0:
        raise RuntimeError(f"Execution failed (rc={run_result.returncode}):\n{run_result.stderr}")

    raw = dump_path.read_bytes()
    n = len(raw) // 4
    return list(ctypes.cast(raw, ctypes.POINTER(ctypes.c_float * n)).contents)


def compare(a: list[float], b: list[float], tol: float = 1e-3, nan_strict: bool = False) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        xn, yn = math.isnan(x), math.isnan(y)
        if xn or yn:
            if nan_strict:
                if not (xn and yn):
                    return False
                continue
            return False
        xi, yi = math.isinf(x), math.isinf(y)
        if xi or yi:
            if not (xi and yi and (x > 0) == (y > 0)):
                return False
            continue
        if abs(x - y) > tol * max(1.0, abs(x)):
            return False
    return True


def run_strict_diff_test(original: Path, rewritten: Path, func: str,
                         arrays: list[str], int_arrays: list[str] | None = None,
                         return_type: str = "void",
                         extra_flags: list[str] | None = None,
                         cc: str | None = None) -> dict:
    """Runs standard, multi-size/seed, NaN/Inf, and overlapping-buffer checks."""
    int_arrays = list(int_arrays or [])
    res = {
        "standard_ok": False,
        "multi_ok": False,
        "nan_inf_ok": False,
        "overlap_ok": None,  # None if <2 float arrays
        "detail": "",
    }
    try:
        # 1. Standard check (matches v2/v3 protocol)
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            o = build_and_run(original, func, arrays, 1000, 42, Path(t1), cc=cc,
                              int_arrays=int_arrays, return_type=return_type,
                              extra_flags=extra_flags)
            r = build_and_run(rewritten, func, arrays, 1000, 42, Path(t2), cc=cc,
                              int_arrays=int_arrays, return_type=return_type,
                              extra_flags=extra_flags)
        res["standard_ok"] = compare(o, r)

        # 2. Multi-size & multi-seed check (includes odd LEN=127 & signed inputs)
        multi_pass = True
        for length, seed, mode in [(127, 7, "neg_pos"), (1024, 1337, "neg_pos"), (513, 99, "normal")]:
            with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
                o = build_and_run(original, func, arrays, length, seed, Path(t1), cc=cc,
                                  int_arrays=int_arrays, return_type=return_type,
                                  mode=mode, extra_flags=extra_flags)
                r = build_and_run(rewritten, func, arrays, length, seed, Path(t2), cc=cc,
                                  int_arrays=int_arrays, return_type=return_type,
                                  mode=mode, extra_flags=extra_flags)
            if not compare(o, r):
                multi_pass = False
                res["detail"] += f"multi_fail(LEN={length},seed={seed}) "
                break
        res["multi_ok"] = multi_pass

        # 3. IEEE-754 NaN/Inf edge-case check (catches 0 * Inf = NaN!)
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            o = build_and_run(original, func, arrays, 128, 17, Path(t1), cc=cc,
                              int_arrays=int_arrays, return_type=return_type,
                              mode="nan_inf", extra_flags=extra_flags)
            r = build_and_run(rewritten, func, arrays, 128, 17, Path(t2), cc=cc,
                              int_arrays=int_arrays, return_type=return_type,
                              mode="nan_inf", extra_flags=extra_flags)
        res["nan_inf_ok"] = compare(o, r, nan_strict=True)
        if not res["nan_inf_ok"]:
            res["detail"] += "nan_inf_fail "

        # 4. Overlapping/aliased buffer check (when >= 2 float arrays)
        if len(arrays) >= 2:
            with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
                o = build_and_run(original, func, arrays, 256, 23, Path(t1), cc=cc,
                                  int_arrays=int_arrays, return_type=return_type,
                                  overlap=True, extra_flags=extra_flags)
                r = build_and_run(rewritten, func, arrays, 256, 23, Path(t2), cc=cc,
                                  int_arrays=int_arrays, return_type=return_type,
                                  overlap=True, extra_flags=extra_flags)
            res["overlap_ok"] = compare(o, r, nan_strict=True)
            if not res["overlap_ok"]:
                res["detail"] += "overlap_fail "
    except Exception as exc:
        res["detail"] += f"error: {exc}"
    return res


def benchmark_runtime_ns(source_path: Path, func: str, arrays: list[str],
                         length: int = 8192, reps: int = 200, runs: int = 5,
                         int_arrays: list[str] | None = None,
                         return_type: str = "void",
                         extra_flags: list[str] | None = None,
                         cc: str | None = None) -> float:
    """Measures median kernel execution time in nanoseconds using CLOCK_MONOTONIC."""
    int_arrays = list(int_arrays or [])
    all_args = ", ".join(arrays + int_arrays)
    call_stmt = (
        f"{func}(LEN, {all_args});"
        if return_type == "void"
        else f"sink += {func}(LEN, {all_args});"
    )
    sink_decl = "" if return_type == "void" else "volatile float sink = 0.0f;"
    sink_touch = f"volatile float _s = {arrays[0]}[LEN - 1]; (void)_s;"
    driver_src = f"""
#define _POSIX_C_SOURCE 199309L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

{_c_sig(func, arrays, int_arrays, return_type)}

static int cmp_double(const void *p, const void *q) {{
    double a = *(const double *)p, b = *(const double *)q;
    return (a > b) - (a < b);
}}

int main(void) {{
    int LEN = {length};
    {_init_array_code(arrays, int_arrays, length, 42, mode="neg_pos")}
    {sink_decl}
    // Warmup
    for (int w = 0; w < 20; w++) {{ {call_stmt} }}
    double times[{runs}];
    for (int r = 0; r < {runs}; r++) {{
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int k = 0; k < {reps}; k++) {{ {call_stmt} }}
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ns = (double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec);
        times[r] = ns / {reps};
    }}
    {sink_touch}
    qsort(times, {runs}, sizeof(double), cmp_double);
    printf("%.2f\\n", times[{runs // 2}]);
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as td:
        bin_path = _compile_driver(source_path, driver_src, Path(td), cc=cc, extra_flags=extra_flags)
        out = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            raise RuntimeError(f"Benchmark failed: {out.stderr}")
        return float(out.stdout.strip())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", required=True)
    parser.add_argument("--original", required=True)
    parser.add_argument("--rewritten", required=True)
    parser.add_argument("--arrays", nargs="+", required=True)
    parser.add_argument("--int-arrays", nargs="*", default=[])
    parser.add_argument("--return-type", default="void", choices=["void", "float"])
    parser.add_argument("--len", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--flag", action="append", default=[])
    args = parser.parse_args()

    if args.strict:
        res = run_strict_diff_test(
            Path(args.original), Path(args.rewritten), args.func,
            args.arrays, args.int_arrays, args.return_type, extra_flags=args.flag,
        )
        print(res)
        if not (res["standard_ok"] and res["multi_ok"] and res["nan_inf_ok"]):
            sys.exit(1)
    else:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            orig_out = build_and_run(Path(args.original), args.func, args.arrays,
                                      args.len, args.seed, Path(tmp1),
                                      int_arrays=args.int_arrays, return_type=args.return_type,
                                      extra_flags=args.flag)
            rewritten_out = build_and_run(Path(args.rewritten), args.func, args.arrays,
                                           args.len, args.seed, Path(tmp2),
                                           int_arrays=args.int_arrays, return_type=args.return_type,
                                           extra_flags=args.flag)
        matches = compare(orig_out, rewritten_out)
        print(f"semantically_equivalent={matches}")
        if not matches:
            sys.exit(1)

    if args.bench:
        t_orig = benchmark_runtime_ns(Path(args.original), args.func, args.arrays,
                                      int_arrays=args.int_arrays, return_type=args.return_type,
                                      extra_flags=args.flag)
        t_new = benchmark_runtime_ns(Path(args.rewritten), args.func, args.arrays,
                                     int_arrays=args.int_arrays, return_type=args.return_type,
                                     extra_flags=args.flag)
        print(f"orig_ns={t_orig:.1f} new_ns={t_new:.1f} speedup={t_orig / max(t_new, 1e-6):.3f}x")


if __name__ == "__main__":
    main()

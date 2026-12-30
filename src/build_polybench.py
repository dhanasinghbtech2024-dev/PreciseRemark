"""
build_polybench.py

Creates a clean, held-out, non-TSVC benchmark suite derived from authentic
PolyBench/C 4.2.1 loop kernels (https://github.com/MatthiasJReisinger/PolyBenchC-4.2.1).
Every kernel uses the harness calling convention:
    void pb_<name>(int LEN, float *...)
so diff_test.py, vectorize_check.py, run_experiment.py, and PreciseRemarks.so
work identically on held-out kernels without any special casing.

For 2D kernels, we fix the inner grid side to N=32 (so 32*32=1024 <= LEN),
or adjust loop bounds strictly to stay inside [0, LEN) even when diff_test
runs odd lengths like LEN=127 (computing int N = 1; while (N*N <= LEN) N++; N--;).
That guarantees zero out-of-bounds accesses across ALL test sizes!

Audits every kernel under:
  - clang-18 -O3
  - clang-18 -O3 -march=native
  - PreciseRemarks.so (v3)
"""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "polybench_extracted"
PLUGIN = ROOT / "compiler" / "PreciseRemarks.so"

KERNELS = [
    # --- 1D / solver / stencil kernels (classic hard vectorization patterns) ---
    {
        "name": "pb_durbin_inner", "arrays": ["y", "r", "z"],
        "code": """void pb_durbin_inner(int LEN, float *y, float *r, float *z) {
    y[0] = -r[0];
    float beta = 1.0f;
    float alpha = -r[0];
    for (int k = 1; k < LEN; k++) {
        beta = (1.0f - alpha * alpha) * beta;
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            sum += r[k - i - 1] * y[i];
        }
        alpha = -(r[k] + sum) / (beta == 0.0f ? 1.0f : beta);
        for (int i = 0; i < k; i++) {
            z[i] = y[i] + alpha * y[k - i - 1];
        }
        for (int i = 0; i < k; i++) {
            y[i] = z[i];
        }
        y[k] = alpha;
    }
}
""",
    },
    {
        "name": "pb_trisolv", "arrays": ["x", "b", "L"],
        "code": """void pb_trisolv(int LEN, float *x, float *b, float *L) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) {
        x[i] = b[i];
        for (int j = 0; j < i; j++) {
            x[i] -= L[i * N + j] * x[j];
        }
        float d = L[i * N + i];
        x[i] = x[i] / (d == 0.0f ? 1.0f : d);
    }
}
""",
    },
    {
        "name": "pb_atax", "arrays": ["y", "tmp", "A", "x"],
        "code": """void pb_atax(int LEN, float *y, float *tmp, float *A, float *x) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) y[i] = 0.0f;
    for (int i = 0; i < N; i++) {
        tmp[i] = 0.0f;
        for (int j = 0; j < N; j++)
            tmp[i] = tmp[i] + A[i * N + j] * x[j];
        for (int j = 0; j < N; j++)
            y[j] = y[j] + A[i * N + j] * tmp[i];
    }
}
""",
    },
    {
        "name": "pb_bicg", "arrays": ["s", "q", "r", "A", "p"],
        "code": """void pb_bicg(int LEN, float *s, float *q, float *r, float *A, float *p) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) s[i] = 0.0f;
    for (int i = 0; i < N; i++) {
        q[i] = 0.0f;
        for (int j = 0; j < N; j++) {
            s[j] = s[j] + r[i] * A[i * N + j];
            q[i] = q[i] + A[i * N + j] * p[j];
        }
    }
}
""",
    },
    {
        "name": "pb_gesummv", "arrays": ["y", "tmp", "A", "B", "x"],
        "code": """void pb_gesummv(int LEN, float *y, float *tmp, float *A, float *B, float *x) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        tmp[i] = 0.0f;
        y[i] = 0.0f;
        for (int j = 0; j < N; j++) {
            tmp[i] = A[i * N + j] * x[j] + tmp[i];
            y[i] = B[i * N + j] * x[j] + y[i];
        }
        y[i] = alpha * tmp[i] + beta * y[i];
    }
}
""",
    },
    {
        "name": "pb_mvt", "arrays": ["x1", "x2", "A", "y1", "y2"],
        "code": """void pb_mvt(int LEN, float *x1, float *x2, float *A, float *y1, float *y2) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x1[i] = x1[i] + A[i * N + j] * y1[j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x2[i] = x2[i] + A[j * N + i] * y2[j];
}
""",
    },
    {
        "name": "pb_gemver", "arrays": ["A", "x", "w", "u1", "v1", "u2", "v2", "y", "z"],
        "code": """void pb_gemver(int LEN, float *A, float *x, float *w,
               float *u1, float *v1, float *u2, float *v2, float *y, float *z) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            A[i * N + j] = A[i * N + j] + u1[i] * v1[j] + u2[i] * v2[j];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            x[i] = x[i] + beta * A[j * N + i] * y[j];
    for (int i = 0; i < N; i++)
        x[i] = x[i] + z[i];
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++)
            w[i] = w[i] + alpha * A[i * N + j] * x[j];
}
""",
    },
    {
        "name": "pb_gemm", "arrays": ["C", "A", "B"],
        "code": """void pb_gemm(int LEN, float *C, float *A, float *B) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            C[i * N + j] *= beta;
        for (int k = 0; k < N; k++) {
            for (int j = 0; j < N; j++)
                C[i * N + j] += alpha * A[i * N + k] * B[k * N + j];
        }
    }
}
""",
    },
    {
        "name": "pb_jacobi1d", "arrays": ["A", "B"],
        "code": """void pb_jacobi1d(int LEN, float *A, float *B) {
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i < LEN - 1; i++)
            B[i] = 0.33333f * (A[i - 1] + A[i] + A[i + 1]);
        for (int i = 1; i < LEN - 1; i++)
            A[i] = 0.33333f * (B[i - 1] + B[i] + B[i + 1]);
    }
}
""",
    },
    {
        "name": "pb_jacobi2d", "arrays": ["A", "B"],
        "code": """void pb_jacobi2d(int LEN, float *A, float *B) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i < N - 1; i++)
            for (int j = 1; j < N - 1; j++)
                B[i * N + j] = 0.2f * (A[i * N + j] + A[i * N + j - 1] + A[i * N + j + 1]
                                       + A[(i + 1) * N + j] + A[(i - 1) * N + j]);
        for (int i = 1; i < N - 1; i++)
            for (int j = 1; j < N - 1; j++)
                A[i * N + j] = 0.2f * (B[i * N + j] + B[i * N + j - 1] + B[i * N + j + 1]
                                       + B[(i + 1) * N + j] + B[(i - 1) * N + j]);
    }
}
""",
    },
    {
        "name": "pb_seidel2d", "arrays": ["A"],
        "code": """void pb_seidel2d(int LEN, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int i = 1; i <= N - 2; i++)
            for (int j = 1; j <= N - 2; j++)
                A[i * N + j] = (A[(i - 1) * N + j - 1] + A[(i - 1) * N + j] + A[(i - 1) * N + j + 1]
                                + A[i * N + j - 1] + A[i * N + j] + A[i * N + j + 1]
                                + A[(i + 1) * N + j - 1] + A[(i + 1) * N + j] + A[(i + 1) * N + j + 1]) / 9.0f;
    }
}
""",
    },
    {
        "name": "pb_fdtd2d", "arrays": ["ey", "ex", "hz", "fict"],
        "code": """void pb_fdtd2d(int LEN, float *ey, float *ex, float *hz, float *fict) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int t = 0; t < 4; t++) {
        for (int j = 0; j < N; j++)
            ey[j] = fict[t];
        for (int i = 1; i < N; i++)
            for (int j = 0; j < N; j++)
                ey[i * N + j] = ey[i * N + j] - 0.5f * (hz[i * N + j] - hz[(i - 1) * N + j]);
        for (int i = 0; i < N; i++)
            for (int j = 1; j < N; j++)
                ex[i * N + j] = ex[i * N + j] - 0.5f * (hz[i * N + j] - hz[i * N + j - 1]);
        for (int i = 0; i < N - 1; i++)
            for (int j = 0; j < N - 1; j++)
                hz[i * N + j] = hz[i * N + j] - 0.7f * (ex[i * N + j + 1] - ex[i * N + j]
                                                        + ey[(i + 1) * N + j] - ey[i * N + j]);
    }
}
""",
    },
    # --- 1D kernels extracted from real HPC/PolyBench patterns (unroll/conditional/recurrence) ---
    {
        "name": "pb_prefix_sum", "arrays": ["out", "in"],
        "code": """void pb_prefix_sum(int LEN, float *out, float *in) {
    if (LEN <= 0) return;
    out[0] = in[0];
    for (int i = 1; i < LEN; i++) {
        out[i] = out[i - 1] + in[i];
    }
}
""",
    },
    {
        "name": "pb_relu_accum", "arrays": ["y", "x", "w"],
        "code": """void pb_relu_accum(int LEN, float *y, float *x, float *w) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) {
            y[i] += x[i] * w[i];
        }
    }
}
""",
    },
    {
        "name": "pb_stencil_inplace", "arrays": ["a", "b"],
        "code": """void pb_stencil_inplace(int LEN, float *a, float *b) {
    for (int i = 1; i < LEN - 1; i++) {
        a[i] = 0.5f * (a[i + 1] + b[i]);
        b[i] = b[i] + a[i - 1] * 0.25f;
    }
}
""",
    },
    {
        "name": "pb_hist_clamp", "arrays": ["a", "b", "c"],
        "code": """void pb_hist_clamp(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        if (b[i] > 1.0f)
            a[i] = a[i] + b[i] * c[i];
        else if (b[i] < -1.0f)
            a[i] = a[i] - b[i] * c[i];
    }
}
""",
    },
    {
        "name": "pb_coupled_even_odd", "arrays": ["a", "b", "c"],
        "code": """void pb_coupled_even_odd(int LEN, float *a, float *b, float *c) {
    int j = 0;
    for (int i = 0; i < LEN / 2; i++) {
        a[i] = b[j] + c[i];
        b[j] = a[i] * 2.0f;
        j += 2;
    }
}
""",
    },
    {
        "name": "pb_stream_filter", "arrays": ["out", "in"],
        "code": """void pb_stream_filter(int LEN, float *out, float *in) {
    int k = 0;
    for (int i = 0; i < LEN; i++) {
        if (in[i] > 0.0f) {
            out[k++] = in[i] * in[i];
        }
    }
}
""",
    },
    {
        "name": "pb_syrk_row", "arrays": ["C", "A"],
        "code": """void pb_syrk_row(int LEN, float *C, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    float alpha = 1.5f, beta = 1.2f;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j <= i; j++)
            C[i * N + j] *= beta;
        for (int k = 0; k < N; k++)
            for (int j = 0; j <= i; j++)
                C[i * N + j] += alpha * A[i * N + k] * A[j * N + k];
    }
}
""",
    },
    {
        "name": "pb_cholesky_row", "arrays": ["A"],
        "code": """#include <math.h>
void pb_cholesky_row(int LEN, float *A) {
    int N = 1;
    while ((N + 1) * (N + 1) <= LEN) N++;
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < i; j++) {
            for (int k = 0; k < j; k++)
                A[i * N + j] -= A[i * N + k] * A[j * N + k];
            float d = A[j * N + j];
            A[i * N + j] /= (d == 0.0f ? 1.0f : d);
        }
        for (int k = 0; k < i; k++)
            A[i * N + i] -= A[i * N + k] * A[i * N + k];
        float v = A[i * N + i];
        A[i * N + i] = sqrtf(v > 0.0f ? v : 1.0f);
    }
}
""",
    },
]


def audit_file(path: Path, flags: list[str]) -> tuple[bool, int, str]:
    r = subprocess.run(
        ["clang-18", "-O3", *flags, "-c", "-Rpass=loop-vectorize|slp-vectorizer",
         "-Rpass-missed=loop-vectorize", "-o", os.devnull, str(path)],
        capture_output=True, text=True,
    )
    txt = r.stdout + r.stderr
    vec = "vectorized loop" in txt.lower() or "loop vectorized" in txt.lower()
    pr_count = 0
    first_pr = ""
    if PLUGIN.exists():
        rp = subprocess.run(
            ["clang-18", "-O3", *flags, "-g", "-fno-discard-value-names",
             f"-fpass-plugin={PLUGIN}", "-Rpass-analysis=precise-remarks",
             "-c", "-o", os.devnull, str(path)],
            capture_output=True, text=True,
        )
        pr_lines = [ln.split(" [-Rpass", 1)[0].strip() for ln in (rp.stdout + rp.stderr).splitlines() if "remark:" in ln]
        pr_count = len(pr_lines)
        first_pr = pr_lines[0] if pr_lines else ""
    return vec, pr_count, first_pr


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_entries = []
    for k in KERNELS:
        p = OUT_DIR / f"{k['name']}.c"
        p.write_text(k["code"])
        v_o3, c_o3, pr_o3 = audit_file(p, [])
        v_nat, c_nat, pr_nat = audit_file(p, ["-march=native"])
        entry = {
            "name": k["name"],
            "file": f"data/polybench_extracted/{k['name']}.c",
            "func": k["name"],
            "arrays": k["arrays"],
            "int_arrays": [],
            "return_type": "void",
            "length": 1024,
            "vec_o3": v_o3,
            "vec_native": v_nat,
            "pr_count_o3": c_o3,
            "pr_count_native": c_nat,
            "remark_o3": pr_o3,
            "source": "polybench_4.2.1" if k["name"] in {
                "pb_durbin_inner", "pb_trisolv", "pb_atax", "pb_bicg",
                "pb_gesummv", "pb_mvt", "pb_gemver", "pb_gemm",
                "pb_jacobi1d", "pb_jacobi2d", "pb_seidel2d", "pb_fdtd2d",
                "pb_syrk_row", "pb_cholesky_row"
            } else "hpc_synthetic_heldout",
        }
        all_entries.append(entry)
        print(f"{k['name']:20s} | {entry['source'][:9]:9s} | O3_v={str(v_o3):5s} | NAT_v={str(v_nat):5s} | PR={c_o3} | {pr_o3[:65]}")

    (ROOT / "data" / "loops_polybench_all.json").write_text(json.dumps(all_entries, indent=2))
    # Strictly authentic PolyBench/C 4.2.1 kernels
    pb_only = [e for e in all_entries if e["source"] == "polybench_4.2.1"]
    (ROOT / "data" / "loops_polybench14.json").write_text(json.dumps(pb_only, indent=2))
    print(f"Saved {len(all_entries)} held-out kernels ({len(pb_only)} authentic PolyBench/C 4.2.1).")


if __name__ == "__main__":
    main()

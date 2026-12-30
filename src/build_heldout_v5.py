"""
build_heldout_v5.py

Builds a brand-new, clean, untouched held-out benchmark suite (data/heldout_v5/)
covering realistic DSP, ML, physics, image-processing, numerical linear algebra,
and finance 1D C loops -- with ZERO overlap with TSVC or HELDOUT-11 (PolyBench)
and ZERO wrapper `while` loops that trigger false early-exit remarks.

Intended workflow (strictly leak-free):
  1. Build and audit all candidate kernels under clang-18 -O3 (keep ONLY live unvec).
  2. Git-tag the frozen PreciseRemarks v5 pass BEFORE running any LLM on this suite.
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "heldout_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "data" / "loops_heldout_v5.json"

# (name, func, arrays, int_arrays, return_type, category, code)
CANDIDATES = [
    # --- Category A: Conditional FP additive updates / ML / Signal / Finance ---
    ("hv_leaky_relu_acc", "hv_leaky_relu_acc", ["y", "w", "x"], [], "void", "branch_add", """void hv_leaky_relu_acc(int LEN, float *y, float *w, float *x) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) y[i] += w[i] * x[i];
    }
}
"""),
    ("hv_threshold_energy", "hv_threshold_energy", ["e", "s", "r"], [], "void", "branch_add", """void hv_threshold_energy(int LEN, float *e, float *s, float *r) {
    for (int i = 0; i < LEN; i++) {
        if (s[i] * s[i] > r[i]) e[i] += s[i] * s[i];
    }
}
"""),
    ("hv_deadzone_update", "hv_deadzone_update", ["a", "b", "c", "d"], [], "void", "branch_add", """void hv_deadzone_update(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN; i++) {
        if (b[i] > d[i] || b[i] < -d[i]) a[i] += b[i] * c[i];
    }
}
"""),
    ("hv_payoff_accum", "hv_payoff_accum", ["p", "s", "k", "w"], [], "void", "branch_add", """void hv_payoff_accum(int LEN, float *p, float *s, float *k, float *w) {
    for (int i = 0; i < LEN; i++) {
        if (s[i] > k[i]) p[i] += w[i] * (s[i] - k[i]);
    }
}
"""),
    ("hv_hinge_grad", "hv_hinge_grad", ["g", "m", "x"], [], "void", "branch_add", """void hv_hinge_grad(int LEN, float *g, float *m, float *x) {
    for (int i = 0; i < LEN; i++) {
        if (m[i] < 1.0f) g[i] += m[i] * x[i];
    }
}
"""),
    ("hv_soft_gate_add", "hv_soft_gate_add", ["y", "a", "b", "c"], [], "void", "branch_add", """void hv_soft_gate_add(int LEN, float *y, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        if (a[i] >= 0.0f) y[i] += b[i] + c[i];
        else y[i] += b[i] - c[i];
    }
}
"""),
    ("hv_band_clamp", "hv_band_clamp", ["out", "in", "lo", "hi"], [], "void", "branch_assign", """void hv_band_clamp(int LEN, float *out, float *in, float *lo, float *hi) {
    for (int i = 0; i < LEN; i++) {
        if (in[i] < lo[i]) out[i] = lo[i];
        else if (in[i] > hi[i]) out[i] = hi[i];
        else out[i] = in[i];
    }
}
"""),
    ("hv_sign_branch", "hv_sign_branch", ["y", "x", "a", "b"], [], "void", "branch_assign", """void hv_sign_branch(int LEN, float *y, float *x, float *a, float *b) {
    for (int i = 0; i < LEN; i++) {
        if (x[i] > 0.0f) y[i] = a[i] * x[i];
        else y[i] = b[i] * x[i];
    }
}
"""),
    ("hv_dual_cond_store", "hv_dual_cond_store", ["a", "b", "c", "d"], [], "void", "branch_add", """void hv_dual_cond_store(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN; i++) {
        float t = c[i] * d[i];
        if (b[i] > 0.0f) a[i] += t;
        if (b[i] < 0.0f) d[i] += t;
    }
}
"""),
    ("hv_abs_blend_add", "hv_abs_blend_add", ["out", "x", "gain"], [], "void", "branch_add", """void hv_abs_blend_add(int LEN, float *out, float *x, float *gain) {
    for (int i = 0; i < LEN; i++) {
        if (gain[i] > 0.5f) out[i] += (x[i] >= 0.0f ? x[i] : -x[i]) * gain[i];
    }
}
"""),
    ("hv_dropout_scale", "hv_dropout_scale", ["y", "x", "mask", "scale"], [], "void", "branch_assign", """void hv_dropout_scale(int LEN, float *y, float *x, float *mask, float *scale) {
    for (int i = 0; i < LEN; i++) {
        if (mask[i] > 0.0f) y[i] = x[i] * scale[i];
        else y[i] = 0.0f;
    }
}
"""),
    ("hv_cond_norm_add", "hv_cond_norm_add", ["dst", "src", "den"], [], "void", "branch_add", """void hv_cond_norm_add(int LEN, float *dst, float *src, float *den) {
    for (int i = 0; i < LEN; i++) {
        if (den[i] > 1e-3f) dst[i] += src[i] / den[i];
    }
}
"""),
    ("hv_split_half_bias", "hv_split_half_bias", ["a", "b", "c"], [], "void", "branch_index", """void hv_split_half_bias(int LEN, float *a, float *b, float *c) {
    int mid = LEN / 2;
    for (int i = 0; i < LEN; i++) {
        if (i < mid) a[i] += b[i] * 2.0f;
        else a[i] += c[i] * 0.5f;
    }
}
"""),
    # --- Category B: WAR / Anti-dependence (temp privatization / distribute) ---
    ("hv_diff_inplace", "hv_diff_inplace", ["a", "b", "c"], [], "void", "war", """void hv_diff_inplace(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN - 1; i++) {
        a[i] = b[i] - c[i];
        b[i] = a[i + 1] + c[i];
    }
}
"""),
    ("hv_shift_mix", "hv_shift_mix", ["a", "b", "c", "d"], [], "void", "war", """void hv_shift_mix(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN - 1; i++) {
        a[i] = a[i + 1] * b[i] + c[i];
        d[i] = a[i] + b[i];
    }
}
"""),
    ("hv_leapfrog_step", "hv_leapfrog_step", ["x", "v", "f"], [], "void", "war", """void hv_leapfrog_step(int LEN, float *x, float *v, float *f) {
    for (int i = 0; i < LEN - 1; i++) {
        v[i] = v[i] + 0.5f * f[i];
        x[i] = x[i] + x[i + 1] * 0.1f + v[i];
    }
}
"""),
    ("hv_neighbor_swap_avg", "hv_neighbor_swap_avg", ["a", "b", "c"], [], "void", "war", """void hv_neighbor_swap_avg(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN - 2; i++) {
        a[i] = 0.5f * (a[i + 1] + a[i + 2]);
        b[i] = a[i] * c[i];
    }
}
"""),
    ("hv_inplace_grad", "hv_inplace_grad", ["u", "g", "w"], [], "void", "war", """void hv_inplace_grad(int LEN, float *u, float *g, float *w) {
    for (int i = 0; i < LEN - 1; i++) {
        float tmp = u[i + 1] - u[i];
        u[i] = u[i] + w[i] * tmp;
        g[i] = tmp * w[i];
    }
}
"""),
    ("hv_dist_rw_hazard", "hv_dist_rw_hazard", ["a", "b", "c", "d"], [], "void", "dist_raw", """void hv_dist_rw_hazard(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 0; i < LEN - 1; i++) {
        a[i + 1] = b[i] * 2.0f + c[i];
        b[i] = c[i] - d[i];
        d[i] = a[i] + b[i];
    }
}
"""),
    ("hv_pipe_stage", "hv_pipe_stage", ["x", "y", "z", "k"], [], "void", "dist_raw", """void hv_pipe_stage(int LEN, float *x, float *y, float *z, float *k) {
    for (int i = 0; i < LEN - 1; i++) {
        x[i + 1] = y[i] + k[i];
        y[i] = k[i] * 0.5f;
        z[i] = x[i] * 3.0f;
    }
}
"""),
    # --- Category C: True RAW recurrences (DSP / IIR / Prefix / Scan) ---
    ("hv_iir1_with_indep", "hv_iir1_with_indep", ["y", "x", "z", "c"], [], "void", "raw_recur", """void hv_iir1_with_indep(int LEN, float *y, float *x, float *z, float *c) {
    for (int i = 1; i < LEN; i++) {
        z[i] = x[i] * c[i];
        y[i] = 0.8f * y[i - 1] + 0.2f * x[i];
    }
}
"""),
    ("hv_ema_dual", "hv_ema_dual", ["e", "s", "out"], [], "void", "raw_recur", """void hv_ema_dual(int LEN, float *e, float *s, float *out) {
    for (int i = 1; i < LEN; i++) {
        out[i] = s[i] * s[i];
        e[i] = 0.9f * e[i - 1] + 0.1f * s[i];
    }
}
"""),
    ("hv_iir2_filter", "hv_iir2_filter", ["y", "x"], [], "void", "raw_recur", """void hv_iir2_filter(int LEN, float *y, float *x) {
    for (int i = 2; i < LEN; i++) {
        y[i] = x[i] + 0.5f * y[i - 1] - 0.25f * y[i - 2];
    }
}
"""),
    ("hv_cross_dep_step", "hv_cross_dep_step", ["a", "b", "c"], [], "void", "raw_cross", """void hv_cross_dep_step(int LEN, float *a, float *b, float *c) {
    for (int i = 1; i < LEN; i++) {
        a[i] = b[i - 1] + c[i];
        b[i] = a[i] * 0.5f + c[i];
    }
}
"""),
    ("hv_jacobi_inplace", "hv_jacobi_inplace", ["u", "rhs"], [], "void", "raw_recur", """void hv_jacobi_inplace(int LEN, float *u, float *rhs) {
    for (int i = 1; i < LEN - 1; i++) {
        u[i] = 0.5f * (u[i - 1] + u[i + 1] - rhs[i]);
    }
}
"""),
    ("hv_wave_carry", "hv_wave_carry", ["a", "b", "c", "d"], [], "void", "raw_cross", """void hv_wave_carry(int LEN, float *a, float *b, float *c, float *d) {
    for (int i = 1; i < LEN; i++) {
        d[i] = b[i] * c[i];
        a[i] = c[i - 1] + b[i];
        c[i] = a[i] - d[i];
    }
}
"""),
    # --- Category D: Coupled strides / wrap-around / carried scalars ---
    ("hv_complex_even_odd", "hv_complex_even_odd", ["re", "im", "out", "gain"], [], "void", "stride", """void hv_complex_even_odd(int LEN, float *re, float *im, float *out, float *gain) {
    int k = 0;
    for (int i = 0; i < LEN / 2; i++) {
        out[k] = re[i] * gain[i];
        out[k + 1] = im[i] * gain[i];
        k += 2;
    }
}
"""),
    ("hv_interleave_pair", "hv_interleave_pair", ["a", "b", "c", "d"], [], "void", "stride", """void hv_interleave_pair(int LEN, float *a, float *b, float *c, float *d) {
    int j = 0;
    for (int i = 0; i < LEN / 2; i++) {
        a[i] = b[j] + c[i];
        b[j] = d[i] - a[i];
        j += 2;
    }
}
"""),
    ("hv_wrap_prev_avg", "hv_wrap_prev_avg", ["out", "x", "w"], [], "void", "carried", """void hv_wrap_prev_avg(int LEN, float *out, float *x, float *w) {
    float prev = x[LEN - 1];
    for (int i = 0; i < LEN; i++) {
        out[i] = 0.5f * (x[i] + prev) * w[i];
        prev = x[i];
    }
}
"""),
    ("hv_wrap_two_prev", "hv_wrap_two_prev", ["out", "x"], [], "void", "carried", """void hv_wrap_two_prev(int LEN, float *out, float *x) {
    float p1 = x[LEN - 1];
    float p2 = x[LEN - 2];
    for (int i = 0; i < LEN; i++) {
        out[i] = (x[i] + p1 + p2) * 0.333f;
        p2 = p1;
        p1 = x[i];
    }
}
"""),
    ("hv_compact_pos", "hv_compact_pos", ["out", "in"], [], "void", "carried_idx", """void hv_compact_pos(int LEN, float *out, float *in) {
    int j = 0;
    for (int i = 0; i < LEN; i++) {
        if (in[i] > 0.0f) {
            out[j] = in[i];
            j++;
        }
    }
}
"""),
    ("hv_running_scalar", "hv_running_scalar", ["a", "b", "c"], [], "void", "carried", """void hv_running_scalar(int LEN, float *a, float *b, float *c) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        a[i] = b[i] + s;
        s = b[i] * c[i];
    }
}
"""),
    # --- Category E: FP reductions / min-max / argmax / last-index / early-exit / libcall ---
    ("hv_l2_norm_sq", "hv_l2_norm_sq", ["a", "b"], [], "float", "fp_red", """float hv_l2_norm_sq(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        float d = a[i] - b[i];
        s += d * d;
    }
    return s;
}
"""),
    ("hv_weighted_sum", "hv_weighted_sum", ["a", "w"], [], "float", "fp_red", """float hv_weighted_sum(int LEN, float *a, float *w) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        if (w[i] > 0.0f) s += a[i] * w[i];
    }
    return s;
}
"""),
    ("hv_dot_unroll4", "hv_dot_unroll4", ["a", "b"], [], "float", "fp_red", """float hv_dot_unroll4(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i + 3 < LEN; i += 4) {
        s = s + a[i]*b[i] + a[i+1]*b[i+1] + a[i+2]*b[i+2] + a[i+3]*b[i+3];
    }
    return s;
}
"""),
    ("hv_max_abs", "hv_max_abs", ["a"], [], "float", "minmax", """float hv_max_abs(int LEN, float *a) {
    float m = 0.0f;
    for (int i = 0; i < LEN; i++) {
        float v = a[i] >= 0.0f ? a[i] : -a[i];
        if (v > m) m = v;
    }
    return m;
}
"""),
    ("hv_argmin_val", "hv_argmin_val", ["a"], [], "float", "argminmax", """float hv_argmin_val(int LEN, float *a) {
    float m = a[0];
    int idx = 0;
    for (int i = 1; i < LEN; i++) {
        if (a[i] < m) {
            m = a[i];
            idx = i;
        }
    }
    return m + (float)idx;
}
"""),
    ("hv_last_above", "hv_last_above", ["a"], [], "int", "last_idx", """int hv_last_above(int LEN, float *a) {
    int j = -1;
    for (int i = 0; i < LEN; i++) {
        if (a[i] > 0.5f) j = i;
    }
    return j;
}
"""),
    ("hv_const_step_Ramp", "hv_const_step_Ramp", ["a", "b"], [], "void", "fp_const", """void hv_const_step_Ramp(int LEN, float *a, float *b) {
    float s = 0.0f;
    for (int i = 0; i < LEN; i++) {
        s += 0.25f;
        a[i] = b[i] + s;
    }
}
"""),
    ("hv_early_break", "hv_early_break", ["a", "b", "c"], [], "void", "early_exit", """void hv_early_break(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        if (a[i] < -1e3f) break;
        a[i] += b[i] * c[i];
    }
}
"""),
    ("hv_exp_decay", "hv_exp_decay", ["out", "x", "rate"], [], "void", "libcall", """#include <math.h>
void hv_exp_decay(int LEN, float *out, float *x, float *rate) {
    for (int i = 0; i < LEN; i++) {
        out[i] = x[i] * expf(-rate[i]);
    }
}
"""),
    ("hv_switch_scale", "hv_switch_scale", ["a", "b", "c", "mode"], ["mode"], "void", "switch", """void hv_switch_scale(int LEN, float *a, float *b, float *c, int *mode) {
    for (int i = 0; i < LEN; i++) {
        switch (mode[i] & 3) {
            case 0: a[i] += b[i]; break;
            case 1: a[i] += c[i]; break;
            case 2: a[i] += b[i] * c[i]; break;
            default: a[i] += b[i] - c[i]; break;
        }
    }
}
"""),
]


def is_unvec_o3(cpath: Path) -> bool:
    r = subprocess.run(
        ["clang-18", "-O3", "-c", "-include", "math.h",
         "-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize",
         str(cpath), "-o", "/dev/null"],
        capture_output=True, text=True,
    )
    txt = r.stdout + r.stderr
    if r.returncode != 0:
        return False
    return ("vectorized loop" not in txt) and (
        "-Rpass-missed=loop-vectorize" in txt
        or "not vectorized" in txt
        or "not beneficial" in txt
    )


def main():
    kept = []
    skipped = []
    for name, func, arrays, int_arrays, rtype, cat, code in CANDIDATES:
        p = OUT_DIR / f"{name}.c"
        p.write_text(code, encoding="utf-8")
        if is_unvec_o3(p):
            kept.append({
                "name": name,
                "file": f"data/heldout_v5/{name}.c",
                "func": func,
                "arrays": arrays,
                "int_arrays": int_arrays,
                "return_type": rtype,
                "length": 1000,
                "category": cat,
                "baseline_vectorizes": False,
            })
        else:
            skipped.append(name)
            p.unlink(missing_ok=True)
    MANIFEST.write_text(json.dumps(kept, indent=2) + "\n", encoding="utf-8")
    print(f"HELDOUT_V5: kept {len(kept)}/{len(CANDIDATES)} unvectorized loops; skipped={skipped}")


if __name__ == "__main__":
    main()

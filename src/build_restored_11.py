"""
build_restored_11.py

Restores the 11 TSVC 1D kernels previously dropped due to extraction gaps:
  - 9 reductions/searches (s311, s312, s313, s314, s315, s316, s3111, s331, s352)
    with explicit `return` values so Clang -O3 does NOT dead-code-eliminate them.
  - s442 with `int *indx` parameter (switch/computed-goto kernel).
  - s451 with `#include <math.h>` (sinf/cosf kernel).

Audits all 11 under:
  - clang-18 -O3 (default SSE2)
  - clang-18 -O3 -march=native
  - PreciseRemarks.so (v3)

Writes data/tsvc_restored/*.c and data/loops_restored11.json.
"""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "tsvc_restored"
PLUGIN = ROOT / "compiler" / "PreciseRemarks.so"

KERNELS = [
    {
        "name": "s311", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s311(int LEN, float *a) {
    float sum = (float)0.;
    for (int i = 0; i < LEN; i++) {
        sum += a[i];
    }
    return sum;
}
""",
    },
    {
        "name": "s312", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s312(int LEN, float *a) {
    float prod = (float)1.;
    for (int i = 0; i < LEN; i++) {
        prod *= a[i];
    }
    return prod;
}
""",
    },
    {
        "name": "s313", "arrays": ["a", "b"], "int_arrays": [], "return_type": "float",
        "code": """float s313(int LEN, float *a, float *b) {
    float dot = (float)0.;
    for (int i = 0; i < LEN; i++) {
        dot += a[i] * b[i];
    }
    return dot;
}
""",
    },
    {
        "name": "s314", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s314(int LEN, float *a) {
    float x = a[0];
    for (int i = 0; i < LEN; i++) {
        if (a[i] > x) {
            x = a[i];
        }
    }
    return x;
}
""",
    },
    {
        "name": "s315", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s315(int LEN, float *a) {
    float x = a[0];
    int index = 0;
    for (int i = 0; i < LEN; ++i) {
        if (a[i] > x) {
            x = a[i];
            index = i;
        }
    }
    return x + (float)index;
}
""",
    },
    {
        "name": "s316", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s316(int LEN, float *a) {
    float x = a[0];
    for (int i = 1; i < LEN; ++i) {
        if (a[i] < x) {
            x = a[i];
        }
    }
    return x;
}
""",
    },
    {
        "name": "s3111", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s3111(int LEN, float *a) {
    float sum = (float)0.;
    for (int i = 0; i < LEN; i++) {
        if (a[i] > (float)0.) {
            sum += a[i];
        }
    }
    return sum;
}
""",
    },
    {
        "name": "s331", "arrays": ["a"], "int_arrays": [], "return_type": "float",
        "code": """float s331(int LEN, float *a) {
    int j = -1;
    for (int i = 0; i < LEN; i++) {
        if (a[i] < (float)0.) {
            j = i;
        }
    }
    return (float)(j + 1);
}
""",
    },
    {
        "name": "s352", "arrays": ["a", "b"], "int_arrays": [], "return_type": "float",
        "code": """float s352(int LEN, float *a, float *b) {
    float dot = (float)0.;
    for (int i = 0; i + 4 < LEN; i += 5) {
        dot = dot + a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2]
            * b[i + 2] + a[i + 3] * b[i + 3] + a[i + 4] * b[i + 4];
    }
    return dot;
}
""",
    },
    {
        "name": "s442", "arrays": ["a", "b", "c", "d", "e"], "int_arrays": ["indx"], "return_type": "void",
        "code": """void s442(int LEN, float *a, float *b, float *c, float *d, float *e, int *indx) {
    for (int i = 0; i < LEN; i++) {
        switch (indx[i]) {
            case 1: goto L15;
            case 2: goto L20;
            case 3: goto L30;
            case 4: goto L40;
        }
L15:
        a[i] += b[i] * b[i];
        goto L50;
L20:
        a[i] += c[i] * c[i];
        goto L50;
L30:
        a[i] += d[i] * d[i];
        goto L50;
L40:
        a[i] += e[i] * e[i];
L50:
        ;
    }
}
""",
    },
    {
        "name": "s451", "arrays": ["a", "b", "c"], "int_arrays": [], "return_type": "void",
        "code": """#include <math.h>
void s451(int LEN, float *a, float *b, float *c) {
    for (int i = 0; i < LEN; i++) {
        a[i] = sinf(b[i]) + cosf(c[i]);
    }
}
""",
    },
]


def audit_file(path: Path, flags: list[str]) -> tuple[bool, str, str]:
    r = subprocess.run(
        ["clang-18", "-O3", *flags, "-c", "-Rpass=loop-vectorize|slp-vectorizer",
         "-Rpass-missed=loop-vectorize", "-o", os.devnull, str(path)],
        capture_output=True, text=True,
    )
    txt = r.stdout + r.stderr
    vec = "vectorized loop" in txt.lower() or "loop vectorized" in txt.lower()
    pr = ""
    if PLUGIN.exists():
        rp = subprocess.run(
            ["clang-18", "-O3", *flags, "-g", "-fno-discard-value-names",
             f"-fpass-plugin={PLUGIN}", "-Rpass-analysis=precise-remarks",
             "-c", "-o", os.devnull, str(path)],
            capture_output=True, text=True,
        )
        pr_lines = [ln.split(" [-Rpass", 1)[0].strip() for ln in (rp.stdout + rp.stderr).splitlines() if "remark:" in ln]
        pr = pr_lines[0] if pr_lines else ""
    return vec, txt.strip().splitlines()[0] if txt.strip() else "", pr


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for k in KERNELS:
        p = OUT_DIR / f"{k['name']}.c"
        p.write_text(k["code"])
        v_o3, msg_o3, pr_o3 = audit_file(p, [])
        v_nat, msg_nat, pr_nat = audit_file(p, ["-march=native"])
        entry = {
            "name": k["name"],
            "file": f"data/tsvc_restored/{k['name']}.c",
            "func": k["name"],
            "arrays": k["arrays"],
            "int_arrays": k["int_arrays"],
            "return_type": k["return_type"],
            "length": 1000,
            "vec_o3": v_o3,
            "vec_native": v_nat,
            "remark_o3": pr_o3,
            "remark_native": pr_nat,
        }
        manifest.append(entry)
        print(f"{k['name']:6s} | O3_vec={str(v_o3):5s} | NAT_vec={str(v_nat):5s} | PR_O3={'YES' if pr_o3 else 'NO '} | {pr_o3[:75]}")

    out_json = ROOT / "data" / "loops_restored11.json"
    out_json.write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(manifest)} restored kernels -> {out_json}")
    unvec_o3 = [e["name"] for e in manifest if not e["vec_o3"]]
    unvec_nat = [e["name"] for e in manifest if not e["vec_native"]]
    print(f"Unvectorized under -O3 ({len(unvec_o3)}): {unvec_o3}")
    print(f"Unvectorized under -O3 -march=native ({len(unvec_nat)}): {unvec_nat}")


if __name__ == "__main__":
    main()

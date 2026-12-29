"""
extract_tsvc_loops.py

Pulls real, standalone loop functions out of TSVC's tsvc_full.c so the
experiment can scale from 5 hand-picked loops to (up to) all of TSVC's 1D
kernels, without hand-writing each one.

For each candidate function (real_t sNAME(struct args_t*)):
  1. strip the outer "for (nl = 0; nl < 2*iterations; nl++)" repeat wrapper
     and the dummy(...) anti-dead-code-elimination call -- neither is part
     of the actual algorithm being tested.
  2. detect which 1D arrays (a,b,c,d,e,x) and int array (indx) the loop body
     actually references.
  3. emit a self-contained function with those arrays as explicit pointer
     parameters (instead of TSVC's global arrays) and LEN_1D replaced by a
     LEN parameter, so it matches the calling convention our harness
     (diff_test.py, vectorize_check.py) already expects.
  4. record, in a manifest, which array is written first (best-guess
     "primary output" for differential testing).

This is intentionally conservative: any candidate whose body doesn't reduce
to something that stand-alone-compiles is DROPPED rather than guessed at,
and every kept loop is proven to compile before being written out.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FUNC_RE = re.compile(r'real_t\s+(s\w+)\s*\(\s*struct args_t\s*\*\s*func_args\s*\)\s*\{')
DUMMY_RE = re.compile(r'dummy\s*\([^;]*\)\s*;')
OUTER_FOR_RE = re.compile(
    r'for\s*\(\s*(?:int\s+)?nl\s*=\s*0\s*;\s*(nl\s*<[^;]*)\s*;\s*nl\+\+\s*\)\s*\{'
)
TWO_D_RE = re.compile(r'\baa\b|\bbb\b|\bcc\b|\btt\b|\bflat_2d_array\b|LEN_2D')
BOILERPLATE_RE = re.compile(
    r'initialise_arrays\s*\([^;]*\)\s*;|gettimeofday\s*\([^;]*\)\s*;|'
    r'func_args\s*->\s*\w+\s*=\s*[^;]*;|calc_checksum\s*\([^;]*\)\s*;|'
    r'return\s+[^;]*;'
)
KNOWN_ARRAYS = ["a", "b", "c", "d", "e", "x"]
KNOWN_INT_ARRAYS = ["indx"]


def find_matching_brace(src: str, open_pos: int) -> int:
    depth = 1
    i = open_pos + 1
    while depth > 0:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    return i - 1


def extract_function_body(src: str, brace_open: int) -> str:
    end = find_matching_brace(src, brace_open)
    return src[brace_open + 1:end]


def strip_outer_wrapper(body: str) -> str:
    """Removes the 'for (nl...) { ... }' repeat wrapper, keeping only its
    contents (the actual loop-under-test runs once). Accepts any arithmetic
    around 'iterations' in the condition (e.g. 'nl < 2*iterations',
    'nl < iterations/2', 'nl < iterations*3') -- TSVC uses several forms."""
    m = OUTER_FOR_RE.search(body)
    if not m or "iterations" not in m.group(1):
        return None
    open_pos = m.end() - 1
    inner = extract_function_body(body, open_pos)
    return inner


def referenced_arrays(body: str):
    used_float = [a for a in KNOWN_ARRAYS if re.search(rf'\b{a}\b\s*\[', body)]
    used_int = [a for a in KNOWN_INT_ARRAYS if re.search(rf'\b{a}\b\s*\[', body)]
    return used_float, used_int


def guess_primary_output(body: str, arrays):
    """First array that appears on the LHS of an assignment, scanning in
    source order -- used as the array diff_test.py compares."""
    for m in re.finditer(r'([a-zA-Z_]\w*)\s*\[[^\]]*\]\s*(?:\+=|-=|\*=|/=|=(?!=))', body):
        name = m.group(1)
        if name in arrays:
            return name
    return arrays[0] if arrays else None


def extract_preamble_decls(body: str) -> str:
    """Local variable declarations that appear between the boilerplate calls
    and the outer nl-loop (e.g. 'int j;' before the loop uses j) -- these are
    needed by the loop body and must be kept, unlike the boilerplate itself."""
    m = OUTER_FOR_RE.search(body)
    if not m or "iterations" not in m.group(1):
        return ""
    preamble = body[:m.start()]
    preamble = re.sub(r'//.*', '', preamble)
    preamble = re.sub(r'/\*.*?\*/', '', preamble, flags=re.DOTALL)
    preamble = BOILERPLATE_RE.sub('', preamble)
    decls = []
    for line in preamble.splitlines():
        line = line.strip()
        if not line or "func_args" in line:
            continue  # depends on external harness config we don't have -- skip, don't guess
        if re.match(r'^(int|real_t|float|double)\b.*;\s*$', line):
            decls.append(line.replace("real_t", "float"))
    return "\n".join(decls)


def build_standalone_source(name: str, inner_loop: str, float_arrays, int_arrays, preamble: str = "") -> str:
    body = BOILERPLATE_RE.sub('', inner_loop)
    body = DUMMY_RE.sub('', body)
    body = body.strip()
    if preamble:
        body = preamble + "\n" + body
    body = re.sub(r'\bLEN_1D\b', 'LEN', body)
    body = re.sub(r'\breal_t\b', 'float', body)
    params = ["int LEN"] + [f"float *{a}" for a in float_arrays] + [f"int *{a}" for a in int_arrays]
    return f"void {name}(int LEN, " + ", ".join(params[1:]) + f") {{\n{body}\n}}\n"


def try_compile(source: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile(suffix=".c", mode="w", delete=False) as f:
        f.write("#include <math.h>\n" + source)
        path = f.name
    result = subprocess.run(
        ["clang", "-c", "-O3", "-fsyntax-only", path],
        capture_output=True, text=True,
    )
    Path(path).unlink(missing_ok=True)
    return result.returncode == 0, result.stderr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="data/tsvc_full.c")
    ap.add_argument("--outdir", default="data/tsvc_extracted")
    ap.add_argument("--manifest-out", default="data/loops_large.json")
    ap.add_argument("--limit", type=int, default=None, help="cap number of loops kept (for a quick trial)")
    args = ap.parse_args()

    src = Path(args.source).read_text()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    kept, dropped = [], []
    for m in FUNC_RE.finditer(src):
        name = m.group(1)
        body = extract_function_body(src, m.end() - 1)
        clean_for_2d_check = DUMMY_RE.sub('', body)
        if TWO_D_RE.search(clean_for_2d_check):
            dropped.append((name, "2D array / out of scope")); continue

        inner = strip_outer_wrapper(body)
        if inner is None:
            dropped.append((name, "no recognizable repeat-loop wrapper")); continue
        if "func_args" in inner:
            dropped.append((name, "loop body depends on external harness config (func_args)")); continue

        float_arrays, int_arrays = referenced_arrays(inner)
        if not float_arrays:
            dropped.append((name, "no 1D float array reference found")); continue

        preamble = extract_preamble_decls(body)
        source_text = build_standalone_source(name, inner, float_arrays, int_arrays, preamble)
        ok, err = try_compile(source_text)
        if not ok:
            dropped.append((name, f"failed to compile standalone: {err.strip().splitlines()[0] if err else 'unknown'}"))
            continue

        primary = guess_primary_output(inner, float_arrays)
        # move primary output to front, matching diff_test.py's expectation
        arrays_ordered = [primary] + [a for a in float_arrays if a != primary]

        out_path = outdir / f"{name}.c"
        out_path.write_text(source_text)
        kept.append({
            "name": name, "file": str(out_path).replace("\\", "/"),
            "func": name, "arrays": arrays_ordered, "length": 1000,
        })
        if args.limit and len(kept) >= args.limit:
            break

    Path(args.manifest_out).write_text(json.dumps(kept, indent=2))

    print(f"Extracted and verified {len(kept)} standalone loops -> {args.manifest_out}")
    print(f"Dropped {len(dropped)} candidates (out of scope or failed to compile standalone).")
    reasons = {}
    for _, why in dropped:
        key = why.split(":")[0]
        reasons[key] = reasons.get(key, 0) + 1
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  - {k}: {v}")


if __name__ == "__main__":
    main()

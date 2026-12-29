"""
analyze_results.py -- reproduce the numbers quoted in the write-up.

Metrics per condition:
  COARSE      : compiled AND vectorized AND semantically equivalent   (pre-planned)
  NO_RESTRICT : COARSE and the rewrite did NOT add 'restrict'
  PURE_SOURCE : COARSE and NO 'restrict' AND NO '#pragma'             (strictest source-level)
  SEM_ERR     : compiled outputs whose differential test returned False

Also reports Fisher exact p-values and per-temperature / per-model breakdowns.
Supports both new (_T{temp}_{trial}.c) and legacy (_{trial}.c) generated filenames.
"""
import argparse, csv, os, re
from collections import defaultdict
from math import comb


def fisher_p(a, b, c, d):
    n = a + b + c + d; r1 = a + b; c1 = a + c
    pr = lambda x: comb(r1, x) * comb(n - r1, c1 - x) / comb(n, c1)
    p0 = pr(a); lo = max(0, c1 - (n - r1)); hi = min(r1, c1)
    return sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= p0 + 1e-12)


def find_generated_file(gen_dir, r):
    temp = r.get("temperature")
    if temp:
        cand = os.path.join(gen_dir, f"{r['loop']}_{r['condition']}_T{temp}_{r['trial']}.c")
        if os.path.exists(cand):
            return cand
    cand_legacy = os.path.join(gen_dir, f"{r['loop']}_{r['condition']}_{r['trial']}.c")
    return cand_legacy if os.path.exists(cand_legacy) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/results_hard46_v2.csv")
    ap.add_argument("--generated", default="results/generated_v2")
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--only-loops", nargs="*", default=None)
    a = ap.parse_args()
    T = lambda x: str(x) == "True"
    only = set(a.only_loops) if a.only_loops else None

    rows = [
        r for r in csv.DictReader(open(a.csv))
        if r["loop"] not in a.exclude and (only is None or r["loop"] in only)
    ]

    st = defaultdict(lambda: {
        "n": 0, "compiled": 0, "vec": 0, "coarse": 0,
        "no_restrict": 0, "pure": 0, "sem_err": 0,
        "restrict": 0, "pragma": 0, "files": 0,
    })
    for r in rows:
        s = st[r["condition"]]
        comp = T(r["compiled"])
        vec = T(r["vectorized"])
        eq = r["semantically_equivalent"]
        ok = comp and vec and eq == "True"
        s["n"] += 1
        s["compiled"] += comp
        s["vec"] += vec
        s["coarse"] += ok
        if comp and eq == "False":
            s["sem_err"] += 1

        # Prefer CSV flags if present (exact, never overwritten); fall back to file scan.
        if "used_restrict" in r and r["used_restrict"] != "":
            uses_r = T(r["used_restrict"])
            uses_p = T(r.get("used_pragma", "False"))
            s["files"] += 1
            s["restrict"] += uses_r
            s["pragma"] += uses_p
            s["no_restrict"] += (ok and not uses_r)
            s["pure"] += (ok and not uses_r and not uses_p)
        else:
            f = find_generated_file(a.generated, r)
            if f:
                code = open(f, errors="ignore").read()
                uses_r = bool(re.search(r"\brestrict\b|__restrict", code))
                uses_p = bool(re.search(r"#pragma\s", code))
                s["files"] += 1
                s["restrict"] += uses_r
                s["pragma"] += uses_p
                s["no_restrict"] += (ok and not uses_r)
                s["pure"] += (ok and not uses_r and not uses_p)

    print(f"CSV: {a.csv} | rows={len(rows)} | loops={len({r['loop'] for r in rows})} | excluded={a.exclude or 'none'}")
    print(f"{'condition':<18}{'n':>6}{'COARSE':>13}{'NO_RESTR':>13}{'PURE_SRC':>13}{'SEM_ERR':>9}{'restr%':>8}{'prag%':>8}")
    for c, s in st.items():
        n = s["n"] or 1
        nf = s["files"] or 1
        print(
            f"{c:<18}{s['n']:>6}"
            f"{s['coarse']:>5} ({100*s['coarse']/n:4.1f}%)"
            f"{s['no_restrict']:>5} ({100*s['no_restrict']/nf:4.1f}%)"
            f"{s['pure']:>5} ({100*s['pure']/nf:4.1f}%)"
            f"{s['sem_err']:>9}"
            f"{100*s['restrict']/nf:>7.1f}%"
            f"{100*s['pragma']/nf:>7.1f}%"
        )

    names = list(st)
    print("\nFisher exact (two-sided) on PURE_SOURCE:")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            x, y = st[names[i]], st[names[j]]
            if x["files"] and y["files"]:
                p = fisher_p(x["pure"], x["files"] - x["pure"], y["pure"], y["files"] - y["pure"])
                print(f"  {names[i]} vs {names[j]}: p = {p:.4f}")

    # Temperature breakdown
    temps = sorted({r.get("temperature", "0.8") for r in rows}, key=float)
    if len(temps) > 1:
        print("\nBy Temperature (COARSE / PURE_SRC):")
        for t in temps:
            parts = []
            for c in names:
                tr = [r for r in rows if r["condition"] == c and r.get("temperature", "0.8") == t]
                if not tr:
                    continue
                ok = sum(T(r["compiled"]) and T(r["vectorized"]) and r["semantically_equivalent"] == "True" for r in tr)
                pure = sum(T(r.get("pure_source_ok", "False")) for r in tr) if "pure_source_ok" in tr[0] else None
                if pure is not None:
                    parts.append(f"{c}={100*ok/len(tr):.1f}%/{100*pure/len(tr):.1f}%")
                else:
                    parts.append(f"{c}={100*ok/len(tr):.1f}%")
            print(f"  T={t:<4}: " + " | ".join(parts))

    # Model breakdown
    model_st = defaultdict(lambda: {"n": 0, "compiled": 0, "vectorized": 0, "coarse": 0})
    for r in rows:
        m = r.get("model_used")
        if m:
            ok = T(r["compiled"]) and T(r["vectorized"]) and r["semantically_equivalent"] == "True"
            model_st[m]["n"] += 1
            model_st[m]["compiled"] += T(r["compiled"])
            model_st[m]["vectorized"] += T(r["vectorized"])
            model_st[m]["coarse"] += ok
    if model_st:
        print("\nBreakdown by Model Used:")
        print(f"{'model_used':<26}{'trials':>7}{'compiled':>10}{'vectorized':>12}{'COARSE':>9}{'rate':>9}")
        for m, ms in sorted(model_st.items(), key=lambda x: x[0]):
            rate = f"{100.0 * ms['coarse'] / ms['n']:.1f}%" if ms['n'] else "0.0%"
            print(f"{m:<26}{ms['n']:>7}{ms['compiled']:>10}{ms['vectorized']:>12}{ms['coarse']:>9}{rate:>9}")


if __name__ == "__main__":
    main()

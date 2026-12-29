"""
plot_results.py -- turn results.csv into the kind of figures the teacher
asked for: a Table-1-style bar chart (success rate by condition) and a
Table-2-style bar chart (success delta by dependence KIND, using the kind
label the compiler pass assigns to each loop), plus a per-loop heatmap.

Usage:
    python src/plot_results.py --csv results/results.csv \
        --manifest data/loops_hard57.json --outdir results/figures
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(csv_path, manifest_path):
    rows = list(csv.DictReader(open(csv_path)))
    manifest = {e["name"]: e for e in json.loads(Path(manifest_path).read_text())}
    return rows, manifest


def is_success(r, metric="coarse"):
    ok = r["compiled"] == "True" and r["vectorized"] == "True" and r["semantically_equivalent"] == "True"
    if metric == "pure":
        if "pure_source_ok" in r and r["pure_source_ok"] != "":
            return r["pure_source_ok"] == "True"
        return ok
    if metric == "no_restrict":
        if "used_restrict" in r and r["used_restrict"] != "":
            return ok and r["used_restrict"] != "True"
        return ok
    return ok


def fig_table1_style(rows, outdir, metric="coarse"):
    """Success rate by condition -- the direct analogue of the paper's Table 1.
    If more than one temperature is present in the data, switches to a
    grouped bar chart (condition x temperature), matching the paper's
    T=0.2/0.8/1.2 columns. With a single temperature, falls back to the
    simple one-bar-per-condition chart (and stays compatible with older
    results.csv files that predate the temperature column)."""
    order = ["no_remarks", "vague_remarks", "compiler_remarks", "precise_remarks"]
    labels_map = {"no_remarks": "No remarks", "vague_remarks": "Vague\n(Clang default)",
                  "compiler_remarks": "Precise\n(our compiler pass)", "precise_remarks": "Precise\n(our Python tool)"}
    colors = {"no_remarks": "#B0B7C6", "vague_remarks": "#D98C55",
              "compiler_remarks": "#4C8C4A", "precise_remarks": "#4A7DB8"}
    present = [c for c in order if any(r["condition"] == c for r in rows)]
    temps = sorted(set(r.get("temperature", "0.8") for r in rows), key=float)

    if len(temps) <= 1:
        stats = {}
        for c in present:
            crows = [r for r in rows if r["condition"] == c]
            stats[c] = 100.0 * sum(is_success(r, metric) for r in crows) / len(crows) if crows else 0.0
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
        bars = ax.bar([labels_map[c] for c in present], [stats[c] for c in present],
                      color=[colors[c] for c in present], edgecolor="black", linewidth=0.8)
        for b, c in zip(bars, present):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{stats[c]:.1f}%",
                    ha="center", fontsize=10, fontweight="bold")
        ax.set_ylabel("Vectorization + correctness success rate (%)")
        ax.set_ylim(0, 108)
        ax.set_title("Success rate by feedback condition\n(analogue of paper's Table 1)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(outdir / "fig_table1_style_by_condition.png")
        plt.close()
        return stats

    # --- grouped by condition x temperature ---
    stats = {}  # (condition, temp) -> rate
    for c in present:
        for t in temps:
            trows = [r for r in rows if r["condition"] == c and r.get("temperature", "0.8") == t]
            stats[(c, t)] = 100.0 * sum(is_success(r, metric) for r in trows) / len(trows) if trows else float("nan")

    x = np.arange(len(present))
    width = 0.8 / len(temps)
    fig, ax = plt.subplots(figsize=(2.2 + 2.3*len(present), 4.6), dpi=150)
    for i, t in enumerate(temps):
        vals = [stats[(c, t)] for c in present]
        offset = (i - (len(temps)-1)/2) * width
        bars = ax.bar(x + offset, vals, width, label=f"T={t}",
                      edgecolor="black", linewidth=0.7)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width()/2, v + 1.5, f"{v:.0f}",
                        ha="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([labels_map[c] for c in present])
    ax.set_ylabel("Vectorization + correctness success rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Success rate by condition and temperature\n(analogue of paper's Table 1, T=0.2/0.8/1.2 columns)")
    ax.legend(title="Sampling temperature", fontsize=8, title_fontsize=8, ncol=len(temps))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(outdir / "fig_table1_style_by_condition_and_temperature.png")
    plt.close()
    return {f"{c}@T{t}": v for (c, t), v in stats.items()}


def compute_kind_deltas(rows, manifest, kind_field="dependence_kind", metric="coarse"):
    """Shared by the bar-chart and literal-table Table-2-style figures.
    Returns (names, temps, deltas) where deltas[(kind, temp)] = success-rate
    delta (precise remarks vs no remarks), restricted to (kind, temp) pairs
    with data on both sides. Kind comes from the compiler pass's own
    classification (see tag_dependence_kinds.py); loops with no dependence
    detected are excluded, matching the paper's own per-remark-type
    aggregation (it only tabulates remark types that actually occurred)."""
    temps = sorted(set(r.get("temperature", "0.8") for r in rows), key=float)
    by_loop_cond_temp = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        t = r.get("temperature", "0.8")
        by_loop_cond_temp[r["loop"]][r["condition"]][t].append(is_success(r, metric))

    kinds = defaultdict(lambda: defaultdict(lambda: {"no": [], "yes": []}))
    for name, entry in manifest.items():
        kind = entry.get(kind_field)
        if not kind or name not in by_loop_cond_temp:
            continue
        for t in temps:
            no_r = by_loop_cond_temp[name].get("no_remarks", {}).get(t, [])
            prec = (by_loop_cond_temp[name].get("compiler_remarks", {}).get(t)
                    or by_loop_cond_temp[name].get("precise_remarks", {}).get(t, []))
            if no_r:
                kinds[kind][t]["no"].extend(no_r)
            if prec:
                kinds[kind][t]["yes"].extend(prec)

    names = sorted(kinds.keys())
    deltas = {}
    for k in names:
        for t in temps:
            v = kinds[k][t]
            if v["no"] and v["yes"]:
                deltas[(k, t)] = 100.0 * sum(v["yes"]) / len(v["yes"]) - 100.0 * sum(v["no"]) / len(v["no"])
    names = [k for k in names if any((k, t) in deltas for t in temps)]
    return names, temps, deltas


def table2_literal(rows, manifest, outdir, kind_field="dependence_kind", compiler_label=None, metric="coarse"):
    names, temps, deltas = compute_kind_deltas(rows, manifest, kind_field, metric=metric)
    if not names:
        print(f"No '{kind_field}' tags with data on both sides -- skipping literal Table 2"
              + (f" for {compiler_label}" if compiler_label else "") + ".")
        return None

    col_labels = ["Dependence kind"] + [f"T={t}" for t in temps]
    cell_rows = []
    for k in names:
        row = [k]
        for t in temps:
            d = deltas.get((k, t))
            row.append(f"{d:+.1f}" if d is not None else "--")
        cell_rows.append(row)

    col_w = [0.42] + [0.58 / len(temps)] * len(temps)
    fig_h = 0.9 + 0.42 * len(cell_rows)
    fig, ax = plt.subplots(figsize=(2.6 + 1.5*len(temps), fig_h), dpi=150)
    ax.axis("off")
    tbl = ax.table(cellText=cell_rows, colLabels=col_labels, colWidths=col_w,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#999999")
        cell.PAD = 0.04
        if r == 0:
            cell.set_text_props(fontweight="bold", color="white")
            cell.set_facecolor("#2E4A7D")
        elif c == 0:
            cell.set_text_props(ha="left")
        else:
            try:
                val = float(cell_rows[r-1][c])
                if val < 0:
                    cell.set_text_props(color="#B84A4A")
            except (ValueError, IndexError):
                pass
    title = "Table 2 (our data). Success-rate delta, precise remarks vs. no\nremarks, by dependence kind and temperature"
    if compiler_label:
        title += f"  --  {compiler_label}"
    plt.title(title, fontsize=10, pad=14)
    plt.tight_layout()
    fname = f"table2_literal_{compiler_label}.png" if compiler_label else "table2_literal.png"
    plt.savefig(outdir / fname, bbox_inches="tight")
    plt.close()
    return cell_rows


def fig_table2_style(rows, manifest, outdir, kind_field="dependence_kind", metric="coarse"):
    names, temps, deltas = compute_kind_deltas(rows, manifest, kind_field, metric=metric)
    if not names:
        print("No per-loop dependence-kind tags found in manifest -- skipping Table 2 style figure. "
              "Run tag_dependence_kinds.py first.")
        return {}

    if len(temps) <= 1:
        vals = [deltas.get((k, temps[0]), 0) for k in names]
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=150)
        colors = ["#4A7DB8" if d >= 0 else "#B84A4A" for d in vals]
        bars = ax.barh(names, vals, color=colors, edgecolor="black", linewidth=0.8)
        for b, d in zip(bars, vals):
            ax.text(d + (1 if d >= 0 else -1), b.get_y() + b.get_height()/2, f"{d:+.0f}",
                    va="center", ha="left" if d >= 0 else "right", fontsize=9, fontweight="bold")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Success-rate delta, precise remarks vs. no remarks (percentage points)")
        ax.set_title("Effect of precise remarks by dependence kind\n(analogue of paper's Table 2)")
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        plt.savefig(outdir / "fig_table2_style_by_kind.png")
        plt.close()
        return {k: deltas.get((k, temps[0])) for k in names}

    # Color encodes TEMPERATURE (consistent with the Table-1-style figure);
    # sign is conveyed by the bar's direction (left/right of zero) and the
    # +/- in its label, not by color -- using color for both would make the
    # legend misleading (a mix of sign-colored and temperature-labeled bars).
    temp_colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(temps)))
    y = np.arange(len(names))
    height = 0.8 / len(temps)
    fig, ax = plt.subplots(figsize=(7.8, 1.6 + 1.0*len(names)), dpi=150)
    xmax = max([abs(v) for v in deltas.values()] + [10])
    for i, t in enumerate(temps):
        vals = [deltas.get((k, t), np.nan) for k in names]
        offset = (i - (len(temps)-1)/2) * height
        bars = ax.barh(y + offset, vals, height, label=f"T={t}",
                       color=temp_colors[i], edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(v + (xmax*0.03 if v >= 0 else -xmax*0.03), b.get_y() + b.get_height()/2,
                        f"{v:+.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlim(-xmax*1.25, xmax*1.25)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel("Success-rate delta, precise remarks vs. no remarks (percentage points)")
    ax.set_title("Effect of precise remarks by dependence kind and temperature\n(analogue of paper's Table 2, T=0.2/0.8/1.2 columns)")
    ax.legend(title="Sampling temperature", fontsize=8, title_fontsize=8,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(outdir / "fig_table2_style_by_kind_and_temperature.png")
    plt.close()
    return {f"{k}@T{t}": v for (k, t), v in deltas.items()}


def table1_literal(rows, outdir, metric="coarse"):
    order = ["no_remarks", "vague_remarks", "compiler_remarks", "precise_remarks"]
    label = {"no_remarks": "No Remarks", "vague_remarks": "Vague Remarks",
              "compiler_remarks": "Precise (compiler pass)",
              "precise_remarks": "Precise (python tool)"}
    compilers = sorted(set(r.get("compiler", "clang") for r in rows))
    conditions = [c for c in order if any(r["condition"] == c for r in rows)]
    temps = sorted(set(r.get("temperature", "0.8") for r in rows), key=float)

    col_labels = ["Compiler", "Config"] + [f"T={t}" for t in temps]
    cell_rows = []
    for comp in compilers:
        for cond in conditions:
            vals = []
            for t in temps:
                trows = [r for r in rows if r.get("compiler", "clang") == comp
                         and r["condition"] == cond and r.get("temperature", "0.8") == t]
                vals.append(f"{100.0*sum(is_success(r, metric) for r in trows)/len(trows):.2f}%" if trows else "--")
            comp_label = {"clang": "Clang", "icx": "Intel (icx)", "icpx": "Intel (icpx)"}.get(comp, comp.capitalize())
            cell_rows.append([comp_label, label[cond]] + vals)

    n_cols = 2 + len(temps)
    # Compiler and Config need much more horizontal room than the T=
    # columns, or long labels ("Precise (compiler pass)") get clipped.
    col_w = [0.16, 0.34] + [0.50 / len(temps)] * len(temps)
    fig_h = 0.9 + 0.42 * len(cell_rows)
    fig, ax = plt.subplots(figsize=(3.0 + 1.6*len(temps), fig_h), dpi=150)
    ax.axis("off")
    tbl = ax.table(cellText=cell_rows, colLabels=col_labels, colWidths=col_w,
                   cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#999999")
        cell.PAD = 0.04
        if r == 0:
            cell.set_text_props(fontweight="bold", color="white")
            cell.set_facecolor("#2E4A7D")
        elif c <= 1:
            cell.set_text_props(ha="left")
    plt.title("Table 1 (our data). Success rate of vectorization by compiler,\n"
              "condition and temperature, over real TSVC loops.", fontsize=10, pad=14)
    plt.tight_layout()
    plt.savefig(outdir / "table1_literal.png", bbox_inches="tight")
    plt.close()
    return cell_rows


def fig_heatmap(rows, outdir, metric="coarse"):
    loops = sorted(set(r["loop"] for r in rows))
    conds = sorted(set(r["condition"] for r in rows),
                    key=lambda c: ["no_remarks", "vague_remarks", "compiler_remarks", "precise_remarks"].index(c)
                    if c in ["no_remarks", "vague_remarks", "compiler_remarks", "precise_remarks"] else 99)
    grid = np.zeros((len(loops), len(conds)))
    for i, loop in enumerate(loops):
        for j, cond in enumerate(conds):
            trials = [r for r in rows if r["loop"] == loop and r["condition"] == cond]
            grid[i, j] = 100.0 * sum(is_success(r, metric) for r in trials) / len(trials) if trials else np.nan

    fig, ax = plt.subplots(figsize=(1.4 + 1.3*len(conds), 0.22*len(loops) + 1.5), dpi=150)
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(conds))); ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(loops))); ax.set_yticklabels(loops, fontsize=6)
    plt.colorbar(im, ax=ax, label="Success rate (%)", shrink=0.7)
    ax.set_title(f"Per-loop success across all {len(loops)} loops")
    plt.tight_layout()
    plt.savefig(outdir / "fig_heatmap_all_loops.png")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/results.csv")
    ap.add_argument("--manifest", default="data/loops_hard46_clean.json")
    ap.add_argument("--outdir", default="results/figures")
    ap.add_argument("--metric", default="coarse", choices=["coarse", "no_restrict", "pure"])
    args = ap.parse_args()
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    rows, manifest = load(args.csv, args.manifest)
    print(f"Loaded {len(rows)} trial rows across {len(set(r['loop'] for r in rows))} loops (metric={args.metric}).")

    compilers = sorted(set(r.get("compiler", "clang") for r in rows))
    print(f"Compiler(s) present in this data: {compilers}")

    cell_rows = table1_literal(rows, outdir, metric=args.metric)
    print("\nTable 1 (literal):")
    for r in cell_rows:
        print("  " + " | ".join(r))

    if len(compilers) == 1:
        t1 = fig_table1_style(rows, outdir, metric=args.metric)
        print("\nTable-1-style (bar chart) success rates:", {k: round(v, 1) for k, v in t1.items()})
        t2 = fig_table2_style(rows, manifest, outdir, metric=args.metric)
        if t2:
            print("Table-2-style deltas by kind:", {k: round(v, 1) for k, v in t2.items()})
        table2_literal(rows, manifest, outdir, metric=args.metric)
        fig_heatmap(rows, outdir, metric=args.metric)
    else:
        # multiple compilers: NEVER silently average clang+icx together --
        # split into one subfolder per compiler for the bar charts/heatmap,
        # and one labeled literal Table 2 per compiler at the top level
        # (Table 1 already combines them in one image -- see table1_literal
        # above -- but Table 2's categories are compiler-pass-specific, so
        # mixing compilers in one Table 2 would be misleading).
        for comp in compilers:
            comp_rows = [r for r in rows if r.get("compiler", "clang") == comp]
            comp_dir = outdir / comp
            comp_dir.mkdir(parents=True, exist_ok=True)
            kind_field = "dependence_kind" if comp == "clang" else f"dependence_kind_{comp}"
            t1 = fig_table1_style(comp_rows, comp_dir)
            print(f"\n[{comp}] Table-1-style success rates:", {k: round(v, 1) for k, v in t1.items()})
            t2 = fig_table2_style(comp_rows, manifest, comp_dir, kind_field=kind_field)
            if t2:
                print(f"[{comp}] Table-2-style deltas by kind:", {k: round(v, 1) for k, v in t2.items()})
            else:
                print(f"[{comp}] No '{kind_field}' tags in manifest -- run "
                      f"tag_dependence_kinds.py --cc {comp} first for the Table-2-style chart.")
            table2_literal(comp_rows, manifest, outdir, kind_field=kind_field, compiler_label=comp)
            fig_heatmap(comp_rows, comp_dir)

    print(f"\nFigures written to {outdir}/")


if __name__ == "__main__":
    main()

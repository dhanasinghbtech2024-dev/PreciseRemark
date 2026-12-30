"""
run_experiment.py

Orchestrates the full comparison across a set of TSVC-style loops and
three conditions, reproducing the structure of the paper's Table 1/2:

    1. no_remarks       - agent gets only the raw loop
    2. vague_remarks    - agent gets Clang's default -Rpass-missed text
    3. precise_remarks  - agent gets our AUTO-GENERATED precise remark
                           (remark_generator.py) -- this is our contribution

For each loop x condition, runs N trials (default 5, keep small given API
cost/time budget), and records: compiled?, vectorized?, semantically
equivalent?, attempts used.

Expects a `loops.json` manifest describing each loop (see loops.example.json).

Usage:
    python3 run_experiment.py --manifest data/loops.json --out results/results.csv --trials 5
"""

import argparse
import concurrent.futures
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from compiler_config import get_cc
from remark_generator import generate_remarks
from agent_harness import (
    run_agent_with_retries,
    get_gemini_client,
    load_gemini_keys,
    DEFAULT_CASCADE_MODELS,
    SUPPORTED_MODELS,
    normalize_model_list,
)
from vectorize_check import check_vectorized
from diff_test import build_and_run, compare, run_strict_diff_test, benchmark_runtime_ns

import tempfile

GENERIC_MASK_TIP = (
    "General tip (no compiler analysis provided): Clang often rejects a ternary "
    "select ('cond ? x : 0.0f') under -O3. For conditional accumulations ('+='), "
    "prefer multiplicative masking ('float m = (cond) ? 1.0f : 0.0f; a[i] += m * expr;') "
    "so LLVM emits unconditional fmul/fadd (caution: 0.0f * Inf yields NaN)."
)


def strip_suggestion(remarks: str | None) -> str | None:
    """Ablation: keep diagnosis only, drop everything after '; suggestion:'."""
    if not remarks:
        return None
    out = []
    for block in remarks.split("\n\n"):
        idx = block.find("; suggestion:")
        out.append(block[:idx].strip() if idx != -1 else block.strip())
    return "\n\n".join(out)


def keep_suggestion_only(remarks: str | None) -> str | None:
    """Ablation: keep prescription/suggestion only, drop diagnosis."""
    if not remarks:
        return None
    out = []
    for block in remarks.split("\n\n"):
        idx = block.find("; suggestion:")
        if idx != -1:
            out.append("suggestion:" + block[idx + len("; suggestion:"):])
        else:
            out.append(block.strip())
    return "\n\n".join(out)


def get_vague_remarks(source_path: Path, extra_cflags: list[str] | None = None) -> str:
    """Compile with -Rpass-missed to capture Clang's own default diagnostic
    text, representing the paper's 'vague remarks' condition."""
    compiler = get_cc()
    flags = list(extra_cflags or [])
    result = subprocess.run(
        [compiler, "-O3", *flags, "-c", "-Rpass-missed=loop-vectorize",
         "-Rpass-analysis=loop-vectorize", "-o", os.devnull, str(source_path)],
        capture_output=True, text=True,
    )
    return (result.stdout + result.stderr).strip() or "(no diagnostic emitted)"


def get_compiler_remarks(source_path: Path, extra_cflags: list[str] | None = None) -> str | None:
    """4th condition: precise remarks produced INSIDE the compiler by our
    LLVM 18 pass plugin (compiler/PreciseRemarks.so), via Clang's own remark
    machinery -- no Python parsing of the source. Uses -g so DebugLoc carries
    exact source line/col and source snippets (e.g. a[i+1])."""
    plugin = Path(__file__).resolve().parent.parent / "compiler" / "PreciseRemarks.so"
    if not plugin.exists():
        raise FileNotFoundError(
            f"{plugin} not found. Build it first: sh compiler/build.sh (Linux, LLVM 18).")
    compiler = get_cc()
    flags = list(extra_cflags or [])
    result = subprocess.run(
        [compiler, "-O3", *flags, "-g", "-fno-discard-value-names", f"-fpass-plugin={plugin}",
         "-Rpass-analysis=precise-remarks", "-c", "-o", os.devnull, str(source_path)],
        capture_output=True, text=True,
    )
    lines = []
    for ln in (result.stdout + result.stderr).splitlines():
        if "remark:" in ln:
            ln = ln.split(" [-Rpass", 1)[0].strip()
            lines.append(ln)
    return "\n\n".join(lines) if lines else None


def run_one(client, models, loop_entry, condition, temperature, trial_idx, workdir,
            assigned_keys: tuple[tuple[int, str], tuple[int, str]] | tuple[int, str] | None = None,
            delay: float = 0.0,
            allow_model_fallback: bool = True,
            extra_cflags: list[str] | None = None,
            strict_diff: bool = False,
            run_bench: bool = False):
    loop_path = Path(loop_entry["file"])
    source = loop_path.read_text()
    flags = list(extra_cflags or [])
    int_arrays = loop_entry.get("int_arrays", [])
    return_type = loop_entry.get("return_type", "void")

    if condition == "no_remarks":
        remarks = None
    elif condition == "vague_remarks":
        remarks = get_vague_remarks(loop_path, extra_cflags=flags)
    elif condition == "precise_remarks":
        auto = generate_remarks(source, filename=str(loop_path))
        remarks = "\n\n".join(auto) if auto else None
    elif condition == "compiler_remarks":
        remarks = get_compiler_remarks(loop_path, extra_cflags=flags)
    elif condition == "compiler_diag_only":
        remarks = strip_suggestion(get_compiler_remarks(loop_path, extra_cflags=flags))
    elif condition == "compiler_sug_only":
        remarks = keep_suggestion_only(get_compiler_remarks(loop_path, extra_cflags=flags))
    elif condition == "generic_mask_tip":
        remarks = GENERIC_MASK_TIP
    else:
        raise ValueError(condition)

    remark_count = 0
    if remarks:
        if condition in ("compiler_remarks", "compiler_diag_only"):
            remark_count = remarks.count("remark:")
        elif condition == "compiler_sug_only":
            remark_count = remarks.count("suggestion:")
        elif condition == "generic_mask_tip":
            remark_count = 1
        else:
            remark_count = remarks.count("assumed ")

    # Include temperature in filename so sweeps never overwrite earlier trials.
    flag_tag = "_nat" if "-march=native" in flags else ""
    out_path = workdir / f"{loop_entry['name']}_{condition}{flag_tag}_T{temperature}_{trial_idx}.c"
    agent_result = run_agent_with_retries(
        client, models, source, remarks, out_path,
        max_attempts=3, temperature=temperature,
        assigned_keys=assigned_keys,
        delay=delay,
        allow_model_fallback=allow_model_fallback,
    )

    used_restrict = False
    used_pragma = False
    if agent_result["final_code"]:
        used_restrict = bool(re.search(r"\brestrict\b|__restrict", agent_result["final_code"]))
        used_pragma = bool(re.search(r"#pragma\s", agent_result["final_code"]))

    row = {
        "loop": loop_entry["name"],
        "condition": condition,
        "temperature": temperature,
        "trial": trial_idx,
        "compiled": agent_result["success"],
        "vectorized": False,
        "semantically_equivalent": None,
        "used_restrict": used_restrict,
        "used_pragma": used_pragma,
        "pure_source_ok": False,
        "strict_no_ov_ok": False,
        "strict_ok": False,
        "attempts": agent_result["attempts"],
        "model_used": agent_result.get("model_used", "unknown"),
        "remark_count": remark_count,
        "cflags": " ".join(flags) if flags else "-O3",
        "multi_ok": "",
        "nan_inf_ok": "",
        "overlap_ok": "",
        "orig_ns": "",
        "new_ns": "",
        "speedup": "",
    }

    if agent_result["success"]:
        vec_result = check_vectorized(out_path, extra_flags=flags)
        row["vectorized"] = vec_result["vectorized"]
        if strict_diff:
            sres = run_strict_diff_test(
                loop_path, out_path, loop_entry["func"], loop_entry["arrays"],
                int_arrays=int_arrays, return_type=return_type, extra_flags=flags,
            )
            row["semantically_equivalent"] = sres["standard_ok"] if not sres["detail"].startswith("error:") else sres["detail"]
            row["multi_ok"] = sres["multi_ok"]
            row["nan_inf_ok"] = sres["nan_inf_ok"]
            row["overlap_ok"] = "" if sres["overlap_ok"] is None else sres["overlap_ok"]
        else:
            try:
                with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
                    orig_out = build_and_run(loop_path, loop_entry["func"], loop_entry["arrays"],
                                              loop_entry.get("length", 1000), 42, Path(tmp1),
                                              int_arrays=int_arrays, return_type=return_type,
                                              extra_flags=flags)
                    new_out = build_and_run(out_path, loop_entry["func"], loop_entry["arrays"],
                                             loop_entry.get("length", 1000), 42, Path(tmp2),
                                             int_arrays=int_arrays, return_type=return_type,
                                             extra_flags=flags)
                row["semantically_equivalent"] = compare(orig_out, new_out)
            except Exception as e:
                row["semantically_equivalent"] = f"error: {e}"
        row["pure_source_ok"] = bool(
            row["compiled"] and row["vectorized"]
            and row["semantically_equivalent"] is True
            and not used_restrict and not used_pragma
        )
        if strict_diff:
            ov_pass = (row["overlap_ok"] == "") or (row["overlap_ok"] is True)
            row["strict_no_ov_ok"] = bool(
                row["pure_source_ok"] and row["multi_ok"] is True and row["nan_inf_ok"] is True
            )
            row["strict_ok"] = bool(row["strict_no_ov_ok"] and ov_pass)
        if run_bench and row["pure_source_ok"]:
            try:
                blen = max(loop_entry.get("length", 1024), 4096) if not any(x in loop_entry["name"] for x in ("pb_trisolv","pb_atax","pb_bicg","pb_gesummv","pb_mvt","pb_gemver","pb_gemm","pb_jacobi2d","pb_seidel2d","pb_fdtd2d","pb_syrk_row","pb_cholesky_row")) else 1024
                t_o = benchmark_runtime_ns(loop_path, loop_entry["func"], loop_entry["arrays"],
                                           length=blen, reps=100, runs=5,
                                           int_arrays=int_arrays, return_type=return_type,
                                           extra_flags=flags)
                t_n = benchmark_runtime_ns(out_path, loop_entry["func"], loop_entry["arrays"],
                                           length=blen, reps=100, runs=5,
                                           int_arrays=int_arrays, return_type=return_type,
                                           extra_flags=flags)
                row["orig_ns"] = f"{t_o:.1f}"
                row["new_ns"] = f"{t_n:.1f}"
                row["speedup"] = f"{t_o / max(t_n, 1e-6):.3f}"
            except Exception:
                pass

    return row


FIELDNAMES = [
    "loop",
    "condition",
    "temperature",
    "trial",
    "compiled",
    "vectorized",
    "semantically_equivalent",
    "used_restrict",
    "used_pragma",
    "pure_source_ok",
    "strict_no_ov_ok",
    "strict_ok",
    "attempts",
    "model_used",
    "remark_count",
    "cflags",
    "multi_ok",
    "nan_inf_ok",
    "overlap_ok",
    "orig_ns",
    "new_ns",
    "speedup",
]


def main():
    parser = argparse.ArgumentParser(description="Run TSVC optimization experiment with Gemini.")
    parser.add_argument("--manifest", default=None, help="Path to loops.json manifest")
    parser.add_argument("--out", default=None, help="Path to output results CSV file")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--temperature", type=float, nargs="+", default=[0.8],
                        help="One or more sampling temperatures, e.g. --temperature 0.2 0.8 1.2 "
                             "for a full sweep (matches the paper's T=0.2/0.8/1.2 columns). "
                             "Default is a single run at T=0.8.")
    parser.add_argument("--model", nargs="+",
                        default=DEFAULT_CASCADE_MODELS,
                        help="Gemini model name(s) in priority fallback order. "
                             f"Supported: {', '.join(SUPPORTED_MODELS.keys())} or friendly names like '3.8 Flash'.")
    parser.add_argument("--list-models", action="store_true",
                        help="List all supported/integrated Flash models and exit.")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API Key (single, defaults to GEMINI_API_KEY environment variable)")
    parser.add_argument("--api-keys", nargs="+", default=None,
                        help="One or more Gemini API keys to use in rotation")
    parser.add_argument("--list-keys", action="store_true",
                        help="List all configured API keys (masked) and exit.")
    parser.add_argument("--delay", type=float, default=12.0,
                        help="Delay in seconds between LLM calls to respect 5 RPM rate limit (default: 12.0s)")
    parser.add_argument("--workdir", default="results/generated")
    parser.add_argument("--conditions", nargs="+",
                        default=["no_remarks", "vague_remarks", "precise_remarks"],
                        choices=["no_remarks", "vague_remarks", "precise_remarks",
                                 "compiler_remarks", "compiler_diag_only",
                                 "compiler_sug_only", "generic_mask_tip"],
                        help="Feedback conditions to run.")
    parser.add_argument("--extra-cflags", nargs="*", default=[],
                        help="Extra compiler flags (e.g. --extra-cflags -march=native).")
    parser.add_argument("--strict-diff", action="store_true",
                        help="Run multi-size/seed, NaN/Inf, and overlapping-buffer checks.")
    parser.add_argument("--interleave", action="store_true",
                        help="Interleave all conditions per (temperature, trial, loop) to eliminate temporal model drift.")
    parser.add_argument("--bench", action="store_true",
                        help="Benchmark median runtime speedup for pure_source_ok outputs.")
    parser.add_argument("--no-resume", action="store_true",
                        help="Do not resume from existing results.csv; start fresh")
    parser.add_argument("--workers", type=int, default=1,
                        help="Number of concurrent worker threads (default: 1). "
                             "Distributes API keys evenly across parallel tasks.")
    parser.add_argument("--strict-model", action="store_true",
                        help="Disable fallback to weaker/other models; pin strictly to the first "
                             "model in --model and rotate only across leased API keys.")
    parser.add_argument("--only-loops", nargs="+", default=None,
                        help="Optional subset of loop names from the manifest to run.")
    args = parser.parse_args()

    if args.list_models:
        print("Supported & Integrated Gemini Flash Models:")
        for model_id, display_name in SUPPORTED_MODELS.items():
            is_default = " [in default fallback cascade]" if model_id in DEFAULT_CASCADE_MODELS else ""
            print(f"  - {model_id:<26} : {display_name}{is_default}")
        print("\nYou can pass model names using either the API ID (e.g. gemini-3.8-flash) or friendly name (e.g. '3.8 Flash').")
        sys.exit(0)

    if args.list_keys:
        keys = load_gemini_keys(args.api_key, args.api_keys)
        print(f"Configured Gemini API Keys ({len(keys)} total):")
        for i, k in enumerate(keys, 1):
            masked = f"{k[:8]}...{k[-4:]}" if len(k) > 12 else "***"
            print(f"  key_{i:<2} : {masked}")
        sys.exit(0)

    if not args.manifest or not args.out:
        parser.error("the following arguments are required: --manifest, --out")

    models = normalize_model_list(args.model)
    if args.strict_model:
        models = [models[0]]
    args.model = models

    with open(args.manifest) as f:
        loops = json.load(f)
    if args.only_loops:
        wanted = set(args.only_loops)
        loops = [e for e in loops if e["name"] in wanted]
        if not loops:
            parser.error(f"No loops matched --only-loops {args.only_loops}")

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    client = get_gemini_client(args.api_key, args.api_keys)
    conditions = args.conditions

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # RESUME SUPPORT: if a results file already exists (e.g. from a run that
    # crashed partway through), read which (loop, condition, trial) rows are
    # already done and skip them instead of re-spending API calls on them.
    completed = set()
    file_exists = out_path.exists() and out_path.stat().st_size > 0
    if file_exists and not args.no_resume:
        try:
            with open(out_path, newline="") as f:
                for r in csv.DictReader(f):
                    # older CSVs (before the temperature sweep) have no
                    # "temperature" column -- treat those rows as T=0.8,
                    # the default that was implicitly used at the time.
                    temp = float(r["temperature"]) if r.get("temperature") else 0.8
                    completed.add((r["loop"], r["condition"], temp, int(r["trial"])))
            if completed:
                print(f"[Resume] Found existing {out_path} with {len(completed)} completed rows -- resuming.\n")
        except Exception as e:
            print(f"[Resume Warning] Could not read existing {out_path}: {e}")

    # Open in append mode and write each row IMMEDIATELY as it completes, so
    # a crash (network blip, server error, Ctrl+C) never loses prior work.
    csv_mode = "w" if (args.no_resume or not file_exists) else "a"
    csv_file = open(out_path, csv_mode, newline="")
    writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
    if not file_exists or args.no_resume:
        writer.writeheader()
        csv_file.flush()

    temperatures = args.temperature
    total = len(loops) * len(conditions) * len(temperatures) * args.trials
    done = len(completed)
    skipped_this_run = 0

    try:
        tasks = []
        if args.interleave:
            for temperature in temperatures:
                for trial in range(args.trials):
                    for loop_entry in loops:
                        for condition in conditions:
                            key = (loop_entry["name"], condition, temperature, trial)
                            if key in completed:
                                skipped_this_run += 1
                            else:
                                tasks.append((loop_entry, condition, temperature, trial))
        else:
            for loop_entry in loops:
                for condition in conditions:
                    for temperature in temperatures:
                        for trial in range(args.trials):
                            key = (loop_entry["name"], condition, temperature, trial)
                            if key in completed:
                                skipped_this_run += 1
                            else:
                                tasks.append((loop_entry, condition, temperature, trial))

        if args.workers <= 1:
            for loop_entry, condition, temperature, trial in tasks:
                if done > 0 and args.delay > 0:
                    print(f"       [Pacing] Waiting {args.delay}s before selecting next key...", flush=True)
                    time.sleep(args.delay)

                assigned_keys = client.acquire_key_triad(3)
                p_info = assigned_keys[0]
                backups_str = ", ".join(f"key_{k[0]}" for k in assigned_keys[1:])
                print(f"\n[{done+1}/{total}] Running {loop_entry['name']} [{condition}] "
                      f"T={temperature} (trial {trial+1}/{args.trials})...", flush=True)
                model_display = args.model if isinstance(args.model, list) else [args.model]
                print(f"       -> Leased primary key_{p_info[0]} with exclusive backups [{backups_str}] | Models: {model_display}...", flush=True)

                try:
                    row = run_one(client, args.model, loop_entry, condition,
                                  temperature, trial, workdir,
                                  assigned_keys=assigned_keys,
                                  delay=args.delay,
                                  allow_model_fallback=not args.strict_model,
                                  extra_cflags=args.extra_cflags,
                                  strict_diff=args.strict_diff,
                                  run_bench=args.bench)
                except Exception as exc:
                    print(f"       !! FAILED after retries & fallbacks: {exc}", file=sys.stderr, flush=True)
                    row = {
                        "loop": loop_entry["name"], "condition": condition,
                        "temperature": temperature, "trial": trial,
                        "compiled": False, "vectorized": False,
                        "semantically_equivalent": None,
                        "used_restrict": False, "used_pragma": False,
                        "pure_source_ok": False, "strict_no_ov_ok": False, "strict_ok": False,
                        "attempts": 0, "model_used": "failed", "remark_count": 0,
                        "cflags": " ".join(args.extra_cflags) if args.extra_cflags else "-O3",
                        "multi_ok": "", "nan_inf_ok": "", "overlap_ok": "",
                        "orig_ns": "", "new_ns": "", "speedup": "",
                    }
                finally:
                    client.release_key_triad(assigned_keys)

                writer.writerow(row)
                csv_file.flush()
                done += 1
                print(f"       => Result: compiled={row['compiled']} | vectorized={row['vectorized']} | "
                      f"equiv={row['semantically_equivalent']} (attempts={row['attempts']} | "
                      f"model={row['model_used']})", flush=True)
        else:
            print(f"\n[Parallel] Distributing {len(tasks)} tasks across {args.workers} workers (key pool: {len(client.keys)} keys)...\n", flush=True)
            csv_lock = threading.Lock()
            print_lock = threading.Lock()
            worker_state = threading.local()
            worker_counter_lock = threading.Lock()
            worker_seq = 0

            def process_task(task_tuple):
                nonlocal done, worker_seq
                loop_entry, condition, temperature, trial = task_tuple

                # Identify worker ID and manage initial stagger or inter-task pacing
                if not hasattr(worker_state, "worker_id"):
                    with worker_counter_lock:
                        worker_state.worker_id = worker_seq
                        worker_seq += 1
                    # Stagger initial start across workers so they don't hit the API at the exact same instant
                    initial_stagger = min(worker_state.worker_id * 1.5, 6.0)
                    if initial_stagger > 0:
                        time.sleep(initial_stagger)
                elif getattr(worker_state, "has_run", False):
                    # Worker completed a previous task; wait configured delay before selecting next key
                    if args.delay > 0:
                        with print_lock:
                            print(f"       [Worker {worker_state.worker_id+1} Pacing] Completed task. "
                                  f"Waiting {args.delay}s before selecting next key...", flush=True)
                        time.sleep(args.delay)

                # Atomically lease key triad from remaining available keys in pool
                assigned_keys = client.acquire_key_triad(3)
                p_info = assigned_keys[0]
                backups_str = ", ".join(f"key_{k[0]}" for k in assigned_keys[1:])

                with print_lock:
                    print(f"[{done+1}/{total}] [Worker {worker_state.worker_id+1}] Starting {loop_entry['name']} [{condition}] "
                          f"T={temperature} (trial {trial+1}/{args.trials}) on key_{p_info[0]} (backups: [{backups_str}])...", flush=True)

                try:
                    row = run_one(client, args.model, loop_entry, condition,
                                  temperature, trial, workdir,
                                  assigned_keys=assigned_keys,
                                  delay=args.delay,
                                  allow_model_fallback=not args.strict_model,
                                  extra_cflags=args.extra_cflags,
                                  strict_diff=args.strict_diff,
                                  run_bench=args.bench)
                except Exception as exc:
                    with print_lock:
                        print(f"       !! FAILED [{loop_entry['name']} {condition} on key_{p_info[0]}]: {exc}", file=sys.stderr, flush=True)
                    row = {
                        "loop": loop_entry["name"], "condition": condition,
                        "temperature": temperature, "trial": trial,
                        "compiled": False, "vectorized": False,
                        "semantically_equivalent": None,
                        "used_restrict": False, "used_pragma": False,
                        "pure_source_ok": False, "strict_no_ov_ok": False, "strict_ok": False,
                        "attempts": 0, "model_used": "failed", "remark_count": 0,
                        "cflags": " ".join(args.extra_cflags) if args.extra_cflags else "-O3",
                        "multi_ok": "", "nan_inf_ok": "", "overlap_ok": "",
                        "orig_ns": "", "new_ns": "", "speedup": "",
                    }
                finally:
                    client.release_key_triad(assigned_keys)
                    worker_state.has_run = True

                with csv_lock:
                    done += 1
                    writer.writerow(row)
                    csv_file.flush()
                    with print_lock:
                        print(f"       => Result [{loop_entry['name']} {condition} trial {trial+1}]: "
                              f"compiled={row['compiled']} | vec={row['vectorized']} | "
                              f"equiv={row['semantically_equivalent']} (model={row['model_used']})", flush=True)

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
                list(executor.map(process_task, tasks))
    finally:
        csv_file.close()

    if skipped_this_run:
        print(f"\nSkipped {skipped_this_run} already-completed rows from a previous run.")
    print(f"Wrote results incrementally to {out_path} ({done} total rows).")


if __name__ == "__main__":
    main()

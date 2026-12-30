# NEW: compiler-level code (Layer 2)

`compiler/PreciseRemarks.cpp` is a real LLVM pass plugin (1,284 lines of C++) that runs
inside Clang -O3, reads LLVM's LoopAccessAnalysis, and emits structured dependence
remarks. See `compiler/README.md`. Everything under `src/` is external Python tooling
(Layer 1). `src/analyze_results.py` reproduces the numbers in the write-up.
Run the pass-based condition with `--conditions compiler_remarks` (Linux/WSL/Colab only).

---

# TSVC Precise-Remarks Project

Extends *"AI Coding Agents Need Better Compiler Remarks"* (Deo, Campanoni,
McMichen — Northwestern, 2026) by **automating** the paper's headline
result: instead of hand-writing precise dependence remarks, this project
detects loop-carried array dependences automatically and generates
remarks in the paper's exact format, then feeds them to an LLM agent
exactly as the paper's workflow does (Figure 1).

## Findings so far (from the first real pilot run + verification pass)

0. **Crash fix (after your first live run hit a 504 DEADLINE_EXCEEDED):**
   the retry logic only recognized rate-limit/timeout errors, not transient
   5xx server errors, so one Google-side hiccup crashed the whole run and
   your 6 completed results were never saved (the script only wrote the
   CSV at the very end). Both are now fixed: `agent_harness.py` treats
   5xx/DEADLINE_EXCEEDED as recoverable and retries with backoff, and
   `run_experiment.py` now writes each row to `results.csv` immediately as
   it completes and **resumes automatically** if you rerun the exact same
   command after a crash (it skips rows already in the CSV). Just rerun
   your command again if it ever stops partway through.

1. **Confirmed on real TSVC source.** `remark_generator.py` correctly
   detects dependences on real, unmodified loops pulled from `tsvc_full.c`
   -- including a cross-*statement* dependence in `s1213` that reproduces
   the paper's headline example almost exactly (`assumed write-after-read
   dependence between a[i+1]... and a[i]...`).
2. **Important caveat discovered: some TSVC loops are no longer "hard."**
   `s112` and `s1221` (simple constant-offset recurrences) are already
   auto-vectorized by baseline Clang -O3 with **zero rewriting**, thanks
   to LLVM's built-in "first-order recurrence" vectorization (present for
   years, using vector shuffles to read the previous lane). This means a
   100% success rate on these loops in the `no_remarks` condition proves
   nothing about remark quality -- the compiler didn't need help. **Use
   `s1213` and `s221` as your primary evidence** (see `data/loops.json`
   notes) -- both are confirmed to fail baseline vectorization, so any
   success there is a real result of the agent's rewrite.
3. **A real limitation surfaced: canned suggestions can be wrong for true
   recurrences.** On a simple prefix-sum-style loop (`a[i]=a[i-1]+b[i]`),
   the generator's generic "use a temporary" suggestion led the agent to
   apply it too literally, which is *not* sufficient to unlock
   vectorization for a genuine sequential recurrence (only a real
   algorithmic restructuring, like block-wise prefix computation, works
   there). This mirrors the paper's own finding about `WriteAfterWrite`
   remarks: dependence information alone isn't always actionable. Worth
   a paragraph in your report/discussion section -- it's a genuine,
   citable finding, not a failure of the pipeline.

## What each piece does

| File | Role |
|---|---|
| `src/remark_generator.py` | **Our core contribution.** Detects WAR/RAW/WAW array recurrence dependences in a C loop and emits a precise, structured remark (no LLVM internals needed — pure pattern matching on source). |
| `src/agent_harness.py` | Calls the LLM (Gemini via Google GenAI SDK) to rewrite the loop given a remark (or none), with up to 3 retries on **syntax** errors only — matching the paper's methodology. |
| `src/vectorize_check.py` | Compiles the rewritten loop with `-Rpass=loop-vectorize` / `-Rpass=slp-vectorizer` and checks whether Clang actually vectorized it. |
| `src/diff_test.py` | Differential testing: runs original vs. rewritten loop on identical random inputs and checks outputs match — this is how we catch "successful" vectorizations that silently broke semantics. |
| `src/run_experiment.py` | Orchestrates all of the above across a set of loops × 3 conditions (`no_remarks`, `vague_remarks`, `precise_remarks`) × N trials, producing a CSV like the paper's Table 1/2. Includes rate-limiting controls for the free tier. |

## Setup

```bash
# 1. Install Google GenAI SDK
pip install google-genai

# 2. Configure Gemini API keys:
# All 18 keys are integrated into .env (GEMINI_API_KEY_1 through GEMINI_API_KEY_18).
# Inspect your configured keys anytime:
python src/agent_harness.py --list-keys

# Model priority cascade:
# 3.8 Flash -> 3.7 Flash -> 3.6 Flash -> 3.5 Flash -> 3.5 Flash Lite -> 3.1 Flash Lite
# Inspect integrated models:
python src/agent_harness.py --list-models

# 3. Verify Clang is on PATH
clang --version
```

## Quick smoke test (single loop, single condition)

```powershell
cd tsvc_project

# 1. See what our generator produces for a sample recurrence loop
python src/remark_generator.py data/s000_sample.c

# 2. Run the agent once with those remarks
# (Generate remark to a temporary file, then pass it to agent_harness)
python src/remark_generator.py data/s000_sample.c > results/remarks_sample.txt
python src/agent_harness.py `
    --loop data/s000_sample.c `
    --remarks-file results/remarks_sample.txt `
    --out results/generated/s112_precise_0.c `
    --model gemini-3.8-flash

# 3. Check if it vectorized
python src/vectorize_check.py results/generated/s112_precise_0.c

# 4. Check it's still semantically correct
python src/diff_test.py --func s112 `
    --original data/s000_sample.c `
    --rewritten results/generated/s112_precise_0.c `
    --arrays a b --len 1000
```

## Integrated Gemini Models

The harness supports the following Flash models (with automatic quota/rate-limit cascading and user-friendly aliases):

| Friendly Name | Canonical API Model ID | Description |
|---|---|---|
| **3.8 Flash** | `gemini-3.8-flash` | Latest Flash generation |
| **3.7 Flash** | `gemini-3.7-flash` | Gemini 3.7 Flash |
| **3.6 Flash** | `gemini-3.6-flash` | Gemini 3.6 Flash |
| **3.5 Flash** | `gemini-3.5-flash` | Fast, high-accuracy flash model |
| **3 Flash** | `gemini-3-flash-preview` | Gemini 3 Flash preview |
| **3.5 Flash Lite** | `gemini-3.5-flash-lite` | Ultra-fast efficient tier |
| **3.1 Flash Lite** | `gemini-3.1-flash-lite` | Fast lightweight model |

### Using Models & Priority Fallback Cascade

1. **Default Cascade**:
   When `--model` is omitted, the harness automatically cascades through:
   `gemini-3.6-flash` -> `gemini-3.5-flash` -> `gemini-3-flash-preview` -> `gemini-3.7-flash` -> `gemini-3.8-flash` -> `gemini-3.5-flash-lite` -> `gemini-3.1-flash-lite`.
   If any model exhausts free-tier quota (HTTP 429) or is overloaded (HTTP 503), it seamlessly fails over to the next model without losing progress.

2. **Custom Models / Aliases**:
   You can pass canonical IDs or friendly names directly:
   ```bash
   python src/run_experiment.py --manifest data/loops.json --out results/results.csv --model "3.8 Flash" "3.7 Flash"
   ```

3. **List Available Models**:
   ```bash
   python src/agent_harness.py --list-models
   # or
   python src/run_experiment.py --list-models
   ```

## Full experiment — YOUR NEXT STEP

Steps 1–2 below are already done in this project (`data/loops.json` is
filled in with 5 real TSVC loops). Just do this:

1. **Rotate your API key first** (see warning above), create a fresh
   `.env` from `.env.example` with the new key.
2. **Run the full manifest** — start with a small trial count to confirm
   everything works and watch your free-tier quota:
   ```powershell
   python src/run_experiment.py --manifest data/loops.json `
       --out results/results.csv --trials 3 --temperature 0.8 `
       --delay 4.0
   ```
   This runs 5 loops × 3 conditions × 3 trials = 45 API calls. At a
   4-second delay that's ~3 minutes of wall time, well under typical free
   Gemini-tier daily limits.
3. Once that completes cleanly, **increase `--trials` to 5 or more** and
   rerun for a more statistically meaningful sample — rerun the whole
   command, it will overwrite `results/results.csv`.
4. **Send me the resulting `results/results.csv`** and I'll help you
   build the comparison tables and write up the findings section,
   including the two things already found (see "Findings so far" above).

Optional, if you have time after that: add more loop kernels beyond the
5 included here (see the `note` field in each `loops.json` entry for
which loops are genuinely hard vs. already-solved by the compiler) —
prioritize loops confirmed to fail baseline vectorization, the same way
`s1213` and `s221` were checked here.

## Known limitations of this implementation (be upfront about these in your report)

- `remark_generator.py` only handles the **recurrence pattern** (single
  array, constant integer offset from loop index `i`). It does not
  handle multiple arrays, 2D loops, or non-constant offsets — this
  mirrors the paper's own scope limitation to TSVC-style loops, but is
  narrower than a real LLVM dependence pass.
- `diff_test.py` assumes a specific function signature shape
  (`void f(int LEN, float *a, float *b, ...)`) matching TSVC convention.
  Kernels with a different shape need the driver template adjusted.
- Only Clang is scripted (no Intel compiler) — acceptable since the
  paper's biggest reported gains for precise remarks were also
  Clang-side (`ReadAfterWrite`/`WriteAfterRead` cases).
- Cost/time control: each trial is one LLM call; with N trials × 3
  conditions × M loops you control total API calls via `--trials`.
  Start with `--trials 3` and a handful of loops to sanity check before
  scaling up.

## Suggested comparison table for your report

Reproduce the paper's structure with your own generator substituted in:

| Condition | Success rate (T=0.2) | Success rate (T=0.8) | Success rate (T=1.2) |
|---|---|---|---|
| No remarks | | | |
| Vague remarks (Clang default) | | | |
| **Precise remarks (auto-generated, ours)** | | | |

Compare your "precise remarks" row against the paper's hand-written
precise-remark numbers (Table 2: WriteAfterRead +45% at T=0.2, etc.) —
if automated generation gets close to the hand-written ceiling, that's
your headline finding.

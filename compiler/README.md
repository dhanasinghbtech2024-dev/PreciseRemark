# compiler/ — the part of this project that lives INSIDE the compiler

`PreciseRemarks.cpp` is an LLVM (new pass manager) **pass plugin**. It is loaded
into an unmodified Clang with `-fpass-plugin=` and runs at `-O3` immediately
*before* the loop vectorizer.

## What it does
For every innermost loop it reads LLVM's **own** dependence analysis
(`LoopAccessAnalysis` — the analysis the vectorizer itself relies on) and turns
each dependence that blocks vectorization into one structured remark:

* the two conflicting accesses (array name + source line:col)
* the kind, from **true temporal order** (write-after-read / read-after-write /
  write-after-write), not from how the source text happens to be laid out
* the dependence **distance** in elements (when ScalarEvolution proves a constant)
* LLVM's own verdict (e.g. "backward loop-carried")
* a fix suggestion that differs for a **true recurrence** (a temporary cannot
  help) vs a **false/anti dependence** (a temporary can)

It does **not** change the program: it returns `PreservedAnalyses::all()`.
Generated assembly is byte-identical with and without the plugin (checked).

## Build & run (Linux / WSL / Google Colab — needs LLVM 18 dev packages)
    sudo apt install clang-18 llvm-18-dev g++
    sh compiler/build.sh                     # -> compiler/PreciseRemarks.so
    clang-18 -O3 -fno-discard-value-names \
        -fpass-plugin=./compiler/PreciseRemarks.so \
        -Rpass-analysis=precise-remarks -c data/s1213_real.c -o /dev/null

`-fno-discard-value-names` keeps source array names (`a`, `b`) in the IR so the
remark can print them. Windows: the official LLVM installer does not ship the
plugin development libraries — use WSL or Colab.

## Use it as a 4th experiment condition
    python src/run_experiment.py --manifest data/loops.json \
        --out results/results.csv --conditions compiler_remarks --trials 3

## Honest limits
* Prototype tied to LLVM 18's API (`LoopAccessInfoManager`, plugin API); newer
  LLVM versions need small edits.
* Only reports what LoopAccessAnalysis can analyse; unanalysable loops give
  "unknown-direction" remarks or nothing.
* LLVM already prints a *textual* dependence message with
  `-Rpass-analysis=loop-vectorize`; this pass restructures and enriches that
  information — it does not discover dependences LLVM cannot.
* Whether these remarks actually help an LLM agent is only weakly tested so far.

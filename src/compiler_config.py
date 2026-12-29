"""
compiler_config.py -- single source of truth for "which compiler binary are
we running against", so every script in this project (vectorize_check.py,
run_experiment.py, classify_and_crosscheck.py, extract_tsvc_loops.py,
tag_dependence_kinds.py, agent_harness.py, diff_test.py) can target either
Clang or Intel's icx/icpx without duplicating logic.

Resolution order (first one found wins):
  1. an explicit --cc argument passed to the calling script
  2. the CC environment variable
  3. "clang" (the default used throughout this project so far)

IMPORTANT, read before using --cc icx:
  Intel's oneAPI DPC++/C++ Compiler (icx) is LLVM/Clang-based, so most flags
  used in this project (-O3, -Rpass=loop-vectorize, -Rpass-missed=...,
  -fsyntax-only, -fpass-plugin=) are EXPECTED to work, because they are
  Clang-family flags, not Clang-specific ones. However:
    - I (the assistant) cannot install or run icx myself -- my sandbox's
      network egress is restricted to an allowlist that does not include
      Intel's package servers (confirmed: apt.repos.intel.com and
      registrationcenter-download.intel.com both return
      "Host not in allowlist" / HTTP 403 here). Every icx-specific claim
      below is from documentation, NOT from a real test I ran.
    - Whether compiler/PreciseRemarks.so (our LLVM pass plugin, built
      against LLVM 18 headers) actually LOADS into icx depends on which
      LLVM version icx embeds. If icx's -fpass-plugin= rejects the .so
      with an API/version mismatch error, it needs to be rebuilt against
      icx's own LLVM headers -- see compiler/README_INTEL.md.
    - Intel also exposes its OWN optimization report via
      -qopt-report=2 -qopt-report-phase=vec (writes a .optrpt file
      alongside the object file, not stdout/stderr like -Rpass). Whether
      -Rpass-missed/-Rpass-analysis alone gives useful "vague remark"
      text on icx, or whether you also need -qopt-report, is something
      to check with get_vague_remarks_sample.py BEFORE running the full
      experiment -- don't find out 500 API calls in.

Run `python3 src/check_compiler_setup.py --cc icx` first. It verifies all
of the above against your real icx install and tells you, concretely,
whether you're ready to run the full experiment.
"""
import os
import shutil


def get_cc(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    env_cc = os.environ.get("CC")
    if env_cc:
        return env_cc
    # Prefer clang-18 when available so compilation matches LLVM 18 plugin ABI.
    if shutil.which("clang-18"):
        return "clang-18"
    return "clang"


def is_intel(cc: str) -> bool:
    return cc in ("icx", "icpx")

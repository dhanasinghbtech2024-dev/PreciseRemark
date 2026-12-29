"""
agent_harness.py

Runs the refactoring agent exactly as described in the paper's workflow
(Figure 1): given a C loop + compiler feedback, the agent rewrites the
source to enable auto-vectorization. Up to 3 attempts are allowed to fix
SYNTAX errors only (matching the paper's methodology).

Uses Google AI Studio (Gemini) via the `google-genai` Python SDK.

Requires:
    pip install google-genai
    $env:GEMINI_API_KEY="your_actual_gemini_api_key_here"   (PowerShell)
    or export GEMINI_API_KEY="your_actual_gemini_api_key_here" (Bash)

Usage:
    python src/agent_harness.py --loop data/s000_sample.c --remarks "precise_remark_text" --out results/s000_rewritten.c
    python src/agent_harness.py --loop data/s000_sample.c --no-remarks --out results/s000_baseline.c
"""

import argparse
import logging
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from compiler_config import get_cc

# Silence non-critical SDK warnings (e.g. AFC notification)
logging.getLogger("google_genai").setLevel(logging.ERROR)

try:
    from google import genai
    from google.genai import types, errors
except ImportError:
    genai = None
    types = None
    errors = None


SYSTEM_PROMPT = """You are an expert performance engineer. You will be given a C loop \
and (optionally) compiler feedback explaining why it could not be auto-vectorized. \
Your job is to rewrite the C source so that the loop CAN be auto-vectorized by the \
compiler, while STRICTLY PRESERVING the program's semantics (the output must be \
identical for all inputs). Common valid transformations include: introducing \
temporaries to break false dependences, splitting loops, reordering independent \
statements, and array privatization. Do NOT change the function signature. \
Return ONLY the complete rewritten C source code for the function, inside a single \
```c code fence, with no other commentary."""


# Hardcoded API keys removed for security prior to GitHub publication.
# Configure GEMINI_API_KEY or GEMINI_API_KEY_1..N in .env or environment variables.
DEFAULT_GEMINI_KEYS: list[str] = []


def load_gemini_keys(api_key: str | None = None, api_keys: list[str] | None = None) -> list[str]:
    """Loads all Gemini API keys in priority order (key_1, key_2, ...)."""
    if api_keys:
        return [k.strip() for k in api_keys if k and k.strip()]
    if api_key:
        return [api_key.strip()]

    collected: list[str] = []

    # Check env vars and .env file
    env_keys: dict[str, str] = {}
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        try:
            for line in env_file.read_text().splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    k, v = stripped.split("=", 1)
                    env_keys[k.strip()] = v.strip().strip('"').strip("'")
        except Exception:
            pass

    # Look for numbered keys GEMINI_API_KEY_1 to GEMINI_API_KEY_50
    for idx in range(1, 51):
        var_name = f"GEMINI_API_KEY_{idx}"
        val = os.environ.get(var_name) or env_keys.get(var_name)
        if val and val.strip():
            collected.append(val.strip())

    if not collected:
        # Check comma-separated GEMINI_API_KEYS
        val = os.environ.get("GEMINI_API_KEYS") or env_keys.get("GEMINI_API_KEYS")
        if val and val.strip():
            collected = [k.strip() for k in val.split(",") if k.strip()]

    if not collected:
        # Check single GEMINI_API_KEY
        val = os.environ.get("GEMINI_API_KEY") or env_keys.get("GEMINI_API_KEY")
        if val and val.strip():
            collected = [val.strip()]

    # If nothing loaded from env, use default 18 built-in keys
    if not collected:
        collected = list(DEFAULT_GEMINI_KEYS)

    return collected


class GeminiKeyPool:
    """Manages a pool of Gemini API keys, lazily creating and caching genai.Client instances.
    Provides thread-safe, mutually exclusive key-pair reservation (primary + backup)
    to guarantee zero key collision across concurrent workers."""

    def __init__(self, keys: list[str]):
        self.keys = list(keys)
        self._clients: dict[str, Any] = {}
        self._key_index: int = 0
        self._in_use: set[int] = set()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

    def acquire_key_triad(self, count: int = 3) -> list[tuple[int, str]]:
        """Atomically leases an exclusive triad of randomly selected keys (1 primary + 2 backups).
        Guarantees that none of the keys are assigned to any other worker concurrently
        as either primary or backup.
        Returns:
            list of [(idx_1based, key), ...] of length min(count, num_keys)
        """
        with self._cond:
            if not self.keys:
                raise RuntimeError("No API keys configured in pool.")

            num_keys = len(self.keys)
            target_count = min(count, num_keys)

            # Wait if fewer than target_count keys are currently free
            while (num_keys - len(self._in_use)) < target_count:
                self._cond.wait(timeout=1.0)

            # Randomly sample target_count keys from the currently free keys
            free_indices = [i for i in range(num_keys) if i not in self._in_use]
            selected_indices = random.sample(free_indices, target_count)

            for idx in selected_indices:
                self._in_use.add(idx)

            return [(idx + 1, self.keys[idx]) for idx in selected_indices]

    def release_key_triad(self, triad: list[tuple[int, str]] | tuple[tuple[int, str], ...]):
        """Releases the leased triad of keys back to the pool."""
        with self._cond:
            for item in triad:
                idx = item[0] - 1
                self._in_use.discard(idx)
            self._cond.notify_all()

    def acquire_key_pair(self) -> tuple[tuple[int, str], tuple[int, str]]:
        """Backwards compatibility adapter: leases 2 keys."""
        triad = self.acquire_key_triad(count=2)
        if len(triad) == 1:
            return triad[0], triad[0]
        return triad[0], triad[1]

    def release_key_pair(self, primary: tuple[int, str], backup: tuple[int, str]):
        """Backwards compatibility adapter."""
        self.release_key_triad([primary, backup])

    def get_next_key(self) -> tuple[int, str]:
        """Thread-safe round-robin selection of a key from the pool.
        Returns (1-based index, key_string).
        """
        with self._lock:
            if not self.keys:
                raise RuntimeError("No API keys configured in pool.")
            idx = self._key_index % len(self.keys)
            self._key_index += 1
            return idx + 1, self.keys[idx]

    def get_key_at(self, index: int) -> tuple[int, str]:
        """Returns (1-based index, key_string) for a specific index."""
        if not self.keys:
            raise RuntimeError("No API keys configured in pool.")
        idx = index % len(self.keys)
        return idx + 1, self.keys[idx]

    def get_client(self, api_key: str):
        if genai is None:
            print(
                "ERROR: 'google-genai' SDK is not installed.\n"
                "Run: pip install google-genai",
                file=sys.stderr,
            )
            sys.exit(1)
        with self._lock:
            if api_key not in self._clients:
                self._clients[api_key] = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=60000),  # 60s timeout prevents indefinite hangs
                )
            return self._clients[api_key]

    @property
    def models(self):
        """Fallback property for backwards compatibility with raw genai.Client usage."""
        if self.keys:
            return self.get_client(self.keys[0]).models
        raise RuntimeError("No API keys configured in pool.")


def get_gemini_client(api_key: str | None = None, api_keys: list[str] | None = None) -> GeminiKeyPool:
    """Initialize the Google GenAI client pool from API key(s), environment, or .env file."""
    if genai is None:
        print(
            "ERROR: 'google-genai' SDK is not installed.\n"
            "Run: pip install google-genai",
            file=sys.stderr,
        )
        sys.exit(1)

    # Silence non-critical AFC warning
    try:
        from google.genai.models import Models
        Models._logged_afc_warning = True
    except Exception:
        pass

    keys = load_gemini_keys(api_key=api_key, api_keys=api_keys)
    if not keys:
        print(
            "ERROR: No Gemini API keys found.\n"
            "Set GEMINI_API_KEY or GEMINI_API_KEY_1..18 in .env or pass via --api-key / --api-keys.",
            file=sys.stderr,
        )
        sys.exit(1)

    return GeminiKeyPool(keys)


def build_user_prompt(loop_source: str, remarks: str | None) -> str:
    if remarks:
        return (
            f"Here is the C function:\n\n```c\n{loop_source}\n```\n\n"
            f"Compiler feedback about why vectorization failed:\n{remarks}\n\n"
            f"Rewrite the function to enable vectorization while preserving semantics."
        )
    return (
        f"Here is the C function:\n\n```c\n{loop_source}\n```\n\n"
        f"No compiler feedback is available. Rewrite the function to enable "
        f"vectorization while preserving semantics, if possible."
    )


def extract_code_block(response_text: str) -> str | None:
    m = re.search(r"```c\s*\n(.*?)```", response_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # fallback: any fenced block
    m = re.search(r"```\s*\n(.*?)```", response_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # fallback: unclosed code fence
    m = re.search(r"```(?:c)?\s*\n(.*)", response_text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # fallback: raw C code returned without markdown fences
    if "void " in response_text and "for " in response_text:
        return response_text.strip()
    return None



SUPPORTED_MODELS: dict[str, str] = {
    "gemini-3.6-flash": "Gemini 3.6 Flash",
    "gemini-3.5-flash": "Gemini 3.5 Flash",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gemini-3.7-flash": "Gemini 3.7 Flash",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite",
    "gemini-3.1-flash-lite": "Gemini 3.1 Flash Lite",
    "gemini-flash-latest": "Gemini Flash Latest",
}

MODEL_ALIASES: dict[str, str] = {
    # 3.6 Flash
    "3.6": "gemini-3.6-flash",
    "3.6-flash": "gemini-3.6-flash",
    "3.6 flash": "gemini-3.6-flash",
    "gemini-3.6": "gemini-3.6-flash",
    "gemini-3.6-flash": "gemini-3.6-flash",

    # 3.5 Flash
    "3.5": "gemini-3.5-flash",
    "3.5-flash": "gemini-3.5-flash",
    "3.5 flash": "gemini-3.5-flash",
    "gemini-3.5": "gemini-3.5-flash",
    "gemini-3.5-flash": "gemini-3.5-flash",

    # 3 Flash
    "3": "gemini-3-flash-preview",
    "3-flash": "gemini-3-flash-preview",
    "3 flash": "gemini-3-flash-preview",
    "3.0": "gemini-3-flash-preview",
    "3.0-flash": "gemini-3-flash-preview",
    "3.0 flash": "gemini-3-flash-preview",
    "gemini-3": "gemini-3-flash-preview",
    "gemini-3-flash": "gemini-3-flash-preview",
    "gemini-3.0-flash": "gemini-3-flash-preview",
    "gemini-3-flash-preview": "gemini-3-flash-preview",

    # 3.7 Flash
    "3.7": "gemini-3.7-flash",
    "3.7-flash": "gemini-3.7-flash",
    "3.7 flash": "gemini-3.7-flash",
    "gemini-3.7": "gemini-3.7-flash",
    "gemini-3.7-flash": "gemini-3.7-flash",

    # 3.8 Flash
    "3.8": "gemini-3.8-flash",
    "3.8-flash": "gemini-3.8-flash",
    "3.8 flash": "gemini-3.8-flash",
    "gemini-3.8": "gemini-3.8-flash",
    "gemini-3.8-flash": "gemini-3.8-flash",

    # 3.5 Flash Lite
    "3.5-flash-lite": "gemini-3.5-flash-lite",
    "3.5 flash lite": "gemini-3.5-flash-lite",
    "3.5 lite": "gemini-3.5-flash-lite",
    "3.5-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-flash-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-lite": "gemini-3.5-flash-lite",

    # 3.1 Flash Lite
    "3.1-flash-lite": "gemini-3.1-flash-lite",
    "3.1 flash lite": "gemini-3.1-flash-lite",
    "3.1 lite": "gemini-3.1-flash-lite",
    "3.1-lite": "gemini-3.1-flash-lite",
    "gemini-3.1-flash-lite": "gemini-3.1-flash-lite",
    "gemini-3.1-lite": "gemini-3.1-flash-lite",

    # Flash latest / fallback
    "flash-latest": "gemini-flash-latest",
    "gemini-flash-latest": "gemini-flash-latest",
}

DEFAULT_CASCADE_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
]


def normalize_model_name(name: str) -> str:
    """Normalize user-provided model strings or friendly aliases to canonical API model IDs."""
    cleaned = str(name).strip()
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/"):]
    low = cleaned.lower()
    if low in MODEL_ALIASES:
        return MODEL_ALIASES[low]
    if not low.startswith("gemini-") and f"gemini-{low}" in MODEL_ALIASES:
        return MODEL_ALIASES[f"gemini-{low}"]
    return cleaned


def normalize_model_list(models: list[str] | str) -> list[str]:
    """Parse and normalize single strings or lists of model names/aliases."""
    if isinstance(models, str):
        if "," in models:
            raw_list = [m.strip() for m in models.split(",") if m.strip()]
        else:
            raw_list = [models.strip()]
    else:
        raw_list = list(models)

    result: list[str] = []
    i = 0
    while i < len(raw_list):
        item = str(raw_list[i]).strip()
        # Lookahead for 3-word aliases (e.g., '3.5', 'Flash', 'Lite')
        if i + 2 < len(raw_list):
            triplet = f"{item} {str(raw_list[i+1]).strip()} {str(raw_list[i+2]).strip()}".lower()
            if triplet in MODEL_ALIASES:
                result.append(MODEL_ALIASES[triplet])
                i += 3
                continue
        # Lookahead for 2-word aliases (e.g., '3.6', 'Flash')
        if i + 1 < len(raw_list):
            pair = f"{item} {str(raw_list[i+1]).strip()}".lower()
            if pair in MODEL_ALIASES:
                result.append(MODEL_ALIASES[pair])
                i += 2
                continue
        result.append(normalize_model_name(item))
        i += 1
    return result


def call_agent(client, models: list[str] | str, loop_source: str, remarks: str | None,
               prior_error: str | None = None, temperature: float = 0.8,
               assigned_keys: tuple[tuple[int, str], tuple[int, str]] | tuple[int, str] | None = None,
               delay: float = 0.0,
               allow_model_fallback: bool = True) -> tuple[str, str]:
    """Calls Gemini using an exclusively leased (primary, backup) key triad.

    Worker gets a dedicated primary key and exclusive backup keys that no other
    concurrent worker can use, guaranteeing zero collision.
    When allow_model_fallback=True, tests the model priority sequence on primary
    before rotating to backups. When False (--strict-model), pins strictly to
    models[0] and rotates only across leased API keys.

    Returns:
        tuple of (generated_code_str, model_name_used)
    """
    model_list = normalize_model_list(models)
    if not model_list:
        model_list = list(DEFAULT_CASCADE_MODELS)
    if not allow_model_fallback:
        model_list = [model_list[0]]

    # Determine key pool
    if isinstance(client, GeminiKeyPool):
        pool = client
    elif hasattr(client, "keys") and hasattr(client, "get_client"):
        pool = client
    else:
        keys = load_gemini_keys()
        pool = GeminiKeyPool(keys)

    # Determine candidate keys from exclusively leased triad (1 primary + 2 backups)
    if assigned_keys is not None:
        if isinstance(assigned_keys, (list, tuple)) and len(assigned_keys) > 0 and isinstance(assigned_keys[0], (list, tuple)):
            candidate_keys = list(assigned_keys)
        elif isinstance(assigned_keys, (list, tuple)) and len(assigned_keys) == 2 and isinstance(assigned_keys[0], int):
            candidate_keys = [assigned_keys]
        else:
            candidate_keys = [assigned_keys]
    elif hasattr(pool, "acquire_key_triad"):
        candidate_keys = pool.acquire_key_triad(3)
    elif hasattr(pool, "get_next_key"):
        candidate_keys = [pool.get_next_key()]
    else:
        candidate_keys = [(1, pool.keys[0])]

    primary_key_idx = candidate_keys[0][0]

    user_prompt = build_user_prompt(loop_source, remarks)
    if prior_error:
        user_prompt += (
            f"\n\nYour previous attempt failed to compile with this error:\n"
            f"{prior_error}\nPlease fix the syntax error and return the corrected code."
        )

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=temperature,
        max_output_tokens=8192,
    )

    last_error: Exception | None = None

    for key_attempt, (key_idx, key) in enumerate(candidate_keys, start=1):
        key_short = f"key_{key_idx} ({key[:8]}...{key[-4:]})"
        cli = pool.get_client(key)

        for model_idx, model in enumerate(model_list):
            try:
                response = cli.models.generate_content(
                    model=model,
                    contents=user_prompt,
                    config=config,
                )
                text = response.text or ""
                code = extract_code_block(text)
                if code is None:
                    raise ValueError(f"Could not extract code block from model response:\n{text[:120]}...")
                return code, model

            except Exception as exc:
                last_error = exc
                err_msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                has_next_model = model_idx + 1 < len(model_list)
                if has_next_model:
                    next_model = model_list[model_idx + 1]
                    print(
                        f"\n[{key_short} error on '{model}': {type(exc).__name__}: {err_msg}]\n"
                        f" -> Falling back to next model '{next_model}' on {key_short} (waiting 8.0s)...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(8.0)
                else:
                    has_backup_key = key_attempt < len(candidate_keys)
                    if has_backup_key:
                        next_k_idx = candidate_keys[key_attempt][0]
                        backup_num = key_attempt
                        print(
                            f"\n[{key_short} exhausted all models: {type(exc).__name__}: {err_msg}]\n"
                            f" -> Switching to dedicated backup_{backup_num} key_{next_k_idx} for this worker"
                            f"{f' (waiting {delay}s)...' if delay > 0 else '...'}",
                            file=sys.stderr,
                            flush=True,
                        )
                        if delay > 0:
                            time.sleep(delay)
                    else:
                        print(
                            f"\n[{key_short} failed across models: {type(exc).__name__}: {err_msg}]\n"
                            f" -> Run step failed across all {len(candidate_keys)} leased keys. Moving to next experiment step.",
                            file=sys.stderr,
                            flush=True,
                        )

    raise RuntimeError(
        f"API call failed for key_{primary_key_idx} across models {model_list}: {last_error}"
    )


def try_compile(c_path: Path, cc: str | None = None) -> tuple[bool, str]:
    """Attempt a syntax-only compile check (no linking). Returns (ok, stderr)."""
    compiler = get_cc(cc)
    result = subprocess.run(
        [compiler, "-c", "-O3", "-fsyntax-only", str(c_path)],
        capture_output=True, text=True,
    )
    return result.returncode == 0, result.stderr


def run_agent_with_retries(client, models: list[str] | str, loop_source: str, remarks: str | None,
                           out_path: Path, max_attempts: int = 3,
                           temperature: float = 0.8,
                           assigned_keys: list[tuple[int, str]] | tuple[tuple[int, str], ...] | tuple[int, str] | None = None,
                           delay: float = 0.0,
                           allow_model_fallback: bool = True) -> dict:
    """Runs the agent, retrying up to max_attempts times on SYNTAX errors only,
    matching the paper's methodology. Returns a result dict with model_used for logging."""
    we_leased = False
    if assigned_keys is None and hasattr(client, "acquire_key_triad"):
        assigned_keys = client.acquire_key_triad(3)
        we_leased = True
    elif assigned_keys is None and hasattr(client, "get_next_key"):
        assigned_keys = [client.get_next_key()]

    try:
        prior_error = None
        code = ""
        model_used = None
        for attempt in range(1, max_attempts + 1):
            if attempt > 1 and delay > 0:
                print(f"       [Syntax Retry Pacing] Waiting {delay}s before retry attempt {attempt}...", flush=True)
                time.sleep(delay)
            code, model_used = call_agent(
                client, models, loop_source, remarks, prior_error,
                temperature, assigned_keys=assigned_keys, delay=delay,
                allow_model_fallback=allow_model_fallback,
            )
            out_path.write_text(code)
            ok, stderr = try_compile(out_path)
            if ok:
                return {
                    "success": True,
                    "attempts": attempt,
                    "final_code": code,
                    "model_used": model_used,
                    "error": None,
                }
            prior_error = stderr
        return {
            "success": False,
            "attempts": max_attempts,
            "final_code": code,
            "model_used": model_used,
            "error": prior_error,
        }
    finally:
        if we_leased and hasattr(client, "release_key_triad"):
            client.release_key_triad(assigned_keys)


def main():
    parser = argparse.ArgumentParser(description="Run loop refactoring agent using Gemini API.")
    parser.add_argument("--loop", default=None, help="Path to input .c file")
    parser.add_argument("--remarks", default=None, help="Precise remark text to feed the agent")
    parser.add_argument("--remarks-file", default=None, help="File containing remark text")
    parser.add_argument("--no-remarks", action="store_true", help="Run baseline with no remarks")
    parser.add_argument("--out", default=None, help="Where to write the rewritten .c file")
    parser.add_argument("--model", nargs="+",
                        default=DEFAULT_CASCADE_MODELS,
                        help="Gemini model name(s) in priority fallback order. "
                             f"Supported: {', '.join(SUPPORTED_MODELS.keys())} or friendly names like '3.8 Flash'.")
    parser.add_argument("--list-models", action="store_true",
                        help="List all supported/integrated Flash models and exit.")
    parser.add_argument("--api-key", default=None,
                        help="Gemini API Key (optional, defaults to GEMINI_API_KEY environment variable)")
    parser.add_argument("--api-keys", nargs="+", default=None,
                        help="One or more Gemini API keys to use in rotation")
    parser.add_argument("--list-keys", action="store_true",
                        help="List all configured API keys (masked) and exit.")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Delay in seconds between syntax retries or backup key switch (default: 0.0s)")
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

    if not args.loop or not args.out:
        parser.error("the following arguments are required: --loop, --out")

    loop_source = Path(args.loop).read_text()
    remarks = None
    if args.remarks_file:
        remarks = Path(args.remarks_file).read_text()
    elif args.remarks:
        remarks = args.remarks
    elif not args.no_remarks:
        print("ERROR: pass --remarks, --remarks-file, or --no-remarks", file=sys.stderr)
        sys.exit(1)

    client = get_gemini_client(args.api_key, args.api_keys)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result = run_agent_with_retries(
        client, args.model, loop_source, remarks, out_path,
        max_attempts=args.max_attempts, temperature=args.temperature,
        delay=args.delay,
    )
    print(f"success={result['success']} attempts={result['attempts']} model_used={result['model_used']}")
    if not result["success"]:
        print(f"final compile error:\n{result['error']}", file=sys.stderr)


if __name__ == "__main__":
    main()

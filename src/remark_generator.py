"""
remark_generator.py

Automated generator of PRECISE dependence remarks in the style hand-written
by Deo et al. ("AI Coding Agents Need Better Compiler Remarks"), e.g.:

    assumed write-after-read dependence between a[i+1] [tsvc.c:1148:13] and a[i] [tsvc.c:1149:27]
    suggestion: consider using a temporary to store a[i+1]

This is the core novel contribution of our project: the original paper's
precise remarks were HAND-WRITTEN by the authors. This module detects the
same class of loop-carried array dependences automatically from C source
and emits a remark in the same structured format, so it can be fed to an
LLM agent exactly like the paper's manual remarks were.

SCOPE (intentionally limited for a 15-day project):
  - Single, perfectly-nested for-loops of the canonical TSVC shape:
        for (i = start; i < end; i++) { ... }
  - Array accesses of the form  name[ i (+|-) const ]  or  name[i]
  - Detects three classes matching the paper's taxonomy:
        WAR (write-after-read):  a[i]  = ...   after   ... = a[i+1]   (read of later index before write of earlier)
        RAW (read-after-write):  ... = a[i-1]  after   a[i] = ...
        WAW (write-after-write): a[i] = ...    and     a[i+k] = ...   (k != 0), both writes
  - Only handles ONE array name per detected dependence pair (the common
    TSVC "recurrence" pattern: a[i] depends on a[i+/-k]).

This is NOT a full alias/dependence analysis (that's LLVM's job). It is a
narrow, precise pattern matcher whose whole purpose is to replace Clang's
vague "unsafe dependent memory operations in loop" remark with an
explicit, actionable one for exactly the recurrence patterns TSVC is built
to test.

Usage:
    python3 remark_generator.py path/to/loop.c
    (or import generate_remarks(source, filename) programmatically)
"""

import re
import sys
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class ArrayAccess:
    array: str
    offset: int          # integer offset relative to loop index, e.g. i+1 -> +1
    is_write: bool        # True if this is a store (appears on LHS of '=')
    line: int
    col: int
    raw_text: str


@dataclass
class Remark:
    kind: str              # "write-after-read" | "read-after-write" | "write-after-write"
    first: ArrayAccess
    second: ArrayAccess
    suggestion: str

    def format(self, filename: str) -> str:
        f = f"{self.first.array}[{_fmt_offset(self.first.offset)}] " \
            f"[{filename}:{self.first.line}:{self.first.col}]"
        s = f"{self.second.array}[{_fmt_offset(self.second.offset)}] " \
            f"[{filename}:{self.second.line}:{self.second.col}]"
        return (
            f"assumed {self.kind} dependence between {f} and {s}\n"
            f"suggestion: {self.suggestion}"
        )


def _fmt_offset(offset: int) -> str:
    if offset == 0:
        return "i"
    if offset > 0:
        return f"i+{offset}"
    return f"i{offset}"  # already has '-'


# Matches: arr [ i OP const ]   or   arr[i]
# Captures: array name, optional operator, optional constant
ACCESS_RE = re.compile(
    r"(?P<array>[A-Za-z_]\w*)\s*\[\s*i\s*(?:(?P<op>[+-])\s*(?P<const>\d+))?\s*\]"
)

# A very small statement splitter good enough for TSVC-style loop bodies:
# splits on ';' but keeps track of line numbers.
def _iter_statements(loop_body: str, body_start_line: int):
    line = body_start_line
    stmt_start_col = 1
    buf = ""
    for ch in loop_body:
        buf += ch
        if ch == "\n":
            line += 1
        if ch == ";":
            yield buf, line
            buf = ""


def _find_accesses(stmt: str, line_of_stmt: int) -> List[ArrayAccess]:
    """Find all array[i +/- k] accesses in a single statement, tagging
    whether each is a write (LHS of the top-level '=') or a read."""
    accesses = []
    # naive LHS/RHS split on first '=' that isn't '==', '<=', '>=', '!='
    eq_match = re.search(r"(?<![=!<>])=(?!=)", stmt)
    lhs, rhs = (stmt[:eq_match.start()], stmt[eq_match.start() + 1:]) if eq_match else ("", stmt)

    for part, is_write in ((lhs, True), (rhs, False)):
        for m in ACCESS_RE.finditer(part):
            offset = 0
            if m.group("op") and m.group("const"):
                offset = int(m.group("const"))
                if m.group("op") == "-":
                    offset = -offset
            accesses.append(
                ArrayAccess(
                    array=m.group("array"),
                    offset=offset,
                    is_write=is_write,
                    line=line_of_stmt,
                    col=m.start() + 1,
                    raw_text=m.group(0),
                )
            )
    return accesses


LOOP_RE = re.compile(
    r"for\s*\(\s*(?:int\s+)?i\s*=\s*[^;]+;\s*i\s*(?:<=?|>=?)\s*[^;]+;"
    r"\s*i\s*(?:\+\+|--|\+=\s*1|-=\s*1)\s*\)\s*\{",
    re.MULTILINE,
)


def _extract_loop_body(source: str):
    """Return (body_text, body_start_line) for the first matching for-loop,
    or None if not found. Handles nested braces via a simple counter."""
    m = LOOP_RE.search(source)
    if not m:
        return None
    start = m.end()
    depth = 1
    i = start
    while i < len(source) and depth > 0:
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
        i += 1
    body = source[start:i - 1]
    body_start_line = source[:start].count("\n") + 1
    return body, body_start_line


def generate_remarks(source: str, filename: str = "tsvc.c") -> List[str]:
    """Analyze `source` (expected to contain one TSVC-style recurrence loop)
    and return a list of formatted precise remark strings."""
    extracted = _extract_loop_body(source)
    if not extracted:
        return []
    body, body_start_line = extracted

    all_accesses: List[ArrayAccess] = []
    for stmt, line in _iter_statements(body, body_start_line):
        all_accesses.extend(_find_accesses(stmt, line))

    remarks: List[Remark] = []

    # Compare every pair of accesses to the SAME array with DIFFERENT offsets.
    for a1 in all_accesses:
        for a2 in all_accesses:
            if a1 is a2 or a1.array != a2.array or a1.offset == a2.offset:
                continue
            # Order by source position so "first" precedes "second" in program order.
            if (a1.line, a1.col) > (a2.line, a2.col):
                continue

            if a1.is_write and not a2.is_write:
                # write at offset a1, later read at a different offset -> WAR
                remarks.append(Remark(
                    kind="write-after-read",
                    first=a2, second=a1,
                    suggestion=f"consider using a temporary to store {a2.array}[{_fmt_offset(a2.offset)}]"
                ))
            elif not a1.is_write and a2.is_write:
                remarks.append(Remark(
                    kind="read-after-write",
                    first=a1, second=a2,
                    suggestion=f"consider using a temporary to store {a1.array}[{_fmt_offset(a1.offset)}] before the write to {a2.array}[{_fmt_offset(a2.offset)}]"
                ))
            elif a1.is_write and a2.is_write:
                remarks.append(Remark(
                    kind="write-after-write",
                    first=a1, second=a2,
                    suggestion=f"consider reordering or buffering writes to {a1.array} to remove the cross-iteration write conflict"
                ))

    # De-duplicate identical remark text.
    seen = set()
    formatted = []
    for r in remarks:
        text = r.format(filename)
        if text not in seen:
            seen.add(text)
            formatted.append(text)
    return formatted


def main():
    if len(sys.argv) != 2:
        print("usage: python3 remark_generator.py path/to/loop.c")
        sys.exit(1)
    path = sys.argv[1]
    with open(path) as f:
        source = f.read()
    remarks = generate_remarks(source, filename=path)
    if not remarks:
        print("# No recurrence-style dependences detected.")
    for r in remarks:
        print(r)
        print()


if __name__ == "__main__":
    main()

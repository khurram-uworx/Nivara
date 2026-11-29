#!/usr/bin/env python3
"""Lightweight guard for benchmark comparison rules (issue #1513).

Checks:
1. Table rows containing '(carried)' or marked cross-session/cross-machine in a
   comparison context must not contain computed numeric ratio/Δ% values unless
   the value is explicitly '—', '-', 'n/a', or also marked '(carried)'.
2. Files containing carried/cross-session markers should include a caveat note
   (best-effort heuristic).

This is intentionally conservative/simple; it is a release checklist guard, not a
full markdown parser.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

RATIO_RE = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+(?:\.\d+)?\s*(?:x|%|×))(?![A-Za-z0-9])")
CARRIED_RE = re.compile(r"\((carried|cross-session|cross-machine)\)|\bcarried\b", re.IGNORECASE)
ALLOWED_VALUE_RE = re.compile(r"^(—|-|n/?a|tbd|none)$", re.IGNORECASE)
CAVEAT_RE = re.compile(r"cross-session|cross-machine|carried|no ratio", re.IGNORECASE)

DEFAULT_FILES = [
    "samples/NivaraInference/README.md",
    "samples/NivaraIncident/README.md",
    "samples/NivaraFineTuning/BERT-TUNING.md",
    "tests/Nivara.PerformanceTests/README.md",
]


def is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and "|" in s[1:-1]


def is_separator_row(line: str) -> bool:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c or "") for c in cells)


def split_cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def cell_is_allowed(cell: str) -> bool:
    c = cell.strip()
    if not c:
        return True
    if ALLOWED_VALUE_RE.match(c):
        return True
    if CARRIED_RE.search(c):
        return True
    return False


def check_file(path: Path) -> list[str]:
    errors: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    saw_carried = False

    for i, line in enumerate(lines, start=1):
        if not is_table_row(line) or is_separator_row(line):
            continue
        cells = split_cells(line)
        if not any(CARRIED_RE.search(c) for c in cells):
            continue
        saw_carried = True
        for j, cell in enumerate(cells, start=1):
            if cell_is_allowed(cell):
                continue
            for m in RATIO_RE.finditer(cell):
                errors.append(
                    f"{path}:{i}:{j}: carried/cross-session row contains computed value '{m.group(1)}' in '{cell}'"
                )

    if saw_carried and not CAVEAT_RE.search(text):
        errors.append(f"{path}: contains carried/cross-session marker but no caveat text was found")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="Markdown files to check")
    args = parser.parse_args()

    files = [Path(f) for f in (args.files or DEFAULT_FILES)]
    errors: list[str] = []
    checked = 0
    for path in files:
        if not path.exists():
            # Missing default files are ignored; explicit files are errors.
            if args.files:
                errors.append(f"{path}: file not found")
            continue
        checked += 1
        errors.extend(check_file(path))

    if errors:
        print("Benchmark rule check FAILED:")
        for e in errors:
            print(f" - {e}")
        print("Rule: carried/cross-session/cross-machine rows must not publish computed ratios/Δ% without explicit marking.")
        return 1

    print(f"Benchmark rule check passed ({checked} file(s) checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
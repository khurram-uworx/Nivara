#!/usr/bin/env python3
"""Canonical release helper: regenerate a README benchmark results table from captured JSON.

Summary
-------
Regenerates rows between `<!--hidden-start-->` and `<!--hidden-end-->` markers in a
Markdown README. It preserves the table header/separator, shifts the old Current value
to Prev, computes Δ% against the shifted Prev, and appends new JSON scenarios as
`Prev = —, Δ% = —`. A `.bak` copy of the README is written before changes.

Supported schema (core perf harness)
------------------------------------
Table:  | Scenario | Prev | Current | Δ% | B/op | gen0/op |
JSON:   { "results": [ { "name", "opsPerSec", "bytesPerOp", "gen0PerOp" }, ... ] }

Tables with different schemas need a schema-specific regenerator.

Usage (from repository root):
    python release/regen_perf_table.py \
        --json release/vX.Y.Z/nivara-perf.json \
        --readme tests/Nivara.PerformanceTests/README.md

Workflow:
    1. Wrap the target table with markers:
       python release/wrap-table.py --readme <README.md> --header "Scenario | Prev"
    2. Regenerate rows from captured JSON (this script).
    3. Review the `<README>.bak` diff and update recording/machine lines by hand.
    4. Remove `<!--hidden-start-->` / `<!--hidden-end-->` markers before committing.

During active work, benchmark captures may be staged in `release/vCurrent/` and promoted
to `release/vX.Y.Z/` before release (see RELEASING.md and release/README.md).
"""
import argparse
import json
import re
from pathlib import Path


def normalize(name):
    return re.sub(r'\\([_*])', r'\1', name.strip('`').strip())


def shift_table(readme_text, json_data):
    start_token = '<!--hidden-start-->'
    end_token = '<!--hidden-end-->'
    start = readme_text.index(start_token) + len(start_token)
    end = readme_text.index(end_token)
    old_block = readme_text[start:end]
    old_lines = old_block.splitlines()
    header_lines = [ln for ln in old_lines
                    if 'Scenario | Prev' in ln or ln.strip().startswith('|---')]
    old_rows = [ln for ln in old_lines
                if ln.strip().startswith('|')
                and 'Scenario | Prev' not in ln
                and not ln.strip().startswith('|---')]
    new_rows = []
    used = set()
    by = {normalize(r['name']): r for r in json_data['results']}
    for ln in old_rows:
        fields = [f.strip() for f in ln.strip().strip('|').split('|')]
        if len(fields) < 6:
            new_rows.append(ln)
            continue
        name_cell = fields[0]
        old_curr = fields[2]
        r = by.get(normalize(name_cell))
        if not r:
            new_rows.append(ln)
            continue
        used.add(normalize(r['name']))
        try:
            old_curr_num = float(old_curr.replace(',', ''))
        except ValueError:
            old_curr_num = None
        new_prev = old_curr if old_curr_num is not None else fields[1]
        ops_per_sec = r['opsPerSec']
        new_curr = f"{ops_per_sec:.1f}" if abs(ops_per_sec) < 1 else f"{round(ops_per_sec):,}"
        if old_curr_num is not None and old_curr_num != 0:
            delta = (ops_per_sec - old_curr_num) / old_curr_num * 100
            delta_str = f"+{delta:.1f}%" if delta >= 0 else f"-{abs(delta):.1f}%"
        else:
            delta_str = '—'
        bop = f"{round(r['bytesPerOp']):,}"
        gen0 = f"{r['gen0PerOp']:.2f}"
        new_rows.append(f"| {name_cell} | {new_prev} | {new_curr} | {delta_str} | {bop} | {gen0} |")
    for r in json_data['results']:
        if normalize(r['name']) in used:
            continue
        ops_per_sec = r['opsPerSec']
        bop = f"{round(r['bytesPerOp']):,}"
        gen0 = f"{r['gen0PerOp']:.2f}"
        new_curr = f"{ops_per_sec:.1f}" if abs(ops_per_sec) < 1 else f"{round(ops_per_sec):,}"
        new_rows.append(f"| {r['name']} | — | {new_curr} | — | {bop} | {gen0} |")
    body = header_lines + new_rows
    new_block = '\n' + '\n'.join(body) + '\n'
    return readme_text[:start] + new_block + readme_text[end:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', required=True)
    ap.add_argument('--readme', required=True)
    args = ap.parse_args()
    json_data = json.loads(Path(args.json).read_text(encoding='utf-8'))
    readme_path = Path(args.readme)
    text = readme_path.read_text(encoding='utf-8')
    Path(str(readme_path) + '.bak').write_text(text, encoding='utf-8')
    text = shift_table(text, json_data)
    readme_path.write_text(text, encoding='utf-8')
    print(f'Regenerated {args.readme}; backup at {args.readme}.bak')


if __name__ == '__main__':
    main()

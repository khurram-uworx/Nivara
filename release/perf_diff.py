#!/usr/bin/env python3
"""Compare two Nivara PerformanceTests JSON reports and emit a summary.

Usage:
    python release/perf_diff.py --baseline release/vA/nivara-perf.json --current release/vB/nivara-perf.json
    python release/perf_diff.py --baseline a.json --current b.json --format json

Matches rows by stable `id` when present, falling back to `name` for legacy
reports. Reports Δops%, B/op, and gen0/op changes. Warns when machine/runtime
metadata differs; do not treat numeric ops/s deltas as regressions/improvements
across different machines or materially different environments.
"""
import argparse
import json
import sys
from pathlib import Path


def load_report(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    results = data.get("results", [])
    return data, results


def stable_id(row):
    value = row.get("id")
    if isinstance(value, str) and value.strip():
        return value.strip()
    name = row.get("name", "")
    return name if isinstance(name, str) else ""


def name_of(row):
    name = row.get("name", "")
    return name if isinstance(name, str) else ""


def num(row, key):
    value = row.get(key, 0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def pct_change(current, baseline):
    if baseline == 0:
        return None
    return (current - baseline) / baseline * 100.0


def fmt_pct(value):
    if value is None:
        return "n/a"
    sign = "+" if value >= 0 else ""
    return f"{sign}{value:.1f}%"


def fmt_num(value):
    if abs(value) >= 1:
        return f"{value:,.0f}"
    return f"{value:.3f}"


def compare_rows(baseline_rows, current_rows):
    baseline_by_id = {}
    baseline_by_name = {}
    for row in baseline_rows:
        baseline_by_id.setdefault(stable_id(row), row)
        baseline_by_name.setdefault(name_of(row), row)

    matched = []
    seen = set()
    for row in current_rows:
        key = stable_id(row)
        base = baseline_by_id.get(key)
        if base is None:
            base = baseline_by_name.get(name_of(row))
        if base is None:
            matched.append({"status": "new", "current": row, "baseline": None})
            continue
        seen.add(id(base))
        matched.append({"status": "matched", "current": row, "baseline": base})

    for row in baseline_rows:
        if id(row) not in seen:
            matched.append({"status": "missing", "current": None, "baseline": row})
    return matched


def machine_warnings(baseline_report, current_report):
    warnings = []
    b_machine = baseline_report.get("machine")
    c_machine = current_report.get("machine")
    if b_machine and c_machine and b_machine != c_machine:
        warnings.append(f"Machine string differs: baseline='{b_machine}' current='{c_machine}'")

    b_info = baseline_report.get("machineInfo") or {}
    c_info = current_report.get("machineInfo") or {}
    for key, label in [
        ("cpu", "CPU"),
        ("logicalProcessors", "Logical processors"),
        ("architecture", "Architecture"),
        ("os", "OS"),
    ]:
        b = b_info.get(key)
        c = c_info.get(key)
        if b not in (None, "", 0) and c not in (None, "", 0) and b != c:
            warnings.append(f"{label} differs: baseline='{b}' current='{c}'")

    b_rt = baseline_report.get("runtime")
    c_rt = current_report.get("runtime")
    if b_rt and c_rt and b_rt != c_rt:
        warnings.append(f"Runtime differs: baseline='{b_rt}' current='{c_rt}'")
    if warnings:
        warnings.append("Do not claim numeric ops/s regression/improvement across different machines/runtimes; re-run on the same idle machine.")
    return warnings


def summarize(comparisons):
    rows = []
    for item in comparisons:
        status = item["status"]
        cur = item["current"]
        base = item["baseline"]
        name = name_of(cur) if cur else name_of(base)
        sid = stable_id(cur) if cur else stable_id(base)
        if status != "matched":
            rows.append({
                "status": status,
                "id": sid,
                "name": name,
                "opsPct": None,
                "bytesPct": None,
                "gen0Delta": None,
                "baselineOps": num(base, "opsPerSec") if base else None,
                "currentOps": num(cur, "opsPerSec") if cur else None,
                "baselineBytes": num(base, "bytesPerOp") if base else None,
                "currentBytes": num(cur, "bytesPerOp") if cur else None,
                "baselineGen0": num(base, "gen0PerOp") if base else None,
                "currentGen0": num(cur, "gen0PerOp") if cur else None,
            })
            continue
        b_ops = num(base, "opsPerSec")
        c_ops = num(cur, "opsPerSec")
        b_bytes = num(base, "bytesPerOp")
        c_bytes = num(cur, "bytesPerOp")
        b_gen0 = num(base, "gen0PerOp")
        c_gen0 = num(cur, "gen0PerOp")
        rows.append({
            "status": status,
            "id": sid,
            "name": name,
            "opsPct": pct_change(c_ops, b_ops),
            "bytesPct": pct_change(c_bytes, b_bytes),
            "gen0Delta": c_gen0 - b_gen0,
            "baselineOps": b_ops,
            "currentOps": c_ops,
            "baselineBytes": b_bytes,
            "currentBytes": c_bytes,
            "baselineGen0": b_gen0,
            "currentGen0": c_gen0,
        })
    return rows


def render_markdown(baseline_path, current_path, baseline_report, current_report, rows, warnings):
    matched = [r for r in rows if r["status"] == "matched" and r["opsPct"] is not None]
    regressions = sorted([r for r in matched if r["opsPct"] < 0], key=lambda r: r["opsPct"])[:10]
    improvements = sorted([r for r in matched if r["opsPct"] > 0], key=lambda r: -r["opsPct"])[:10]
    bytes_spikes = sorted([r for r in matched if (r["bytesPct"] or 0) > 1.0], key=lambda r: -(r["bytesPct"] or 0))[:10]
    gen0_spikes = sorted([r for r in matched if (r["gen0Delta"] or 0) > 0.05], key=lambda r: -(r["gen0Delta"] or 0))[:10]
    new_rows = [r for r in rows if r["status"] == "new"]
    missing_rows = [r for r in rows if r["status"] == "missing"]

    lines = []
    lines.append("# Performance diff summary")
    lines.append("")
    lines.append(f"- Baseline: `{baseline_path}`")
    lines.append(f"- Current: `{current_path}`")
    lines.append(f"- Baseline runtime: `{baseline_report.get('runtime', '')}` machine: `{baseline_report.get('machine', '')}`")
    lines.append(f"- Current runtime: `{current_report.get('runtime', '')}` machine: `{current_report.get('machine', '')}`")
    lines.append(f"- Matched: {len(matched)}, New: {len(new_rows)}, Missing: {len(missing_rows)}")
    lines.append("")
    if warnings:
        lines.append("## Comparability warnings")
        lines.append("")
        for w in warnings:
            lines.append(f"- {w}")
        lines.append("")

    def table(title, items, include_gen0=False):
        lines.append(f"## {title}")
        lines.append("")
        if not items:
            lines.append("_None._")
            lines.append("")
            return
        if include_gen0:
            lines.append("| Scenario | Δops% | Baseline ops/s | Current ops/s | ΔB/op% | B/op baseline | B/op current | Δgen0/op |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for r in items:
                lines.append(
                    f"| {r['name']} | {fmt_pct(r['opsPct'])} | {fmt_num(r['baselineOps'])} | {fmt_num(r['currentOps'])} | {fmt_pct(r['bytesPct'])} | {fmt_num(r['baselineBytes'])} | {fmt_num(r['currentBytes'])} | {fmt_pct((r['gen0Delta'] / r['baselineGen0'] * 100) if r['baselineGen0'] else None) if r['gen0Delta'] is not None else 'n/a'} ({r['gen0Delta']:+.2f}) |"
                )
        else:
            lines.append("| Scenario | Δops% | Baseline ops/s | Current ops/s | ΔB/op% | Δgen0/op |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for r in items:
                gen0_delta = "n/a" if r["gen0Delta"] is None else f"{r['gen0Delta']:+.2f}"
                lines.append(
                    f"| {r['name']} | {fmt_pct(r['opsPct'])} | {fmt_num(r['baselineOps'])} | {fmt_num(r['currentOps'])} | {fmt_pct(r['bytesPct'])} | {gen0_delta} |"
                )
        lines.append("")

    table("Top regressions (ops/s)", regressions)
    table("Top improvements (ops/s)", improvements)
    table("B/op spikes (>1%)", bytes_spikes)
    table("Gen0/op spikes (>+0.05)", gen0_spikes)

    if new_rows or missing_rows:
        lines.append("## Row coverage")
        lines.append("")
        if new_rows:
            lines.append("### New rows (no baseline)")
            lines.append("")
            for r in new_rows:
                lines.append(f"- {r['name']} (`{r['id']}`)")
            lines.append("")
        if missing_rows:
            lines.append("### Missing rows (in baseline, not current)")
            lines.append("")
            for r in missing_rows:
                lines.append(f"- {r['name']} (`{r['id']}`)")
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Diff two Nivara PerformanceTests JSON reports.")
    parser.add_argument("--baseline", required=True, help="Baseline nivara-perf JSON file")
    parser.add_argument("--current", required=True, help="Current nivara-perf JSON file")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown", help="Output format")
    parser.add_argument("--output", help="Write output to file instead of stdout")
    args = parser.parse_args()

    baseline_report, baseline_rows = load_report(args.baseline)
    current_report, current_rows = load_report(args.current)
    comparisons = compare_rows(baseline_rows, current_rows)
    rows = summarize(comparisons)
    warnings = machine_warnings(baseline_report, current_report)

    if args.format == "json":
        payload = {
            "baseline": args.baseline,
            "current": args.current,
            "baselineReport": {
                "schemaVersion": baseline_report.get("schemaVersion"),
                "runtime": baseline_report.get("runtime"),
                "machine": baseline_report.get("machine"),
                "machineInfo": baseline_report.get("machineInfo"),
                "timestamp": baseline_report.get("timestamp"),
                "runs": baseline_report.get("runs"),
            },
            "currentReport": {
                "schemaVersion": current_report.get("schemaVersion"),
                "runtime": current_report.get("runtime"),
                "machine": current_report.get("machine"),
                "machineInfo": current_report.get("machineInfo"),
                "timestamp": current_report.get("timestamp"),
                "runs": current_report.get("runs"),
            },
            "warnings": warnings,
            "rows": rows,
        }
        output = json.dumps(payload, indent=2) + "\n"
    else:
        output = render_markdown(args.baseline, args.current, baseline_report, current_report, rows, warnings)

    if args.output:
        Path(args.output).write_text(output, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stdout.write(output)


if __name__ == "__main__":
    main()
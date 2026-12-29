#!/usr/bin/env python3
"""Compose a release benchmark folder from fresh + carried-forward leg artefacts.

Usage:
  python release/compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5
  python release/compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 --dry-run
  python release/compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 --allow-missing embeddinggemma2

The composition unit is a leg (the same leg->owned-artefact map as run-benchmarks.cmd).
A leg is FRESH when all its owned artefacts exist and are non-empty in --from.
A leg is CARRIED when not fresh in --from but all owned artefacts exist and are non-empty in --baseline.
Missing required legs fail the composition unless explicitly waived with --allow-missing;
waiving a required leg additionally requires --waive-required.
Required legs must be present (fresh or carried) by default; use --require-fresh to force rerun.

Outputs (unless --dry-run):
  release/v<target>/benchmark-manifest.json   provenance (per leg)
  release/v<target>/run-summary.txt            composed summary (no fake commands)
  release/v<target>/status.txt                 PASS_COMPOSED only when no required leg is missing/unwaived
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import shutil
import sys
from pathlib import Path

RUNNER_SCRIPT = "run-benchmarks.cmd"
RUNNER_LEG_RE = re.compile(r'^\s*call\s+:maybe_run_leg\s+"?([A-Za-z0-9_-]+)"?\s+(\S+)\s*$', re.IGNORECASE)
RUNNER_ARTIFACT_RE = re.compile(
    r'^\s*if\s+/I\s+"%~1"=="([A-Za-z0-9_-]+)"\s+call\s+:(del_if_exist|all_exist_nonempty)\s+(.+?)\s*$',
    re.IGNORECASE,
)
RUNNER_OUT_FILE_RE = re.compile(r'%OUT%\\([^"%\s]+)')

LEG_ORDER = [
    "core",
    "incident",
    "incident-silk",
    "incident-1m-nivara",
    "incident-1m-polars",
    "inference-cpu",
    "inference-silk",
    "inference-blas",
    "pytorch-refs",
    "finetuning",
    "embeddinggemma2",
]

OWNED_ARTIFACTS: dict[str, list[str]] = {
    "core": ["core.txt", "nivara-perf.json"],
    "incident": ["nivaraincident.txt"],
    "incident-silk": ["nivaraincident-silk.txt"],
    "incident-1m-nivara": ["nivaraincident-1m-nivara.txt"],
    "incident-1m-polars": ["nivaraincident-1m-polars.txt"],
    "inference-cpu": ["nivarainference-cpu.txt"],
    "inference-silk": ["nivarainference-silk.txt"],
    "inference-blas": ["nivarainference-blas.txt"],
    "pytorch-refs": [
        "pytorch-minilm.txt",
        "pytorch-distilbert.txt",
        "pytorch-distilbert-sst.txt",
        "pytorch-modernbert.txt",
        "pytorch-smollm-f32.txt",
        "pytorch-smollm-bf16.txt",
    ],
    "finetuning": ["nivarafinetuning.txt"],
    "embeddinggemma2": ["nivarainference-embeddinggemma2.txt"],
}

DEFAULT_REQUIRED = ["core", "incident"]


def parse_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve_release_dir(arg: str, root: Path) -> Path:
    p = Path(arg)
    if p.is_dir():
        return p.resolve()
    candidate = root / "release" / f"v{arg}"
    if candidate.is_dir():
        return candidate.resolve()
    candidate2 = root / "release" / arg
    if candidate2.is_dir():
        return candidate2.resolve()
    # Return the conventional path even if missing; caller validates.
    return (root / "release" / f"v{arg}").resolve()


def target_release_dir(arg: str, root: Path) -> Path:
    if arg.lower() == "current":
        return root / "release" / "vCurrent"
    if arg.startswith("v"):
        return root / "release" / arg
    return root / "release" / f"v{arg}"


def is_nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def leg_complete(folder: Path, leg: str) -> tuple[bool, list[str], list[str]]:
    present: list[str] = []
    missing: list[str] = []
    for name in OWNED_ARTIFACTS[leg]:
        p = folder / name
        if is_nonempty_file(p):
            present.append(name)
        else:
            missing.append(name)
    return (len(missing) == 0, present, missing)


def read_run_summary_metadata(folder: Path) -> dict[str, str]:
    summary = folder / "run-summary.txt"
    meta: dict[str, str] = {}
    if not summary.is_file():
        return meta
    wanted = {"version", "started_utc", "machine", "processor", "overall", "profile", "only_missing", "legs_filter"}
    try:
        for line in summary.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            if key in wanted and key not in meta:
                meta[key] = value.strip()
            if line.startswith("overall="):
                meta["overall"] = value.strip()
    except OSError:
        return meta
    # Also detect composed marker
    if (folder / "status.txt").is_file():
        try:
            first = (folder / "status.txt").read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            meta["status_marker"] = first
        except Exception:
            pass
    return meta


def copy_leg_artifacts(leg: str, src: Path, dst: Path, names: list[str] | None = None) -> list[str]:
    copied: list[str] = []
    for name in OWNED_ARTIFACTS[leg] if names is None else names:
        src_file = src / name
        dst_file = dst / name
        if src_file.resolve() != dst_file.resolve():
            shutil.copy2(src_file, dst_file)
        copied.append(name)
    return copied


def waived_copy_map(
    leg: str, from_dir: Path, baseline_dir: Path, must_be_fresh: bool
) -> dict[str, str]:
    chosen: dict[str, str] = {}
    for name in OWNED_ARTIFACTS[leg]:
        if is_nonempty_file(from_dir / name):
            chosen[name] = str(from_dir)
        elif not must_be_fresh and is_nonempty_file(baseline_dir / name):
            chosen[name] = str(baseline_dir)
    return chosen


def runner_leg_map(root: Path) -> tuple[list[str], dict[str, list[str]], dict[str, list[str]], list[str]]:
    path = root / "release" / RUNNER_SCRIPT
    text = path.read_text(encoding="utf-8", errors="replace")
    legs: list[str] = []
    prepare: dict[str, list[str]] = {}
    complete: dict[str, list[str]] = {}
    problems: list[str] = []

    for line in text.splitlines():
        match = RUNNER_LEG_RE.match(line)
        if match:
            leg = match.group(1)
            if leg.lower() not in {known.lower() for known in legs}:
                legs.append(leg)
            continue
        match = RUNNER_ARTIFACT_RE.match(line)
        if not match:
            continue
        leg = match.group(1)
        helper = match.group(2).lower()
        names = [Path(name).name for name in RUNNER_OUT_FILE_RE.findall(match.group(3))]
        if not names:
            problems.append(f"cannot parse %OUT% artefacts for runner leg {leg} ({helper})")
            continue
        bucket = prepare if helper == "del_if_exist" else complete
        if leg in bucket and bucket[leg] != names:
            problems.append(f"runner has conflicting artefact lists for leg {leg} ({helper})")
        bucket[leg] = names

    return legs, prepare, complete, problems


def check_leg_map_drift(root: Path) -> list[str]:
    try:
        runner_legs, prepare, complete, problems = runner_leg_map(root)
    except OSError as exc:
        return [f"cannot read {RUNNER_SCRIPT}: {exc}"]

    if [leg.lower() for leg in runner_legs] != [leg.lower() for leg in LEG_ORDER]:
        problems.append(
            f"runner leg order {runner_legs} differs from compose LEG_ORDER {LEG_ORDER}"
        )

    for leg in runner_legs + LEG_ORDER:
        if leg not in OWNED_ARTIFACTS:
            problems.append(f"compose OWNED_ARTIFACTS is missing runner leg {leg}")
            continue
        if leg not in prepare or leg not in complete:
            problems.append(f"runner has no owned-artefact check for leg {leg}")
            continue
        owned = sorted(OWNED_ARTIFACTS[leg])
        for section, names in (("prepare", prepare[leg]), ("complete", complete[leg])):
            if sorted(names) != owned:
                problems.append(
                    f"leg {leg}: runner {section} owns {sorted(names)}, compose owns {owned}"
                )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Compose release benchmark evidence from fresh + baseline artefacts.")
    parser.add_argument("--target", required=True, help="Target version/folder name (e.g. 1.5.7 or Current).")
    parser.add_argument("--from", dest="from_dir", required=True, help="Fresh/staging source (e.g. vCurrent).")
    parser.add_argument("--baseline", required=True, help="Baseline release to carry forward missing legs from (e.g. 1.5.4).")
    parser.add_argument("--require", default=",".join(DEFAULT_REQUIRED), help="Comma-separated required legs (default: core,incident).")
    parser.add_argument("--allow-missing", default="", help="Comma-separated legs allowed to be missing/waived (recorded in manifest/summary).")
    parser.add_argument("--waive-required", action="store_true", help="Explicitly allow --allow-missing to waive required legs (recorded in manifest/summary/status).")
    parser.add_argument("--require-fresh", default="", help="Comma-separated legs that must be fresh in --from (carry-forward from baseline not allowed).")
    parser.add_argument("--force", action="store_true", help="Overwrite existing target directory contents for composed outputs.")
    parser.add_argument("--dry-run", action="store_true", help="Show plan only; do not copy or write outputs.")
    args = parser.parse_args()

    root = repo_root()
    drift = check_leg_map_drift(root)
    if drift:
        print("ERROR: compose/runner leg map drift:", file=sys.stderr)
        for problem in drift:
            print(f" - {problem}", file=sys.stderr)
        return 2

    from_dir = resolve_release_dir(args.from_dir, root)
    baseline_dir = resolve_release_dir(args.baseline, root)
    target_dir = target_release_dir(args.target, root)

    if not from_dir.is_dir():
        print(f"ERROR: --from directory not found: {from_dir}", file=sys.stderr)
        return 2
    if not baseline_dir.is_dir():
        print(f"ERROR: --baseline directory not found: {baseline_dir}", file=sys.stderr)
        return 2

    required = parse_csv(args.require)
    allow_missing = set(parse_csv(args.allow_missing))
    require_fresh = set(parse_csv(args.require_fresh))

    unknown = [leg for leg in required + list(allow_missing) + list(require_fresh) if leg not in OWNED_ARTIFACTS]
    if unknown:
        print(f"ERROR: unknown leg(s): {', '.join(sorted(set(unknown)))}", file=sys.stderr)
        print(f"Known legs: {', '.join(LEG_ORDER)}", file=sys.stderr)
        return 2

    waived_required = sorted(set(required) & allow_missing)
    if waived_required and not args.waive_required:
        print(
            f"ERROR: required leg(s) in --allow-missing require --waive-required: {', '.join(waived_required)}",
            file=sys.stderr,
        )
        return 2

    baseline_meta = read_run_summary_metadata(baseline_dir)
    from_meta = read_run_summary_metadata(from_dir)

    plan: dict[str, dict] = {}
    errors: list[str] = []
    carried_count = 0
    fresh_count = 0
    missing_count = 0
    waived_count = 0

    for leg in LEG_ORDER:
        fresh_ok, _fresh_present, fresh_missing = leg_complete(from_dir, leg)
        base_ok, _base_present, base_missing = leg_complete(baseline_dir, leg)
        is_required = leg in required
        allowed_missing = leg in allow_missing
        must_be_fresh = leg in require_fresh

        entry: dict[str, object] = {
            "leg": leg,
            "required": is_required,
            "artifacts": OWNED_ARTIFACTS[leg],
        }

        if fresh_ok:
            entry.update({"status": "FRESH", "source": str(from_dir), "copied_from": str(from_dir)})
            fresh_count += 1
        elif base_ok and not must_be_fresh:
            entry.update({"status": "CARRIED", "source": str(baseline_dir), "copied_from": str(baseline_dir)})
            carried_count += 1
        elif base_ok and must_be_fresh and not allowed_missing:
            entry.update({
                "status": "MISSING",
                "source": None,
                "reason": "fresh artefacts missing in --from; baseline has artefacts but leg is marked --require-fresh",
                "from_missing": fresh_missing,
                "baseline_missing": [],
            })
            missing_count += 1
            errors.append(f"{leg}: leg must be fresh but only baseline artefacts were found")
        elif allowed_missing:
            copied_files = waived_copy_map(leg, from_dir, baseline_dir, must_be_fresh)
            reason = (
                "fresh artefacts missing in --from; --require-fresh blocks baseline carry; explicitly allowed via --allow-missing"
                if must_be_fresh
                else "missing or incomplete in --from and --baseline; explicitly allowed via --allow-missing"
            )
            entry.update({
                "status": "WAIVED_MISSING",
                "source": None,
                "reason": reason,
                "from_missing": fresh_missing,
                "baseline_missing": base_missing,
                "present": list(copied_files),
                "copied_files": copied_files,
                "missing": [name for name in OWNED_ARTIFACTS[leg] if name not in copied_files],
            })
            waived_count += 1
        else:
            entry.update({
                "status": "MISSING",
                "source": None,
                "reason": "artefacts missing or incomplete in --from and --baseline",
                "from_missing": fresh_missing,
                "baseline_missing": base_missing,
            })
            missing_count += 1
            if is_required:
                errors.append(f"{leg}: required leg missing (from missing {fresh_missing}; baseline missing {base_missing})")
            else:
                errors.append(f"{leg}: missing (use --allow-missing {leg} to waive explicitly)")

        # Attach source metadata for carried/fresh legs
        if entry["status"] == "CARRIED":
            entry["source_run_summary"] = baseline_meta
            entry["source_status_marker"] = baseline_meta.get("status_marker")
        elif entry["status"] == "FRESH":
            entry["source_run_summary"] = from_meta
            entry["source_status_marker"] = from_meta.get("status_marker")
        plan[leg] = entry

    manifest = {
        "schema": "nivara.benchmark-compose/v1",
        "target": str(target_dir),
        "target_version": args.target,
        "from": str(from_dir),
        "baseline": str(baseline_dir),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "host": platform.node(),
        "required_legs": required,
        "allow_missing": sorted(allow_missing),
        "waive_required": args.waive_required,
        "waived_required": waived_required,
        "require_fresh": sorted(require_fresh),
        "from_run_summary": from_meta,
        "baseline_run_summary": baseline_meta,
        "legs": plan,
        "totals": {
            "fresh": fresh_count,
            "carried": carried_count,
            "missing": missing_count,
            "waived_missing": waived_count,
            "waived_copied_files": sum(len(e.get("copied_files", {})) for e in plan.values()),
        },
    }

    print(f"Target:   {target_dir}")
    print(f"From:     {from_dir}")
    print(f"Baseline: {baseline_dir}")
    print(f"Required: {', '.join(required) if required else '(none)'}")
    print()
    for leg in LEG_ORDER:
        e = plan[leg]
        src = e.get("source") or "-"
        reason = f" reason={e['reason']}" if "reason" in e else ""
        copied = f" copied={','.join(e['copied_files'])}" if e.get("copied_files") else ""
        missing = f" missing={','.join(e['missing'])}" if e.get("missing") else ""
        print(f"  {leg:20s} {e['status']:15s} source={src}{reason}{copied}{missing}")
    print()
    print(
        f"Totals: fresh={fresh_count} carried={carried_count} missing={missing_count} "
        f"waived_missing={waived_count} waived_copied_files={manifest['totals']['waived_copied_files']}"
    )

    if errors:
        print()
        print("Composition INVALID:")
        for err in errors:
            print(f" - {err}")
        print()
        print("No files written.")
        return 1

    if args.dry_run:
        print()
        print("Dry run: no files written.")
        return 0

    if target_dir.exists() and not args.force:
        existing = [p.name for p in target_dir.iterdir()]
        if existing:
            print(f"ERROR: target directory already exists and is not empty: {target_dir}", file=sys.stderr)
            print("Use --force to overwrite composed outputs (only owned artefacts/manifest/summary/status are replaced).", file=sys.stderr)
            return 2

    target_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale composed outputs/owned artefacts before writing (idempotent with --force).
    stale_names = ["benchmark-manifest.json", "run-summary.txt", "status.txt"] + [n for leg in LEG_ORDER for n in OWNED_ARTIFACTS[leg]]
    for name in stale_names:
        p = target_dir / name
        if p.exists():
            p.unlink()

    for leg in LEG_ORDER:
        e = plan[leg]
        status = e["status"]
        if status in ("FRESH", "CARRIED"):
            copy_leg_artifacts(leg, Path(str(e["copied_from"])), target_dir)
        elif status == "WAIVED_MISSING":
            for name, source in e.get("copied_files", {}).items():
                copy_leg_artifacts(leg, Path(str(source)), target_dir, names=[name])

    manifest_path = target_dir / "benchmark-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary_path = target_dir / "run-summary.txt"
    lines: list[str] = []
    lines.append("Nivara benchmark composed summary")
    lines.append("schema=nivara.benchmark-compose/v1")
    lines.append(f"target={args.target}")
    lines.append(f"created_utc={manifest['created_utc']}")
    lines.append(f"host={manifest['host']}")
    lines.append(f"from={from_dir}")
    lines.append(f"baseline={baseline_dir}")
    lines.append(f"required_legs={','.join(required)}")
    lines.append(f"allow_missing={','.join(sorted(allow_missing))}")
    lines.append(f"waived_required={','.join(waived_required) if waived_required else '(none)'}")
    lines.append(f"require_fresh={','.join(sorted(require_fresh))}")
    lines.append(f"manifest={manifest_path}")
    lines.append("")
    for leg in LEG_ORDER:
        e = plan[leg]
        src = e.get("source") or ""
        line = f"leg={leg} class={'required' if e['required'] else 'waivable'} result={e['status']}"
        if src:
            line += f" source={src}"
        if e.get("source_status_marker"):
            line += f" source_status={e['source_status_marker']}"
        if e.get("reason"):
            line += f" reason={e['reason']}"
        if e.get("copied_files"):
            line += f" copied={','.join(e['copied_files'])}"
        if e.get("missing"):
            line += f" missing={','.join(e['missing'])}"
        lines.append(line)
    lines.append("")
    waived_copied_files = manifest["totals"]["waived_copied_files"]
    lines.append(
        f"totals: fresh={fresh_count} carried={carried_count} missing={missing_count} "
        f"waived_missing={waived_count} waived_copied_files={waived_copied_files}"
    )
    overall = "PASS_COMPOSED" if missing_count == 0 else "INCOMPLETE"
    lines.append(f"overall={overall}")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    status_path = target_dir / "status.txt"
    if missing_count == 0:
        status_lines = [
            "PASS_COMPOSED",
            f"target={args.target}",
            f"created_utc={manifest['created_utc']}",
            f"manifest={manifest_path}",
            f"fresh={fresh_count}",
            f"carried={carried_count}",
            f"waived_missing={waived_count}",
            f"waived_required={','.join(waived_required) if waived_required else '(none)'}",
            f"waived_copied_files={waived_copied_files}",
            f"from={from_dir}",
            f"baseline={baseline_dir}",
        ]
        status_path.write_text("\n".join(status_lines) + "\n", encoding="utf-8")
        print()
        print(f"Wrote: {manifest_path}")
        print(f"Wrote: {summary_path}")
        print(f"Wrote: {status_path}")
        print("PASS_COMPOSED")
        return 0

    print()
    print(f"Wrote: {manifest_path}")
    print(f"Wrote: {summary_path}")
    print("INCOMPLETE: status.txt not written (missing required/unwaived legs).")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

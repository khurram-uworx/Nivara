# TODO: Issue #1615 — benchmark burden / carry-forward composition

## Problem

Release benchmark evidence is expensive to collect end-to-end (core + incident + 1M incident + inference CPU/Silk/BLAS + PyTorch refs + fine-tuning + embeddinggemma2). In practice runs are partial or skipped:

- v1.5.5: runner manually terminated mid-run; `release/v1.5.5/run-summary.txt` exists but no `status.txt` (incomplete). Core/incident/inference CPU+Silk completed, BLAS partial, PyTorch refs/fine-tuning did not run.
- v1.5.6: benchmarks intentionally skipped (no ambiguous partial artefacts) but README tables stayed stale; #1614/#1615 carried forward.

The runner already supports partial recovery (`--only-missing/--legs/--skip/--allow-missing`) and a leg->owned-artefact contract, but RELEASING.md still reads as "run every benchmark" / "required, non-skippable" and there is no documented composition flow for "run what changed, carry forward the rest from a known baseline".

Issue: #1615 (milestone 1.5.7).

## Goal (user direction)

Allow benchmark evidence to accumulate in `release/vCurrent/` (run only affected legs), then compose a release folder by taking fresh artefacts from vCurrent and carrying forward missing artefacts from a selected baseline release (last complete release). Running all benchmarks remains optional/opt-in for the release manager; no fabricated or cross-session ratios.

## Grounding / constraints (G1)

- Grounded in existing code/policy (code-memory MCP + source read): `release/run-benchmarks.cmd` (leg map, `:prepare_leg`, `:leg_artifacts_complete`, status/summary contract), `release/README.md`, `RELEASING.md`, `release/TASK-TEMPLATE-BENCHMARKS.md`, `release/check-benchmark-rules.py`.
- Microsoft-learn MCP not applicable (no new/unstable .NET API; change is release tooling/docs/policy). No Tensor/Vector/BFloat16 API surface involved.
- Existing contract to preserve: `status.txt` written only on success marker; missing `status.txt` or non-zero runner exit = failed/incomplete. `check-benchmark-rules.py` blocks computed ratios on carried/cross-session rows.
- Naming drift exists historically (v1.5.4 used version-suffixed names); v1.5.5+ canonical names. Compose targets canonical runner-owned names.

## Blast radius

- `release/run-benchmarks.cmd` — add `--profile` preset (smoke/full) + summary field; no behavior change to existing flags/default full run.
- `release/compose-benchmarks.py` — new script (no existing callers).
- `release/README.md`, `RELEASING.md`, `release/TASK-TEMPLATE-BENCHMARKS.md` — policy/docs.
- No `src/` or `tests/` product code changes. No docs/*.md changes (so DocsCoveragePins unaffected). `docs/TODO.md` is plan-only and excluded from doc scan; deleted before conclusion.

## Proposed changes

### 1) Policy (RELEASING.md) — required vs optional/waivable

- Define leg classes:
  - **Required every release (default):** `core`, `incident` (fast, .NET-only, no model/Python/OpenCL dependency beyond incident dataset already required).
  - **Affected-area / waivable (carry-forward allowed with explicit waiver):** `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `inference-silk`, `inference-blas`, `pytorch-refs`, `finetuning`, `embeddinggemma2` (heavy/env-gated; rerun when affected or by release-manager opt-in/cadence).
  - **Full run** (`--profile full` / no filter) remains supported and recommended for perf-sensitive or cadence releases.
- Waiver rule: PR/review/benchmark-refresh issue must record reason, owner, baseline release, carried legs, affected-area justification, and confirm no fabricated/cross-session ratios. Carried table rows remain `-`/`(carried)` per existing rule.
- Baseline rule: explicit `--baseline vX.Y.Z` pointing to a release folder with canonical artefacts and acceptable status (`PASS` or `PASS_COMPOSED`) / maintainer-accepted evidence; never assume N-1.

### 2) Runner (`release/run-benchmarks.cmd`)

- Add `--profile <name>`: `full` (default, all legs), `smoke` (core,incident), `inference` (inference-cpu,inference-silk,inference-blas,embeddinggemma2,pytorch-refs), `heavy` (incident-1m-nivara,incident-1m-polars,finetuning). `--legs` still wins when passed explicitly (or is combined? simplest: --profile sets default legs_filter only when --legs empty). Record `profile=` in run-summary.
- Update usage/leg docs. No change to existing default behavior.
- Keep embeddinggemma2 in leg list (already supported); fix README drift.

### 3) Composition tool (`release/compose-benchmarks.py`)

New stdlib-only Python script:

```
python release/compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 [--allow-carried core,incident,...] [--require ...] [--dry-run] [--force]
```

Behavior:
- Leg ownership map mirrors runner (canonical names). Composition unit = leg (all owned artefacts copied together).
- For each leg: if all owned artefacts present/non-empty in `--from` => FRESH (copy from from-dir). Else if all present/non-empty in `--baseline` and leg is allowed to be carried => CARRIED (copy from baseline). Else => MISSING (error unless waived by explicit `--allow-missing`/not-required policy).
- Default required legs = `core,incident`. `--require` overrides/adds; `--allow-carried` defaults to all non-required legs (i.e. required legs must be fresh unless explicitly listed as allowed-carried — but default is to require fresh for required legs). This makes "full benchmark optional" while keeping core/incident default-required.
- Copies artefacts into `release/v<target>/` (self-contained, per policy). Does not overwrite an existing target dir unless `--force`. Never mixes files within a leg.
- Writes `benchmark-manifest.json` with: target, from, baseline, created_utc, host, legs{status,source,artifacts,source_run_summary{version,machine,processor,started_utc,overall/result if present}} and missing/waived reasons.
- Writes `run-summary.txt` (composed) with per-leg `result=FRESH|CARRIED|MISSING|WAIVED source=...` (no fake command execution). Includes manifest path.
- Writes `status.txt` only when no required leg is MISSING/unwaived: `PASS_COMPOSED` (+ manifest path + carried count). Missing status.txt still means incomplete.
- `--dry-run` prints plan, writes nothing.

This satisfies "compose v1.5.7 = 3/10 from vCurrent + 7/10 from baseline" by leg granularity.

### 4) Docs/templates

- `release/README.md`: document compose command, vCurrent accumulation workflow, baseline rule, `PASS` vs `PASS_COMPOSED`, profile names, fix embeddinggemma2 in legs list, recovery/compose examples.
- `release/TASK-TEMPLATE-BENCHMARKS.md`: add manifest/status fields (`PASS` or `PASS_COMPOSED`), carried-leg provenance table, waiver fields.
- `RELEASING.md`: Step 5 reworked to "run required legs; run affected heavy legs or carry forward with waiver; full run optional/opt-in"; add compose flow; keep BLAS/Silk comparability rules when those legs are run/carried; keep no-cross-session-ratio rule.

### 5) Small guard

- `compose-benchmarks.py` validates manifest covers every canonical owned artefact for every selected leg and that carried legs have source metadata. (No new test project; script is self-validating and we add a dry-run/smoke check in verification.)

## Decisions (defensible defaults)

- Composition marker is `PASS_COMPOSED` (explicit) rather than overloading `PASS` or omitting status. Docs updated so missing status remains bad.
- Required-by-default = core+incident. Heavy inference/fine-tuning/pytorch/1M/embeddinggemma2 are waivable/carry-forwardable when unaffected. User can opt into full run.
- Baseline is explicit. No N-1 guess.
- Copy carried files for self-contained canonical release folder.
- Within-leg partial merge not supported (whole-leg unit) — keeps artefact integrity.

## Verification

- `python -m py_compile release/compose-benchmarks.py` (and run --help / --dry-run smoke).
- `python release/check-benchmark-rules.py` (existing guard).
- `python release/compose-benchmarks.py --help` and a dry-run against real folders (e.g. --from v1.5.5 --baseline v1.5.4 --target _tmp --dry-run) to confirm mapping/diagnostics.
- `cmd /c release\run-benchmarks.cmd --help` smoke check (expect exit 2) after runner edit.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- No product code/tests changed; no docs/*.md added/removed except TODO.md which is excluded. Confirm DocsCoveragePins not affected.
- Ask before running dotnet test? User explicitly asked to test PR changes; targeted docs/gate tests not needed (no docs/*.md/gated snippets changed). Will run the smoke checks above (not dotnet test).

## Planned commits

1. `docs: plan #1615 benchmark carry-forward composition in TODO.md`
2. `release: add compose-benchmarks script and benchmark profiles`
3. `docs: define benchmark required/waiver carry-forward policy`
4. (if needed) fixups from review/testing
5. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1615 — release: reduce benchmark burden / define required vs optional benchmark legs (this work)
- [ ] (add any newly discovered deferred work here immediately when found)

## Review notes (G2, to fill before deleting TODO)

- (pending)

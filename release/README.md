# Release tooling and artefacts

This folder holds:

1. **Canonical benchmark runner** - `run-benchmarks.cmd <version>`.
2. **Test evidence runner** - `run-tests.cmd <version> [--releasereadiness]`.
3. **Parity evidence capture scripts** - `bert-inference.cmd`, `modernbert-inference.cmd`,
   `laya-inference.cmd`, `silk-cli-parity-smoke.cmd` (human-run, GPU-gated; deterministic output files, curated `.md` manifests / structured JSON metadata).
4. **Helper scripts** - `wrap-table.py` (hidden-tag wrapping),
   `regen_perf_table.py` (canonical README perf-table regenerator), and
   `perf_diff.py` (release-to-release perf JSON comparison summary).
5. **Task templates** - `TASK-TEMPLATE-BENCHMARKS.md` for 1506-like benchmark README refresh issues, and `TASK-TEMPLATE-DOCS.md` for per-release docs refresh issues (Step 2/Step 6, see #1507).
6. **Committed evidence** - versioned `release/vX.Y.Z/` subfolders with captured benchmark
   output (canonical/permanent), and `release/vCurrent/` for mutable in-repo staging
   (see `RELEASING.md` "Benchmark artefact policy").

## Running benchmarks

From the repository root:

```powershell
cmd /c release\run-benchmarks.cmd 1.5.1
```

For mutable in-repo staging during active work, pass `Current` to write to
`release\vCurrent\` (not canonical release evidence); promote/compose to `release\vX.Y.Z\`
before release.

Profiles (optional; `--legs` overrides profile):

```powershell
cmd /c release\run-benchmarks.cmd 1.5.1 --profile smoke       # core,incident
cmd /c release\run-benchmarks.cmd 1.5.1 --profile inference   # inference-cpu/silk/blas + embeddinggemma2 + pytorch-refs
cmd /c release\run-benchmarks.cmd 1.5.1 --profile heavy       # 1M incident + finetuning
cmd /c release\run-benchmarks.cmd 1.5.1 --profile full        # all legs (default)
```

Launch it **in the background with no timeout** (heavy legs take tens of minutes). It writes
captures to `release\v<version>\` (or `release\vCurrent\` when staging):

- `nivara-perf.json` - core perf harness (canonical evidence).
- `core.txt` - core perf harness console capture.
- `nivaraincident.txt`
- `nivaraincident-silk.txt` - `incident-silk` leg (`analyze --benchmark --silk`)
- `nivaraincident-1m-nivara.txt` - Nivara side of the 1M Nivara vs Polars comparison (requires 1M dataset)
- `nivaraincident-1m-polars.txt` - Polars side of the 1M comparison (requires Python/Polars + 1M dataset)
- `nivaraincident-online-compare.txt` - not a runner leg. Written by `streamix --compare` on the incident sample.
- `nivarainference-cpu/silk/blas.txt`
- `nivarainference-embeddinggemma2.txt`
- `pytorch-*.txt`
- `nivarafinetuning.txt`
- `run-summary.txt` - written on every run; per-leg PASS/FAIL/SKIP/ALLOWED_MISSING outcomes, commands, exit codes, and artefact checks.
- `status.txt` - written **only on full success** (`PASS`). The runner deletes any stale `status.txt` at run start. Missing `status.txt` or a non-zero runner exit means the run failed or is incomplete.

Never run it as a blocking foreground command (tool timeouts will kill it).

## Running Silk CLI parity smoke (human-run, GPU-gated)

Captures end-to-end NivaraInference CLI mode-gated Silk parity smoke evidence (issue #1834).
Synthetic cases run without checkpoints; real-checkpoint cases require local `samples\data\*`
checkpoints and are skipped by the test when absent.

```powershell
cmd /c release\silk-cli-parity-smoke.cmd Current
```

Writes to `release\vCurrent\` (or `release\v<version>\`):

- `silk-cli-parity-smoke.trx` - NUnit TRX (test pass/fail/skip).
- `silk-cli-parity-smoke.log` - console capture (gitignored by `*.log`).
- `silk-cli-parity-smoke.json` - structured per-case metadata (model/mode/device/precision/flags/command/result/device/driver/runtime/commit).

This is device-specific evidence, not universal release certification. Promote `vCurrent` artifacts
to `release\vX.Y.Z\` before release.

## Runner smoke check (Windows)

Before launching the canonical runner or any recovery run, validate that `release/run-benchmarks.cmd` parses and its argument/help path executes. Run from the repo root on Windows:

```powershell
cmd /c release\run-benchmarks.cmd --help; if ($LASTEXITCODE -ne 2) { throw "run-benchmarks.cmd smoke check failed: expected exit 2 (usage), got $LASTEXITCODE" }
```

Expected result: exit code `2` (usage path). This catches `cmd.exe` parse/syntax errors and argument-path regressions (including CRLF/LF batch-file issues) early. It does **not** run benchmark legs or prove model/data/tool dependencies.

## Failure and recovery

The runner is leg-aware and continues remaining independent legs after a failure, then exits non-zero if any selected required leg failed or produced missing/empty expected artefacts.

Legs: `core`, `incident`, `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `inference-silk`, `inference-blas`, `pytorch-refs`, `finetuning`, `embeddinggemma2`.

Profiles: `full` (all), `smoke` (core,incident), `inference` (inference-cpu,inference-silk,inference-blas,embeddinggemma2,pytorch-refs), `heavy` (incident-1m-nivara,incident-1m-polars,finetuning).

Recovery options:

```powershell
# Rerun only legs whose expected artefacts are missing or empty.
cmd /c release\run-benchmarks.cmd 1.5.1 --only-missing

# Rerun specific legs.
cmd /c release\run-benchmarks.cmd 1.5.1 --legs inference-cpu,pytorch-refs

# Skip an environment-gated leg you cannot run on this machine; record the reason in the PR/notes.
cmd /c release\run-benchmarks.cmd 1.5.1 --skip incident-1m-polars

# Allow a missing/failed environment-gated leg without failing the overall run; record the reason in the PR/notes.
cmd /c release\run-benchmarks.cmd 1.5.1 --allow-missing incident-1m-nivara,incident-1m-polars
```

Recovery rules:

- **Do not overwrite unrelated existing artefacts.** A selected recovery rerun regenerates only that leg's owned artefact(s).
- **No blind append duplication.** Aggregate capture files owned by a leg (for example `nivarainference-cpu.txt`) are regenerated for that leg rerun; the runner does not append duplicate benchmark output into an existing aggregate capture.
- **Record gaps.** If any required leg remains unfetched/failed after recovery, record the gap, reason, owner, and planned follow-up in the release PR/notes. A missing `status.txt` or non-zero exit is not release-grade evidence of a complete run.

## Carry-forward composition (optional benchmark burden reduction)

When a release does not need a full rerun, accumulate fresh evidence in `release/vCurrent/` (run only affected legs), then compose the release folder from fresh + baseline artefacts:

```powershell
# Accumulate only affected legs in vCurrent.
cmd /c release\run-benchmarks.cmd Current --profile smoke
cmd /c release\run-benchmarks.cmd Current --legs inference-silk

# Preview composition (no writes).
python release\compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 --dry-run

# Compose: fresh legs from vCurrent, missing legs carried from baseline.
python release\compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 --allow-missing incident-silk,pytorch-refs,finetuning,embeddinggemma2
```

Composition rules:

- Unit is a **leg** (same owned-artefact map as the runner, including `incident-silk`). Compose checks its leg map against `run-benchmarks.cmd` on startup and exits 2 on drift instead of silently dropping a runner leg.
- **FRESH** = all owned artefacts present/non-empty in `--from`. **CARRIED** = missing in `--from` but present/non-empty in `--baseline`. A complete leg is copied whole from one source; files are never mixed within a complete leg.
- Required legs default to `core,incident` and must be present (fresh or carried). Use `--require-fresh <legs>` to force rerun (blocks baseline carry); use `--allow-missing <legs>` only with an explicit waiver recorded in PR/review. Waiving a required leg additionally requires `--waive-required`, and `waived_required` is recorded in the manifest/summary/status so a `PASS_COMPOSED` waiver is never implicit.
- **WAIVED_MISSING** = explicitly waived incomplete leg. Every owned artefact that exists in `--from` (preferred) or `--baseline` is copied with per-file provenance, and the missing names are recorded in `benchmark-manifest.json` and `run-summary.txt`. Present evidence is not dropped, and the leg is never reported as `FRESH`, `CARRIED`, or `result=PASS`.
- Baseline must be explicit (`--baseline vX.Y.Z`) and should be a release with canonical artefact names and known provenance.
- Outputs: `benchmark-manifest.json` (per-leg provenance/source metadata), composed `run-summary.txt` (FRESH/CARRIED/WAIVED_MISSING rows, no fake commands), and `status.txt` containing `PASS_COMPOSED` only when no required/unwaived leg is missing, with every waiver and missing name recorded.
- `PASS_COMPOSED` means the folder is a complete, provenance-tracked composed evidence set with all waivers explicit. Missing `status.txt` still means incomplete.
- Carried values keep existing cross-session/cross-machine rules: do not recompute ratios across sessions/machines; mark carried table rows `-`/`(carried)` with caveat.

## Running test evidence

When you want preserved local test evidence for a release, use the canonical test runner
instead of gitignored `TestResults/`:

```powershell
# Full filtered suite (excludes Performance, ReleaseReadiness, Gpu)
cmd /c release\run-tests.cmd 1.5.5

# ReleaseReadiness only
cmd /c release\run-tests.cmd 1.5.5 --releasereadiness
```

Launch in the background with no timeout if needed. Outputs are written to
`release\v<version>\filtered-suite.txt/.trx` or `release\v<version>\releasereadiness.txt/.trx`.
Commit them only when useful as release evidence; otherwise keep them local and summarize the
outcome in the PR/release review.

## Regenerating README tables

`release/regen_perf_table.py` is the canonical regenerator. It supports the 6-column
core-perf schema (`Scenario | Prev | Current | Δ% | B/op | gen0/op`) with JSON
`results[].{name,opsPerSec,bytesPerOp,gen0PerOp}`. Tables with different schemas need a
schema-specific regenerator.

1. Wrap the target table in markers:

```powershell
python release\wrap-table.py --readme tests\Nivara.PerformanceTests\README.md --header "Scenario | Prev"
```

2. Regenerate rows from the captured JSON:

```powershell
python release\regen_perf_table.py --json release\vX.Y.Z\nivara-perf.json --readme tests\Nivara.PerformanceTests\README.md
```

Use `release\vCurrent\...` during active staging work if you have not promoted captures to
a versioned folder yet; promote to `release\vX.Y.Z\` before release.

3. Review the `.bak` diff, update recording/machine lines by hand, then remove the
   `<!--hidden-start-->` / `<!--hidden-end-->` markers before committing.

## Comparing perf JSON reports

Compare two committed `nivara-perf*.json` files (schema v1, with legacy v0 fallback):

```powershell
python release\perf_diff.py --baseline release\vA\nivara-perf.json --current release\vB\nivara-perf.json
```

Options: `--format markdown|json`, `--output <file>`. The report includes top Δops% regressions/improvements, B/op and gen0/op spikes, missing/new rows, and machine/runtime comparability warnings. Match key is `id` when present, else `name`.

## Parity evidence bundles (Silk inference)

Human-run, GPU-gated parity evidence bundles (not CI/release-runner legs) live as flat files in `release/vCurrent/` and promote into `release/vX.Y.Z/`:

- `<bundle>.md` — human-curated manifest (blockers, claim boundaries, metadata, commands). **Not script-generated.**
- `<bundle>.trx` — canonical NUnit TRX output (script-owned).
- `<bundle>.log` — console capture (script-owned; gitignored by `*.log`).

Canonical capture scripts (run once, then agents/humans consume outputs):

```powershell
cmd /c release\bert-inference.cmd Current
cmd /c release\modernbert-inference.cmd Current
cmd /c release\laya-inference.cmd Current
```

Use `--help` for usage; pass a version (e.g. `1.5.5`) to write to `release\v1.5.5\`. Scripts delete/regenerate their owned `.trx`/`.log` outputs before rerun and do not modify the curated `.md`. These captures require local OpenCL hardware and local checkpoints where noted in the corresponding `.md`; ignored/failed prerequisite runs must be recorded honestly (no fabricated evidence).

## Rules

- Never overwrite or repurpose a prior versioned `release/vX.Y.Z/` folder. `release/vCurrent/` is mutable staging (overwrite allowed) and is not canonical release evidence; promote to `release/vX.Y.Z/` before release.
- `release.cmd` at the repo root is commit noise and must never be committed; the
  committed runner here (`run-benchmarks.cmd`) is the canonical entry point.
- **Batch-file line endings (CRLF):** `.gitattributes` is the source of truth — `*.cmd` and `*.bat` use `eol=crlf` because `cmd.exe` does not reliably parse LF-only batch files. Do not override that rule. If the smoke check fails unexpectedly, verify line endings with `git ls-files --eol -- release/run-benchmarks.cmd`.
- Before publishing benchmark tables, run `python release/check-benchmark-rules.py` and fix any carried/cross-session ratio violations.
- Silk captures must include OpenCL device/vendor and driver version (or explicitly `OpenCL driver: unavailable`).
- BLAS captures must pass and record both `--threads` and `--openblas-threads`; document deviations in artefact and PR.
- Qwen CPU/Silk comparative ratios require the same prompt profile, token/context shape, decode cap, and protocol. Use `qwen --plain benchmark` (CPU) vs `qwen --silk benchmark` (Silk) for the comparable pair; treat tool-call benchmarks as diagnostic/non-comparable.
- Update this README when benchmark commands or artefact names change.
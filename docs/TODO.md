# TODO — Issue #1512: make benchmark runs reliable and complete

Branch: `khurram/1512`  
Issue: [#1512 [9] Make benchmark runs reliable and complete (with explicit success marker)](https://github.com/khurram-uworx/Nivara/issues/1512) (milestone 1.5.5)

> Reminder (iterative-work skill): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log below. Do not rely on memory or wait until the plan finishes.

## Problem

Release retros described benchmark runner failures/incompleteness (e.g. a run exiting non-zero with no `status.txt`, missing artefact legs) and later successful runs after fixes. The canonical runner is `release/run-benchmarks.cmd <version>`.

Evidence in-tree:
- `release/run-benchmarks.cmd` runs all legs sequentially, redirects output, but performs **no exit-code checks**. It writes `echo DONE > "%OUT%\status.txt"` unconditionally at the end (`:74`), so partial/failed runs can still report success.
- `release/v1.5.3/` is missing `status.txt`, PyTorch refs, and fine-tuning captures; `v1.5.4`/`v1.5.2` have `status.txt`. `v1.5.1` contains ad-hoc `nivarainference-status.txt`, indicating manual recovery.
- `release/README.md` says `status.txt` presence means completed; it does not define failure/recovery semantics. `RELEASING.md` documents the runner but has no standard partial-capture recovery protocol. `release/TASK-TEMPLATE-BENCHMARKS.md` inventories artefacts but assumes external capture.

Issue requirements:
1. Canonical runner completes fully or fails loudly: write `status.txt` (or equivalent success marker) **only on full success**; treat missing marker or non-zero exit as failed.
2. Fix mid-run failure causes observed in past releases; keep runner aligned with `RELEASING.md` required legs (core, incident, inference CPU/Silk/BLAS as applicable, PyTorch refs where required, fine-tuning as specified).
3. Define and document a standard partial-capture recovery: re-run only missing legs, append outputs without overwriting existing artefacts, and record gaps in release notes/PR if anything remains unfetched.

## Blast radius

| Area | Files | Risk | Notes |
|---|---|---|---|
| Canonical runner | `release/run-benchmarks.cmd` | Medium | Behavior change: exit codes, status marker semantics, new CLI flags/modes, leg tracking. Used by humans/agents during release prep; no CI/build dependency. |
| Release docs | `release/README.md`, `RELEASING.md` | Low/Medium | Must accurately describe new contract; RELEASING is a release-process source of truth. |
| Benchmark refresh template | `release/TASK-TEMPLATE-BENCHMARKS.md` | Low | Add recovery/gap-recording guidance. |
| Fine-tuning sub-runner | `samples/NivaraFineTuning/benchmark_timing.cmd` | Low/Medium | Only if needed for exit-code propagation / mid-run failure cause. Called by canonical runner. |
| Docs coverage pins | `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` (and related docs tests) | Low | Only if doc/citation counts/gates require update; verify before PR. |
| Release artefacts | `release/v*/` | None | No existing release folders modified. |

No `src/` product code changes expected. No NuGet/package behavior changes.

## Proposed changes

### 1) Define the runner contract

- **Success marker**: `status.txt` is written **only on full success** of the selected run. Content should be explicit (at minimum `PASS`, version, UTC timestamp, machine, legs run). Missing marker = failed/incomplete.
- **Failure**: on any selected required leg failure, runner exits non-zero, does **not** write a success `status.txt`. It writes a failure summary (recommend `status.txt` absent + `run-summary.txt`/`run-log.txt` always written with per-leg PASS/FAIL/SKIP and command exit codes; or write `FAILED` status in a separate file — decide in G1). Stale success `status.txt` from a previous run in the same version dir must not survive a failed rerun.
- **Run summary**: always emit a human-readable summary file in the output dir listing leg name, required/optional, selected/skipped, artefact(s), result, exit code, and notes. This is the evidence for "fails loudly" and gap recording.

**Decision to confirm (G1):** exact failure-marker shape. I recommend: delete any existing `status.txt` at run start; write `run-summary.txt` on every run; write `status.txt` only when overall result is PASS. This preserves the issue's "missing marker or non-zero exit = failed" rule and avoids stale success markers.

### 2) Make `run-benchmarks.cmd` leg-aware and fail-loud

Refactor the cmd script into leg-oriented execution with shared helpers:

- Parse args: `<version>` required; optional recovery flags. Proposed CLI:
  - `run-benchmarks.cmd <version>` — full run (default).
  - `run-benchmarks.cmd <version> --only-missing` — run only legs whose expected artefacts are missing/incomplete.
  - `run-benchmarks.cmd <version> --legs core,incident,inference-cpu,...` — run selected legs (for targeted recovery). 
  - (Optional) `--allow-missing <leg,...>` or `--optional <leg,...>` for environment-gated legs; only if needed after G1.
- Define legs with metadata (name, requiredness, expected artefact paths, commands). Expected required legs aligned to RELEASING/issue:
  - `core` — `core.txt`, `nivara-perf-v%VERSION%.json`
  - `incident` — `nivaraincident-v%VERSION%.txt`
  - `incident-1m-nivara` — `nivaraincident-1m-nivara-v%VERSION%.txt` (environment-gated: 1M dataset)
  - `incident-1m-polars` — `nivaraincident-1m-polars-v%VERSION%.txt` (environment-gated: 1M dataset + Python/Polars)
  - `inference-cpu` — `nivarainference-cpu-v%VERSION%.txt`
  - `inference-silk` — `nivarainference-silk-v%VERSION%.txt` (environment-gated: OpenCL/AC as per RELEASING)
  - `inference-blas` — `nivarainference-blas-v%VERSION%.txt` (environment-gated: OpenBLAS DLL)
  - `pytorch-refs` — `pytorch-minilm/distilbert/modernbert/smollm-f32/smollm-bf16-v%VERSION%.txt` (environment-gated: Python/PyTorch/weights)
  - `finetuning` — `nivarafinetuning-v%VERSION%.txt`
- For each selected leg:
  - Log start.
  - If `--only-missing` and all expected artefacts exist and are non-empty, mark SKIP_EXISTING and do not overwrite.
  - Run commands; check `%ERRORLEVEL%` after every command. On failure, record FAIL, keep going to other independent legs? **Decision (G1):** fail-fast vs continue-and-report. Continue-and-report is better for evidence/gap recording, but exit non-zero at end; fail-fast is simpler. I lean continue-and-report with clear summary, because the issue asks for "fails loudly" and partial-capture recovery.
  - For aggregate append files owned by a leg (`nivarainference-*.txt`), regenerate the leg-owned file atomically on rerun (write to temp/name then move/replace) so rerun does not duplicate appended content and does not clobber unrelated leg artefacts.
- Preserve existing artefact names and `release\v%VERSION%\` layout.

**Sketch (cmd shape, illustrative):**

```bat
set "FAILED=0"
call :run_leg core required "%OUT%\core.txt" "%OUT%\nivara-perf-v%VERSION%.json" do_core
...
if "%FAILED%"=="0" (
  > "%OUT%\status.txt" echo PASS
  >> "%OUT%\status.txt" echo version=%VERSION%
  ...
  exit /b 0
) else (
  if exist "%OUT%\status.txt" del /q "%OUT%\status.txt"
  exit /b 1
)
```

(Actual implementation may differ; cmd quoting/ERRORLEVEL/delayed expansion need care.)

### 3) Partial-capture recovery semantics

- **"Re-run only missing legs"**: `--only-missing` skips legs whose expected artefacts all exist and are non-empty. Legs with missing/empty artefacts run.
- **"Append outputs without overwriting existing artefacts"**: interpret as "do not overwrite unrelated existing artefacts; regenerate only the selected/rerun leg's owned artefacts". For aggregate files, regenerate the whole owned file on rerun (no blind `>>` into an existing file). Document this interpretation explicitly in README/RELEASING because the literal word "append" is ambiguous against duplication risk.
- **Gap recording**: run summary lists missing/failed/skipped legs. RELEASING/PR template text instructs recording gaps in release notes/PR if anything remains unfetched.

**Decision to confirm (G1):** confirm the append/overwrite interpretation with human before implementation.

### 4) Documentation updates

- `release/README.md`: update status semantics, add failure/recovery section, document CLI flags/modes, document run-summary artefact, keep "never run as blocking foreground command" warning.
- `RELEASING.md`: Step 5 / Canonical runner / Benchmark artefact policy - add "missing marker or non-zero exit = failed", partial-capture recovery procedure, gap recording rule, and required-leg applicability notes. Keep existing rules.
- `release/TASK-TEMPLATE-BENCHMARKS.md`: add recovery commands, run-summary/status expectations, and explicit gap recording fields.
- `AGENTS.md`: no change expected unless release tooling guidance needs it (unlikely).

### 5) Optional/subordinate fix: `samples/NivaraFineTuning/benchmark_timing.cmd`

Inspect during implementation. If it masks failures (e.g. `tee` exit code, missing `setlocal`/error checks), fix minimally so the canonical runner can detect failure. Keep behavior compatible.

## Verification steps

- [ ] `git diff --check` clean.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes (if any touched file is in formatting scope; cmd/md usually unaffected, but verify).
- [ ] Manual smoke test in a temp output dir (no real benchmarks): run a fake/controlled invocation or a dry-run/path-check mode if added; at minimum, exercise arg parsing and missing-leg detection logic with a small harness script or by running with a deliberately failing command shim. **Ask before running any long-running command.**
- [ ] Validate runner behavior against issue acceptance criteria:
  - Full success => `status.txt` present, exit 0.
  - Any selected required leg failure => no success `status.txt`, exit non-zero, run summary records failure.
  - `--only-missing` reruns only missing/incomplete legs; existing unrelated artefacts untouched.
  - Rerunning a failed aggregate leg does not duplicate appended content.
- [ ] Docs sanity: `release/README.md`, `RELEASING.md`, `TASK-TEMPLATE-BENCHMARKS.md` describe the same contract.
- [ ] `dotnet build Nivara.slnx -c Release` not expected to be needed (no src/tests code changes planned), but run if any code file changes. **Ask before running tests.**
- [ ] If docs/citations/gates affected, run targeted docs coverage tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (**ask before running**).
- [ ] Review `DocsCoveragePins` / doc gate impact before PR.

## Planned commits

1. `docs: plan issue 1512 benchmark runner reliability in TODO.md` (this file)
2. `chore: make benchmark runner leg-aware and fail loudly` (runner contract: arg parsing, leg metadata, per-command error checks, run summary, status.txt only on full success, non-zero on failure)
3. `chore: add benchmark runner partial-capture recovery mode` (only-missing/legs selection, atomic leg rerun, gap reporting) — may be combined with (2) if small/cleaner.
4. `docs: document benchmark runner recovery and failure semantics` (`release/README.md`, `RELEASING.md`, `TASK-TEMPLATE-BENCHMARKS.md`)
5. `test/docs: adjust docs coverage pins if required` (only if needed)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] None yet.

## G1 grounding notes (confirmed)

- [x] Grounded Windows cmd/batch patterns via microsoft-learn MCP: `if errorlevel 1` is >=1; `call`/`exit /b` propagate rc; `setlocal`/delayed expansion caveats; `pushd/popd`/`move /y` semantics. Avoided delayed expansion in runner; used explicit `set "RC=%ERRORLEVEL%"` after commands.
- [x] code-memory MCP + grep confirmed no `src/`/test dependencies on `run-benchmarks.cmd`/`status.txt`; references are release tooling/docs/templates/artefacts. `benchmark_timing.cmd` is the finetuning sub-runner.
- [x] Human confirmed "go ahead" with recommended defaults.
- [x] **Append/overwrite interpretation (confirmed)**: do not overwrite unrelated existing leg artefacts. Recovery reruns regenerate selected leg-owned artefacts atomically/cleanly (no blind append into aggregate capture files that would duplicate). Append only to run-summary/log.
- [x] **Failure-marker shape (confirmed)**: delete stale `status.txt` at run start; always write `run-summary.txt`; write `status.txt` only on overall PASS. Missing marker or non-zero exit = failed.
- [x] **Continue-and-report (confirmed)**: continue remaining independent legs after failure, record outcomes, exit non-zero at end.
- [x] **Environment-gated legs (confirmed)**: leg class recorded in summary (`required`/`applicable`); use `--skip`/`--allow-missing` for environment-gated legs that cannot run, record reason in release PR/notes. Full success requires selected required legs pass.
- [x] **Artefact naming (confirmed by human follow-up)**: files inside `release/v<version>/` no longer repeat the version in filenames (e.g. `nivara-perf.json`, `nivarainference-cpu.txt`); the versioned folder provides context. Historical `release/v*/` artefacts are unchanged.

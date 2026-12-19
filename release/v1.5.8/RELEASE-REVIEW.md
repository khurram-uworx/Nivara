# v1.5.8 Release Retrospective

Observations and improvement ideas from the v1.5.8 release process.
Items below are recorded as retrospective lessons; unfiled suggestions are explicitly
closed as **no action** unless a future issue is created and linked here.

## What went well

- **Branch/prep started from clean `main`.** Release prep performed on `release/v1.5.8` branched from `main` at `ccd26037` (`v1.5.7..HEAD` = 520 commits, 465 non-merge commits).
- **Last-release review consulted before prep.** `release/v1.5.7/RELEASE-REVIEW.md` reviewed; carried issues addressed explicitly (see below).
- **Version bump and changelog cut.** `VersionPrefix` moved from `1.6.0-preview` to `1.5.8` in `Directory.Build.props`; both csproj `PackageReleaseNotes` updated for v1.5.8; `CHANGELOG.md` `## [1.5.8] - 2026-12-19` added above 1.5.7 after reviewing `git log v1.5.7..HEAD --oneline`.
- **Changelog rebuilt from full log.** Drafted from the full `v1.5.7..HEAD` range (520 commits) and grouped by user-visible impact (Breaking/Added/Changed/Fixed/Performance), with issue refs for major areas (Silk GGUF decode/prefill, SpaceOps/VDM, LoRA/PEFT hardening, classifier/vision parity, quantization knob normalization).
- **Benchmark runner partial-run contract fixed.** `release/run-benchmarks.cmd` now marks partial/recovery runs (`--profile != full`, `--only-missing`, `--legs`, `--skip`, `--allow-missing`) as `overall=PASS_PARTIAL` and exits 0 on selected-leg success without writing a misleading `status.txt` `PASS` marker. `RELEASING.md` updated to document the contract. Smoke check passed (`cmd /c release\run-benchmarks.cmd --help` exit 2).
- **Accidental package metadata cleaned up.** Removed stray per-project `Microsoft.SourceLink.GitHub` `PackageVersion`/`PackageReference` update blocks (left behind by the post-v1.5.7 "Nugets" commit) so SourceLink remains centrally managed via `Directory.Packages.props` CPM/global reference.
- **Pack validation clean.** Both `Nivara` and `Nivara.Extensions` packed successfully against baseline `1.5.7` with `-p:PackageVersion=0.0.0-ci` (no API compat/package validation errors).

## Bugs / Tech Debt carried from v1.5.7

### 1. `docs/` coverage accounting is mechanical (carried from v1.5.0-v1.5.7)

**Status:** Still deferred (structural). Release retrospective remains under `release/v1.5.8/RELEASE-REVIEW.md` (not `docs/`), so this review does not move `DocsCoveragePins`. General mechanical pin churn for other doc/citation changes remains unchanged.

### 2. Stable package depends on prerelease dependencies (carried)

**Status:** No regression observed. No prerelease package versions found in `Directory.Packages.props`; both packages pack cleanly against the 1.5.7 baseline. Confirm again before tagging if dependencies change.

### 3. Docs refresh step applied unevenly (carried)

**Status:** Addressed for this prep pass (review + tracking issue). Required Step 2/Step 6 docs reviewed against `v1.5.7..HEAD`: `README.md`, `GETTING-STARTED.md`, `ARCHITECTURE.md`, `docs/AUTODIFF.md`, `EXAMPLES.md`, `samples/README.md`, `AGENTS.md`, `RELEASING.md`, and `docs/adr/` records. No stale `TypeSafeAI`/`typesafe`/`auto-silk`/old serializer/column-builder references found in key docs; sample docs for classifier/quantization/NivaraChat/NivaraFineTuning changes were already updated by feature PRs. Tracking issue created: #1980.

### 4. Changelog completeness (carried)

**Status:** Addressed for prep. `CHANGELOG.md` drafted from `git log v1.5.7..HEAD` (full range reviewed) and grouped by user-visible impact. Re-review before tagging if commits land after this prep.

## Release Process

### 5. Benchmarks

**Status:** **Run with explicit human approval (sequential, canonical runner, background/no-timeout).** Smoke check passed first (`cmd /c release\run-benchmarks.cmd --help` exit 2). Runner launched as `cmd /c release\run-benchmarks.cmd 1.5.8 --profile full`.

**Outcome:** runner finished with `overall=FAIL` (no `PASS` status) because `inference-silk` failed at `inference-silk-laya` (rc=1) and `inference-blas` failed at `inference-blas-laya` (rc=1). All other selected legs passed and produced artefacts: `core`, `incident`, `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `pytorch-refs`, `finetuning`, `embeddinggemma2`.

**Runner bug found during run (fixed, not rerun):** the old failure path deleted partial leg artefacts (`prepare_leg` ran on failure), which destroyed the partial `nivarainference-silk.txt` / `nivarainference-blas.txt` captures even though earlier commands in those legs had completed. Fixed in `release/run-benchmarks.cmd` (keep partial artefacts on failure; only clean on allowed-missing). Per instruction, no rerun was performed.

**Composition:** `python release/compose-benchmarks.py --target 1.5.8 --from <staged copy of release/v1.5.8> --baseline 1.5.7 --force` produced `PASS_COMPOSED` with manifest/provenance. Fresh: `core`, `incident`, `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `pytorch-refs`, `finetuning`, `embeddinggemma2`. Carried from baseline `release/v1.5.7`: `inference-silk`, `inference-blas`.

**Waiver record (carried silk/blas):** reason=runner failure-path deleted partial captures; `laya --silk benchmark` and `laya benchmark --blas` exited rc=1 in this run (no rerun per explicit instruction); owner=release prep (agent, explicit human approval for benchmark run); baseline=`release/v1.5.7` (PASS_COMPOSED); carried=`inference-silk,inference-blas`; affected-area justification=Silk/BLAS laya legs blocked by runtime failure + lost partial capture; no numbers fabricated and no cross-session/cross-machine ratios computed.

**v1.5.7 friction addressed:** partial/recovery runs no longer emit misleading `PASS`; they emit `PASS_PARTIAL` in `run-summary.txt` and leave `status.txt` absent. Failure path no longer deletes partial leg artefacts.

### 6. CI / local verification during prep

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - **passed**.
- `dotnet build Nivara.slnx -c Release -v minimal` - **passed** (0 warnings, 0 errors).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - **passed** (67/67).
- `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` - **passed**.
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` - **passed**.
- Targeted tests for changed areas - **passed** (docs namespace; release-prep changes are docs/metadata/runner contract).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - **not run locally** (long-running; ask before running). CI is the gate.

### 7. Missed steps / process friction

- **Inference silk/blas Laya sub-commands failed (rc=1)** during the full run; partial captures were deleted by the runner's old failure path (fixed in this prep). Per instruction, no rerun was performed; silk/blas legs carried forward from `release/v1.5.7` with waiver/provenance in manifest.
- **Runner failure-path deleted partial artefacts** (newly observed): fixed by keeping artefacts on failure (only clean on allow-missing). This should prevent loss of partial evidence in future recovery scenarios.
- **README benchmark tables partially refreshed / remaining skipped for v1.5.8 (explicit decision):** core perf + NivaraIncident (10M + 1M) updated from real v1.5.8 evidence. Inference/fine-tuning/embeddinggemma2 README tables **intentionally not regenerated for this release** per maintainer decision ("skip for this release"); real captures exist under `release/v1.5.8/` (and silk/blas carried from v1.5.7 baseline). #1981 remains open as follow-up tracking for the remaining table refresh (no fabricated numbers, no cross-session ratios).
- Package validation baseline is `1.5.7` (correct; bump to 1.5.8 only after v1.5.8 is published per RELEASING Step 10b).

## Local verification outcome

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet build Nivara.slnx -c Release -v minimal`
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [x] `dotnet pack` (Nivara + Nivara.Extensions, `PackageVersion=0.0.0-ci`, against 1.5.7 baseline)
- [x] Targeted tests for changed areas (docs namespace; release prep is docs/metadata/runner contract)
- [ ] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - not run locally; CI is the gate
- [x] Benchmarks run with explicit approval; canonical runner full profile (sequential, background). Evidence composed: `release/v1.5.8/status.txt` = `PASS_COMPOSED`, `benchmark-manifest.json` present. Silk/BLAS carried from v1.5.7 with waiver (laya rc=1 + runner failure-path deleted partial captures; no rerun per instruction).
- [~] README/sample benchmark tables partially refreshed: core perf (`tests/Nivara.PerformanceTests/README.md`) and NivaraIncident 10M+1M tables updated from `release/v1.5.8` artefacts. Inference/fine-tuning/embeddinggemma2 README tables intentionally skipped for v1.5.8 per maintainer decision (captures exist under `release/v1.5.8/`; #1981 tracks follow-up).
- [x] Changelog reviewed against `git log v1.5.7..HEAD` (drafted from full log; re-review before tagging if commits land)
- [x] Release review written to `release/v1.5.8/RELEASE-REVIEW.md` (not under `docs/`)
- [x] Docs refresh tracking issue created: #1980
- [x] Benchmark refresh tracking issue created: #1981

---

*Recorded during the v1.5.8 release prep on 2026-12-19.*
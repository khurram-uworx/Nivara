# v1.5.7 Release Retrospective

Observations and improvement ideas from the v1.5.7 release process.
Items below are recorded as retrospective lessons; unfiled suggestions are explicitly
closed as **no action** unless a future issue is created and linked here.

## What went well

- **Branch/prep started from clean `main`.** Release prep performed on `release/1.5.7` branched from `main` at `3cdf64c4` (post-v1.5.6 dev line).
- **Last-release review consulted before prep.** `release/v1.5.6/RELEASE-REVIEW.md` (and carried v1.5.5 items) reviewed; carried issues addressed explicitly (see below).
- **Version bump and changelog cut.** `VersionPrefix` moved from `1.5.7-preview` to `1.5.7` in `Directory.Build.props`; both csproj `PackageReleaseNotes` updated for v1.5.7; `CHANGELOG.md` `## [Unreleased]` replaced with `## [1.5.7] - 2026-12-12` after reviewing `git log v1.5.6..HEAD`.
- **Changelog rebuilt from full log.** Unreleased section had only one entry but `git log v1.5.6..HEAD` contained substantial user-visible work (LoRA/PEFT/GGUF interop, IO formats, EmbeddingGemma2, VDM, INT4/INT8, query/column improvements, CLI hardening, fixes). Changelog was rewritten to reflect shipped behavior.
- **Benchmark runner smoke check passed.** `cmd /c release\run-benchmarks.cmd --help` exited with expected usage code `2` before any benchmark run.
- **Benchmarks run with explicit approval and canonical evidence composed.** Full runner was launched (`--profile full`) with explicit human approval; env-blocked legs were recovered/carried forward via `release/compose-benchmarks.py` with manifest/provenance (no fabricated numbers, no cross-session/cross-machine ratios).

## Bugs / Tech Debt carried from v1.5.6

### 1. `docs/` coverage accounting is mechanical (carried from v1.5.0-v1.5.6)

**Status:** Still deferred (structural). Release retrospectives remain under `release/vX.Y.Z/RELEASE-REVIEW.md` (not `docs/`), so this review does not move `DocsCoveragePins`. General mechanical pin churn for other doc/citation changes remains unchanged.

### 2. Stable package depends on prerelease dependencies (carried)

**Status:** No regression observed during prep review. `NU5104` suppression remains removed (#1509) and `Parquet.Net` remains on the 6.1.0 release line in `Directory.Packages.props`; no new prerelease dependency introduced in this prep. Confirm pack validation before tagging.

### 3. Docs refresh step applied unevenly (carried)

**Status:** Addressed for this prep pass (review). Required Step 2/Step 6 docs reviewed against `v1.5.6..HEAD`: README.md, GETTING-STARTED.md, ARCHITECTURE.md, docs/AUTODIFF.md, EXAMPLES.md, samples/README.md, AGENTS.md, RELEASING.md, and docs/adr/ records. Fixed stale `ModelSerializer.StateDictToJson`/`JsonToStateDict` reference in `GETTING-STARTED.md` to `StateDictToBytes`/`StateDictFromBytes` (binary artifact format). Confirmed no stale `NivaraColumnBuilder`/`NivaraSeriesBuilder`/`NivaraColumnFactory`/`LoraAdapterSerializer` references remain in the key docs. No new ADR required for the release changes reviewed. Confirm final per-file owner sign-off in the PR description.

### 4. Changelog completeness (carried)

**Status:** Addressed for prep. `CHANGELOG.md` drafted from `git log v1.5.6..HEAD` and grouped by user-visible impact (Breaking/Added/Changed/Fixed). Re-review before tagging if commits land after this prep.

## Release Process

### 5. Benchmarks

**Status:** **Run with explicit approval; composed PASS_COMPOSED.** Canonical runner (`release/run-benchmarks.cmd 1.5.7 --profile full`) launched with explicit human approval. Initial full run produced `run-summary.txt` but no `status.txt` (overall FAIL) due to environment/prereq blockers on this machine: missing `samples/data/incident-lab` and `samples/data/benchmark-1m` datasets, missing `distilbert_sst` model weights (`samples/data/distilbert_sst/model.safetensors`), and `python`/polars not on PATH for pytorch-refs / incident-1m-polars.

Recovery (same machine/session, real captures only):
- Generated incident dataset (`dotnet run --project samples/NivaraIncident -c Release -- generate --dataset ./samples/data/incident-lab --scenario A --scale 1`) and reran `--legs incident` (PASS).
- Re-captured `inference-cpu` (mobilenet_v2, resnet18, minilm, distilbert) and `inference-silk`/`inference-blas` (minilm, distilbert) with real command output; `distilbert_sst` explicitly skipped with recorded env reason (missing weights). No fabricated numbers.
- Composed `release/v1.5.7/` via `python release/compose-benchmarks.py --target 1.5.7 --from vCurrent --baseline 1.5.5 --allow-missing pytorch-refs --force`.

Final evidence (`release/v1.5.7/`): `status.txt` = `PASS_COMPOSED`, `benchmark-manifest.json`, composed `run-summary.txt`, `core.txt` + `nivara-perf.json` (FRESH), `nivaraincident.txt` (FRESH), `nivarafinetuning.txt` (FRESH), `nivarainference-embeddinggemma2.txt` (FRESH), `nivarainference-cpu.txt`/`nivarainference-silk.txt`/`nivarainference-blas.txt` (FRESH, partial: distilbert_sst env-missing), `nivaraincident-1m-nivara.txt`/`nivaraincident-1m-polars.txt` (CARRIED from v1.5.5 baseline).

Waiver record (required): owner=release prep (agent, explicit human approval), baseline=`release/v1.5.5`, waived=`pytorch-refs` (python not on PATH; not present in baseline), carried=`incident-1m-nivara`,`incident-1m-polars` (1M dataset/polars env not available on this machine), partial=`inference-cpu/silk/blas` missing distilbert_sst only (model weights missing). Justification: env/prereq blockers only; no code regression indicated. Confirmation: no numbers fabricated, no cross-session/cross-machine ratios computed.

**Post-release evidence promotion (2026-12-12, same v1.5.7 shipped code):** fresh sequential numbers promoted from `release/vCurrent/` to `release/v1.5.7/` (per maintainer direction; 1.5.7 already tagged/published, numbers apply to same code). Added fresh: `pytorch-minilm.txt`, `pytorch-distilbert.txt`, `pytorch-modernbert.txt`, `pytorch-smollm-f32.txt`, `pytorch-smollm-bf16.txt`, `nivaraincident-1m-nivara.txt`, `nivaraincident-1m-polars.txt`, and distilbert_sst captures (`nivarainference-sst-cpu/silk/blas.txt`). Manifest updated to FRESH for these legs. `release/vCurrent/` cleaned.

### 6. CI / local verification during prep

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - **passed**.
- `dotnet build Nivara.slnx -c Release -v minimal` - **passed** (0 warnings, 0 errors).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - **passed** (66/66).
- Targeted tests for changed areas - **passed** (docs namespace; release prep is docs/metadata/benchmark evidence).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - **not run locally** (long-running); CI is the gate.

### 7. Missed steps / process friction

- Canonical full runner produced a non-success overall run due to machine prereq gaps (datasets/model weights/python). Recovery/compose handled it, but the runner's `--legs incident` follow-up overwrote the full run summary and emitted a misleading `PASS` status for a partial selection; the final composed `PASS_COMPOSED` manifest is the authoritative record. Consider making single-leg recovery runs write a distinct summary or not emit global PASS.
- `distilbert_sst` benchmark weights were missing on this machine, so inference cpu/silk/blas captures are partial (real runs for other models, explicit skip note).
- Package validation baseline remains `1.5.5` (expected until post-release housekeeping per RELEASING Step 10b).

## Local verification outcome

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet build Nivara.slnx -c Release -v minimal`
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [x] Targeted tests for changed areas (docs namespace; release prep is docs/metadata/benchmark evidence)
- [ ] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - not run locally; CI is the gate
- [x] Benchmarks run with explicit approval; evidence composed (`release/v1.5.7/status.txt` = `PASS_COMPOSED`, manifest present). Env-blocked legs waived/carried with provenance (see waiver record).
- [ ] README benchmark tables refreshed where safe from evidence (no cross-session ratios). Core perf/incident/inference tables not auto-regenerated in this pass; evidence committed under `release/v1.5.7/` for follow-up.
- [x] Changelog reviewed against `git log v1.5.6..HEAD` (drafted from full log; re-review before tagging if commits land)
- [x] Release review written to `release/v1.5.7/RELEASE-REVIEW.md` (not under `docs/`)

---
*Recorded during the v1.5.7 release prep on 2026-12-12.*

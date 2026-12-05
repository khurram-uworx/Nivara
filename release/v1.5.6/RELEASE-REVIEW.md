# v1.5.6 Release Retrospective

Observations and improvement ideas from the v1.5.6 release process.
Items below are recorded as retrospective lessons; unfiled suggestions are explicitly
closed as **no action** unless a future issue is created and linked here.

## What went well

- **Branch/prep started from clean `main`.** Release prep performed on top of `main` at `7411689e` (post-v1.5.5 dev line).
- **Last-release review consulted before prep.** `release/v1.5.5/RELEASE-REVIEW.md` reviewed; carried issues addressed explicitly (see below).
- **Version bump and changelog cut.** `VersionPrefix` moved from `1.6.0-preview` to `1.5.6` in `Directory.Build.props`; both csproj `PackageReleaseNotes` updated; `CHANGELOG.md` `## [Unreleased]` replaced with `## [1.5.6] - 2026-12-05` after reviewing `git log v1.5.5..HEAD`.
- **Breaking checkpoint-format change captured.** #1561 replaced checkpoint format with the versioned `nivara-training-v1` mixed-training schema (legacy compatibility intentionally removed per ADR-012); called out in the changelog Breaking section.
- **No partial benchmark state.** Unlike v1.5.5 (manual termination left `run-summary.txt` without `status.txt`), benchmarks were intentionally not run for this release, so no incomplete/ambiguous artefacts were produced.

## Bugs / Tech Debt carried from v1.5.5

### 1. `docs/` coverage accounting is mechanical (carried from v1.5.0-v1.5.5)

**Status:** Still deferred (structural). Release retrospectives remain under `release/vX.Y.Z/RELEASE-REVIEW.md` (not `docs/`), so this review does not move `DocsCoveragePins`. General mechanical pin churn for other doc/citation changes remains unchanged.

### 2. Stable package depends on prerelease dependencies (carried)

**Status:** No regression observed. `NU5104` suppression remains removed (#1509) and `Parquet.Net` remains on the 6.1.0 release line; no new prerelease dependency was introduced in this prep.

### 3. Docs refresh step applied unevenly (carried)

**Status:** Addressed for this prep pass (review). Required Step 2/Step 6 docs reviewed against `v1.5.5..HEAD`: README.md, GETTING-STARTED.md, ARCHITECTURE.md, docs/AUTODIFF.md, EXAMPLES.md, samples/README.md, AGENTS.md, RELEASING.md, and docs/adr/ records (including ADR-012). No stale version strings or checkpoint-API drift found in the unchanged docs; changed docs (AGENTS/ARCHITECTURE/AUTODIFF/RELEASING/ADR-012) were already updated in the release range. Confirm final per-file owner sign-off in the PR description.

### 4. Changelog completeness (carried)

**Status:** Addressed for prep. `CHANGELOG.md` drafted from `git log v1.5.5..HEAD` and grouped by user-visible impact (Breaking/Added/Changed/Fixed). Re-review before tagging if commits land after this prep.

## Release Process

### 5. Benchmarks

**Status:** **Not run (explicit maintainer decision).** Per maintainer direction, benchmarks were not run for v1.5.6; #1615 tracks optimizing the benchmark/release-branch workflow. No `run-summary.txt`/`status.txt` or benchmark captures were produced for `release/v1.5.6/` (avoids the v1.5.5 partial-run ambiguity). No README benchmark tables were refreshed because there is no new v1.5.6 benchmark evidence; prior v1.5.5 numbers remain as last recorded values. #1614 (v1.5.5 table refresh follow-up) remains the reference for the deferred inference/fine-tuning table refresh.

### 6. CI / local verification during prep

- `dotnet build Nivara.slnx -c Release -v minimal` - **passed** (0 warnings, 0 errors).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - **passed**.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - **passed** (66/66).
- Targeted tests for changed areas - **passed** (docs namespace; release prep is docs/metadata only).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - **not run locally during this prep pass** (long-running; run before PR merge/tag per RELEASING Step 7 / CI gate).

### 7. Missed steps / process friction

- No benchmark evidence for v1.5.6 by explicit decision (#1615). This is intentional; the risk is release-table staleness, not a partial-run artifact. Carry forward #1615/#1614 until benchmark workflow is optimized and tables are refreshed.
- Package validation baseline remains `1.5.5` (expected: validates against last published release).

## Local verification outcome

- [x] `dotnet build Nivara.slnx -c Release -v minimal`
- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [x] Targeted tests for changed areas (docs namespace; release prep is docs/metadata only)
- [ ] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - not run locally in this prep pass; required green before merge/tag (CI/local evidence to be recorded in PR).
- [ ] Benchmarks - intentionally not run for v1.5.6 (maintainer decision, #1615). No partial artefacts.
- [x] README benchmark tables not refreshed (no new v1.5.6 benchmark evidence; #1615/#1614 carry forward).
- [x] Changelog reviewed against `git log v1.5.5..HEAD` (no missed/stale user-visible entries identified; checkpoint-format break added).
- [x] Release review written to `release/v1.5.6/RELEASE-REVIEW.md` (not under `docs/`).

---
*Recorded during the v1.5.6 release prep on 2026-12-05.*

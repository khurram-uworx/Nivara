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

**Status:** **Pending explicit approval / not run during this prep pass.** User requested running all needed benchmarks; agent must obtain explicit approval before launching benchmarks (AGENTS.md / RELEASING.md). No benchmark captures or `run-summary.txt`/`status.txt` produced for `release/v1.5.7/` yet. v1.5.6 had no benchmark run; v1.5.5 had an incomplete run (no `status.txt`) — for v1.5.7, use the canonical runner (`release/run-benchmarks.cmd`) with per-leg recovery/compose as needed, and record evidence under `release/v1.5.7/`.

### 6. CI / local verification during prep

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - **pending**.
- `dotnet build Nivara.slnx -c Release -v minimal` - **pending**.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - **pending**.
- Targeted tests for changed areas - **pending** (release prep is docs/metadata + changelog; docs tests required).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - **not run** (long-running; requires explicit confirmation before launch).

### 7. Missed steps / process friction

- Benchmarks not yet run; blocked on explicit approval. This is the main carry-forward risk from v1.5.5/v1.5.6.
- Package validation baseline remains `1.5.5` (expected until post-release housekeeping per RELEASING Step 10b).
- Tracking issues for benchmark table refresh and docs refresh must be created/linked per RELEASING Steps 2/5.

## Local verification outcome

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] `dotnet build Nivara.slnx -c Release -v minimal`
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [ ] Targeted tests for changed areas (docs namespace; release prep is docs/metadata only)
- [ ] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - not run; requires confirmation
- [ ] Benchmarks - not run; requires explicit approval
- [ ] README benchmark tables refreshed (depends on benchmark evidence / compose policy)
- [x] Changelog reviewed against `git log v1.5.6..HEAD` (drafted from full log; re-review before tagging if commits land)
- [x] Release review written to `release/v1.5.7/RELEASE-REVIEW.md` (not under `docs/`)

---
*Recorded during the v1.5.7 release prep on 2026-12-12.*

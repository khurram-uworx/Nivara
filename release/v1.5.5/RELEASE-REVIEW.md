# v1.5.5 Release Retrospective

Observations and improvement ideas from the v1.5.5 release process.
Items below are recorded as retrospective lessons; unfiled suggestions are explicitly
closed as **no action** unless a future issue is created and linked here.

## What went well

- **Branch cut cleanly.** `release/v1.5.5` created from `main`.
- **Last-release review consulted before prep.** The v1.5.4 retrospective was read from
  git history (`docs/RELEASE1.5.4-REVIEW.md`, removed by 07582e39 when retrospectives moved
  to `release/vX.Y.Z/RELEASE-REVIEW.md`) and its carried issues were addressed where possible.
- **Version bump and changelog cut.** `VersionPrefix` moved to `1.5.5` in
  `Directory.Build.props`; both csproj `PackageReleaseNotes` updated; `CHANGELOG.md`
  `## [Unreleased]` replaced with `## [1.5.5] - 2026-12-02` after reviewing
  `git log v1.5.4..HEAD`.
- **Tracking issues created.** Docs refresh: #1613; benchmark README table refresh: #1614; benchmark burden follow-up: #1615.
- **Breaking API/docs drift caught during prep.** While reviewing docs for ADR-011/#1529,
  stale public claims for `QueryPlan`/`QueryPlanAnalyzer`/`QueryDiagnostics`/`ExecutionEngine`
  were found in README/AGENTS/ARCHITECTURE/STREAMING and corrected. The changelog breaking
  section was expanded to include the #1529 internalizations.

## Bugs / Tech Debt carried from v1.5.4

### 1. `docs/` coverage accounting is mechanical (carried from v1.5.0–v1.5.4)

**Status:** Partially addressed. Release retrospectives now live under
`release/vX.Y.Z/RELEASE-REVIEW.md` (not `docs/`), so the review document no longer moves
`DocsCoveragePins`. The general mechanical pin churn for other doc/citation changes remains
deferred.

### 2. Stable package depends on prerelease dependencies (carried)

**Status:** Addressed. `NU5104` prerelease-dependency suppression was removed (#1509) and the
dependency moved to `Parquet.Net` 6.1.0 release. Verify no new prerelease dependency warnings
appear in pack/publish.

### 3. Docs refresh step applied unevenly (carried)

**Status:** Addressed for this prep pass. README.md, GETTING-STARTED.md, ARCHITECTURE.md,
docs/AUTODIFF.md, EXAMPLES.md, samples/README.md, AGENTS.md, RELEASING.md, and docs/adr/ were
reviewed; stale query-planning/execution public-surface claims were corrected. Confirm final
per-file owner sign-off in the PR description.

### 4. Changelog completeness (carried)

**Status:** Addressed. `CHANGELOG.md` was drafted from `git log v1.5.4..HEAD` and grouped by
user-visible impact. Review again before tagging if commits land after this prep.

## Release Process

### 5. Benchmarks

**Status:** Partially run; manually terminated by maintainer (explicit approval given; AC power). `release/v1.5.5/run-summary.txt` is present; `release/v1.5.5/status.txt` is **missing** (incomplete run by runner contract).

Completed legs (per `run-summary.txt`): `core` PASS, `incident` PASS, `incident-1m-nivara` PASS, `incident-1m-polars` PASS, `inference-cpu` PASS, `inference-silk` PASS. `inference-blas` commands executed with `rc=0` but leg did not complete before termination; `pytorch-refs` and `finetuning` not run.

README table refresh: core perf and NivaraIncident tables refreshed from committed artefacts. **Inference and fine-tuning README tables intentionally not refreshed for v1.5.5** per explicit maintainer decision ("skip updating inference/fine-tuning tables for this release"); tracked for process improvement in #1615 and #1614.

Artefacts in `release/v1.5.5/`: `nivara-perf.json`, `core.txt`, `nivaraincident.txt`, `nivaraincident-1m-nivara.txt`, `nivaraincident-1m-polars.txt`, `nivarainference-cpu.txt`, `nivarainference-silk.txt`, `nivarainference-blas.txt` (partial), `run-summary.txt`, `filtered-suite.*`, `RELEASE-REVIEW.md`.

### 6. CI / local verification during prep

- `dotnet build Nivara.slnx -c Release -v minimal` — **passed** (0 warnings, 0 errors).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — **passed**.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` — **passed** (66/66).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) — **passed** (4766 passed, 0 failed, 0 skipped; 8.26 min). Evidence: `release/v1.5.5/filtered-suite.txt`, `release/v1.5.5/filtered-suite.trx`.

### 7. Missed steps / process friction

- Canonical benchmark run was manually terminated; run is incomplete (no `status.txt`). PyTorch refs and fine-tuning legs did not run; inference-blas leg incomplete in summary. Partial artefacts preserved and recorded.
- Inference/fine-tuning README table refresh skipped by explicit maintainer decision for v1.5.5; follow-up #1615 opened to define required vs optional benchmark legs / lighter release policy.
- `.opencode/command/do-release.md` was updated to point at `release/vX.Y.Z/RELEASE-REVIEW.md` instead of `docs/RELEASE*-REVIEW.md`.

## Local verification outcome

- [x] `dotnet build Nivara.slnx -c Release -v minimal`
- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [x] Targeted tests for changed areas (docs namespace; release prep is docs/metadata only)
- [x] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) — 4766/4766 passed; evidence in `release/v1.5.5/filtered-suite.*`
- [x] Benchmarks run with approval (AC power) but **manually terminated**; partial artefacts committed under `release/v1.5.5/` with `run-summary.txt` and no `status.txt` (incomplete). See #1614/#1615.
- [x] Core perf and NivaraIncident README tables refreshed from `release/v1.5.5/` artefacts; inference/fine-tuning table refresh explicitly skipped for this release (maintainer decision).
- [x] Changelog re-reviewed against `git log v1.5.4..HEAD` before tag (no new commits landed).

---
*Recorded during the v1.5.5 release prep on 2026-12-02.*

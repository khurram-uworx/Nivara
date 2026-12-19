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

**Status:** **Not run in this prep session (explicit human approval required).** Per RELEASING/AGENTS, benchmarks must be run only with explicit human approval, sequentially (never in parallel), in the background via the canonical runner, with smoke check first. No benchmark numbers were fabricated and no cross-session/cross-machine ratios were computed.

Planned path (when approved):
- Smoke check: `cmd /c release\run-benchmarks.cmd --help` (exit 2) — **passed**.
- Run affected/required legs sequentially via `cmd /c release\run-benchmarks.cmd 1.5.8 ...` (background, no timeout), capture under `release/v1.5.8/`.
- Default policy: `core` + `incident` required (fresh or explicit waiver); carry forward unaffected heavy legs from accepted baseline (`release/v1.5.7`, `PASS_COMPOSED`) via `release/compose-benchmarks.py` with manifest/provenance + waiver record.
- Tracking issue: #1981.

**v1.5.7 friction addressed:** partial/recovery runs no longer emit misleading `PASS`; they emit `PASS_PARTIAL` in `run-summary.txt` and leave `status.txt` absent.

### 6. CI / local verification during prep

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - **passed**.
- `dotnet build Nivara.slnx -c Release -v minimal` - **passed** (0 warnings, 0 errors).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - **passed** (67/67).
- `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` - **passed**.
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` - **passed**.
- Targeted tests for changed areas - **passed** (docs namespace; release-prep changes are docs/metadata/runner contract).
- Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - **not run locally** (long-running; ask before running). CI is the gate.

### 7. Missed steps / process friction

- **Benchmarks not executed in this session** because explicit human approval was not provided. Release cannot be finalized/tagged until required benchmark evidence is captured or an explicit waiver/carry-forward record is completed per RELEASING.
- **README benchmark tables not refreshed** (no new benchmark evidence in this session). v1.5.7 noted the same gap; #1981 tracks refresh.
- **Runner partial-run PASS issue fixed** (v1.5.7 §7): see §5 / runner contract.
- Package validation baseline is `1.5.7` (correct; bump to 1.5.8 only after v1.5.8 is published per RELEASING Step 10b).

## Local verification outcome

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [x] `dotnet build Nivara.slnx -c Release -v minimal`
- [x] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [x] `dotnet pack` (Nivara + Nivara.Extensions, `PackageVersion=0.0.0-ci`, against 1.5.7 baseline)
- [x] Targeted tests for changed areas (docs namespace; release prep is docs/metadata/runner contract)
- [ ] Full filtered suite (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`) - not run locally; CI is the gate
- [ ] Benchmarks run with explicit approval; evidence composed (`release/v1.5.8/status.txt` = `PASS` or `PASS_COMPOSED`, manifest present). Not run in this session; #1981 tracks.
- [ ] README/sample benchmark tables refreshed where safe from evidence (no cross-session ratios). Not run in this session; #1981 tracks.
- [x] Changelog reviewed against `git log v1.5.7..HEAD` (drafted from full log; re-review before tagging if commits land)
- [x] Release review written to `release/v1.5.8/RELEASE-REVIEW.md` (not under `docs/`)
- [x] Docs refresh tracking issue created: #1980
- [x] Benchmark refresh tracking issue created: #1981

---

*Recorded during the v1.5.8 release prep on 2026-12-19.*
# Plan: Lean CI — identify and assess slow default-suite tests

## Problem

The CI workflow (`.github/workflows/ci.yml`) runs the default NUnit suite on every push/PR to `main`:

```text
dotnet test --no-build --configuration Release --verbosity normal \
  --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu" \
  --logger "trx;LogFileName=ci.trx" --results-directory TestResults \
  --collect:"XPlat Code Coverage"
```

CI excludes `Performance`, `ReleaseReadiness`, and `Gpu`, but still includes `Integration` (27 attributes), `Stress` (1), `CliEndToEnd` (1), and all `Feature: ...` property-test tags. Some tests in the default suite may be slow enough to warrant recategorization or splitting, but we do not know which ones without measurement.

Goal: run the CI-equivalent suite locally, capture TRX, identify the top 10 slowest tests, and assess each for a more suitable category or other action to keep CI lean — without sacrificing correctness coverage.

## Scope / non-goals

- **In scope:** CI-equivalent default suite measurement; top-10 slow-test analysis; recategorization/split/optimization only where justified; docs/metadata updates required by any change.
- **Out of scope:** changing `ReleaseReadiness`, `Gpu`, or benchmark harness flows; inventing new CI-excluded categories without explicit human decision; weakening correctness coverage for speed.

## Proposed changes

1. **Baseline measurement (local, CI-equivalent)**
   - Restore/build in Release like CI.
   - Run the exact CI filter with TRX and log capture:
     - `--filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"`
     - `--logger "trx;LogFileName=ci-local.trx" --results-directory TestResults`
     - `> TestResults/ci-local.log 2>&1`
   - Capture `dotnet test` exit status (`$LASTEXITCODE`) immediately after the run.

2. **TRX analysis**
   - Parse `TestResults/**/ci-local.trx` for `UnitTestResult` `duration`, `outcome`, `testName`.
   - Produce top 10 slowest tests (and record total count/runtime for context).
   - Save analysis artifact in-session notes / PR comment as needed; no temp junk committed.

3. **Per-test assessment (top 10)**
   - For each test: file/fixture, current categories, duration, what it asserts, why slow, CI value, recommendation.
   - Decision criteria:
     - Timing/allocation/microbench or >2s by AGENTS.md rule -> candidate `Performance`, **but** only if semantics fit and correctness coverage is preserved (split if needed). Snippet gate is the documented exception.
     - Hardware/OpenCL/Silk dependent -> `Gpu`.
     - Docs/release gate -> `ReleaseReadiness` (removes from CI, not CD/release-readiness).
     - Meaningful correctness/integration coverage -> keep in CI by default; optimize/split rather than recategorize.
     - `Integration`/`Stress`/`CliEndToEnd` currently run in CI; moving them requires semantic fit, not just slowness.

4. **Implement justified changes**
   - Apply only changes supported by evidence and category semantics.
   - If a test is moved out of CI, ensure equivalent correctness coverage remains in CI or document where it runs.
   - Update `tests/README.md` if category behavior/description changes.
   - Check `SlowTestCategorisationTests` and timing-guard rules when touching timing/allocation tests.

5. **Review & wrap-up (per user request)**
   - Review branch changes; revise `DocsCoveragePins` if required (docs/citation/count changes).
   - Run required verification; fix issues.
   - Push and create PR (user gave explicit go-ahead).
   - Test branch changes / PR test plan; fix identified issues.
   - Update PR description marking things dandy; add concluding PR comment describing what was tested and how.

## Verification steps

- [ ] `git status` clean before commits; branch is `khurram/lean-ci`.
- [ ] G1 grounding completed; decisions/red flags escalated.
- [ ] CI-equivalent baseline run completed in Release with TRX/log captured (after explicit confirmation).
- [ ] Top 10 slow tests extracted from TRX with durations/outcomes.
- [ ] Each top-10 test assessed with rationale and recommendation.
- [ ] Any recategorization/split/optimization covered by targeted tests.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- [ ] If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` passes and `DocsCoveragePins` revised if required.
- [ ] `SlowTestCategorisationTests` considered/run if measurement-related tests changed.
- [ ] PR created, test plan executed, issues fixed, PR description/comment updated.

## Planned commits

1. `docs: plan lean CI slow-test assessment in TODO.md`
2. `test: <targeted recategorization/split/fix>` (one commit per logical change; may be zero or several depending on findings)
3. `docs: update test/category docs for lean CI changes` (if needed)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Blast radius

- **Workflows**: read-only for this task unless a new excluded category is intentionally introduced (would require human decision; currently not planned). Primary file: `.github/workflows/ci.yml`.
- **Tests**: potentially affected files are whichever top-10 slow tests are recategorized/split/optimized. May touch `tests/Nivara.Tests/**/*.cs`, especially tests currently in default CI suite.
- **Docs**: `tests/README.md` if category guidance changes; `docs/TODO.md` temporary; `DocsCoveragePins` / docs tests only if docs/citations/counts change.
- **Risk**: moving a test out of CI can hide regressions. Every recategorization must preserve correctness coverage or have an explicit, reviewed rationale. Splitting is preferred over blind recategorization.

## Decision / red-flag log

- [x] **D1 - Full CI suite run confirmation**: Confirmed. Local CI-equivalent run executed; aborted at 37m with native OpenCL crash stack and 6 env fixture failures in `QwenInstructParityTests`. Not a clean baseline.
- [x] **D2 - Recategorization vs split vs keep**: User confirmed weight/fixture-heavy tests that skip on GitHub CI can live as-is ("Github CI doesnt run weight tests so they can live as is they dont hurt us"). No recategorization for CI-skipped weight tests.
- [ ] **D3 - New CI-excluded category**: Not needed based on current evidence. Avoid unless clear semantic fit and human decision.

## Temporary local setup (MUST restore before concluding)

To simulate GitHub CI (no large model weights present), temporarily move `samples/data` so only tracked files remain. **User offered to do this manually.**

- **Planned moved location**: `samples/data._moved_lean_ci` (sibling of `samples/data`)
- **Move + restore tracked-only skeleton (PowerShell, repo root)**:
  ```powershell
  Move-Item samples/data samples/data._moved_lean_ci
  git restore --source=HEAD -- samples/data
  git status --short -- samples/data   # should be clean
  ```
- **Restore command (run before G2/delete TODO/push final)**:
  ```powershell
  Remove-Item -Recurse -Force samples/data   # removes tracked-only restored skeleton
  Move-Item samples/data._moved_lean_ci samples/data
  git status --short -- samples/data   # should be clean
  ```
- **Why**: GitHub CI does not have ignored model weights; local weights make weight-gated tests run/skip differently. Moving them gives CI-like local behavior.

## GitHub issues log

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory.

- (none yet)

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

## Findings (canonical)

- **GitHub CI (PR #1577, run 46621680388, success)**: 4749 total, 4700 executed, 4700 passed, 0 failed, 49 not executed. Top slowest default-suite test: 1.61s (`DocSnippetCompilerTests.Compile_BlockWithItsOwnUsingDirective_CompilesInsteadOfReportingCS1529`). No test exceeded ~1.7s.
- **Local CI-equivalent run** (Release, Windows, weights present initially): 37.06 min, aborted at end by native OpenCL crash stack; 2125 executed, 2119 passed, 6 failed (all `QwenInstructParityTests`, env/fixture mismatch on this machine). Top 3 were weight-gated tests (DistilBERT precision 18:16/14:44, Qwen safetensors mmap 1:24) that `Assert.Ignore` when weights absent and do **not** run on GitHub CI.
- **Conclusion**: No CI-lean recategorization/split/optimization changes warranted. Default CI suite is healthy. Weight-gated tests can live as-is (do not hurt GitHub CI).

## Top 10 (GitHub CI canonical)

| # | Duration | Class | Test | Assessment |
|---:|---:|---|---|---|
| 1 | 1.61s | `Docs.DocSnippetCompilerTests` | `Compile_BlockWithItsOwnUsingDirective_CompilesInsteadOfReportingCS1529` | Keep. Compiler unit test; under 2s. |
| 2 | 1.03s | `Samples.RagIndexCacheTests` | `Load_WhenLockHeld_ThrowsWithoutHanging` | Keep. Lock-wait by design. |
| 3 | 1.01s | `Inference.InferenceCliArgumentTests` | `QwenAcceptedModes_ReachTheModelFileLookup` | Keep. |
| 4 | 1.01s | `Samples.MultiViewIndexCacheTests` | `IsValid_WhenLockIsHeld_ReturnsFalseInsteadOfBlocking` | Keep. Lock-wait by design. |
| 5 | 1.01s | `Samples.RagIndexCacheTests` | `TrySave_WhenLockHeld_ReturnsFalseWithoutHanging` | Keep. Lock-wait by design. |
| 6 | 1.01s | `Samples.RagIndexCacheTests` | `IsValid_WhenLockHeld_ReturnsFalseWithoutHanging` | Keep. Lock-wait by design. |
| 7 | 1.01s | `Samples.MultiViewIndexCacheTests` | `TrySave_WhenLockIsHeld_ReturnsFalse` | Keep. Lock-wait by design. |
| 8 | 0.82s | `Incident.IncidentSurfaceTests` | `IncidentSurface_AllExercisesSucceed` | Keep. |
| 9 | 0.78s | `Inference.InferenceCliArgumentTests` | `UnknownMode_RejectedOnEveryModel` | Keep. |
| 10 | 0.69s | `SlowTestCategorisationTests` | `TheRepository_HasNoUncategorisedMeasurement` | Keep. |

## Verification steps

- [x] `git status` clean before commits; branch is `khurram/lean-ci`.
- [x] G1 grounding completed; decisions/red flags escalated and resolved.
- [x] CI-equivalent baseline run completed in Release with TRX/log captured (local noisy; canonical GitHub CI used as source of truth).
- [x] Top 10 slow tests extracted from TRX with durations/outcomes.
- [x] Each top-10 test assessed with rationale and recommendation.
- [x] No recategorization/split/optimization changes warranted; no targeted code/test changes required.
- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` not required for code (no code changes); docs-only changes.
- [x] DocsCoveragePins revision not required (no docs/citation/count changes; `docs/TODO.md` is excluded from doc scan).
- [x] GitHub CI green on PR #1577 (run 46621680388).
- [ ] G2 review complete, `docs/TODO.md` removed, PR updated/finalized.

## Planned commits

1. `docs: plan lean CI slow-test assessment in TODO.md` (done)
2. `docs: record CI-like local weight-move plan in TODO` (done)
3. `docs: record CI slow-test findings in TODO` (this update)
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## Blast radius

- **Workflows**: read-only; no workflow changes.
- **Tests**: no test changes.
- **Docs**: `docs/TODO.md` temporary plan file only.
- **Risk**: none from code changes (no code changes). Conclusion is evidence-based from canonical CI TRX.

## Decision / red-flag log

- [x] **D1 - Full CI suite run confirmation**: Confirmed. Local CI-equivalent run executed; aborted at 37m with native OpenCL crash stack and 6 env fixture failures in `QwenInstructParityTests`. Not a clean baseline.
- [x] **D2 - Recategorization vs split vs keep**: User confirmed weight/fixture-heavy tests that skip on GitHub CI can live as-is. Canonical CI shows no >2s tests; no recategorization warranted.
- [x] **D3 - New CI-excluded category**: Not needed.

## Temporary local setup (MUST restore before concluding)

- [x] `samples/data` temporarily moved for CI-like local runs and restored by user before wrap-up.

## GitHub issues log

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory.

- (none)

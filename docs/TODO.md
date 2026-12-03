# TODO: Issue #1624 - NivaraChat eval E2 learned weights export and --rag-eval scoring hook

## Problem

Issue #1624 (milestone 1.5.6) tracks Wave E2 from `docs/plan/NIVARACHAT-EVALS.md`:
make learned fusion weights exportable and scoreable in `--rag-eval` without
retraining, on the same path as fixed fusion.

Commit `e3b7fc4c` (`Export learned retrieval weights and load them in rag-eval`)
already implemented most scope: versioned `LearnedWeightsExport`, `--rag-learn`
export, `--rag-eval --weights-file`, learned configs in candidate union, and
round-trip tests. This plan closes remaining acceptance gaps and verifies the
issue end-to-end.

## Acceptance criteria (issue)

- [ ] `--rag-learn` exports a versioned weights JSON artifact.
- [ ] Exported weights round-trip reproduces in-process scoring.
- [ ] `--rag-eval --weights-file ...` scores learned config alongside fixed baselines.
- [ ] Learned config participates in candidate union/unlabelled-hit accounting.
- [ ] Fixed-weight eval path has a golden/compatibility test showing no regression.

## Current evidence

- `samples/NivaraChat/Helpers/LearnedWeightsExport.cs` - schema v1 export/load/validate/fingerprint.
- `samples/NivaraChat/Modes/RagLearnMode.cs` - writes `learned-weights.json`, includes seed/fold(null)/fingerprint/model kind/params/hyperparams/training summary.
- `samples/NivaraChat/Modes/RagEvalMode.cs` - `--weights-file` loads learned global/gated, adds configs, scores over full corpus; candidate union built from all configs' retrieved hits; `--fold` explicitly reports unsupported/no filter (no silent fold invention).
- `tests/Nivara.Tests/Samples/LearnedWeightsExportTests.cs` - global+gated round-trip within 1e-6f.
- Existing RagEval tests: `RagEvalMetricsTests`, `RagEvalLabelsTests`, `RagEvalJudgeTests`.

## Gaps to close

1. **Golden/compatibility test for fixed-weight eval path** - no test pins fixed-weight
   eval numbers against current implementation for same inputs. Add deterministic
   golden test covering fixed config metric computation path used by `RagEvalMode`.
2. **Unlabelled-hit accounting clarity** - candidate union already includes learned
   configs; add/confirm explicit coverage that learned-only retrieved hits are not
   silently treated as irrelevant/unaccounted. Keep behavior additive.
3. **Verification/documentation hygiene** - run issue verification commands, confirm
   no docs touched (Docs namespace tests not required unless docs change), confirm
   DocsCoveragePins unaffected.

## Proposed changes

### A. Testable eval seam (minimal, behavior-preserving)

- Extract a small internal/static helper in `RagEvalMode` for per-config metric
  computation over retrieved ids + grades (the same logic currently inline around
  metric calculation). Keep public behavior and numbers identical.
- If needed, expose a helper for candidate-union construction inputs/outputs for test
  coverage; avoid broad refactor.

Files:
- `samples/NivaraChat/Modes/RagEvalMode.cs`
- `tests/Nivara.Tests/Samples/RagEvalMetricsTests.cs` or new `tests/Nivara.Tests/Samples/RagEvalModeTests.cs`

### B. Golden/compatibility tests

- Add golden test that constructs deterministic fixed-weight retrieval results and
  grades, computes metrics through the same eval path/helper, and asserts exact
  expected numbers (precision/recall/MRR/nDCG, and aggregate where relevant).
- Add test that a learned config's retrieved hit participates in candidate union /
  accounting (not silently ignored). Prefer deterministic unit-level fixture.

Files:
- `tests/Nivara.Tests/Samples/RagEvalModeTests.cs` (preferred) or existing RagEval tests

### C. Optional follow-up only if needed

- If "unlabelled-hit accounting" requires explicit reporting, add per-config
  retrieved-but-unlabelled count to report/console without changing fixed metric
  values. Treat as additive; confirm against issue intent before broadening.

## Blast radius

- `samples/NivaraChat/Modes/RagEvalMode.cs` - eval mode only; used by `--rag-eval`.
  Risk: accidental metric/report regression. Mitigated by golden test.
- `samples/NivaraChat/Helpers/LearnedWeightsExport.cs`, `RagLearnMode.cs` - expected
  no behavior change; only touched if a clear gap is found.
- Tests: `tests/Nivara.Tests/Samples/*RagEval*`, `LearnedWeightsExportTests.cs`,
  `RetrievalTrainerTests.cs` as targeted filter coverage.
- No `src/` changes. No docs changes expected. No DocsCoveragePins change expected.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RetrievalTrainerTests|FullyQualifiedName~RagEval|FullyQualifiedName~RagLearn"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs namespace tests only if docs touched (not expected).
- PR test plan: run issue verification commands; confirm learned weights load/score path
  covered by tests; confirm fixed-path golden test passes.

## Planned commits

1. `docs: plan issue 1624 rag-eval E2 gaps in TODO.md`
2. `test: add golden coverage for rag-eval fixed and learned accounting paths` (or split if needed)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1624 — NivaraChat eval E2: learned weights export and --rag-eval scoring hook (this plan)

Reminder: as each task executes, if deferred work or a concern is found outside
this plan, create a GitHub issue immediately via
`gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not
wait until the end of the plan.

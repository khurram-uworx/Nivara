# Issue 2010 follow-up: cover remaining CI-safe composition gaps

## GitHub issues log

- [ ] (none yet — record any deferred work/follow-up discovered during execution here immediately)

## Problem

PR #2015 addressed the main #2010 acceptance criteria, but two small composition gaps remain:

- Saturation per-service row-index grouping is built inline in `AnalyzeSaturationOrderingSilk` (mixed with materialization) and is not directly testable as a pure seam.
- The multistat empty-result frame shape is returned inline in `AnalyzeGroupedAggregationMultiStatSilk` before the kernel call; no CI-safe test pins that composition shape.

## Proposed changes

- Extract `internal static Dictionary<string, List<int>> GroupRowIndicesByService(string[] serviceNames)` in `Analysis.cs` and use it from `AnalyzeSaturationOrderingSilk` (behavior-preserving).
- Extract `internal static NivaraFrame CreateEmptyGroupedAggregationMultiStatResult()` (or equivalent) and use it from `AnalyzeGroupedAggregationMultiStatSilk`.
- Add CI-safe deterministic tests for both seams/cases in `Incident/AnalysisTests.cs`.

No `Nivara.Silk` API changes, no CPU fallback, no public method signature/name changes.

## Blast radius

- `samples/Nivara.Samples/Incident/Analysis.cs` (small internal seam extraction; public method behavior unchanged)
- `tests/Nivara.Tests/Incident/AnalysisTests.cs` (new deterministic tests)
- No docs/citations/ADR changes expected; DocsCoveragePins unaffected.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Ask before running tests; then `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~AnalysisTests.Compose|FullyQualifiedName~AnalysisTests.CreateEmptyGroupedAggregationMultiStatResult|FullyQualifiedName~AnalysisTests.GroupRowIndicesByService"`

## Planned commits

1. `docs: plan issue 2010 follow-up composition gaps`
2. `test: cover saturation grouping and multistat empty composition seams`
3. `docs: remove TODO.md — plan executed`

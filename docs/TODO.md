# Issue 2010: CI-safe composition seam/tests for GPU-only Silk analysis methods

## GitHub issues log

- [ ] (none yet — record any deferred work/follow-up discovered during execution here immediately)

## Problem

Follow-up from PR 2009 (issue 1864 closure pass). The three sample-owned Silk analysis methods in
`samples/Nivara.Samples/Incident/Analysis.cs` are GPU-only by design (no CPU fallback, no same-name CPU API in
`Nivara.Silk`):

- `Analysis.AnalyzeDegradationOrderingSilk(string datasetPath, IncidentScenario scenario, int minPeriods = 0)` (L65-119)
- `Analysis.AnalyzeSaturationOrderingSilk(string datasetPath, IncidentScenario scenario, int minPeriods = 0)` (L241-329)
- `Analysis.AnalyzeGroupedAggregationMultiStatSilk(string datasetPath, IncidentScenario scenario)` (L525-609)

Value-level parity assertions for these live only in `tests/Nivara.Tests/Incident/GpuIncidentTests.cs`
(`[Category("Gpu")]`), so CI/default filtered runs do not execute them. `tests/Nivara.Tests/Incident/IncidentSurfaceTests.cs`
keeps CI-safe registration but skips the three GPU-only methods.

## Grounding / evidence (code-memory MCP + source)

- code-memory `sql_query` + `find_related_code`: each `*Silk` method calls exactly one Silk kernel
  (`SilkAnalytics.RollingMean` / `RollingMax` / `GroupedMultiStatReduce` in `src/Nivara.Extensions/Silk/SilkAnalytics.cs`)
  and otherwise does pure composition (row shaping, per-service grouping, aggregate projection, frame creation).
- code-memory call edges: only `GpuIncidentTests` calls the three methods (`DegradationOrderingSilk_MatchesCpuReference`,
  `SaturationOrderingSilk_MatchesCpuAggregates`, `GroupedAggregationMultiStatSilk_MatchesCpuGroupedTotals`).
- `IncidentSurfaceTests.Skipped()` explicitly skips the three public methods (OpenCL GPU required); skips are "resolved"
  by the surface gate but not executed.
- `tests/Nivara.Tests/Nivara.Tests.csproj` references `samples/Nivara.Samples`; `Nivara.Samples.csproj` already grants
  `InternalsVisibleTo("Nivara.Tests")` — an `internal static` seam is testable without widening public API.
- No CPU fallback / same-name CPU API exists or should be added in `Nivara.Silk` (constraint).

## Blast radius

- **Code changed (planned):** `samples/Nivara.Samples/Incident/Analysis.cs` only (extract internal composition seam(s);
  public `*Silk` methods keep name/signature/runtime selection/fail-loud/kernel call).
- **Tests added (planned):** `tests/Nivara.Tests/Incident/AnalysisTests.cs` (or a small sibling test file) — new CI-safe,
  non-GPU tests calling the internal seam with deterministic inputs. No changes to `GpuIncidentTests.cs`.
- **Not changed:** `src/Nivara.Silk/*` (no API/fallback changes), `IncidentSurfaceTests` skip list (public methods remain
  GPU-only), public method names/signatures, GPU parity tests.
- **Downstream impact:** sample-only seam; no `src/` public API changes, no package/API-compat surface impact. Risk is
  behavior drift inside the three `*Silk` methods during refactor — mitigated by keeping runtime+kernel call in place and by
  existing GPU parity tests remaining (acceptance criterion 3) plus targeted/unit verification.

## Proposed changes (minimal seam)

Factor post-kernel composition into `internal static` methods (sample, testable via existing InternalsVisibleTo). Public
methods retain: IO/load/filter/sort/collect, row materialization, `new SilkRuntime()` (fail-loud), real `SilkAnalytics.*`
kernel call, then delegate to composition.

1. **Degradation seam** (`ComposeDegradationOrderingResult`)
   - Inputs: per-row `string[] services, string[] endpoints, long[] timestamps, int[] statusCodes, float[] means, bool[] valid`.
   - Output: `NivaraFrame` (same columns/order as today).
   - Contains current post-kernel logic: build nullable `ErrorRate`/`PrevErrorRate` from `valid` mask with shifted-prev state;
     build frame. `minPeriods` defaulting (`<=0 ? 60 : 60/minPeriods`) remains at the public kernel-call site.

2. **Saturation seam** (`ComposeSaturationOrderingResult` or equivalent small helpers)
   - Covers deterministic composition: per-service row-index grouping, per-service peak mapping from rolling-max results
     (preserving `effectiveMinPeriods = minPeriods <= 0 ? 1 : minPeriods` rule and `valid ? Round(max) : queueOut` fallback),
     and typed-LINQ aggregate projection (`Count/Max/Quantile/StdDev` etc.).
   - GPU boundary stays in public method: public method creates `SilkRuntime()` and supplies the real kernel invocation
     (delegate/func taking per-service values -> `(float[] Maxes, bool[] Valid)` / equivalent) so runtime selection/fail-loud
     is unchanged. The internal seam accepts the delegate so CI-safe tests can pass a deterministic fake (not a CPU fallback
     API in `Nivara.Silk`; seam is sample-internal).

3. **MultiStat seam** (`ComposeGroupedAggregationMultiStatResult` or equivalent)
   - Inputs: service-name/id mapping + kernel result arrays (`counts, errors, sums, sumsq, mins, maxs`).
   - Output: `NivaraFrame` with rows ordered by service name and reordered stat columns (current L579-608 logic).
   - Public method keeps load/extract/encoding/empty-case + runtime + `GroupedMultiStatReduce` call.

Keep public method names/signatures/behavior unchanged. No changes under `src/Nivara.Silk/`.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before committing/pushing).
- Ask before running tests. Then targeted CI-safe tests:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Incident"`
- Confirm new composition tests run without `[Category("Gpu")]` (CI-safe) and pass deterministically.
- Confirm existing GPU parity tests remain unchanged (code review / diff) — they still compile; not executed without GPU.
- Review `IncidentSurfaceTests` skip list remains correct (public `*Silk` methods still GPU-only).
- Review branch changes and revise `DocsCoveragePins` if required (no docs changes expected; confirm).
- Run full filtered suite only if asked/appropriate (with `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`).

## Planned commits

1. `docs: plan issue 2010 Silk composition seam in TODO.md`
2. `test: add CI-safe composition seams for incident Silk analyses` (or split code+test if clearer) — implement seam + deterministic tests; keep public methods behavior-preserving.
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## Notes / reminders

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately
  (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above.
- Do not push. Do not run `dotnet test` without explicit human confirmation.
- One logical change per commit; stage selectively; never commit unrelated dirty files on this branch.

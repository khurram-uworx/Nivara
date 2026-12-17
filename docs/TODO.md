# Issue 1932 follow-up — tighten SpaceOps schema rules

## GitHub issues log

- (none yet) — create an issue immediately if deferred work/concern is found outside this plan; record it here.

## Problem

Post-PR follow-up on #1932 (PR #1957): tighten schema constraints to match runtime rules more exactly, and make the `k` constraint rule explicit (no hidden default-value coupling).

## Proposed changes

1. **Tighter `minItems` lower bounds (exact-safe)**
   - `labels` minItems 2 (runtime: "At least two labels are required").
   - `membersFlat`/`aFlat`/`bFlat`/`vectorsFlat` minItems 2 (runtime: needs at least two rows; dimension >=1 => flat length >=2).
   - `baseLogitsFlat`/`variantLogitsFlat` minItems 2 (rowCount>=1 and width>=2 => >=2).
   - Keep `query`/`candidate`/`referenceLabelIndices`/`referencesFlat`/option arrays at minItems 1 (runtime allows 1 reference / 1 option; over-tightening would drift).

2. **Make `k` rule explicit**
   - Replace default-value heuristic with explicit per-tool schema options: membership uses `kMinimum: 0`; knn-outlier uses `kMinimum: 1`.
   - Keep one shared transform implementation with an explicit `kMinimum` parameter.

3. **Skip broad "shared MEAI-schema helper for sample tools" refactor**
   - Only two sample files use AIFunctionFactory today; a generic helper would be speculative. The explicit per-tool options + named method is the minimal clear fix.

## Blast radius

- `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` only.
- `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` (schema assertions).
- No docs/citations/public API changes.

## Verification

- Ask before running tests.
- `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore`
- `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests"` 
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan SpaceOps schema follow-up in TODO.md`
2. `Tighten SpaceOps schema minItems and make k rule explicit`
3. `docs: remove TODO.md — plan executed`

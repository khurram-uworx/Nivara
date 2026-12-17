# Issue 1932 — SpaceOps MEAI tool schema tightening

## GitHub issues log

- (none yet) — create an issue immediately if deferred work/concern is found outside this plan; record it here.

## Problem

Issue #1932 (PR #1929 / #1902 follow-up): `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` exposes 6 SpaceOps operations as MEAI `AIFunction` tools via `AIFunctionFactory.Create`. The generated JSON schema only advertises CLR types:

- `distance` is a plain `string` (default `"cosine"`); the parser accepts canonical `cosine|dotProduct|squaredEuclidean` (case-insensitive/trimmed) plus aliases `dot|dot_product|squared_euclidean`, but the schema does not advertise allowed values.
- Flat matrix/vector inputs are `float[]`/`double[]` with row-width/shape/bounds constraints expressed only in prose `[Description]` (and enforced at invocation).
- Result: agents can invent invalid values/shapes and only discover errors at invocation.

Goal: make schemas more precise without changing behavior. Invalid inputs must still produce clear `ArgumentException` / `ArgumentOutOfRangeException` (never partial results). Keep flat arrays (no spans), keep result shapes/semantics.

## Grounding (G1) / decisions

- MEAI pinned to `Microsoft.Extensions.AI.Abstractions` 11.1.0 (`Directory.Packages.props`). Verified installed API (`net10.0` lib): `AIFunctionFactoryOptions.JsonSchemaCreateOptions` (`AIJsonSchemaCreateOptions`) supports `TransformSchemaNode` (`Func<AIJsonSchemaCreateContext, JsonNode, JsonNode>`) and `AIJsonSchemaCreateContext` exposes `ParameterAttributeProvider`/`Path`/`PropertyInfo`/`GetCustomAttribute<T>()`. Schema constraints (`enum`, `minimum`, `exclusiveMinimum/Maximum`, `minItems`) can be injected cleanly.
- Decision (backward compat, per issue): advertise **canonical** distance enum values in schema (`cosine`, `dotProduct`, `squaredEuclidean`) but keep `ParseDistance` accepting existing aliases at invocation (`dot`, `dotproduct`, `dot_product`, `squared_euclidean`). Runtime remains lenient; schema is clear. Pin with an invocation test.
- Constraint values must mirror existing runtime validation (no schema/runtime drift):
  - `dimensions >= 1` (SplitVectors / SpaceOps); `membership.k >= 0` (0 = auto); `outlier.k >= 1`; `quantile` in [0,1]; `permutations >= 19`; `bandwidth > 0` (exclusiveMinimum 0); `alpha` in (0,1) exclusive; `maxRowsPerPopulation >= 1`; `maxCombinedRows >= 2`; `rowCount >= 1`; `atol >= 0`; non-empty arrays (`minItems: 1`) where already required.
- No public package API changes; no new overloads/jagged-array signatures (document flattening contract). Samples layer only.

## Blast radius

- `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` — add schema options + descriptions (behavior unchanged; ParseDistance unchanged except maybe not needed).
- `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` — extend schema assertions + add alias-compat invocation case; existing tests remain.
- `docs/DECISION-MODELS.md` — small text update to agent-tools sentence (doc-scanned; no fenced csharp/citation changes).
- `samples/NivaraVdm/README.md` — small text update (outside doc scan scope) to match contract.
- No `src/` public API, no package surface, no other samples/tools.

## Proposed changes

1. **`SpaceOpsAIFunctions.cs`**
   - Add private static `AIFunctionFactoryOptions` (shared) with `JsonSchemaCreateOptions.TransformSchemaNode` that:
     - matches `distance` parameter (`ParameterInfo.Name == "distance"`) => set `enum` to canonical values.
     - matches known numeric/array parameters by name => add `minimum`/`exclusiveMinimum`/`maximum`/`exclusiveMaximum`/`minItems` matching runtime rules above.
   - Pass options to all 6 `Create*Tool()` `AIFunctionFactory.Create` calls.
   - Tighten `[Description]` text on parameters to state flat row-major layout, width/dimension coupling, and bounds/default semantics (keep "not a posterior"/"p-value is not P(shifted)" in tool descriptions unchanged).
   - Keep `ParseDistance` aliases accepted; keep validation/errors unchanged.

2. **Tests**
   - Assert `distance` schema contains canonical `enum` values.
   - Assert selected constraints (`minItems`/`minimum`/`exclusiveMinimum`/`maximum`/bounds) on representative params across tools.
   - Add invocation proving aliases still accepted (`dot`, `dot_product`, `squared_euclidean`) while canonical values work.
   - Keep all existing parity + invalid-input tests passing (all 6 tools).

3. **Docs**
   - `docs/DECISION-MODELS.md`: mention canonical distance enum advertised + aliases accepted at invocation; restate flat-array shape/bounds contract.
   - `samples/NivaraVdm/README.md`: same alignment.

## Verification

- Ask before running tests (AGENTS.md).
- `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests"`
- If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan SpaceOps MEAI schema tightening in TODO.md` (this file)
2. `Tighten SpaceOps MEAI tool schemas and shape contracts` (code + tests + docs)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## Notes / reminders

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above. Do not rely on memory.
- Do not push.

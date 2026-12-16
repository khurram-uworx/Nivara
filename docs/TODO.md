# Plan: SpaceOps MEAI agent-tool surface (#1902)

## Problem

`Nivara.AI.SpaceOps` exposes geometric vector-space operations, but agents using
Microsoft.Extensions.AI have no discoverable/invocable `AIFunction` wrappers. Issue #1902
asks for a small agent-tool surface over `NearestReference`, `MembershipByKnnDistance`,
`PopulationShiftRbfMmd`, and `CompareChoiceLogits`, with JSON-friendly inputs, explicit
non-posterior semantics, clear input errors, tests, and a sample registration/call.

`SpaceOps` and its result records already exist on `main` (PR #1901 merged). The wrappers
are presentation glue, so this plan starts in the sample layer to avoid expanding the
public package API.

## Proposed changes

### 1. Sample-layer tool wrappers

Create `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` (namespace `Nivara.Samples`):

- `CreateNearestReferenceTool()`
- `CreateMembershipTool()`
- `CreatePopulationShiftTool()`
- `CreateCompareChoiceLogitsTool()`
- `CreateAll()` returning `IReadOnlyList<AIFunction>`

Each tool is built with `AIFunctionFactory.Create`, stable camelCase names
(`spaceNearestReference`, `spaceMembershipByKnnDistance`,
`spacePopulationShiftRbfMmd`, `spaceCompareChoiceLogits`), and descriptions that repeat:

- nearest reference / membership / counterfactual comparison: **not a posterior**
- population shift: **p-value is not P(shifted)** and **not a posterior**

Reuse the existing `Nivara.AI` result records for output; they serialize cleanly and
carry `Semantics` / `Test` caveat strings.

### 2. JSON-friendly flat-array inputs

| Tool | Inputs |
|---|---|
| `spaceNearestReference` | `float[] query`, `int[] referenceLabelIndices`, `float[] referencesFlat`, `string[] labels`, optional `string distance` (`cosine` / `dotProduct` / `squaredEuclidean`) |
| `spaceMembershipByKnnDistance` | `float[] candidate`, `float[] membersFlat`, optional `int k = 0`, `double quantile = 0.95` |
| `spacePopulationShiftRbfMmd` | `float[] aFlat`, `float[] bFlat`, `int dimensions`, optional `bandwidth`, `permutations`, `seed`, `alpha`, row limits |
| `spaceCompareChoiceLogits` | `string[] baseOptions`, `double[] baseLogitsFlat`, `string[] variantOptions`, `double[] variantLogitsFlat`, `int rowCount`, optional `double atol = 1e-6` |

The wrappers validate before calling `SpaceOps`:

- Flat arrays divide cleanly by the derived/supplied dimension.
- Row counts match label/index/option counts.
- Unknown distance strings are rejected clearly.
- Empty vectors, dimension mismatches, invalid quantiles/alphas/permutations, and
  non-finite values surface `ArgumentException` / `ArgumentOutOfRangeException`
  rather than partial results.

### 3. Sample registration and call

In `samples/NivaraVdm/Program.cs`:

- Add an explicit `--space-ops-tools` mode; leave the existing `--space-ops` output unchanged.
- Build the tools via `SpaceOpsAIFunctions.CreateAll()`.
- Print tool names/schemas for discoverability and invoke at least one tool through MEAI
  using JSON-shaped arguments over the existing seed embeddings.
- Document the flag and registration/call snippet in `samples/NivaraVdm/README.md`.

Update `docs/DECISION-MODELS.md` Space operations section with a short note about the
sample-level MEAI wrappers, flat-array contracts, and caveats. Avoid a new gated
`csharp` block unless required; if added, update `DocumentationSnippetTests` counts.

### 4. Tests

Add `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` covering:

- **Schema shape:** tool names, required properties, parameter types/descriptions,
  optional parameters, and descriptions containing the required caveat phrases.
- **Invocation:** all four tools invoked through `AIFunction.InvokeAsync`, including
  JSON-shaped argument values.
- **Parity:** outputs match direct `SpaceOps` calls (labels, distances, p-values,
  deterministic seeded shift, counterfactual rows including implicit `none`).
- **Invalid inputs:** malformed flat arrays, dimension mismatch, bad distance string,
  invalid row counts/options, and insufficient labels/rows produce clear errors.

## Blast radius

- New sample helper: `samples/Nivara.Samples/SpaceOpsAIFunctions.cs`.
- Sample entry point and docs: `samples/NivaraVdm/Program.cs`, `samples/NivaraVdm/README.md`.
- Documentation prose: `docs/DECISION-MODELS.md` (may change snippet/citation pins if a
  gated code block or symbol citation is added).
- New tests: `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs`.
- No public package API changes expected; no `PublicAPI.Unshipped.txt` changes.
- Downstream callers: none beyond the sample and tests.

## Verification

- Targeted tests:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOpsAIFunctions"`
  plus `VdmSampleTests` if sample argument handling is touched.
- If docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- `dotnet format Nivara.slnx whitespace` then `--verify-no-changes --no-restore`.
- Review `DocsCoveragePins` after docs changes and revise only if the counts require it.
- Do not run the full suite without asking.

## Planned commits

1. `docs: plan SpaceOps MEAI tool surface in TODO.md`
2. `feat: add SpaceOps MEAI AIFunction wrappers`
3. `test: cover SpaceOps AIFunction schema, invocation, and errors`
4. `feat: demonstrate SpaceOps tools in NivaraVdm`
5. `docs: document SpaceOps MEAI tool surface`
6. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] None yet. Create an issue immediately if deferred work or a concern is found during execution.

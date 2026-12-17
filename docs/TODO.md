# Plan: SpaceOps MEAI tools for KnnOutlierScores / LeaveOneOutCentroidDistances (#1930)

## GitHub issues log

- [ ] #1930 — wrap remaining `SpaceOps` primitives (`KnnOutlierScores`, `LeaveOneOutCentroidDistances`) as MEAI `AIFunction` tools (this plan). No deferred issues identified at planning time; add entries here immediately if any arise during execution.

## Problem

PR #1929 (#1902) added the sample-layer MEAI tool surface in `samples/Nivara.Samples/SpaceOpsAIFunctions.cs`, wrapping 4/6 public `SpaceOps` primitives. Two remain without an agent-tool wrapper:

- `SpaceOps.KnnOutlierScores(IReadOnlyList<ReadOnlyMemory<float>> vectors, int k = 5, CancellationToken cancellationToken = default)` (`src/Nivara.Extensions/AI/SpaceOps.Knn.cs::KnnOutlierScores(IReadOnlyList<ReadOnlyMemory<float>>, int, CancellationToken)`) — per-row squared Euclidean distance to k-th nearest *other* row (larger = more isolated). O(n²); pairwise matrix up to 4096 rows, on-the-fly above. Requires >=2 rows, equal non-empty finite dims, `1 <= k < rowCount`.
- `SpaceOps.LeaveOneOutCentroidDistances(IReadOnlyList<ReadOnlyMemory<float>> vectors)` (`src/Nivara.Extensions/AI/SpaceOps.cs::LeaveOneOutCentroidDistances(IReadOnlyList<ReadOnlyMemory<float>>)` ) — per-row squared Euclidean distance to centroid of the *other* rows. Requires >=2 rows, equal non-empty finite dims. No cancellation token.

Agent flows needing outlier/isolation or centroid-distance diagnostics currently must hand-roll loops or convert spans manually.

## Grounding (G1)

- Code-memory MCP (`sql_query`) mapped symbols/relationships: `Nivara.Samples.SpaceOpsAIFunctions` (static, `samples/Nivara.Samples/SpaceOpsAIFunctions.cs`, lines 11-172) exposes 4 tool-name consts, 4 descriptions, 4 `Create*Tool()` factories, `ParseDistance`, `SplitVectors`, `CreateAll()`. Tests in `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` pin name/description/schema/invoke-parity/invalid-input behavior. Core primitives and direct tests confirmed in `SpaceOps.cs`/`SpaceOps.Knn.cs` and `SpaceOpsVectorOpsTests`/`SpaceOpsFrameTests`.
- Microsoft Learn MCP (`microsoft_docs_search`/docs): `AIFunctionFactory.Create` binds `CancellationToken` automatically and excludes it from the generated JSON schema (cannot be overridden); other params are schema-bound from arguments; return values serialize to `JsonElement` via serializer options. This confirms the Knn tool may accept `CancellationToken` (schema-excluded, matching existing membership tool test) and LeaveOneOut omits it (matching core API).
- Pattern to follow (existing): flat `float[]` inputs + `int dimensions` -> `SplitVectors` (null/dims<1/divisibility checks) -> row-shape/count validation -> call `SpaceOps.*` directly; `[Description]` on params; caveated description containing "not a posterior"; `CreateAll()` returns all tools.
- Return-shape decision (pinned): return bare `IReadOnlyList<double>` (serializes as JSON array), preserving per-input-row order. Rationale: matches core return type and existing convention (tools return underlying `SpaceOps` result directly; no wrapper record), satisfies issue's "serializes as a JSON array" option, no extra schema/type. (Issue asked to decide/pin; this is the lower-risk/consistent choice.)

## Blast radius

- **Changed (sample layer only, no public package API / no `PublicAPI.*.txt`):**
  - `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` — add 2 const names, 2 descriptions, 2 factory methods, extend `CreateAll()` (6 tools).
  - `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` — update count/name expectations; extend schema test; add invoke-parity + invalid-input tests for both new tools.
  - `samples/NivaraVdm/README.md` — update tool list/count/caveats (prose).
  - `docs/DECISION-MODELS.md` — update "For agent flows..." paragraph to list 6 tools / 2 new names + caveats (prose; no new fenced csharp block).
- **Not changed:** `src/Nivara.Extensions/AI/SpaceOps*.cs` (core semantics already correct), `PublicAPI.*.txt`, package validation suppressions, core library behavior. VDM `Program.cs` already prints dynamic tool count (`Tools!.Count`) and needs no code change.
- **Downstream impact:** sample consumers of `SpaceOpsAIFunctions.CreateAll()` will see 2 additional tools (additive). No breaking API change.

## Proposed changes

1. `SpaceOpsAIFunctions.cs`
   - `public const string KnnOutlierScoresToolName = "spaceKnnOutlierScores";`
   - `public const string LeaveOneOutCentroidDistancesToolName = "spaceLeaveOneOutCentroidDistances";`
   - Knn description: geometric squared Euclidean distance to the k-th nearest other row per input; larger means more isolated; not a posterior. (Also note O(n^2)/interactive-size caveat consistent with core.)
   - LeaveOneOut description: geometric squared Euclidean leave-one-out centroid distance per input row; not a posterior.
   - `CreateKnnOutlierScoresTool()`: (`float[] vectorsFlat`, `int dimensions`, `int k = 5`, `CancellationToken cancellationToken = default`). Null-check `vectorsFlat`; `var vectors = SplitVectors(vectorsFlat, dimensions, nameof(vectorsFlat));` then pre-validate `vectors.Length >= 2` (ArgumentException) and `k` range (`1 <= k < vectors.Length`, ArgumentOutOfRangeException) for clear errors before calling `SpaceOps.KnnOutlierScores(vectors, k, cancellationToken)`.
   - `CreateLeaveOneOutCentroidDistancesTool()`: (`float[] vectorsFlat`, `int dimensions`). Null-check; split; pre-validate `vectors.Length >= 2`; return `SpaceOps.LeaveOneOutCentroidDistances(vectors)`.
   - `CreateAll()` returns the 6 tools (existing 4 + 2 new).

2. `SpaceOpsAIFunctionsTests.cs`
   - `CreateAll_ReturnsDistinctToolsWithCaveatedDescriptions`: expect 6 names including the two new ones.
   - `ToolSchemas_ExposeFlatArrayParametersAndOptionalDefaults`: assert Knn schema (required `vectorsFlat`,`dimensions`; optional `k` integer defaulted; `vectorsFlat` array-of-number; `dimensions` integer; `cancellationToken` excluded). Assert LeaveOneOut schema (required `vectorsFlat`,`dimensions`; no `k`, no `cancellationToken`).
   - `KnnOutlierScoresTool_Invoke_MatchesSpaceOpsAndPreservesOrder`: compare JSON array to direct `SpaceOps.KnnOutlierScores` for a small case (and preserves row order / values within 1e-12).
   - `LeaveOneOutCentroidDistancesTool_Invoke_MatchesSpaceOpsAndPreservesOrder`: same parity check.
   - Invalid-input tests for each tool: null arrays, `dimensions < 1`, ragged flat, fewer than two rows, invalid `k` (Knn only), null/NaN vectors surface as clear errors (via core). Assert exception types/messages are clear.

3. Docs
   - `docs/DECISION-MODELS.md`: list the two new tools/names and caveats in the existing "For agent flows..." MEAI tools paragraph.
   - `samples/NivaraVdm/README.md`: update mentions of "four operations/tools" to six / include the two new tool names and caveats.

## Verification

- `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore`
- Targeted tests (targeted run; no full suite): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- Docs gate (after doc edits): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual sample check (optional): `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash` (confirms 6 tools printed).

## Planned commits

1. `docs: plan SpaceOps MEAI outlier/centroid tools in TODO.md` (this file)
2. `Add MEAI tools for SpaceOps outlier and centroid distances` (factory + tests + docs)

(If review surfaces a gap, fix as an additional commit and re-run G2.)

## G2 checklist (before deleting this plan)

- (a) Branch-as-a-whole: re-read #1930 acceptance criteria vs diff; confirm minimal/sample-layer-only; confirm tests pin parity + invalid inputs + schema + count.
- (b) Against this plan: each proposed change landed; verification run; blast radius matches reality; issue log accurate.
- Delete `docs/TODO.md` only after both reviews clear.

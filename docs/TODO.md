# Plan: SpaceOps frame-native LeaveOneOutCentroidDistances (#1946)

## GitHub issues log

- [ ] (none yet — record any deferred work/follow-up discovered during execution here immediately)

## Problem

Issue #1946 (backlog, enhancement, low): PR #1944 (#1905) added frame-native overloads and result frames for `KnnOutlierScores`, `MembershipByKnnDistance`, `NearestReference`, and `PopulationShiftRbfMmd`, and added a flat row-major `SpaceOps.LeaveOneOutCentroidDistances(ReadOnlySpan<float>, int rowCount, int dimension)` overload, but no `NivaraFrame` adapter or result-frame variant. Frame callers must manually extract the `float[]` embedding column into a flat buffer and handle null rows/dimension rules for leave-one-out centroid distances.

## Grounding / evidence (code-memory + source)

- `SpaceOps` is `public static partial class` in `namespace Nivara.AI` (`src/Nivara.Extensions/AI/SpaceOps.cs:10`, `src/Nivara.Extensions/AI/SpaceOps.Frame.cs:3`).
- Existing LeaveOneOut symbols (`SymbolRecord`): `LeaveOneOutCentroidDistances(IReadOnlyList<ReadOnlyMemory<float>>)` `SpaceOps.cs:87-100`; `LeaveOneOutCentroidDistances(ReadOnlySpan<float> rowMajorVectors, int rowCount, int dimension)` `SpaceOps.cs:110-123`; private `LeaveOneOutCentroidDistancesCore(ReadOnlySpan<double>, int, int)` `SpaceOps.cs:196-227`. No frame overloads.
- Reusable helper: `ReadRowMajor(NivaraFrame frame, string embeddingColumnName, int? dimension, NullEmbeddingReplacement? nullReplacement, out int rowCount, out int resolvedDimension)` `SpaceOps.Frame.cs:299-351` (null-without-replacement throws naming row+column+policy; all-null without explicit dimension throws; dimension mismatch throws naming row/column/expected). `ResolveEmbeddingDimension` `:353-383`.
- Per-row frame pattern to mirror: `KnnOutlierScores` frame adapter `SpaceOps.Frame.cs:16-26` (ReadRowMajor -> flat core) and `KnnOutlierScoresFrame` `:41-66` (validate names, compute, materialize `Row` int[] + score double[], `NivaraFrame.Create`).
- Non-cancellable precedent: `NearestReference`/`NearestReferenceFrame` (`SpaceOps.Frame.cs:146-195`) take no `CancellationToken` because their flat core takes none; cancellable frame adapters (`KnnOutlierScores`, `MembershipByKnnDistance`, `PopulationShiftRbfMmd`) take/pass a token because their flat core does.
- Public API baseline already lists the two flat LeaveOneOut overloads (`src/Nivara.Extensions/PublicAPI.Unshipped.txt:424-425`). New frame overloads must be added.
- Existing tests: only flat parity `LeaveOneOutCentroidDistances_Flat_MatchListOverloadExactly` (`tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs:107`). No frame/null/sliced/composition coverage for LeaveOneOut.
- `docs/DECISION-MODELS.md` contains no `LeaveOneOutCentroidDistances` reference (update only if it improves clarity).

## Decision / red flag (G1 — needs human confirmation before implementation)

**Cancellation token on the frame adapter.** The issue's sample signature includes `CancellationToken cancellationToken = default`. However the LeaveOneOut flat core/list/row-major overloads are non-cancellable (`SpaceOps.cs:87-123`), and the existing codebase pattern is: frame adapters take a `CancellationToken` only when the flat core takes one (`KnnOutlierScores` does; `NearestReference` does not, `SpaceOps.Frame.cs:146-195`). Adding an unused token would be misleading public API surface.

**Plan default (recommended):** omit `CancellationToken` from both new frame overloads, matching `NearestReference` and the actual core. If you want the token kept for signature parity with the other frame adapters despite being unused, I can add it (and document that the core is non-cancellable) — but I will not guess.

## Proposed changes

### 1. `src/Nivara.Extensions/AI/SpaceOps.Frame.cs`

Add two methods to the `SpaceOps` partial class, mirroring KnnOutlierScores but without `k` and (per recommended decision) without `CancellationToken`:

```csharp
/// <summary>
/// Computes each embedding row's squared Euclidean distance to the centroid of the other
/// rows (leave-one-out). Geometric; not a posterior.
/// </summary>
/// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
/// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
/// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
/// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
/// <returns>One squared distance per input row.</returns>
public static IReadOnlyList<double> LeaveOneOutCentroidDistances(
    this NivaraFrame frame,
    string embeddingColumnName = "Embedding",
    NullEmbeddingReplacement? nullReplacement = null,
    int? dimension = null)
{
    var data = ReadRowMajor(frame, embeddingColumnName, dimension, nullReplacement, out int rowCount, out int resolvedDimension);
    return LeaveOneOutCentroidDistances(data, rowCount, resolvedDimension);
}

/// <summary>
/// Computes each embedding row's squared Euclidean leave-one-out centroid distance and
/// returns a frame with the original row index and distance. Geometric; not a posterior.
/// </summary>
/// <param name="frame">Frame holding the <c>float[]</c> embedding column.</param>
/// <param name="embeddingColumnName">Name of the column holding the vectors.</param>
/// <param name="scoreColumnName">Name of the produced distance column.</param>
/// <param name="rowIndexColumnName">Name of the produced zero-based row-index column.</param>
/// <param name="nullReplacement">Supplies a vector for each null embedding row. Required when the column contains nulls.</param>
/// <param name="dimension">Embedding dimension. Inferred from the first non-null vector when omitted.</param>
/// <returns>A frame with one row per input row and the row index and distance columns.</returns>
public static NivaraFrame LeaveOneOutCentroidDistancesFrame(
    this NivaraFrame frame,
    string embeddingColumnName = "Embedding",
    string scoreColumnName = "CentroidDistance",
    string rowIndexColumnName = "Row",
    NullEmbeddingReplacement? nullReplacement = null,
    int? dimension = null)
{
    ArgumentException.ThrowIfNullOrWhiteSpace(scoreColumnName);
    ArgumentException.ThrowIfNullOrWhiteSpace(rowIndexColumnName);

    var scores = frame.LeaveOneOutCentroidDistances(embeddingColumnName, nullReplacement, dimension);
    var scoreValues = new double[scores.Count];
    for (int i = 0; i < scoreValues.Length; i++)
        scoreValues[i] = scores[i];

    var rows = new int[frame.RowCount];
    for (int i = 0; i < rows.Length; i++)
        rows[i] = i;

    return NivaraFrame.Create(
        (rowIndexColumnName, (IColumn)NivaraColumn.Create(rows)),
        (scoreColumnName, (IColumn)NivaraColumn.Create(scoreValues)));
}
```

Notes: reuses `ReadRowMajor` (null/dimension/row-indexed errors handled there). No cancellation token plumbed (core has none). Result-frame defaults follow issue (`CentroidDistance` / `Row`) and optional name overrides follow `KnnOutlierScoresFrame`.

### 2. `src/Nivara.Extensions/PublicAPI.Unshipped.txt`

Add:
- `static Nivara.AI.SpaceOps.LeaveOneOutCentroidDistances(this Nivara.NivaraFrame! frame, string! embeddingColumnName = "Embedding", Nivara.AI.NullEmbeddingReplacement? nullReplacement = null, int? dimension = null) -> System.Collections.Generic.IReadOnlyList<double>!`
- `static Nivara.AI.SpaceOps.LeaveOneOutCentroidDistancesFrame(this Nivara.NivaraFrame! frame, string! embeddingColumnName = "Embedding", string! scoreColumnName = "CentroidDistance", string! rowIndexColumnName = "Row", Nivara.AI.NullEmbeddingReplacement? nullReplacement = null, int? dimension = null) -> Nivara.NivaraFrame!`

(Exact formatting to match existing entries; confirm against build/RS0026 if needed.)

### 3. `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`

Add tests mirroring KnnOutlierScores frame coverage:
- `LeaveOneOutCentroidDistances_FrameWithMetaColumns_MatchesListOverloadExactly` (parity + frame columns preserved).
- `LeaveOneOutCentroidDistances_SlicedAndFilteredFrames_MatchListOverloadExactly`.
- `LeaveOneOutCentroidDistances_ExplicitDimension_OverridesInference` (and wrong/zero dimension errors).
- `LeaveOneOutCentroidDistances_NullEmbeddingWithoutPolicy_ThrowsAndNamesRowAndPolicy`.
- `LeaveOneOutCentroidDistances_NullEmbeddingWithPolicy_UsesReplacementInsteadOfZeroFill` (captures row/dimension calls).
- `LeaveOneOutCentroidDistances_NullEmbeddingReplacement_InvalidResult_ThrowsClearErrors` (wrong length / null).
- `LeaveOneOutCentroidDistances_AllNullEmbeddings_WithoutExplicitDimension_ThrowsRequiresDimension`.
- `LeaveOneOutCentroidDistances_AllNullEmbeddings_WithExplicitDimensionAndReplacement_ComputesScores`.
- Extend existing non-finite / missing-mistyped / empty-single-row / null-frame-blank-name tests OR add LeaveOneOut-specific assertions consistent with the existing frame-adapter tests (prefer adding assertions into the existing grouped tests where the pattern already groups adapters, or add focused tests if cleaner).
- `LeaveOneOutCentroidDistancesFrame_ProducesRowAndScoreColumns` (defaults + custom names + blank-name validation).
- `LeaveOneOutCentroidDistancesFrame_ComposesWithFilterSortAndJoin`.

### 4. `docs/DECISION-MODELS.md`

No change planned (no existing LeaveOneOut reference; issue says "update only if it improves clarity"). Reconfirm during G2.

## Blast radius

- **Code:** `src/Nivara.Extensions/AI/SpaceOps.Frame.cs` only (additive new public static methods on existing partial class). No change to `SpaceOps.cs` core, no change to `ReadRowMajor`/helpers, no change to storage/query/execution.
- **Public API:** two new extension methods on `Nivara.AI.SpaceOps` (Extensions package) — additive; requires PublicAPI.Unshipped.txt update. No breaking change.
- **Tests:** `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs` (additive). No existing tests modified except possibly adding LeaveOneOut cases to grouped adapter-error tests (same file).
- **Docs:** `docs/TODO.md` plan (temporary); `docs/DECISION-MODELS.md` expected unchanged. DocsCoveragePins revision only if a new `docs/*.md` / citation is added (not expected).
- **Downstream:** none (new API). Existing callers unaffected.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOpsFrameTests"` (and/or `FullyQualifiedName~SpaceOps`).
- Docs snippet gate not expected to be impacted (no doc code blocks changed); if any doc touched, run `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Build/pack validation for PublicAPI: `dotnet build Nivara.slnx -c Release` (surfaces RS0026/PublicAPI mismatches).

## Planned commits

1. `docs: plan SpaceOps LeaveOneOut frame adapter in TODO.md` (this plan)
2. `Add LeaveOneOutCentroidDistances frame adapter and result frame` (Frame.cs + PublicAPI.Unshipped.txt + tests)
3. (only if needed) fixup commit from G2 review / test failures — then re-run G2
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Execution notes

- As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log above — do not rely on memory.
- Ask before running `dotnet test` / long-running verification.
- Do not push until explicitly confirmed (user gave advance confirmation in-session for push+PR after sorting; still follow the sequence).

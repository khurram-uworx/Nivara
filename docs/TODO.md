# Plan: Vector-space decision ops (issue #1894)

## Problem

Add pure vector-space decision operations (no trained head, no training loop) to
`Nivara.Extensions` (`Nivara.AI`), inspired by reference VDM `space-ops` in
`E:\github\Hyperplane`. The ops answer geometric questions over embedding vectors
and must carry explicit "not a posterior" semantics. They are lower-level,
in-memory, dependency-light primitives that complement `OutcomeStore` evidence
reduction.

Reference behavior was verified against `E:\github\Hyperplane\src\Hyperplane\Space\SpaceOps.gs`,
`Numerics/VectorMath.gs`, `Numerics/Prob.gs`, `Numerics/Rng.gs`, and the
service-level caps in `Decisions/DecisionService.gs`.

## Decisions (resolved during planning)

- **Class name:** `SpaceOps` (the issue's `space-ops` sketch is not valid C#).
- **`ComparedOptions` includes the implicit `"none"` option.** Hyperplane appends
  `"none"` to both option lists before computing the common set
  (`SpaceOps.gs:403-420`), so `ComparedOptions` is shared real options in base
  order followed by `"none"`. `Added`/`Removed` never contain `"none"`;
  `SameOptionSet` compares real option sets only.
- **No hard row cap for k-NN/membership.** Hyperplane's `SpaceOps` has no cap for
  `KnnOutlierScores`/`Membership`; the 512 cap is a service-layer policy
  (`DecisionService.CheckSpaceRows`). Document the O(n^2) cost and the 4096
  pairwise-matrix threshold instead. `PopulationShiftLimits` keeps the
  reference's 512-per-population / 1024-combined defaults.
- **Population shift requires at least 2 rows per population** (Hyperplane
  `SpaceOps.gs:286`), matching the reference rather than the issue's looser
  "non-empty" wording.
- **Seeded RNG:** port Hyperplane's xoshiro256** (SplitMix64-seeded) generator
  and shuffle the MMD weights array, so seeded p-values match the reference for
  the same seed. This is small, deterministic, and makes cross-implementation
  verification possible.
- **Dot products accumulate in float64.** Hyperplane widens float32 to float64
  before multiplying/accumulating (`VectorMath.gs`). Convert float vectors to
  `double` once per operation and use `TensorPrimitives.Dot(double)` (or scalar
  double loops where clearer), matching reference precision.
- **Zero vectors are accepted.** `VectorMath.Normalize` clamps the norm to
  `1e-12`; membership distance is `max(0, 1 - dot)` with no upper clamp. For
  `NearestReference` cosine, use the `VectorMath.Cosine` rule: norm product
  `<= 1e-24` yields score 0.
- **`CompareChoiceLogits`:** non-empty option lists and at least one state row;
  option strings must be non-empty (empty string rejected, whitespace allowed),
  not `"none"`, unique; ties use `maximum - value <= atol`; first maximum wins
  for the choice; shared-logit delta must be finite.
- **`NearestReference` squared Euclidean** is exposed as a negated distance so
  the reference's "per-label max score" rule stays uniform across metrics.
- **Cancellation:** optional `CancellationToken` on `KnnOutlierScores`,
  `MembershipByKnnDistance`, and `PopulationShiftRbfMmd` only (per issue).

## Proposed public API (`Nivara.AI`)

```csharp
public static partial class SpaceOps
{
    public static NearestReferenceResult NearestReference(
        ReadOnlySpan<float> query,
        ReadOnlySpan<int> referenceLabelIndices,
        IReadOnlyList<ReadOnlyMemory<float>> references,
        IReadOnlyList<string> labels,
        VectorDistance distance = VectorDistance.Cosine);

    public static IReadOnlyList<double> LeaveOneOutCentroidDistances(
        IReadOnlyList<ReadOnlyMemory<float>> vectors);

    public static IReadOnlyList<double> KnnOutlierScores(
        IReadOnlyList<ReadOnlyMemory<float>> vectors,
        int k = 5,
        CancellationToken cancellationToken = default);

    public static MembershipResult MembershipByKnnDistance(
        ReadOnlySpan<float> candidate,
        IReadOnlyList<ReadOnlyMemory<float>> members,
        int k = 0,                 // 0 => min(10, members.Count - 1)
        double quantile = 0.95,
        CancellationToken cancellationToken = default);

    public static PopulationShiftResult PopulationShiftRbfMmd(
        IReadOnlyList<ReadOnlyMemory<float>> a,
        IReadOnlyList<ReadOnlyMemory<float>> b,
        double bandwidth = 1.0,
        int permutations = 199,
        int seed = 42,
        double alpha = 0.05,
        PopulationShiftLimits? limits = null,
        CancellationToken cancellationToken = default);

    public static CounterfactualChoiceResult CompareChoiceLogits(
        IReadOnlyList<string> baseOptions,
        ReadOnlySpan<double> baseLogitsFlat,
        IReadOnlyList<string> variantOptions,
        ReadOnlySpan<double> variantLogitsFlat,
        int rowCount,
        double atol = 1e-6);

    public static CounterfactualChoiceResult CompareChoiceLogits(
        IReadOnlyList<string> baseOptions,
        IReadOnlyList<ReadOnlyMemory<double>> baseLogits,
        IReadOnlyList<string> variantOptions,
        IReadOnlyList<ReadOnlyMemory<double>> variantLogits,
        double atol = 1e-6);
}

public enum VectorDistance { Cosine, DotProduct, SquaredEuclidean }

public sealed record PopulationShiftLimits(
    int MaxRowsPerPopulation = 512,
    int MaxCombinedRows = 1024);
```

Result records (`NearestReferenceResult`, `MembershipResult`,
`PopulationShiftResult`, `CounterfactualChoiceResult`,
`CounterfactualChoiceRow`) carry the issue's semantics strings.

## Implementation notes

- `SpaceOps.cs`: class, `NearestReference`, `LeaveOneOutCentroidDistances`,
  shared validation/distance helpers.
- `SpaceOps.Knn.cs`: `KnnOutlierScores` (4096 matrix threshold, bounded
  max-heap k-th selection, on-the-fly above threshold),
  `MembershipByKnnDistance` (normalize with 1e-12 clamp, member k-th cosine
  distances, type-7 quantile cutoff).
- `SpaceOps.PopulationShift.cs`: RBF kernel, weights-form biased MMD
  (`w^T K w`), xoshiro256**/SplitMix64 seeded permutation of weights,
  `(1 + exceed) / (permutations + 1)` p-value, `sqrt(max(observed, 0))`
  effect size, `p <= alpha` shift decision, `space_rows` limit errors and
  `Array.MaxLength` kernel guard.
- `SpaceOps.CompareChoiceLogits.cs`: option-identity set comparison with
  implicit trailing `"none"`, first-max choice, atol-based tie sets,
  added/removed/kept options, per-row choice/abstention changes, max shared
  logit delta and `atol` unchanged flag. Flat-span core plus row-list overload.
- `SpaceOpsResults.cs`: enum, limits, result records.

## Blast radius

- New files only under `src/Nivara.Extensions/AI/`; no existing symbols change.
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt`: additive entries only.
- New test files under `tests/Nivara.Tests/Vdm/`; no existing tests change.
- `docs/DECISION-MODELS.md`: prose subsection only (ungated doc; no snippet or
  citation pin changes). `samples/NivaraVdm/README.md` is outside the docs
  snippet scan; `samples/NivaraVdm/Program.cs` is compiled by the solution.
- No `src/Nivara` core changes, no MEVD/MEAI dependency changes, no changes to
  `OutcomeStore` or `VdmDecisionClient`.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet run --project samples/NivaraVdm -c Release -- --space-ops --embedder hash`

## Planned commits

1. `docs: plan vector-space decision ops in TODO.md`
2. `feat: add SpaceOps vector primitives and nearest/membership ops`
3. `feat: add population shift RBF MMD op`
4. `feat: add counterfactual choice-logit comparison`
5. `test: cover SpaceOps vector-space decision ops`
6. `docs: document SpaceOps and add NivaraVdm space-ops demo`
7. `docs: remove TODO.md — plan executed`

## GitHub issues log

- (none yet)
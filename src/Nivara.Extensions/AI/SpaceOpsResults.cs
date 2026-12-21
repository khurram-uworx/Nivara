namespace Nivara.AI;

/// <summary>
/// Geometric score used by <c>SpaceOps.NearestReference</c>. All values are
/// oriented so that larger is closer; squared Euclidean is exposed as a negated distance.
/// </summary>
public enum VectorDistance
{
    /// <summary>Cosine similarity (higher is closer).</summary>
    Cosine,

    /// <summary>Dot product (higher is closer).</summary>
    DotProduct,

    /// <summary>Squared Euclidean distance exposed as a negated score (higher is closer).</summary>
    SquaredEuclidean
}

/// <summary>
/// Row limits for <c>SpaceOps.PopulationShiftRbfMmd</c>. The defaults mirror the
/// reference VDM safety posture: 512 rows per population and 1024 combined.
/// </summary>
/// <param name="MaxRowsPerPopulation">Maximum rows allowed in either population.</param>
/// <param name="MaxCombinedRows">Maximum combined rows across both populations.</param>
public sealed record PopulationShiftLimits(
    int MaxRowsPerPopulation = 512,
    int MaxCombinedRows = 1024);

/// <summary>
/// Result of <c>SpaceOps.NearestReference</c>. Geometric nearest-reference
/// scoring; not a posterior.
/// </summary>
/// <param name="Label">Label of the winning reference outcome.</param>
/// <param name="LabelIndex">Index of the winning label in the supplied label list.</param>
/// <param name="Margin">Best per-label score minus the second-best per-label score.</param>
/// <param name="BestScore">Best per-label score.</param>
/// <param name="SecondBestScore">Second-best per-label score.</param>
/// <param name="Semantics">Explicit non-posterior semantics.</param>
public sealed record NearestReferenceResult(
    string Label,
    int LabelIndex,
    double Margin,
    double BestScore,
    double SecondBestScore,
    string Semantics = "Nearest reference by geometric score; not a posterior.");

/// <summary>
/// Result of <c>SpaceOps.MembershipByKnnDistance</c>. Geometric k-NN density
/// membership; not a posterior.
/// </summary>
/// <param name="IsMember">Whether the candidate's k-th cosine distance is within the member cutoff.</param>
/// <param name="Distance">The candidate's k-th cosine distance to the members.</param>
/// <param name="ReferenceCutoff">The member-population quantile cutoff.</param>
/// <param name="K">The effective neighbour count.</param>
/// <param name="Quantile">The cutoff quantile.</param>
/// <param name="Semantics">Explicit non-posterior semantics.</param>
public sealed record MembershipResult(
    bool IsMember,
    double Distance,
    double ReferenceCutoff,
    int K,
    double Quantile,
    string Semantics = "Geometric membership against member k-NN distance cutoff; not a posterior.");

/// <summary>
/// Result of <c>SpaceOps.PopulationShiftRbfMmd</c>. The p-value is not
/// <c>P(shifted)</c>.
/// </summary>
/// <param name="Shifted">Whether the permutation p-value is at or below alpha.</param>
/// <param name="PValue">Permutation p-value; not <c>P(shifted)</c>.</param>
/// <param name="EffectSize">Square root of the observed biased MMD statistic, floored at zero.</param>
/// <param name="Permutations">Number of permutations used.</param>
/// <param name="Bandwidth">RBF bandwidth used.</param>
/// <param name="Alpha">Significance threshold used.</param>
/// <param name="Semantics">Description of the test and its non-posterior semantics.</param>
public sealed record PopulationShiftResult(
    bool Shifted,
    double PValue,
    double EffectSize,
    int Permutations,
    double Bandwidth,
    double Alpha,
    string Semantics = "permutation-calibrated RBF MMD; p-value is not P(shifted)");

/// <summary>
/// Result of <see cref="SpaceOps.CompareChoiceLogits(System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double}, System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double}, int, double)"/>.
/// Geometric comparison of choice logits by option identity; not a posterior.
/// </summary>
/// <param name="SameOptionSet">Whether both frames declare the same real option set (order-independent).</param>
/// <param name="Added">Options present only in the variant frame.</param>
/// <param name="Removed">Options present only in the base frame.</param>
/// <param name="ComparedOptions">Shared options in base order, including the implicit <c>none</c> option.</param>
/// <param name="Rows">Per-state comparison rows.</param>
public sealed record CounterfactualChoiceResult(
    bool SameOptionSet,
    IReadOnlyList<string> Added,
    IReadOnlyList<string> Removed,
    IReadOnlyList<string> ComparedOptions,
    IReadOnlyList<CounterfactualChoiceRow> Rows);

/// <summary>
/// Per-state comparison produced by <see cref="SpaceOps.CompareChoiceLogits(System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double}, System.Collections.Generic.IReadOnlyList{string}, System.ReadOnlySpan{double}, int, double)"/>.
/// Geometric, not a posterior.
/// </summary>
/// <param name="BaseChoice">The base frame's winning option (first maximum).</param>
/// <param name="VariantChoice">The variant frame's winning option (first maximum).</param>
/// <param name="ChoiceChanged">Whether the base and variant choices differ.</param>
/// <param name="AbstentionChanged">Whether one frame chose <c>none</c> and the other did not.</param>
/// <param name="BaseTies">Base options within <c>atol</c> of the maximum, including <c>none</c> when tied.</param>
/// <param name="VariantTies">Variant options within <c>atol</c> of the maximum, including <c>none</c> when tied.</param>
/// <param name="MaxSharedLogitDelta">Largest absolute logit delta over shared options, including <c>none</c>.</param>
/// <param name="SharedScoresUnchanged">Whether every shared logit delta is within <c>atol</c>.</param>
public sealed record CounterfactualChoiceRow(
    string BaseChoice,
    string VariantChoice,
    bool ChoiceChanged,
    bool AbstentionChanged,
    IReadOnlyList<string> BaseTies,
    IReadOnlyList<string> VariantTies,
    double MaxSharedLogitDelta,
    bool SharedScoresUnchanged);

/// <summary>
/// Result of <c>SpaceOps.KnnOutlierScores</c>. Geometric k-NN outlier scores; not a posterior.
/// </summary>
/// <param name="Scores">One squared Euclidean k-th-nearest-neighbour distance per input row, in input order. Larger means more isolated.</param>
/// <param name="Semantics">Explicit non-posterior semantics.</param>
public sealed record KnnOutlierScoresResult(
    IReadOnlyList<double> Scores,
    string Semantics = "Geometric k-NN outlier scores (squared Euclidean distance to k-th nearest other row); larger means more isolated; not a posterior.");

/// <summary>
/// Result of <c>SpaceOps.LeaveOneOutCentroidDistances</c>. Geometric leave-one-out centroid distances; not a posterior.
/// </summary>
/// <param name="Distances">One squared Euclidean distance per input row to the centroid of the other rows, in input order.</param>
/// <param name="Semantics">Explicit non-posterior semantics.</param>
public sealed record LeaveOneOutCentroidDistancesResult(
    IReadOnlyList<double> Distances,
    string Semantics = "Geometric leave-one-out centroid distances (squared Euclidean distance to the centroid of the other rows); not a posterior.");

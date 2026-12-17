using Microsoft.Extensions.AI;
using Nivara.AI;
using System.ComponentModel;

namespace Nivara.Samples;

/// <summary>
/// Factory methods that wrap <see cref="SpaceOps"/> geometric operations as
/// <see cref="AIFunction"/> tools for Microsoft.Extensions.AI function-calling flows.
/// </summary>
public static class SpaceOpsAIFunctions
{
    public const string NearestReferenceToolName = "spaceNearestReference";
    public const string MembershipToolName = "spaceMembershipByKnnDistance";
    public const string PopulationShiftToolName = "spacePopulationShiftRbfMmd";
    public const string CompareChoiceLogitsToolName = "spaceCompareChoiceLogits";
    public const string KnnOutlierScoresToolName = "spaceKnnOutlierScores";
    public const string LeaveOneOutCentroidDistancesToolName = "spaceLeaveOneOutCentroidDistances";

    const string NearestReferenceDescription =
        "Geometric nearest reference by vector score; not a posterior. Scores each reference, takes the per-label maximum, and returns the winning label, margin, and best/second-best scores.";

    const string MembershipDescription =
        "Geometric k-NN cosine-distance membership against a member-population quantile cutoff; not a posterior. Returns whether the candidate is a member, its k-th distance, and the reference cutoff.";

    const string PopulationShiftDescription =
        "Permutation-calibrated RBF MMD population-shift test; p-value is not P(shifted) and is not a posterior. Returns the shift decision at alpha, permutation p-value, effect size sqrt(MMD), and test settings.";

    const string CompareChoiceLogitsDescription =
        "Geometric counterfactual comparison of choice logits by option identity across two frames, including the implicit none column; not a posterior. Returns option-set differences and per-row choice/abstention/tie/delta comparisons.";

    const string KnnOutlierScoresDescription =
        "Geometric k-NN outlier scores as squared Euclidean distance to each row's k-th nearest other row; larger means more isolated; not a posterior. O(n^2) in row count; keep interactive reference sets to a few hundred rows.";

    const string LeaveOneOutCentroidDistancesDescription =
        "Geometric leave-one-out centroid distances as squared Euclidean distance from each row to the centroid of the other rows; not a posterior. Returns one distance per input row in input order.";

    public static AIFunction CreateNearestReferenceTool() =>
        AIFunctionFactory.Create(
            ([Description("Query vector as a flat float array.")] float[] query,
             [Description("Label index for each reference vector; one entry per reference.")] int[] referenceLabelIndices,
             [Description("Reference vectors stored row-major as a flat float array; row count must equal referenceLabelIndices length and row width must equal query length.")] float[] referencesFlat,
             [Description("Distinct label names indexed by referenceLabelIndices.")] string[] labels,
             [Description("Geometric score: cosine (default), dotProduct, or squaredEuclidean (negated so larger is closer).")] string distance = "cosine") =>
            {
                ArgumentNullException.ThrowIfNull(query);
                ArgumentNullException.ThrowIfNull(referenceLabelIndices);
                ArgumentNullException.ThrowIfNull(labels);
                if (query.Length == 0)
                    throw new ArgumentException("Query vector must be non-empty.", nameof(query));

                var references = SplitVectors(referencesFlat, query.Length, nameof(referencesFlat));
                if (references.Length != referenceLabelIndices.Length)
                    throw new ArgumentException(
                        $"Reference vectors ({references.Length}) must match referenceLabelIndices length ({referenceLabelIndices.Length}).",
                        nameof(referencesFlat));

                return SpaceOps.NearestReference(query, referenceLabelIndices, references, labels, ParseDistance(distance));
            },
            name: NearestReferenceToolName,
            description: NearestReferenceDescription);

    public static AIFunction CreateMembershipTool() =>
        AIFunctionFactory.Create(
            ([Description("Candidate vector as a flat float array.")] float[] candidate,
             [Description("Member vectors stored row-major as a flat float array; row width must equal candidate length.")] float[] membersFlat,
             [Description("Neighbour rank, or 0 for min(10, members.Count - 1).")] int k = 0,
             [Description("Cutoff quantile in [0, 1] over member self-distances.")] double quantile = 0.95,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(candidate);
                ArgumentNullException.ThrowIfNull(membersFlat);
                if (candidate.Length == 0)
                    throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));

                var members = SplitVectors(membersFlat, candidate.Length, nameof(membersFlat));
                return SpaceOps.MembershipByKnnDistance(candidate, members, k, quantile, cancellationToken);
            },
            name: MembershipToolName,
            description: MembershipDescription);

    public static AIFunction CreatePopulationShiftTool() =>
        AIFunctionFactory.Create(
            ([Description("Population A vectors stored row-major as a flat float array; each row has 'dimensions' values.")] float[] aFlat,
             [Description("Population B vectors stored row-major as a flat float array; each row has 'dimensions' values.")] float[] bFlat,
             [Description("Vector dimension (values per row) for both populations.")] int dimensions,
             [Description("Positive finite RBF bandwidth.")] double bandwidth = 1.0,
             [Description("Number of permutations; at least 19.")] int permutations = 199,
             [Description("Seed for the deterministic permutation stream.")] int seed = 42,
             [Description("Significance threshold in (0, 1).")] double alpha = 0.05,
             [Description("Maximum rows allowed in either population.")] int maxRowsPerPopulation = 512,
             [Description("Maximum combined rows across both populations.")] int maxCombinedRows = 1024,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(aFlat);
                ArgumentNullException.ThrowIfNull(bFlat);

                var a = SplitVectors(aFlat, dimensions, nameof(aFlat));
                var b = SplitVectors(bFlat, dimensions, nameof(bFlat));
                var limits = new PopulationShiftLimits(maxRowsPerPopulation, maxCombinedRows);
                return SpaceOps.PopulationShiftRbfMmd(
                    a,
                    b,
                    bandwidth,
                    permutations,
                    seed,
                    alpha,
                    limits,
                    cancellationToken);
            },
            name: PopulationShiftToolName,
            description: PopulationShiftDescription);

    public static AIFunction CreateCompareChoiceLogitsTool() =>
        AIFunctionFactory.Create(
            ([Description("Base option identities; unique, non-empty, and not 'none'.")] string[] baseOptions,
             [Description("Row-major base logits as a flat double array; rowCount rows of baseOptions.Length + 1 values (options followed by an implicit none column).")] double[] baseLogitsFlat,
             [Description("Variant option identities; unique, non-empty, and not 'none'.")] string[] variantOptions,
             [Description("Row-major variant logits as a flat double array; rowCount rows of variantOptions.Length + 1 values (options followed by an implicit none column).")] double[] variantLogitsFlat,
             [Description("Number of state rows.")] int rowCount,
             [Description("Absolute tolerance for tie sets and shared-score equality.")] double atol = 1e-6) =>
            {
                ArgumentNullException.ThrowIfNull(baseOptions);
                ArgumentNullException.ThrowIfNull(baseLogitsFlat);
                ArgumentNullException.ThrowIfNull(variantOptions);
                ArgumentNullException.ThrowIfNull(variantLogitsFlat);

                return SpaceOps.CompareChoiceLogits(
                    baseOptions,
                    baseLogitsFlat.AsSpan(),
                    variantOptions,
                    variantLogitsFlat.AsSpan(),
                    rowCount,
                    atol);
            },
            name: CompareChoiceLogitsToolName,
            description: CompareChoiceLogitsDescription);

    public static AIFunction CreateKnnOutlierScoresTool() =>
        AIFunctionFactory.Create(
            ([Description("Vectors stored row-major as a flat float array; each row has 'dimensions' values.")] float[] vectorsFlat,
             [Description("Vector dimension (values per row).")] int dimensions,
             [Description("Neighbour rank (k-th nearest other row); must satisfy 1 <= k < row count.")] int k = 5,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(vectorsFlat);
                var vectors = SplitVectors(vectorsFlat, dimensions, nameof(vectorsFlat));
                if (vectors.Length < 2)
                    throw new ArgumentException("k-NN outlier scores need at least two rows.", nameof(vectorsFlat));
                if (k < 1 || k >= vectors.Length)
                    throw new ArgumentOutOfRangeException(nameof(k), k, "k must satisfy 1 <= k < row count.");

                return SpaceOps.KnnOutlierScores(vectors, k, cancellationToken);
            },
            name: KnnOutlierScoresToolName,
            description: KnnOutlierScoresDescription);

    public static AIFunction CreateLeaveOneOutCentroidDistancesTool() =>
        AIFunctionFactory.Create(
            ([Description("Vectors stored row-major as a flat float array; each row has 'dimensions' values.")] float[] vectorsFlat,
             [Description("Vector dimension (values per row).")] int dimensions) =>
            {
                ArgumentNullException.ThrowIfNull(vectorsFlat);
                var vectors = SplitVectors(vectorsFlat, dimensions, nameof(vectorsFlat));
                if (vectors.Length < 2)
                    throw new ArgumentException("Leave-one-out distances need at least two rows.", nameof(vectorsFlat));

                return SpaceOps.LeaveOneOutCentroidDistances(vectors);
            },
            name: LeaveOneOutCentroidDistancesToolName,
            description: LeaveOneOutCentroidDistancesDescription);

    public static IReadOnlyList<AIFunction> CreateAll() =>
    [
        CreateNearestReferenceTool(),
        CreateMembershipTool(),
        CreatePopulationShiftTool(),
        CreateCompareChoiceLogitsTool(),
        CreateKnnOutlierScoresTool(),
        CreateLeaveOneOutCentroidDistancesTool()
    ];

    static VectorDistance ParseDistance(string? distance)
    {
        if (string.IsNullOrWhiteSpace(distance))
            throw new ArgumentException("Distance must be cosine, dotProduct, or squaredEuclidean.", nameof(distance));

        return distance.Trim().ToLowerInvariant() switch
        {
            "cosine" => VectorDistance.Cosine,
            "dot" or "dotproduct" or "dot_product" => VectorDistance.DotProduct,
            "squaredeuclidean" or "squared_euclidean" => VectorDistance.SquaredEuclidean,
            _ => throw new ArgumentException(
                $"Unknown distance '{distance}'. Use cosine, dotProduct, or squaredEuclidean.",
                nameof(distance))
        };
    }

    static ReadOnlyMemory<float>[] SplitVectors(float[] flat, int dimensions, string paramName)
    {
        ArgumentNullException.ThrowIfNull(flat, paramName);
        if (dimensions < 1)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Vector dimension must be positive.");
        if (flat.Length % dimensions != 0)
            throw new ArgumentException(
                $"{paramName} length {flat.Length} is not a multiple of vector dimension {dimensions}.",
                paramName);

        int rows = flat.Length / dimensions;
        var result = new ReadOnlyMemory<float>[rows];
        for (int i = 0; i < rows; i++)
            result[i] = flat.AsMemory(i * dimensions, dimensions);

        return result;
    }
}

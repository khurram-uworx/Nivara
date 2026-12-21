using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;
using System.ComponentModel;
using System.Text.Json.Nodes;

namespace Nivara.AI;

/// <summary>
/// Factory methods that wrap <see cref="SpaceOps"/> geometric operations as
/// <see cref="AIFunction"/> tools for Microsoft.Extensions.AI function-calling flows.
/// </summary>
public static class SpaceOpsAIFunctions
{
    /// <summary>Tool name for <see cref="CreateNearestReferenceTool"/>.</summary>
    public const string NearestReferenceToolName = "spaceNearestReference";
    /// <summary>Tool name for <see cref="CreateMembershipTool"/>.</summary>
    public const string MembershipToolName = "spaceMembershipByKnnDistance";
    /// <summary>Tool name for <see cref="CreatePopulationShiftTool"/>.</summary>
    public const string PopulationShiftToolName = "spacePopulationShiftRbfMmd";
    /// <summary>Tool name for <see cref="CreateCompareChoiceLogitsTool"/>.</summary>
    public const string CompareChoiceLogitsToolName = "spaceCompareChoiceLogits";
    /// <summary>Tool name for <see cref="CreateKnnOutlierScoresTool"/>.</summary>
    public const string KnnOutlierScoresToolName = "spaceKnnOutlierScores";
    /// <summary>Tool name for <see cref="CreateLeaveOneOutCentroidDistancesTool"/>.</summary>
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

    /// <summary>Result of the <c>spaceKnnOutlierScores</c> tool: per-row squared k-th-nearest-neighbour distances with an explicit non-posterior semantics caveat.</summary>
    /// <param name="Scores">One squared k-th-nearest-neighbour distance per input row, in input order.</param>
    /// <param name="Semantics">Explicit non-posterior semantics for the scores.</param>
    public sealed record KnnOutlierScoresResult(IReadOnlyList<double> Scores, string Semantics);
    /// <summary>Result of the <c>spaceLeaveOneOutCentroidDistances</c> tool: per-row leave-one-out centroid distances with an explicit non-posterior semantics caveat.</summary>
    /// <param name="Distances">One squared Euclidean distance per input row to the centroid of the other rows, in input order.</param>
    /// <param name="Semantics">Explicit non-posterior semantics for the distances.</param>
    public sealed record LeaveOneOutCentroidDistancesResult(IReadOnlyList<double> Distances, string Semantics);

    static readonly AIFunctionFactoryOptions defaultSchemaOptions = CreateSchemaOptions(kMinimum: 1);
    static readonly AIFunctionFactoryOptions membershipSchemaOptions = CreateSchemaOptions(kMinimum: 0);

    static AIFunctionFactoryOptions CreateSchemaOptions(int kMinimum) =>
        new()
        {
            JsonSchemaCreateOptions = new AIJsonSchemaCreateOptions
            {
                TransformOptions = new AIJsonSchemaTransformOptions
                {
                    TransformSchemaNode = (context, node) =>
                    {
                        if (context.PropertyName is { Length: > 0 } && node is JsonObject obj)
                            ApplyParameterSchema(context.PropertyName, obj, kMinimum);

                        return node;
                    }
                }
            }
        };

    /// <summary>Creates the <c>spaceNearestReference</c> MEAI tool wrapping <see cref="SpaceOps.NearestReference(ReadOnlySpan{float}, ReadOnlySpan{int}, ReadOnlySpan{float}, int, int, IReadOnlyList{string}, VectorDistance)"/>.</summary>
    public static AIFunction CreateNearestReferenceTool() =>
        AIFunctionFactory.Create(
            ([Description("Query vector as a flat float array (length = dimensions, >= 1).")] float[] query,
             [Description("Label index for each reference vector; one entry per reference row.")] int[] referenceLabelIndices,
             [Description("Reference vectors stored row-major as a flat float array (length = referenceCount * query.Length). Row count must equal referenceLabelIndices length; row width must equal query length.")] float[] referencesFlat,
             [Description("Distinct label names indexed by referenceLabelIndices.")] string[] labels,
             [Description("Geometric score (canonical values: cosine, dotProduct, squaredEuclidean). Aliases dot, dot_product, squared_euclidean are also accepted at invocation.")] string distance = "cosine") =>
            {
                ArgumentNullException.ThrowIfNull(query);
                ArgumentNullException.ThrowIfNull(referenceLabelIndices);
                ArgumentNullException.ThrowIfNull(labels);
                if (query.Length == 0)
                    throw new ArgumentException("Query vector must be non-empty.", nameof(query));

                var referenceCount = GetFlatRowCount(referencesFlat, query.Length, nameof(referencesFlat));
                if (referenceCount != referenceLabelIndices.Length)
                    throw new ArgumentException(
                        $"Reference vectors ({referenceCount}) must match referenceLabelIndices length ({referenceLabelIndices.Length}).",
                        nameof(referencesFlat));

                return SpaceOps.NearestReference(query, referenceLabelIndices, referencesFlat, referenceCount, query.Length, labels, ParseDistance(distance));
            },
            new AIFunctionFactoryOptions
            {
                Name = NearestReferenceToolName,
                Description = NearestReferenceDescription,
                JsonSchemaCreateOptions = defaultSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates the <c>spaceMembershipByKnnDistance</c> MEAI tool wrapping <see cref="SpaceOps.MembershipByKnnDistance(ReadOnlySpan{float}, ReadOnlySpan{float}, int, int, int, double, CancellationToken)"/>. When <paramref name="runtime"/> is provided, the tool uses Silk GPU acceleration.</summary>
    /// <param name="runtime">Optional Silk runtime for GPU-accelerated execution.</param>
    public static AIFunction CreateMembershipTool(SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
            ([Description("Candidate vector as a flat float array (length = dimensions, >= 1).")] float[] candidate,
             [Description("Member vectors stored row-major as a flat float array (length = memberCount * candidate.Length, >= 2 rows). Row width must equal candidate length.")] float[] membersFlat,
             [Description("Neighbour rank: 0 means min(10, memberCount - 1); otherwise must satisfy 1 <= k < memberCount.")] int k = 0,
             [Description("Cutoff quantile in [0, 1] over member self-distances.")] double quantile = 0.95,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(candidate);
                ArgumentNullException.ThrowIfNull(membersFlat);
                if (candidate.Length == 0)
                    throw new ArgumentException("Candidate vector must be non-empty.", nameof(candidate));

                var memberCount = GetFlatRowCount(membersFlat, candidate.Length, nameof(membersFlat));
                return runtime is null
                    ? SpaceOps.MembershipByKnnDistance(candidate, membersFlat, memberCount, candidate.Length, k, quantile, cancellationToken)
                    : SilkSpaceOps.MembershipByKnnDistance(runtime, candidate, membersFlat, memberCount, candidate.Length, k, quantile, cancellationToken);
            },
            new AIFunctionFactoryOptions
            {
                Name = MembershipToolName,
                Description = MembershipDescription,
                JsonSchemaCreateOptions = membershipSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates the <c>spacePopulationShiftRbfMmd</c> MEAI tool wrapping <see cref="SpaceOps.PopulationShiftRbfMmd(ReadOnlySpan{float}, int, ReadOnlySpan{float}, int, int, double, int, int, double, PopulationShiftLimits?, CancellationToken)"/>. When <paramref name="runtime"/> is provided, the tool uses Silk GPU acceleration.</summary>
    /// <param name="runtime">Optional Silk runtime for GPU-accelerated execution.</param>
    public static AIFunction CreatePopulationShiftTool(SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
            ([Description("Population A vectors stored row-major as a flat float array (length = rowCountA * dimensions). Each row has 'dimensions' values.")] float[] aFlat,
             [Description("Population B vectors stored row-major as a flat float array (length = rowCountB * dimensions). Each row has 'dimensions' values.")] float[] bFlat,
             [Description("Vector dimension (values per row) for both populations; must be >= 1.")] int dimensions,
             [Description("Positive finite RBF bandwidth (> 0).")] double bandwidth = 1.0,
             [Description("Number of permutations; must be >= 19.")] int permutations = 199,
             [Description("Seed for the deterministic permutation stream.")] int seed = 42,
             [Description("Significance threshold in (0, 1), exclusive.")] double alpha = 0.05,
             [Description("Maximum rows allowed in either population; must be >= 1.")] int maxRowsPerPopulation = 512,
             [Description("Maximum combined rows across both populations; must be >= 2.")] int maxCombinedRows = 1024,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(aFlat);
                ArgumentNullException.ThrowIfNull(bFlat);

                var rowCountA = GetFlatRowCount(aFlat, dimensions, nameof(aFlat));
                var rowCountB = GetFlatRowCount(bFlat, dimensions, nameof(bFlat));
                var limits = new PopulationShiftLimits(maxRowsPerPopulation, maxCombinedRows);
                return runtime is null
                    ? SpaceOps.PopulationShiftRbfMmd(
                        aFlat,
                        rowCountA,
                        bFlat,
                        rowCountB,
                        dimensions,
                        bandwidth,
                        permutations,
                        seed,
                        alpha,
                        limits,
                        cancellationToken)
                    : SilkSpaceOps.PopulationShiftRbfMmd(
                        runtime,
                        aFlat,
                        rowCountA,
                        bFlat,
                        rowCountB,
                        dimensions,
                        bandwidth,
                        permutations,
                        seed,
                        alpha,
                        limits,
                        cancellationToken);
            },
            new AIFunctionFactoryOptions
            {
                Name = PopulationShiftToolName,
                Description = PopulationShiftDescription,
                JsonSchemaCreateOptions = defaultSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates the <c>spaceCompareChoiceLogits</c> MEAI tool wrapping <see cref="SpaceOps.CompareChoiceLogits(IReadOnlyList{string}, ReadOnlySpan{double}, IReadOnlyList{string}, ReadOnlySpan{double}, int, double)"/>.</summary>
    public static AIFunction CreateCompareChoiceLogitsTool() =>
        AIFunctionFactory.Create(
            ([Description("Base option identities; unique, non-empty, and not 'none'.")] string[] baseOptions,
             [Description("Row-major base logits as a flat double array; length must be rowCount * (baseOptions.Length + 1) (options followed by an implicit none column).")] double[] baseLogitsFlat,
             [Description("Variant option identities; unique, non-empty, and not 'none'.")] string[] variantOptions,
             [Description("Row-major variant logits as a flat double array; length must be rowCount * (variantOptions.Length + 1) (options followed by an implicit none column).")] double[] variantLogitsFlat,
             [Description("Number of state rows; must be >= 1.")] int rowCount,
             [Description("Absolute tolerance for tie sets and shared-score equality; must be finite and >= 0.")] double atol = 1e-6) =>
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
            new AIFunctionFactoryOptions
            {
                Name = CompareChoiceLogitsToolName,
                Description = CompareChoiceLogitsDescription,
                JsonSchemaCreateOptions = defaultSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates the <c>spaceKnnOutlierScores</c> MEAI tool wrapping <see cref="SpaceOps.KnnOutlierScores(ReadOnlySpan{float}, int, int, int, CancellationToken)"/>. When <paramref name="runtime"/> is provided, the tool uses Silk GPU acceleration.</summary>
    /// <param name="runtime">Optional Silk runtime for GPU-accelerated execution.</param>
    public static AIFunction CreateKnnOutlierScoresTool(SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
            ([Description("Vectors stored row-major as a flat float array (length = rowCount * dimensions). Each row has 'dimensions' values.")] float[] vectorsFlat,
             [Description("Vector dimension (values per row); must be >= 1.")] int dimensions,
             [Description("Neighbour rank (k-th nearest other row); must satisfy 1 <= k < rowCount.")] int k = 5,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(vectorsFlat);
                var rowCount = GetFlatRowCount(vectorsFlat, dimensions, nameof(vectorsFlat));
                var scores = runtime is null
                    ? SpaceOps.KnnOutlierScores(vectorsFlat, rowCount, dimensions, k, cancellationToken)
                    : SilkSpaceOps.KnnOutlierScores(runtime, vectorsFlat, rowCount, dimensions, k, cancellationToken);
                return new KnnOutlierScoresResult(scores, KnnOutlierScoresDescription);
            },
            new AIFunctionFactoryOptions
            {
                Name = KnnOutlierScoresToolName,
                Description = KnnOutlierScoresDescription,
                JsonSchemaCreateOptions = defaultSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates the <c>spaceLeaveOneOutCentroidDistances</c> MEAI tool wrapping <see cref="SpaceOps.LeaveOneOutCentroidDistances(ReadOnlySpan{float}, int, int, CancellationToken)"/>.</summary>
    public static AIFunction CreateLeaveOneOutCentroidDistancesTool() =>
        AIFunctionFactory.Create(
            ([Description("Vectors stored row-major as a flat float array (length = rowCount * dimensions). Each row has 'dimensions' values.")] float[] vectorsFlat,
             [Description("Vector dimension (values per row); must be >= 1.")] int dimensions,
             CancellationToken cancellationToken = default) =>
            {
                ArgumentNullException.ThrowIfNull(vectorsFlat);
                var rowCount = GetFlatRowCount(vectorsFlat, dimensions, nameof(vectorsFlat));
                return new LeaveOneOutCentroidDistancesResult(SpaceOps.LeaveOneOutCentroidDistances(vectorsFlat, rowCount, dimensions, cancellationToken), LeaveOneOutCentroidDistancesDescription);
            },
            new AIFunctionFactoryOptions
            {
                Name = LeaveOneOutCentroidDistancesToolName,
                Description = LeaveOneOutCentroidDistancesDescription,
                JsonSchemaCreateOptions = defaultSchemaOptions.JsonSchemaCreateOptions
            });

    /// <summary>Creates all SpaceOps MEAI tools.</summary>
    /// <param name="runtime">Optional Silk runtime for GPU-accelerated execution of supported tools.</param>
    public static IReadOnlyList<AIFunction> CreateAll(SilkRuntime? runtime = null) =>
    [
        CreateNearestReferenceTool(),
        CreateMembershipTool(runtime),
        CreatePopulationShiftTool(runtime),
        CreateCompareChoiceLogitsTool(),
        CreateKnnOutlierScoresTool(runtime),
        CreateLeaveOneOutCentroidDistancesTool()
    ];

    static void ApplyParameterSchema(string name, JsonObject obj, int kMinimum)
    {
        switch (name)
        {
            case "distance":
                obj["enum"] = new JsonArray("cosine", "dotProduct", "squaredEuclidean");
                break;
            case "query":
            case "candidate":
            case "referenceLabelIndices":
            case "referencesFlat":
            case "baseOptions":
            case "variantOptions":
                // Runtime requires these to be non-empty; some allow length 1 (single reference/option).
                obj["minItems"] = 1;
                break;
            case "labels":
                // SpaceOps.NearestReference requires at least two labels.
                obj["minItems"] = 2;
                break;
            case "membersFlat":
            case "aFlat":
            case "bFlat":
            case "vectorsFlat":
                // Runtime requires at least two rows and dimension >= 1, so flat length is >= 2.
                obj["minItems"] = 2;
                break;
            case "baseLogitsFlat":
            case "variantLogitsFlat":
                // Runtime requires rowCount >= 1 and width >= 2 (at least one option plus implicit none).
                obj["minItems"] = 2;
                break;
            case "dimensions":
            case "rowCount":
            case "maxRowsPerPopulation":
                obj["minimum"] = 1;
                break;
            case "maxCombinedRows":
                obj["minimum"] = 2;
                break;
            case "k":
                // Membership: 0 means auto (min(10, memberCount - 1)). Outlier: 1 <= k < rowCount.
                obj["minimum"] = kMinimum;
                break;
            case "permutations":
                obj["minimum"] = 19;
                break;
            case "quantile":
                obj["minimum"] = 0.0;
                obj["maximum"] = 1.0;
                break;
            case "alpha":
                obj["exclusiveMinimum"] = 0.0;
                obj["exclusiveMaximum"] = 1.0;
                break;
            case "bandwidth":
                obj["exclusiveMinimum"] = 0.0;
                break;
            case "atol":
                obj["minimum"] = 0.0;
                break;
        }
    }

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

    static int GetFlatRowCount(float[] flat, int dimensions, string paramName)
    {
        ArgumentNullException.ThrowIfNull(flat, paramName);
        if (dimensions < 1)
            throw new ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Vector dimension must be positive.");
        if (flat.Length % dimensions != 0)
            throw new ArgumentException(
                $"{paramName} length {flat.Length} is not a multiple of vector dimension {dimensions}.",
                paramName);

        return flat.Length / dimensions;
    }
}


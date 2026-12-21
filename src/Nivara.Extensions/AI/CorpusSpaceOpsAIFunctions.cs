using Microsoft.Extensions.AI;
using Nivara.Silk;
using System.ComponentModel;

namespace Nivara.AI;

/// <summary>
/// Factory methods that wrap <see cref="SpaceOps"/> geometric operations as corpus-bound
/// <see cref="AIFunction"/> tools over a Nivara embedding frame. Tools embed query text via a
/// caller-supplied delegate and operate on the frame's embedding column - no raw float arrays -
/// so an LLM can orchestrate corpus inspection through normal MEAI function calling.
/// </summary>
/// <remarks>
/// The frame follows the Nivara embeddings convention (an embedding column, default
/// <c>Embedding</c>, plus optional metadata columns such as <c>ChunkId</c>, <c>Source</c>,
/// <c>Title</c>, <c>AclGroup</c>). Metadata columns are read when present; missing columns yield
/// null metadata values. All results are geometric and carry explicit non-posterior semantics.
/// </remarks>
public static class CorpusSpaceOpsAIFunctions
{
    /// <summary>Tool name for <see cref="CreateCheckQueryInScopeTool"/>.</summary>
    public const string CheckQueryInScopeToolName = "check_query_in_scope";
    /// <summary>Tool name for <see cref="CreateFindOutlierChunksTool"/>.</summary>
    public const string FindOutlierChunksToolName = "find_outlier_chunks";
    /// <summary>Tool name for <see cref="CreateNearestDocSectionTool"/>.</summary>
    public const string NearestDocSectionToolName = "nearest_doc_section";
    /// <summary>Tool name for <see cref="CreateCompareCorpusShiftTool"/>.</summary>
    public const string CompareCorpusShiftToolName = "compare_corpus_shift";

    const string InScopeDescription =
        "Geometric in-scope check: embeds the query and compares its k-th cosine distance to the indexed corpus against a member-population quantile cutoff. Returns isMember, distance, referenceCutoff, k, quantile, and semantics. Not a posterior.";
    const string OutliersDescription =
        "Geometric k-NN outlier scores over indexed corpus chunks (squared Euclidean distance to each row's k-th nearest other row). Larger means more isolated. Returns the top-N most isolated chunks with source metadata. Not a posterior.";
    const string NearestSectionDescription =
        "Geometric nearest reference routing: embeds the query and scores it against corpus rows grouped by label (AclGroup, falling back to Source), returning the winning label, margin, and best/second-best scores. Not a posterior.";
    const string ShiftDescription =
        "Permutation-calibrated RBF MMD population-shift test between two named corpus groups (AclGroup slices). Returns shifted, pValue, effectSize, permutations, bandwidth, alpha, and test. p-value is not P(shifted); not a posterior.";

    /// <summary>
    /// Creates all corpus-bound SpaceOps MEAI tools over a frame.
    /// </summary>
    /// <param name="frame">Frame containing an embedding column and optional metadata columns.</param>
    /// <param name="embedQuery">Embeds query text into a float vector. Returning null/empty throws at tool invocation.</param>
    /// <param name="options">Tool options. When null, defaults are used.</param>
    public static IReadOnlyList<AIFunction> CreateAll(
        NivaraFrame frame,
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        CorpusSpaceOpsOptions? options)
    {
        options ??= new CorpusSpaceOpsOptions();
        return CreateAll(
            frame,
            embedQuery,
            embeddingColumnName: options.EmbeddingColumnName,
            aclGroupFilter: options.AclGroupFilter,
            defaultTopN: options.DefaultTopN,
            runtime: options.Runtime,
            chunkIdColumnName: options.ChunkIdColumnName,
            sourceColumnName: options.SourceColumnName,
            titleColumnName: options.TitleColumnName,
            aclGroupColumnName: options.AclGroupColumnName);
    }

    /// <summary>
    /// Creates all corpus-bound SpaceOps MEAI tools over a frame.
    /// </summary>
    /// <param name="frame">Frame containing an embedding column and optional metadata columns.</param>
    /// <param name="embedQuery">Embeds query text into a float vector. Returning null/empty throws at tool invocation.</param>
    /// <param name="embeddingColumnName">Embedding column name. Default: <c>Embedding</c>.</param>
    /// <param name="aclGroupFilter">Optional ACL group to restrict the working set (case-insensitive match against <paramref name="aclGroupColumnName"/>).</param>
    /// <param name="defaultTopN">Default number of outlier chunks returned when the tool caller does not specify <c>topN</c>.</param>
    /// <param name="runtime">Optional Silk runtime for GPU-accelerated membership/outlier/shift operations.</param>
    /// <param name="chunkIdColumnName">Metadata column for chunk id. Default: <c>ChunkId</c>.</param>
    /// <param name="sourceColumnName">Metadata column for source. Default: <c>Source</c>.</param>
    /// <param name="titleColumnName">Metadata column for title. Default: <c>Title</c>.</param>
    /// <param name="aclGroupColumnName">Metadata column for ACL group. Default: <c>AclGroup</c>.</param>
    public static IReadOnlyList<AIFunction> CreateAll(
        NivaraFrame frame,
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        string embeddingColumnName = "Embedding",
        string? aclGroupFilter = null,
        int defaultTopN = 5,
        SilkRuntime? runtime = null,
        string chunkIdColumnName = "ChunkId",
        string sourceColumnName = "Source",
        string titleColumnName = "Title",
        string aclGroupColumnName = "AclGroup")
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(embedQuery);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);
        if (defaultTopN < 1)
            throw new ArgumentOutOfRangeException(nameof(defaultTopN), defaultTopN, "defaultTopN must be >= 1.");

        var workingFrame = BuildWorkingSet(frame, embeddingColumnName, aclGroupFilter, aclGroupColumnName);

        return
        [
            CreateCheckQueryInScopeTool(workingFrame, embedQuery, embeddingColumnName, runtime),
            CreateFindOutlierChunksTool(workingFrame, embeddingColumnName, defaultTopN, runtime, chunkIdColumnName, sourceColumnName, titleColumnName, aclGroupColumnName),
            CreateNearestDocSectionTool(workingFrame, embedQuery, embeddingColumnName, aclGroupColumnName, sourceColumnName),
            CreateCompareCorpusShiftTool(workingFrame, embeddingColumnName, aclGroupColumnName, runtime)
        ];
    }

    /// <summary>Creates the <c>check_query_in_scope</c> corpus tool.</summary>
    public static AIFunction CreateCheckQueryInScopeTool(
        NivaraFrame frame,
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        string embeddingColumnName = "Embedding",
        SilkRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(embedQuery);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);

        return AIFunctionFactory.Create(
            async ([Description("The user query to check against the indexed corpus.")] string query,
                   [Description("Neighbour rank: 0 means min(10, memberCount - 1); otherwise 1 <= k < memberCount.")] int k = 0,
                   [Description("Cutoff quantile in [0, 1] over member self-distances.")] double quantile = 0.95,
                   CancellationToken cancellationToken = default) =>
            {
                var vector = await EmbedRequiredAsync(embedQuery, query, cancellationToken).ConfigureAwait(false);
                EnsureMinRows(frame, 2, "in-scope check");
                return runtime is null
                    ? SpaceOps.MembershipByKnnDistance(frame, embeddingColumnName, vector, k, quantile, cancellationToken: cancellationToken)
                    : SilkSpaceOps.MembershipByKnnDistance(runtime, frame, embeddingColumnName, vector, k, quantile, cancellationToken);
            },
            new AIFunctionFactoryOptions { Name = CheckQueryInScopeToolName, Description = InScopeDescription });
    }

    /// <summary>Creates the <c>find_outlier_chunks</c> corpus tool.</summary>
    public static AIFunction CreateFindOutlierChunksTool(
        NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        int defaultTopN = 5,
        SilkRuntime? runtime = null,
        string chunkIdColumnName = "ChunkId",
        string sourceColumnName = "Source",
        string titleColumnName = "Title",
        string aclGroupColumnName = "AclGroup")
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);
        if (defaultTopN < 1)
            throw new ArgumentOutOfRangeException(nameof(defaultTopN), defaultTopN, "defaultTopN must be >= 1.");

        return AIFunctionFactory.Create(
            ([Description("Neighbour rank (k-th nearest other row); must satisfy 1 <= k < row count.")] int k = 5,
             [Description("Maximum number of most-isolated chunks to return.")] int topN = -1,
             CancellationToken cancellationToken = default) =>
            {
                int take = topN > 0 ? topN : defaultTopN;
                EnsureMinRows(frame, 2, "outlier scoring");
                var result = runtime is null
                    ? SpaceOps.KnnOutlierScores(frame, embeddingColumnName, k, cancellationToken: cancellationToken)
                    : SilkSpaceOps.KnnOutlierScores(runtime, frame, embeddingColumnName, k, cancellationToken);
                var scores = result.Scores;
                if (scores.Count != frame.RowCount)
                    throw new InvalidOperationException($"Outlier score count ({scores.Count}) does not match frame row count ({frame.RowCount}).");

                var items = scores
                    .Select((score, row) => new { score, row })
                    .OrderByDescending(x => x.score)
                    .ThenBy(x => x.row)
                    .Take(Math.Min(take, scores.Count))
                    .Select((x, i) => new
                    {
                        rank = i + 1,
                        chunkId = GetStringColumnValue(frame, chunkIdColumnName, x.row),
                        source = GetStringColumnValue(frame, sourceColumnName, x.row),
                        title = GetStringColumnValue(frame, titleColumnName, x.row),
                        aclGroup = GetStringColumnValue(frame, aclGroupColumnName, x.row),
                        score = x.score
                    })
                    .ToArray();

                return new
                {
                    items,
                    semantics = result.Semantics
                };
            },
            new AIFunctionFactoryOptions { Name = FindOutlierChunksToolName, Description = OutliersDescription });
    }

    /// <summary>Creates the <c>nearest_doc_section</c> corpus tool.</summary>
    public static AIFunction CreateNearestDocSectionTool(
        NivaraFrame frame,
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        string embeddingColumnName = "Embedding",
        string aclGroupColumnName = "AclGroup",
        string sourceColumnName = "Source")
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(embedQuery);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);

        return AIFunctionFactory.Create(
            async ([Description("The user query to route to the nearest corpus section.")] string query,
                   [Description("Geometric score (cosine, dotProduct, or squaredEuclidean).")] string distance = "cosine",
                   CancellationToken cancellationToken = default) =>
            {
                var vector = await EmbedRequiredAsync(embedQuery, query, cancellationToken).ConfigureAwait(false);
                var labelColumn = ChooseLabelColumn(frame, aclGroupColumnName, sourceColumnName);
                if (labelColumn is null)
                    throw new InvalidOperationException("Nearest doc section needs at least two distinct labels (AclGroup or Source) in the indexed corpus.");

                return SpaceOps.NearestReference(frame, embeddingColumnName, labelColumn, vector, ParseDistance(distance));
            },
            new AIFunctionFactoryOptions { Name = NearestDocSectionToolName, Description = NearestSectionDescription });
    }

    /// <summary>Creates the <c>compare_corpus_shift</c> corpus tool.</summary>
    public static AIFunction CreateCompareCorpusShiftTool(
        NivaraFrame frame,
        string embeddingColumnName = "Embedding",
        string aclGroupColumnName = "AclGroup",
        SilkRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);
        ArgumentException.ThrowIfNullOrWhiteSpace(aclGroupColumnName);

        return AIFunctionFactory.Create(
            ([Description("First corpus group name (matched against AclGroup, case-insensitive).")] string groupA,
             [Description("Second corpus group name (matched against AclGroup, case-insensitive).")] string groupB,
             [Description("Positive finite RBF bandwidth (> 0).")] double bandwidth = 1.0,
             [Description("Number of permutations; must be >= 19.")] int permutations = 199,
             [Description("Seed for the deterministic permutation stream.")] int seed = 42,
             [Description("Significance threshold in (0, 1), exclusive.")] double alpha = 0.05,
             CancellationToken cancellationToken = default) =>
            {
                if (string.IsNullOrWhiteSpace(groupA))
                    throw new ArgumentException("groupA must not be empty.", nameof(groupA));
                if (string.IsNullOrWhiteSpace(groupB))
                    throw new ArgumentException("groupB must not be empty.", nameof(groupB));
                if (string.Equals(groupA.Trim(), groupB.Trim(), StringComparison.OrdinalIgnoreCase))
                    throw new ArgumentException("groupA and groupB must name different corpus groups.");

                var frameA = FilterByAclGroup(frame, groupA, aclGroupColumnName);
                var frameB = FilterByAclGroup(frame, groupB, aclGroupColumnName);
                if (frameA.RowCount < 2)
                    throw new ArgumentException($"Group '{groupA}' has {frameA.RowCount} indexed chunk(s); at least 2 are required for a population-shift test.", nameof(groupA));
                if (frameB.RowCount < 2)
                    throw new ArgumentException($"Group '{groupB}' has {frameB.RowCount} indexed chunk(s); at least 2 are required for a population-shift test.", nameof(groupB));

                return runtime is null
                    ? SpaceOps.PopulationShiftRbfMmd(frameA, frameB, embeddingColumnName, bandwidth, permutations, seed, alpha, cancellationToken: cancellationToken)
                    : SilkSpaceOps.PopulationShiftRbfMmd(runtime, frameA, frameB, embeddingColumnName, bandwidth, permutations, seed, alpha, cancellationToken: cancellationToken);
            },
            new AIFunctionFactoryOptions { Name = CompareCorpusShiftToolName, Description = ShiftDescription });
    }

    static NivaraFrame BuildWorkingSet(
        NivaraFrame frame,
        string embeddingColumnName,
        string? aclGroupFilter,
        string aclGroupColumnName)
    {
        if (!frame.HasColumn(embeddingColumnName))
            throw new ArgumentException($"Frame must contain an '{embeddingColumnName}' column.", nameof(frame));

        var embedding = frame.GetColumn<float[]>(embeddingColumnName);
        var keep = new List<int>(frame.RowCount);
        for (int i = 0; i < frame.RowCount; i++)
        {
            if (embedding.IsNull(i))
                continue;

            if (!string.IsNullOrEmpty(aclGroupFilter))
            {
                var group = GetStringColumnValue(frame, aclGroupColumnName, i);
                if (!string.Equals(group, aclGroupFilter, StringComparison.OrdinalIgnoreCase))
                    continue;
            }

            keep.Add(i);
        }

        if (keep.Count == frame.RowCount)
            return frame;

        if (keep.Count == 0)
            throw new InvalidOperationException("No indexed chunks with non-null embeddings are available for SpaceOps tools. Rebuild the index or relax the ACL filter.");

        var mask = new bool[frame.RowCount];
        foreach (var i in keep)
            mask[i] = true;

        return frame.FilterByMask(NivaraColumn.Create(mask));
    }

    static string? GetStringColumnValue(NivaraFrame frame, string columnName, int row)
    {
        if (!frame.HasColumn(columnName))
            return null;
        var col = frame.GetColumn<string>(columnName);
        return col.IsNull(row) ? null : col[row];
    }

    static NivaraFrame FilterByAclGroup(NivaraFrame frame, string group, string aclGroupColumnName)
    {
        if (!frame.HasColumn(aclGroupColumnName))
            throw new InvalidOperationException($"Corpus frame has no '{aclGroupColumnName}' column; cannot compare groups.");

        var col = frame.GetColumn<string>(aclGroupColumnName);
        var mask = new bool[frame.RowCount];
        int count = 0;
        for (int i = 0; i < frame.RowCount; i++)
        {
            bool match = !col.IsNull(i) && string.Equals(col[i], group, StringComparison.OrdinalIgnoreCase);
            mask[i] = match;
            if (match) count++;
        }

        if (count == 0)
            throw new ArgumentException($"No indexed chunks found for AclGroup '{group}'.", nameof(group));

        return frame.FilterByMask(NivaraColumn.Create(mask));
    }

    static string? ChooseLabelColumn(NivaraFrame frame, string aclGroupColumnName, string sourceColumnName)
    {
        if (HasAtLeastDistinctLabels(frame, aclGroupColumnName, 2))
            return aclGroupColumnName;
        if (HasAtLeastDistinctLabels(frame, sourceColumnName, 2))
            return sourceColumnName;
        return null;
    }

    static bool HasAtLeastDistinctLabels(NivaraFrame frame, string columnName, int minimum)
    {
        if (!frame.HasColumn(columnName))
            return false;

        var col = frame.GetColumn<string>(columnName);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < col.Length; i++)
        {
            if (col.IsNull(i))
                continue;
            seen.Add(col[i]);
            if (seen.Count >= minimum)
                return true;
        }

        return false;
    }

    static async Task<float[]> EmbedRequiredAsync(
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        string query,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(query))
            throw new ArgumentException("Query must not be empty.", nameof(query));

        var vector = await embedQuery(query, cancellationToken).ConfigureAwait(false);
        if (vector is null || vector.Length == 0)
            throw new InvalidOperationException("Embedding generator returned no vector for the query.");
        return vector;
    }

    static void EnsureMinRows(NivaraFrame frame, int minRows, string operation)
    {
        if (frame.RowCount < minRows)
            throw new InvalidOperationException($"The {operation} needs at least {minRows} indexed chunks with non-null embeddings, but found {frame.RowCount}.");
    }

    static VectorDistance ParseDistance(string? distance)
    {
        if (string.IsNullOrWhiteSpace(distance))
            return VectorDistance.Cosine;

        return distance.Trim().ToLowerInvariant() switch
        {
            "cosine" => VectorDistance.Cosine,
            "dot" or "dotproduct" or "dot_product" => VectorDistance.DotProduct,
            "squaredeuclidean" or "squared_euclidean" => VectorDistance.SquaredEuclidean,
            _ => throw new ArgumentException($"Unknown distance '{distance}'. Use cosine, dotProduct, or squaredEuclidean.", nameof(distance))
        };
    }
}

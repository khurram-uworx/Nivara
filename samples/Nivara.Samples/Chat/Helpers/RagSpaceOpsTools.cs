using Microsoft.Extensions.AI;
using Nivara;
using Nivara.AI;
using Nivara.Silk;
using System.ComponentModel;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// Factory methods that wrap <see cref="SpaceOps"/> geometric operations as
/// corpus-bound <see cref="AIFunction"/> tools over a loaded RAG index. Tools embed
/// query text via the index generator and operate on the index frame - no raw float
/// arrays - so an LLM can orchestrate corpus inspection through normal MEAI function calling.
/// </summary>
public static class RagSpaceOpsTools
{
    public const string CheckQueryInScopeToolName = "check_query_in_scope";
    public const string FindOutlierChunksToolName = "find_outlier_chunks";
    public const string NearestDocSectionToolName = "nearest_doc_section";
    public const string CompareCorpusShiftToolName = "compare_corpus_shift";

    const string InScopeDescription =
        "Geometric in-scope check: embeds the query and compares its k-th cosine distance to the indexed corpus against a member-population quantile cutoff. Returns isMember, distance, referenceCutoff, k, quantile, and semantics. Not a posterior.";
    const string OutliersDescription =
        "Geometric k-NN outlier scores over indexed corpus chunks (squared Euclidean distance to each row's k-th nearest other row). Larger means more isolated. Returns the top-N most isolated chunks with source metadata. Not a posterior.";
    const string NearestSectionDescription =
        "Geometric nearest reference routing: embeds the query and scores it against corpus rows grouped by label (AclGroup, falling back to Source), returning the winning label, margin, and best/second-best scores. Not a posterior.";
    const string ShiftDescription =
        "Permutation-calibrated RBF MMD population-shift test between two named corpus groups (AclGroup slices). Returns shifted, pValue, effectSize, permutations, bandwidth, alpha, and test. p-value is not P(shifted); not a posterior.";

    /// <summary>Creates corpus-bound tools over a loaded <see cref="RagIndex"/>.</summary>
    public static IReadOnlyList<AIFunction> CreateAll(RagIndex index, int defaultTopN = 5, SilkRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(index);
        if (index.Frame is null)
            throw new InvalidOperationException("RagIndex has no frame. Build the index with frame store (not --store inmemory) before creating SpaceOps tools.");

        return CreateAll(index.Frame, index.Chunks, (text, ct) => index.EmbedAsync(text, ct), index.AclGroupFilter, defaultTopN, runtime);
    }

    /// <summary>Creates corpus-bound tools over an explicit frame/chunk set. Intended for tests.</summary>
    public static IReadOnlyList<AIFunction> CreateAll(
        NivaraFrame frame,
        IReadOnlyList<RagChunk> chunks,
        Func<string, CancellationToken, Task<float[]?>> embedQuery,
        string? aclGroupFilter = null,
        int defaultTopN = 5,
        SilkRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(chunks);
        ArgumentNullException.ThrowIfNull(embedQuery);
        if (defaultTopN < 1)
            throw new ArgumentOutOfRangeException(nameof(defaultTopN), defaultTopN, "defaultTopN must be >= 1.");

        var (workingFrame, workingChunks) = BuildWorkingSet(frame, chunks, aclGroupFilter);

        return
        [
            CreateCheckQueryInScopeTool(workingFrame, embedQuery, runtime),
            CreateFindOutlierChunksTool(workingFrame, workingChunks, defaultTopN, runtime),
            CreateNearestDocSectionTool(workingFrame, embedQuery),
            CreateCompareCorpusShiftTool(workingFrame, runtime)
        ];
    }

    public static AIFunction CreateCheckQueryInScopeTool(NivaraFrame frame, Func<string, CancellationToken, Task<float[]?>> embedQuery, SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
            async ([Description("The user query to check against the indexed corpus.")] string query,
                   [Description("Neighbour rank: 0 means min(10, memberCount - 1); otherwise 1 <= k < memberCount.")] int k = 0,
                   [Description("Cutoff quantile in [0, 1] over member self-distances.")] double quantile = 0.95,
                   CancellationToken cancellationToken = default) =>
            {
                var vector = await EmbedRequiredAsync(embedQuery, query, cancellationToken).ConfigureAwait(false);
                EnsureMinRows(frame, 2, "in-scope check");
                return runtime is null
                    ? SpaceOps.MembershipByKnnDistance(frame, "Embedding", vector, k, quantile, cancellationToken: cancellationToken)
                    : SilkSpaceOps.MembershipByKnnDistance(runtime, frame, "Embedding", vector, k, quantile, cancellationToken);
            },
            new AIFunctionFactoryOptions { Name = CheckQueryInScopeToolName, Description = InScopeDescription });

    public static AIFunction CreateFindOutlierChunksTool(NivaraFrame frame, IReadOnlyList<RagChunk> chunks, int defaultTopN = 5, SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
            ([Description("Neighbour rank (k-th nearest other row); must satisfy 1 <= k < row count.")] int k = 5,
             [Description("Maximum number of most-isolated chunks to return.")] int topN = -1,
             CancellationToken cancellationToken = default) =>
            {
                int take = topN > 0 ? topN : defaultTopN;
                EnsureMinRows(frame, 2, "outlier scoring");
                var result = runtime is null
                    ? SpaceOps.KnnOutlierScores(frame, "Embedding", k, cancellationToken: cancellationToken)
                    : SilkSpaceOps.KnnOutlierScores(runtime, frame, "Embedding", k, cancellationToken);
                var scores = result.Scores;
                if (scores.Count != chunks.Count)
                    throw new InvalidOperationException($"Outlier score count ({scores.Count}) does not match chunk count ({chunks.Count}).");

                var items = scores
                    .Select((score, row) => new { score, row })
                    .OrderByDescending(x => x.score)
                    .ThenBy(x => x.row)
                    .Take(Math.Min(take, scores.Count))
                    .Select((x, i) => new
                    {
                        rank = i + 1,
                        chunkId = chunks[x.row].ChunkId,
                        source = chunks[x.row].Source,
                        title = chunks[x.row].Title,
                        aclGroup = chunks[x.row].AclGroup,
                        score = x.score
                    })
                    .ToArray();

                return new
                {
                    items,
                    semantics = "Geometric k-NN outlier scores (squared Euclidean distance to k-th nearest other row); larger means more isolated; not a posterior."
                };
            },
            new AIFunctionFactoryOptions { Name = FindOutlierChunksToolName, Description = OutliersDescription });

    public static AIFunction CreateNearestDocSectionTool(NivaraFrame frame, Func<string, CancellationToken, Task<float[]?>> embedQuery) =>
        AIFunctionFactory.Create(
            async ([Description("The user query to route to the nearest corpus section.")] string query,
                   [Description("Geometric score (cosine, dotProduct, or squaredEuclidean).")] string distance = "cosine",
                   CancellationToken cancellationToken = default) =>
            {
                var vector = await EmbedRequiredAsync(embedQuery, query, cancellationToken).ConfigureAwait(false);
                var labelColumn = ChooseLabelColumn(frame);
                if (labelColumn is null)
                    throw new InvalidOperationException("Nearest doc section needs at least two distinct labels (AclGroup or Source) in the indexed corpus.");

                return SpaceOps.NearestReference(frame, "Embedding", labelColumn, vector, ParseDistance(distance));
            },
            new AIFunctionFactoryOptions { Name = NearestDocSectionToolName, Description = NearestSectionDescription });

    public static AIFunction CreateCompareCorpusShiftTool(NivaraFrame frame, SilkRuntime? runtime = null) =>
        AIFunctionFactory.Create(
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

                var frameA = FilterByAclGroup(frame, groupA);
                var frameB = FilterByAclGroup(frame, groupB);
                if (frameA.RowCount < 2)
                    throw new ArgumentException($"Group '{groupA}' has {frameA.RowCount} indexed chunk(s); at least 2 are required for a population-shift test.", nameof(groupA));
                if (frameB.RowCount < 2)
                    throw new ArgumentException($"Group '{groupB}' has {frameB.RowCount} indexed chunk(s); at least 2 are required for a population-shift test.", nameof(groupB));

                return runtime is null
                    ? SpaceOps.PopulationShiftRbfMmd(frameA, frameB, "Embedding", bandwidth, permutations, seed, alpha, cancellationToken: cancellationToken)
                    : SilkSpaceOps.PopulationShiftRbfMmd(runtime, frameA, frameB, "Embedding", bandwidth, permutations, seed, alpha, cancellationToken: cancellationToken);
            },
            new AIFunctionFactoryOptions { Name = CompareCorpusShiftToolName, Description = ShiftDescription });

    static (NivaraFrame Frame, IReadOnlyList<RagChunk> Chunks) BuildWorkingSet(
        NivaraFrame frame,
        IReadOnlyList<RagChunk> chunks,
        string? aclGroupFilter)
    {
        if (frame.RowCount != chunks.Count)
            throw new ArgumentException($"Frame row count ({frame.RowCount}) must match chunk count ({chunks.Count}).", nameof(chunks));
        if (!frame.HasColumn("Embedding"))
            throw new ArgumentException("Frame must contain an 'Embedding' column.", nameof(frame));

        var keep = new List<int>(frame.RowCount);
        var embedding = frame.GetColumn<float[]>("Embedding");
        for (int i = 0; i < frame.RowCount; i++)
        {
            if (embedding.IsNull(i))
                continue;

            if (!string.IsNullOrEmpty(aclGroupFilter))
            {
                var group = GetStringColumnValue(frame, "AclGroup", i);
                if (!string.Equals(group, aclGroupFilter, StringComparison.Ordinal))
                    continue;
            }

            keep.Add(i);
        }

        if (keep.Count == frame.RowCount)
            return (frame, chunks);

        if (keep.Count == 0)
            throw new InvalidOperationException("No indexed chunks with non-null embeddings are available for SpaceOps tools. Rebuild the index or relax the ACL filter.");

        var mask = new bool[frame.RowCount];
        foreach (var i in keep)
            mask[i] = true;

        var filteredFrame = frame.FilterByMask(NivaraColumn.Create(mask));
        var filteredChunks = keep.Select(i => chunks[i]).ToArray();
        return (filteredFrame, filteredChunks);
    }

    static string? GetStringColumnValue(NivaraFrame frame, string columnName, int row)
    {
        if (!frame.HasColumn(columnName))
            return null;
        var col = frame.GetColumn<string>(columnName);
        return col.IsNull(row) ? null : col[row];
    }

    static NivaraFrame FilterByAclGroup(NivaraFrame frame, string group)
    {
        if (!frame.HasColumn("AclGroup"))
            throw new InvalidOperationException("Corpus frame has no 'AclGroup' column; cannot compare groups.");

        var col = frame.GetColumn<string>("AclGroup");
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

    static string? ChooseLabelColumn(NivaraFrame frame)
    {
        if (HasAtLeastDistinctLabels(frame, "AclGroup", 2))
            return "AclGroup";
        if (HasAtLeastDistinctLabels(frame, "Source", 2))
            return "Source";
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


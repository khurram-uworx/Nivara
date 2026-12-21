using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// Thin sample adapter that binds <see cref="CorpusSpaceOpsAIFunctions"/> (supported package
/// surface) to the sample <see cref="RagIndex"/> / <see cref="RagChunk"/> model.
/// </summary>
public static class RagSpaceOpsTools
{
    public const string CheckQueryInScopeToolName = CorpusSpaceOpsAIFunctions.CheckQueryInScopeToolName;
    public const string FindOutlierChunksToolName = CorpusSpaceOpsAIFunctions.FindOutlierChunksToolName;
    public const string NearestDocSectionToolName = CorpusSpaceOpsAIFunctions.NearestDocSectionToolName;
    public const string CompareCorpusShiftToolName = CorpusSpaceOpsAIFunctions.CompareCorpusShiftToolName;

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
        ArgumentNullException.ThrowIfNull(chunks);
        if (frame.RowCount != chunks.Count)
            throw new ArgumentException($"Frame row count ({frame.RowCount}) must match chunk count ({chunks.Count}).", nameof(chunks));

        return CorpusSpaceOpsAIFunctions.CreateAll(
            frame,
            embedQuery,
            embeddingColumnName: "Embedding",
            aclGroupFilter: aclGroupFilter,
            defaultTopN: defaultTopN,
            runtime: runtime,
            chunkIdColumnName: "ChunkId",
            sourceColumnName: "Source",
            titleColumnName: "Title",
            aclGroupColumnName: "AclGroup");
    }

    public static AIFunction CreateCheckQueryInScopeTool(NivaraFrame frame, Func<string, CancellationToken, Task<float[]?>> embedQuery, SilkRuntime? runtime = null) =>
        CorpusSpaceOpsAIFunctions.CreateCheckQueryInScopeTool(frame, embedQuery, "Embedding", runtime);

    public static AIFunction CreateFindOutlierChunksTool(NivaraFrame frame, IReadOnlyList<RagChunk> chunks, int defaultTopN = 5, SilkRuntime? runtime = null)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        if (frame.RowCount != chunks.Count)
            throw new ArgumentException($"Frame row count ({frame.RowCount}) must match chunk count ({chunks.Count}).", nameof(chunks));
        return CorpusSpaceOpsAIFunctions.CreateFindOutlierChunksTool(frame, "Embedding", defaultTopN, runtime, "ChunkId", "Source", "Title", "AclGroup");
    }

    public static AIFunction CreateNearestDocSectionTool(NivaraFrame frame, Func<string, CancellationToken, Task<float[]?>> embedQuery) =>
        CorpusSpaceOpsAIFunctions.CreateNearestDocSectionTool(frame, embedQuery, "Embedding", "AclGroup", "Source");

    public static AIFunction CreateCompareCorpusShiftTool(NivaraFrame frame, SilkRuntime? runtime = null) =>
        CorpusSpaceOpsAIFunctions.CreateCompareCorpusShiftTool(frame, "Embedding", "AclGroup", runtime);
}

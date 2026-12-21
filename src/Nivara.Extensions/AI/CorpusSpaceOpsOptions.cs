using Nivara.Silk;

namespace Nivara.AI;

/// <summary>
/// Options for corpus-bound <see cref="CorpusSpaceOpsAIFunctions"/> tool creation..
/// </summary>
public sealed record CorpusSpaceOpsOptions
{
    /// <summary>Embedding column name. Default: <c>Embedding</c>.</summary>
    public string EmbeddingColumnName { get; init; } = "Embedding";

    /// <summary>Optional ACL group to restrict the working set (case-insensitive match against <see cref="AclGroupColumnName"/>).</summary>
    public string? AclGroupFilter { get; init; }

    /// <summary>Default number of outlier chunks returned when the tool caller does not specify <c>topN</c>.</summary>
    public int DefaultTopN { get; init; } = 5;

    /// <summary>Optional Silk runtime for GPU-accelerated membership/outlier/shift operations.</summary>
    public SilkRuntime? Runtime { get; init; }

    /// <summary>Metadata column for chunk id. Default: <c>ChunkId</c>.</summary>
    public string ChunkIdColumnName { get; init; } = "ChunkId";

    /// <summary>Metadata column for source. Default: <c>Source</c>.</summary>
    public string SourceColumnName { get; init; } = "Source";

    /// <summary>Metadata column for title. Default: <c>Title</c>.</summary>
    public string TitleColumnName { get; init; } = "Title";

    /// <summary>Metadata column for ACL group. Default: <c>AclGroup</c>.</summary>
    public string AclGroupColumnName { get; init; } = "AclGroup";
}

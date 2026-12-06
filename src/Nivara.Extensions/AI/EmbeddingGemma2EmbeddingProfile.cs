namespace Nivara.AI;

/// <summary>
/// Pinned embedding profile for EmbeddingGemma-2-270m (text-only). Captures the fields that
/// determine vector compatibility so VDM/RAG stores can detect mismatches (Venn lesson).
/// </summary>
public sealed record EmbeddingGemma2EmbeddingProfile
{
    /// <summary>Hugging Face model id.</summary>
    public string ModelId { get; init; } = "google/embeddinggemma-2";

    /// <summary>Pinned model revision/commit (set when weights are resolved; "unknown" if not pinned).</summary>
    public string Revision { get; init; } = "unknown";

    /// <summary>Output embedding dimension (after projection/truncation; 768 is the model default).</summary>
    public int Dimension { get; init; } = 768;

    /// <summary>Pooling mode applied over token hidden states.</summary>
    public string Pooling { get; init; } = "mean";

    /// <summary>Whether prompt tokens are included in pooling (matches sentence-transformers config).</summary>
    public bool IncludePrompt { get; init; } = true;

    /// <summary>Whether the final vector is L2-normalized.</summary>
    public bool Normalize { get; init; } = true;

    /// <summary>Named prompt/prefix id used to format inputs.</summary>
    public string PromptName { get; init; } = "SearchDocument";

    /// <summary>Prompt template used to format inputs ({content} placeholder).</summary>
    public string PromptTemplate { get; init; } = "title: none | text: {content}";

    /// <summary>Maximum sequence length used by the embedder.</summary>
    public int MaxSequenceLength { get; init; } = 512;

    /// <summary>Backend used to produce the embedding (e.g. silk-opencl).</summary>
    public string Backend { get; init; } = "silk-opencl";

    /// <summary>Stable profile tag for storage/compatibility checks.</summary>
    public string Tag =>
        $"{ModelId}@{Revision}|d={Dimension}|pool={Pooling}|prompt={PromptName}|max={MaxSequenceLength}|norm={(Normalize ? "l2" : "none")}";

    /// <summary>Formats text using the pinned prompt template.</summary>
    public string FormatPrompt(string content)
    {
        ArgumentNullException.ThrowIfNull(content);
        return PromptTemplate.Replace("{content}", content, StringComparison.Ordinal);
    }

    /// <summary>Default profile for document/index-side embeddings (VDM evidence).</summary>
    public static EmbeddingGemma2EmbeddingProfile SearchDocument(string revision = "unknown", int maxSequenceLength = 512, string backend = "silk-opencl") =>
        new()
        {
            Revision = revision,
            PromptName = "SearchDocument",
            PromptTemplate = "title: none | text: {content}",
            MaxSequenceLength = maxSequenceLength,
            Backend = backend,
        };

    /// <summary>Default profile for query-side embeddings.</summary>
    public static EmbeddingGemma2EmbeddingProfile SearchQuery(string revision = "unknown", int maxSequenceLength = 512, string backend = "silk-opencl") =>
        new()
        {
            Revision = revision,
            PromptName = "SearchQuery",
            PromptTemplate = "task: search result | query: {content}",
            MaxSequenceLength = maxSequenceLength,
            Backend = backend,
        };
}

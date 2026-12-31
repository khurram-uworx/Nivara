namespace Nivara.AI;

/// <summary>
/// Identifies the embedded GGUF tokenizer kind reported by <see cref="GgufModelProbe"/>.
/// </summary>
public enum GgufEmbeddedTokenizerKind
{
    /// <summary>No embedded tokenizer metadata was detected.</summary>
    None = 0,

    /// <summary>GPT-2 style byte-level BPE tokenizer metadata (<c>tokenizer.ggml.model=gpt2</c>).</summary>
    Gpt2Bpe = 1,

    /// <summary>Llama/SentencePiece tokenizer metadata (<c>tokenizer.ggml.model=llama</c>, tokens+scores+token_type).</summary>
    LlamaSentencePiece = 2,
}

/// <summary>
/// Describes whether a GGUF file carries embedded tokenizer metadata that Nivara can use for local chat.
/// </summary>
/// <param name="Kind">Detected embedded tokenizer kind.</param>
/// <param name="IsSupported">Whether Nivara can build a tokenizer from the embedded metadata.</param>
/// <param name="Reason">Human-readable reason, especially for missing/unsupported metadata.</param>
/// <param name="Model">Raw <c>tokenizer.ggml.model</c> value when present.</param>
/// <param name="Pre">Raw <c>tokenizer.ggml.pre</c> value when present.</param>
public sealed record GgufEmbeddedTokenizerCapability(
    GgufEmbeddedTokenizerKind Kind,
    bool IsSupported,
    string Reason,
    string? Model = null,
    string? Pre = null)
{
    /// <summary>Gets a capability indicating no embedded tokenizer metadata was detected.</summary>
    public static GgufEmbeddedTokenizerCapability Missing { get; } =
        new(GgufEmbeddedTokenizerKind.None, false, "missing embedded GGUF tokenizer metadata (tokenizer.ggml.model/tokens/merges not present)");
}

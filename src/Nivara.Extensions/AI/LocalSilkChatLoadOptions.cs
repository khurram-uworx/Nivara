namespace Nivara.AI;

/// <summary>
/// Options for loading a local Llama-family model into a runnable Silk chat bundle.
/// </summary>
public sealed record LocalSilkChatLoadOptions
{
    /// <summary>Path to a <c>.gguf</c> model file or an HF model directory.</summary>
    public required string ModelPath { get; init; }

    /// <summary>
    /// HF tokenizer/config directory. Required for GGUF models in Phase 1 because GGUF-embedded tokenizer
    /// extraction is not supported; ignored when <see cref="ModelPath"/> is an HF directory (the model
    /// directory is used).
    /// </summary>
    public string? TokenizerPath { get; init; }

    /// <summary>
    /// Chat template override: <c>auto</c> (default), <c>qwen</c>, or <c>llama</c>.
    /// </summary>
    public string Template { get; init; } = "auto";

    /// <summary>
    /// When true (Phase 1 default), loading fails loudly if Silk/OpenCL cannot run the model.
    /// </summary>
    public bool RequireSilk { get; init; } = true;
}

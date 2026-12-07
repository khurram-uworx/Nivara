using Microsoft.Extensions.AI;

namespace Nivara.Samples.Chat.Helpers;

/// <summary>
/// Identifies a selected embedder for logging and cache identity.
/// </summary>
/// <param name="Kind">Canonical embedder kind (<c>minilm</c> or <c>embeddinggemma2</c>).</param>
/// <param name="ModelDir">Resolved model directory.</param>
/// <param name="DisplayName">Human-readable model/backend name.</param>
/// <param name="Dimension">Embedding dimension.</param>
/// <param name="Backend">Backend label (<c>cpu</c> or <c>silk</c>).</param>
/// <param name="ModelId">Stable model identifier used for cache identity.</param>
public sealed record EmbedderInfo(
    string Kind,
    string ModelDir,
    string DisplayName,
    int Dimension,
    string Backend,
    string ModelId);

/// <summary>
/// Creates embedder generators for chat samples. Shared by CLI and RAG/MultiView helpers so
/// embedder selection stays consistent and model-missing failures stay explicit.
/// </summary>
public static class ChatEmbedderFactory
{
    public const string MiniLmKind = "minilm";
    public const string EmbeddingGemma2Kind = "embeddinggemma2";

    public static (IEmbeddingGenerator<string, Embedding<float>> Generator, EmbedderInfo Info) Create(
        string? kind,
        string? modelDir,
        bool useSilk)
    {
        var canonicalKind = CanonicalKind(kind);
        var resolvedModelDir = ResolveModelDir(canonicalKind, modelDir);
        var backend = useSilk ? "silk" : "cpu";

        if (canonicalKind == EmbeddingGemma2Kind)
        {
            ValidateModelDir(resolvedModelDir, "EmbeddingGemma-2 weights", $"hf download google/embeddinggemma-2 --local-dir \"{resolvedModelDir}\"");
            var generator = EmbeddingGemma2Embedder.CreateGenerator(resolvedModelDir, useSilk: useSilk);
            var info = new EmbedderInfo(
                canonicalKind,
                resolvedModelDir,
                useSilk ? "EmbeddingGemma2-270m (Silk/OpenCL)" : "EmbeddingGemma2-270m (CPU)",
                Dimension: 768,
                Backend: backend,
                ModelId: "google/embeddinggemma-2");
            return (generator, info);
        }

        if (canonicalKind == MiniLmKind)
        {
            ValidateModelDir(resolvedModelDir, "MiniLM weights", null);
            var generator = MiniLMEmbedder.CreateGenerator(resolvedModelDir, useSilk);
            var info = new EmbedderInfo(
                canonicalKind,
                resolvedModelDir,
                useSilk ? "MiniLM (Silk)" : "MiniLM (CPU)",
                Dimension: 384,
                Backend: backend,
                ModelId: "sentence-transformers/all-MiniLM-L6-v2");
            return (generator, info);
        }

        throw new ArgumentException($"Unknown embedder '{kind}'. Use --embedder minilm|embeddinggemma2.", nameof(kind));
    }

    public static string CanonicalKind(string? kind)
    {
        if (string.IsNullOrWhiteSpace(kind))
            throw new ArgumentException("Missing required --embedder. Choose one: --embedder minilm | --embedder embeddinggemma2 (use --embedder-model-dir to override the default samples/data/<model> location).", nameof(kind));

        if (kind.Equals(MiniLmKind, StringComparison.OrdinalIgnoreCase))
            return MiniLmKind;
        if (kind.Equals(EmbeddingGemma2Kind, StringComparison.OrdinalIgnoreCase) || kind.Equals("gemma", StringComparison.OrdinalIgnoreCase))
            return EmbeddingGemma2Kind;

        throw new ArgumentException($"Unknown embedder '{kind}'. Use --embedder minilm|embeddinggemma2.", nameof(kind));
    }

    public static string ResolveModelDir(string canonicalKind, string? modelDir)
    {
        if (!string.IsNullOrWhiteSpace(modelDir))
            return modelDir;

        var repoRoot = SampleRepoPaths.GetRepoRoot();
        return canonicalKind == EmbeddingGemma2Kind
            ? Path.Combine(repoRoot, "samples", "data", "embeddinggemma2")
            : Path.Combine(repoRoot, "samples", "data", "minilm");
    }

    static void ValidateModelDir(string modelDir, string label, string? downloadHint)
    {
        if (Directory.Exists(modelDir) && File.Exists(Path.Combine(modelDir, "model.safetensors")))
            return;

        var hint = downloadHint is null
            ? "No fallback; use --embedder hash only where explicitly supported."
            : $"Download with: {downloadHint}";
        throw new DirectoryNotFoundException($"{label} not found at: {modelDir}. {hint}");
    }
}

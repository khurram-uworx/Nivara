using Microsoft.Extensions.AI;
using Nivara.Samples;

namespace Nivara.Samples.Chat.Helpers;

static class EmbedderFactory
{
    public static (IEmbeddingGenerator<string, Embedding<float>> Generator, string Name, int Dims) Create(bool useSilk)
    {
        var args = Environment.GetCommandLineArgs();
        string embedder = SampleArgs.Require(args, "--embedder",
            "Missing required --embedder. Choose one: --embedder minilm | --embedder embeddinggemma2 (use --embedder-model-dir to override the default samples/data/<model> location).");

        string repoRoot = GetRepoRoot();
        string defaultDir = embedder.Equals("embeddinggemma2", StringComparison.OrdinalIgnoreCase) || embedder.Equals("gemma", StringComparison.OrdinalIgnoreCase)
            ? Path.Combine(repoRoot, "samples", "data", "embeddinggemma2")
            : Path.Combine(repoRoot, "samples", "data", "minilm");
        string modelDir = SampleArgs.Get(args, "--embedder-model-dir") ?? SampleArgs.Get(args, "--model-dir") ?? defaultDir;

        if (embedder.Equals("embeddinggemma2", StringComparison.OrdinalIgnoreCase) || embedder.Equals("gemma", StringComparison.OrdinalIgnoreCase))
        {
            if (!Directory.Exists(modelDir) || !File.Exists(Path.Combine(modelDir, "model.safetensors")))
                throw new DirectoryNotFoundException($"EmbeddingGemma-2 weights not found at: {modelDir}. Download with: hf download google/embeddinggemma-2 --local-dir \"{modelDir}\"");
            var gen = EmbeddingGemma2Embedder.CreateGenerator(modelDir, useSilk: useSilk);
            return (gen, useSilk ? "EmbeddingGemma2-270m (Silk/OpenCL)" : "EmbeddingGemma2-270m (CPU)", 768);
        }

        if (embedder.Equals("minilm", StringComparison.OrdinalIgnoreCase))
        {
            if (!Directory.Exists(modelDir) || !File.Exists(Path.Combine(modelDir, "model.safetensors")))
                throw new DirectoryNotFoundException($"MiniLM weights not found at: {modelDir}. No fallback; use --embedder hash only where explicitly supported.");
            var gen = MiniLMEmbedder.CreateGenerator(modelDir, useSilk);
            return (gen, useSilk ? "MiniLM (Silk)" : "MiniLM (CPU)", 384);
        }

        throw new ArgumentException($"Unknown embedder '{embedder}'. Use --embedder minilm|embeddinggemma2.");
    }

    static string GetRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
            dir = dir.Parent;
        return dir?.FullName ?? Directory.GetCurrentDirectory();
    }
}

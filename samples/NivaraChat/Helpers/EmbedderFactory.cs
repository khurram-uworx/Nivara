using Microsoft.Extensions.AI;
using Nivara.Samples;

namespace Nivara.Samples.Chat.Helpers;

static class EmbedderFactory
{
    public static (IEmbeddingGenerator<string, Embedding<float>> Generator, string Name, int Dims) Create(bool useSilk)
    {
        var selection = CreateSelection(useSilk, required: true);
        return (selection.Generator, selection.Info.DisplayName, selection.Info.Dimension);
    }

    public static (IEmbeddingGenerator<string, Embedding<float>> Generator, EmbedderInfo Info) CreateSelection(
        bool useSilk,
        bool required = true,
        string? defaultKind = null)
    {
        var args = Environment.GetCommandLineArgs();
        var embedder = SampleArgs.Get(args, "--embedder");
        if (string.IsNullOrWhiteSpace(embedder))
        {
            if (required)
            {
                _ = SampleArgs.Require(args, "--embedder",
                    "Missing required --embedder. Choose one: --embedder minilm | --embedder embeddinggemma2 (use --embedder-model-dir to override the default samples/data/<model> location).");
            }

            if (string.IsNullOrWhiteSpace(defaultKind))
                throw new ArgumentException("Missing required --embedder. Choose one: --embedder minilm | --embedder embeddinggemma2 (use --embedder-model-dir to override the default samples/data/<model> location).");

            embedder = defaultKind;
        }

        string? modelDir = SampleArgs.Get(args, "--embedder-model-dir") ?? SampleArgs.Get(args, "--model-dir");
        return ChatEmbedderFactory.Create(embedder, modelDir, useSilk);
    }
}

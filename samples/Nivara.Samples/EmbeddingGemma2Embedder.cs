using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;

namespace Nivara.Samples;

/// <summary>
/// EmbeddingGemma-2-270m (text-only) embedding factory. Supports CPU and Silk/OpenCL paths.
/// </summary>
public static class EmbeddingGemma2Embedder
{
    public sealed class Handle : IDisposable
    {
        public Func<string, float[]> Embed { get; }
        public Func<IEnumerable<string>, float[][]> EmbedBatch { get; }
        public int Dimension { get; }
        public EmbeddingGemma2EmbeddingProfile Profile { get; }
        private readonly IDisposable? lifetime;

        public Handle(
            Func<string, float[]> embed,
            Func<IEnumerable<string>, float[][]> embedBatch,
            int dimension,
            EmbeddingGemma2EmbeddingProfile profile,
            IDisposable? lifetime)
        {
            Embed = embed;
            EmbedBatch = embedBatch;
            Dimension = dimension;
            Profile = profile;
            this.lifetime = lifetime;
        }

        public void Dispose() => lifetime?.Dispose();
    }

    public static IEmbeddingGenerator<string, Embedding<float>> CreateGenerator(
        string modelDir,
        bool useSilk,
        EmbeddingGemma2EmbeddingProfile? profile = null,
        int maxSeqLen = 512,
        string revision = "unknown",
        EmbeddingGemma2EmbeddingTableResidency embeddingResidency = EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
    {
        var handle = useSilk
            ? CreateSilk(modelDir, profile, maxSeqLen, revision, embeddingResidency)
            : CreateCpu(modelDir, profile, maxSeqLen, revision);
        return new EmbeddingGeneratorHandle(handle, useSilk);
    }

    public static Handle CreateSilk(
        string modelDir,
        EmbeddingGemma2EmbeddingProfile? profile = null,
        int maxSeqLen = 512,
        string revision = "unknown",
        EmbeddingGemma2EmbeddingTableResidency embeddingResidency = EmbeddingGemma2EmbeddingTableResidency.DeviceResident)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        var tokenizer = EmbeddingGemma2Tokenizer.LoadFromDirectory(modelDir);
        var session = SilkEmbeddingGemma2Session.Open(modelDir, maxSeqLen: maxSeqLen, revision: revision, embeddingResidency: embeddingResidency);
        profile ??= session.Profile;

        float[] EmbedOne(string text)
        {
            var formatted = profile.FormatPrompt(text ?? string.Empty);
            var (ids, mask, _) = tokenizer.EncodePadded(formatted, maxSeqLen);
            return session.Embed(ids, mask, maxSeqLen);
        }

        float[][] EmbedMany(IEnumerable<string> texts)
        {
            var input = texts?.ToList() ?? [];
            var result = new float[input.Count][];
            for (int i = 0; i < input.Count; i++)
            {
                var text = input[i];
                if (string.IsNullOrWhiteSpace(text)) { result[i] = []; continue; }
                result[i] = EmbedOne(text);
            }
            return result;
        }

        return new Handle(EmbedOne, EmbedMany, session.EmbeddingDimension, profile, session);
    }

    public static Handle CreateCpu(
        string modelDir,
        EmbeddingGemma2EmbeddingProfile? profile = null,
        int maxSeqLen = 512,
        string revision = "unknown")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        var session = EmbeddingGemma2CpuSession.Open(modelDir, maxSeqLen, revision);
        profile ??= session.Profile;

        float[] EmbedOne(string text) => session.Embed(text ?? string.Empty);

        float[][] EmbedMany(IEnumerable<string> texts)
        {
            var input = texts?.ToList() ?? [];
            var result = new float[input.Count][];
            for (int i = 0; i < input.Count; i++)
            {
                var text = input[i];
                if (string.IsNullOrWhiteSpace(text)) { result[i] = []; continue; }
                result[i] = session.Embed(text);
            }
            return result;
        }

        return new Handle(EmbedOne, EmbedMany, session.EmbeddingDimension, profile, session);
    }

    sealed class EmbeddingGeneratorHandle : IEmbeddingGenerator<string, Embedding<float>>, IDisposable
    {
        readonly Handle handle;
        readonly NivaraEmbeddingGenerator<string> inner;

        public EmbeddingGeneratorHandle(Handle handle, bool useSilk)
        {
            this.handle = handle;
            inner = new NivaraEmbeddingGenerator<string>(
                handle.Embed,
                handle.EmbedBatch,
                handle.Dimension,
                useSilk ? "Nivara-EmbeddingGemma2 (Silk/OpenCL)" : "Nivara-EmbeddingGemma2 (CPU)",
                "google/embeddinggemma-2");
        }

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
            => inner.GenerateAsync(values, options, cancellationToken);

        public object? GetService(Type serviceType, object? serviceKey)
            => inner.GetService(serviceType, serviceKey);

        public void Dispose() => handle.Dispose();
    }
}

using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;

namespace Nivara.Samples;

/// <summary>
/// EmbeddingGemma-2-270m (text-only) embedding factory. Silk-first (OpenCL).
/// CPU backport is tracked as a follow-up issue.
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
        int maxSeqLen = 512)
    {
        if (!useSilk)
        {
            throw new NotSupportedException(
                "EmbeddingGemma-2 CPU embedder is not implemented yet (Silk-first). " +
                "Use useSilk:true, or track the CPU backport follow-up issue in docs/TODO.md / GitHub issues log.");
        }

        var handle = CreateSilk(modelDir, profile, maxSeqLen);
        return new SilkEmbeddingGenerator(handle);
    }

    public static Handle CreateSilk(
        string modelDir,
        EmbeddingGemma2EmbeddingProfile? profile = null,
        int maxSeqLen = 512)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        profile ??= EmbeddingGemma2EmbeddingProfile.SearchDocument(maxSequenceLength: maxSeqLen, backend: "silk-opencl");

        var tokenizer = EmbeddingGemma2Tokenizer.LoadFromDirectory(modelDir);
        var session = SilkEmbeddingGemma2Session.Open(modelDir, maxSeqLen: maxSeqLen);
        var lifetime = new CompositeDisposable(session);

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
                if (string.IsNullOrWhiteSpace(text))
                {
                    result[i] = [];
                    continue;
                }
                result[i] = EmbedOne(text);
            }
            return result;
        }

        return new Handle(EmbedOne, EmbedMany, session.EmbeddingDimension, profile, lifetime);
    }

    sealed class SilkEmbeddingGenerator : IEmbeddingGenerator<string, Embedding<float>>, IDisposable
    {
        readonly Handle handle;
        readonly NivaraEmbeddingGenerator<string> inner;

        public SilkEmbeddingGenerator(Handle handle)
        {
            this.handle = handle;
            inner = new NivaraEmbeddingGenerator<string>(
                handle.Embed,
                handle.EmbedBatch,
                handle.Dimension,
                "Nivara-EmbeddingGemma2 (Silk)",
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

    sealed class CompositeDisposable : IDisposable
    {
        readonly IDisposable a;
        public CompositeDisposable(IDisposable a) { this.a = a; }
        public void Dispose() => a.Dispose();
    }
}

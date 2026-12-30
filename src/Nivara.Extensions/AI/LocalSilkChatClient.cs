using Microsoft.Extensions.AI;
using System.Buffers;
using System.Runtime.CompilerServices;

namespace Nivara.AI;

/// <summary>
/// MEAI <see cref="IChatClient"/> adapter over a <see cref="LocalSilkChatBundle"/>.
/// Keeps the bundle as the low-level runtime seam while exposing the idiomatic
/// chat surface (history + GetResponseAsync/GetStreamingResponseAsync).
/// </summary>
public sealed class LocalSilkChatClient : IChatClient
{
    readonly LocalSilkChatBundle bundle;
    readonly int defaultMaxNewTokens;
    readonly float defaultTemperature;
    readonly float defaultTopP;
    readonly long? defaultSeed;
    readonly bool useKvCache;
    readonly object gate = new();
    readonly Random defaultRng;

    /// <summary>
    /// Initializes a new local Silk chat client.
    /// </summary>
    /// <param name="bundle">The loaded local Silk chat bundle.</param>
    /// <param name="maxNewTokens">Default maximum tokens to generate when <see cref="ChatOptions.MaxOutputTokens"/> is not set.</param>
    /// <param name="temperature">Default sampling temperature when <see cref="ChatOptions.Temperature"/> is not set. 0 means greedy.</param>
    /// <param name="topP">Default nucleus sampling cutoff when <see cref="ChatOptions.TopP"/> is not set.</param>
    /// <param name="seed">Default random seed when <see cref="ChatOptions.Seed"/> is not set.</param>
    /// <param name="useKvCache">Whether to use the model KV cache during generation.</param>
    public LocalSilkChatClient(
        LocalSilkChatBundle bundle,
        int maxNewTokens = 128,
        float? temperature = null,
        float? topP = null,
        long? seed = null,
        bool useKvCache = true)
    {
        ArgumentNullException.ThrowIfNull(bundle);
        this.bundle = bundle;
        defaultMaxNewTokens = maxNewTokens > 0 ? maxNewTokens : 1;
        defaultTemperature = temperature ?? 0f;
        defaultTopP = Math.Clamp(topP ?? 1f, 0f, 1f);
        defaultSeed = seed;
        this.useKvCache = useKvCache;
        defaultRng = CreateRandom(defaultSeed);
    }

    /// <inheritdoc />
    public ChatClientMetadata Metadata => new("Nivara", null, bundle.Spec.SourcePath);

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        if (serviceKey is not null) return null;
        if (serviceType == typeof(IChatClient)) return this;
        if (serviceType == typeof(LocalSilkChatClient)) return this;
        if (serviceType == typeof(LocalSilkChatBundle)) return bundle;
        if (serviceType == typeof(ChatClientMetadata)) return Metadata;
        return null;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        // Bundle owns runtime resources and may be shared/owned by the caller.
    }

    /// <inheritdoc />
    public Task<ChatResponse> GetResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var (maxNewTokens, temp, topP, rng) = ResolveOptions(options);
        var promptIds = EncodePrompt(messages);
        var text = new System.Text.StringBuilder();

        lock (gate)
        {
            foreach (var tokenId in Generate(promptIds, maxNewTokens, temp, topP, rng, cancellationToken))
                text.Append(bundle.DecodeToken(tokenId));
        }

        return Task.FromResult(new ChatResponse([new ChatMessage(ChatRole.Assistant, text.ToString())]));
    }

    /// <inheritdoc />
    public async IAsyncEnumerable<ChatResponseUpdate> GetStreamingResponseAsync(
        IEnumerable<ChatMessage> messages,
        ChatOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(messages);
        var (maxNewTokens, temp, topP, rng) = ResolveOptions(options);
        var promptIds = EncodePrompt(messages);

        lock (gate)
        {
            foreach (var tokenId in Generate(promptIds, maxNewTokens, temp, topP, rng, cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                yield return new ChatResponseUpdate(ChatRole.Assistant, bundle.DecodeToken(tokenId));
            }
        }

        await Task.CompletedTask;
    }

    int[] EncodePrompt(IEnumerable<ChatMessage> messages)
    {
        var prompt = bundle.RenderPrompt(messages, addGenerationPrompt: true);
        var ids = bundle.EncodePrompt(prompt);
        if (ids is int[] arr) return arr;
        var copy = new int[ids.Count];
        for (int i = 0; i < ids.Count; i++) copy[i] = ids[i];
        return copy;
    }

    (int MaxNewTokens, float Temperature, float TopP, Random Rng) ResolveOptions(ChatOptions? options)
    {
        int maxNewTokens = options?.MaxOutputTokens is > 0 ? options.MaxOutputTokens.Value : defaultMaxNewTokens;
        float temperature = options?.Temperature ?? defaultTemperature;
        float topP = Math.Clamp(options?.TopP ?? defaultTopP, 0f, 1f);
        long? seed = options?.Seed ?? defaultSeed;
        Random rng = options?.Seed is not null ? CreateRandom(seed) : defaultRng;
        return (maxNewTokens, temperature, topP, rng);
    }

    static Random CreateRandom(long? seed)
        => seed.HasValue ? new Random(unchecked((int)seed.Value)) : new Random(0);

    IEnumerable<int> Generate(int[] promptIds, int maxNewTokens, float temperature, float topP, Random rng, CancellationToken cancellationToken)
    {
        bool greedy = temperature <= 0f;
        int maxNew = maxNewTokens > 0 ? maxNewTokens : 1;

        if (useKvCache)
        {
            bundle.ResetCache();
            int seqLen = Math.Min(promptIds.Length, bundle.MaxPositionEmbeddings);
            if (seqLen < 1) seqLen = 1;
            int[] window = seqLen == promptIds.Length ? promptIds : promptIds.AsSpan(promptIds.Length - seqLen, seqLen).ToArray();

            int next;
            bool useArgmax = false;
            if (greedy)
            {
                var argmax = bundle.PrefillArgmax(window);
                if (argmax.HasValue)
                {
                    next = argmax.Value;
                    useArgmax = true;
                }
                else
                {
                    float[] logits = bundle.Prefill(window);
                    next = ArgMax(logits, Math.Min(bundle.VocabSize, logits.Length));
                }
            }
            else
            {
                float[] logits = bundle.Prefill(window);
                next = SampleToken(logits, bundle.VocabSize, temperature, topP, rng);
            }

            int position = window.Length;
            for (int generated = 0; generated < maxNew; generated++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (bundle.IsStopToken(next))
                    yield break;

                yield return next;

                if (useArgmax)
                {
                    int? argmax = bundle.DecodeCachedArgmax(next, position++);
                    if (argmax.HasValue)
                    {
                        next = argmax.Value;
                        continue;
                    }

                    float[] logits = bundle.DecodeCached(next, position - 1);
                    next = ArgMax(logits, Math.Min(bundle.VocabSize, logits.Length));
                    useArgmax = false;
                    continue;
                }

                float[] nextLogits = bundle.DecodeCached(next, position++);
                next = greedy
                    ? ArgMax(nextLogits, Math.Min(bundle.VocabSize, nextLogits.Length))
                    : SampleToken(nextLogits, bundle.VocabSize, temperature, topP, rng);
            }

            yield break;
        }

        var ids = new List<int>(promptIds);
        for (int generated = 0; generated < maxNew; generated++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int seqLen = Math.Min(ids.Count, bundle.MaxPositionEmbeddings);
            if (seqLen < 1) seqLen = 1;
            int[] window = ids.Count == seqLen ? ids.ToArray() : ids.GetRange(ids.Count - seqLen, seqLen).ToArray();

            int next;
            if (greedy)
            {
                int? argmax = bundle.LastLogitsArgmax(window);
                if (argmax.HasValue)
                    next = argmax.Value;
                else
                {
                    float[] logits = bundle.LastLogits(window);
                    next = ArgMax(logits, Math.Min(bundle.VocabSize, logits.Length));
                }
            }
            else
            {
                float[] logits = bundle.LastLogits(window);
                next = SampleToken(logits, bundle.VocabSize, temperature, topP, rng);
            }

            if (bundle.IsStopToken(next))
                yield break;

            ids.Add(next);
            yield return next;
        }
    }

    static int SampleToken(float[] logits, int vocabSize, float temperature, float topP, Random rng)
    {
        if (vocabSize <= 0 || logits.Length == 0) return 0;
        int vocab = Math.Min(vocabSize, logits.Length);
        if (temperature <= 0f)
            return ArgMax(logits, vocab);

        var exp = ArrayPool<double>.Shared.Rent(vocab);
        try
        {
            double max = logits[0];
            for (int i = 1; i < vocab; i++)
                if (logits[i] > max) max = logits[i];

            double sum = 0;
            for (int i = 0; i < vocab; i++)
            {
                double v = Math.Exp((logits[i] - max) / temperature);
                exp[i] = v;
                sum += v;
            }

            if (sum <= 0 || !double.IsFinite(sum))
                return ArgMax(logits, vocab);

            if (topP < 1f)
            {
                var pq = new PriorityQueue<int, double>(vocab);
                for (int i = 0; i < vocab; i++)
                    pq.Enqueue(i, -exp[i]);

                var nucleus = new List<int>(Math.Min(vocab, 64));
                double cum = 0;
                while (pq.Count > 0)
                {
                    int idx = pq.Dequeue();
                    nucleus.Add(idx);
                    cum += exp[idx];
                    if (cum >= topP) break;
                }

                if (nucleus.Count == 0)
                    return ArgMax(logits, vocab);

                double kept = 0;
                for (int i = 0; i < nucleus.Count; i++) kept += exp[nucleus[i]];
                double r = rng.NextDouble() * kept;
                double acc = 0;
                for (int i = 0; i < nucleus.Count; i++)
                {
                    acc += exp[nucleus[i]];
                    if (r <= acc) return nucleus[i];
                }

                return nucleus[0];
            }

            double rFull = rng.NextDouble() * sum;
            double accFull = 0;
            for (int i = 0; i < vocab; i++)
            {
                accFull += exp[i];
                if (rFull <= accFull) return i;
            }

            return vocab - 1;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(exp);
        }
    }

    static int ArgMax(float[] logits, int vocab)
    {
        int best = 0;
        float bestVal = logits[0];
        for (int i = 1; i < vocab; i++)
        {
            if (logits[i] > bestVal)
            {
                bestVal = logits[i];
                best = i;
            }
        }

        return best;
    }
}

/// <summary>
/// MEAI convenience extensions for <see cref="LocalSilkChatBundle"/>.
/// </summary>
public static class LocalSilkChatBundleExtensions
{
    /// <summary>
    /// Creates an <see cref="IChatClient"/> over this bundle.
    /// The returned client does not dispose the bundle; the caller owns bundle lifetime.
    /// </summary>
    public static IChatClient AsChatClient(
        this LocalSilkChatBundle bundle,
        int maxNewTokens = 128,
        float? temperature = null,
        float? topP = null,
        long? seed = null,
        bool useKvCache = true)
        => new LocalSilkChatClient(bundle, maxNewTokens, temperature, topP, seed, useKvCache);
}

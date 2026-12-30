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
        var ops = new CausalLmOps(
            Prefill: bundle.Prefill,
            Cached: bundle.DecodeCached,
            LastLogits: bundle.LastLogits,
            ResetCache: bundle.ResetCache,
            IsStopToken: bundle.IsStopToken,
            VocabSize: bundle.VocabSize,
            EosTokenId: bundle.StopTokenIds.Count > 0 ? bundle.StopTokenIds[0] : -1,
            MaxSequenceLength: bundle.MaxPositionEmbeddings,
            PrefillArgmax: bundle.PrefillArgmax,
            CachedArgmax: bundle.DecodeCachedArgmax,
            LastLogitsArgmax: bundle.LastLogitsArgmax);

        return CausalLmGenerator.Generate(
            ops, promptIds, maxNewTokens, temperature, topP, rng, useKvCache, cancellationToken);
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

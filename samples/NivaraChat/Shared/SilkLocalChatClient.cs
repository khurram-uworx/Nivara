using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Chat.Shared;

namespace NivaraChat.Shared;

/// <summary>
/// <see cref="IChatClient"/> adapter over a <see cref="LocalSilkChatBundle"/>.
/// </summary>
internal sealed class SilkLocalChatClient : CausalLmChatClientBase
{
    readonly LocalSilkChatBundle bundle;
    readonly TokenizePrefixCache tokenizeCache = new();

    public SilkLocalChatClient(
        LocalSilkChatBundle bundle,
        int maxNewTokens = 128,
        float? temperature = null,
        float? topP = null,
        int? seed = null,
        bool useKvCache = true)
        : base(temperature ?? 0f, Math.Clamp(topP ?? 1f, 0f, 1f), maxNewTokens, useKvCache, new Random(seed ?? 0))
    {
        ArgumentNullException.ThrowIfNull(bundle);
        this.bundle = bundle;
    }

    public override ChatClientMetadata? Metadata { get; } =
        new ChatClientMetadata("Nivara", null, "Local Silk chat bundle (Llama-family)");

    public int TokenizeCacheHits => tokenizeCache.Hits;

    public override void Dispose() => bundle.Dispose();

    protected override string RenderPrompt(IEnumerable<ChatMessage> messages)
        => bundle.RenderPrompt(messages, addGenerationPrompt: true);

    protected override IReadOnlyList<int> Encode(string prompt)
        => tokenizeCache.Encode(prompt, p => bundle.EncodePrompt(p));

    protected override string DecodeToken(int tokenId)
        => bundle.DecodeToken(tokenId);

    protected override string DecodeAll(IReadOnlyList<int> ids)
        => bundle.Decode(ids);

    protected override CausalLmOps BuildOps() => new(
        Prefill: w => bundle.Prefill(w),
        Cached: (t, p) => bundle.DecodeCached(t, p),
        LastLogits: w => bundle.LastLogits(w),
        ResetCache: bundle.ResetCache,
        IsStopToken: bundle.IsStopToken,
        VocabSize: bundle.VocabSize,
        EosTokenId: bundle.StopTokenIds.Count > 0 ? bundle.StopTokenIds[0] : -1,
        MaxSequenceLength: bundle.MaxPositionEmbeddings,
        PrefillArgmax: w => bundle.PrefillArgmax(w) ?? Argmax(bundle.Prefill(w)),
        CachedArgmax: (t, p) => bundle.DecodeCachedArgmax(t, p) ?? Argmax(bundle.DecodeCached(t, p)),
        LastLogitsArgmax: w => bundle.LastLogitsArgmax(w) ?? Argmax(bundle.LastLogits(w)));

    static int Argmax(float[] logits)
    {
        int best = 0;
        float bestVal = float.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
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

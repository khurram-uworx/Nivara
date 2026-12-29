using Microsoft.Extensions.AI;
using Nivara.Silk;

namespace Nivara.AI;

/// <summary>
/// A runnable local Silk chat bundle: capability-gated model spec, tokenizer, resolved template,
/// and a Silk/OpenCL session ready for causal-LM generation.
/// </summary>
public sealed class LocalSilkChatBundle : IDisposable
{
    readonly Action dispose;
    readonly Func<int[], float[]> prefill;
    readonly Func<int, int, float[]> cached;
    readonly Func<int[], float[]> lastLogits;
    readonly Action resetCache;
    readonly Func<int[], int>? prefillArgmax;
    readonly Func<int, int, int>? cachedArgmax;
    readonly Func<int[], int>? lastLogitsArgmax;
    readonly Func<int, bool> isStopToken;

    internal LocalSilkChatBundle(
        LocalLlamaModelSpec spec,
        LocalChatTemplateKind templateKind,
        Gpt2BpeTokenizer tokenizer,
        IReadOnlyList<int> stopTokenIds,
        int maxPositionEmbeddings,
        int vocabSize,
        string deviceDescription,
        Action dispose,
        Func<int[], float[]> prefill,
        Func<int, int, float[]> cached,
        Func<int[], float[]> lastLogits,
        Action resetCache,
        Func<int, bool> isStopToken,
        Func<int[], int>? prefillArgmax = null,
        Func<int, int, int>? cachedArgmax = null,
        Func<int[], int>? lastLogitsArgmax = null)
    {
        Spec = spec;
        TemplateKind = templateKind;
        Tokenizer = tokenizer;
        StopTokenIds = stopTokenIds;
        MaxPositionEmbeddings = maxPositionEmbeddings;
        VocabSize = vocabSize;
        DeviceDescription = deviceDescription;
        this.dispose = dispose;
        this.prefill = prefill;
        this.cached = cached;
        this.lastLogits = lastLogits;
        this.resetCache = resetCache;
        this.isStopToken = isStopToken;
        this.prefillArgmax = prefillArgmax;
        this.cachedArgmax = cachedArgmax;
        this.lastLogitsArgmax = lastLogitsArgmax;
    }

    /// <summary>Gets the normalized model spec.</summary>
    public LocalLlamaModelSpec Spec { get; }

    /// <summary>Gets the resolved chat template kind.</summary>
    public LocalChatTemplateKind TemplateKind { get; }

    /// <summary>Gets the tokenizer.</summary>
    public Gpt2BpeTokenizer Tokenizer { get; }

    /// <summary>Gets generation stop token ids.</summary>
    public IReadOnlyList<int> StopTokenIds { get; }

    /// <summary>Gets the model max position embeddings (context window).</summary>
    public int MaxPositionEmbeddings { get; }

    /// <summary>Gets vocab size.</summary>
    public int VocabSize { get; }

    /// <summary>Gets the Silk device description.</summary>
    public string DeviceDescription { get; }

    /// <summary>Renders a plain chat prompt using the resolved template.</summary>
    public string RenderPrompt(IEnumerable<ChatMessage> messages, bool addGenerationPrompt = true)
        => LocalChatTemplateResolver.RenderPrompt(TemplateKind, messages, addGenerationPrompt);

    /// <summary>Encodes a prompt with ChatML special-token awareness.</summary>
    public IReadOnlyList<int> EncodePrompt(string prompt)
    {
        ArgumentNullException.ThrowIfNull(prompt);
        var ids = new List<int>();
        int pos = 0;
        ReadOnlySpan<string> special = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"];
        while (pos < prompt.Length)
        {
            int bestIndex = prompt.Length;
            int bestSpecial = -1;
            for (int i = 0; i < special.Length; i++)
            {
                int idx = prompt.IndexOf(special[i], pos, StringComparison.Ordinal);
                if (idx >= 0 && idx < bestIndex)
                {
                    bestIndex = idx;
                    bestSpecial = i;
                }
            }

            if (bestSpecial < 0)
            {
                ids.AddRange(Tokenizer.Encode(prompt[pos..]));
                break;
            }

            if (bestIndex > pos)
                ids.AddRange(Tokenizer.Encode(prompt[pos..bestIndex]));

            int tokenId = Tokenizer.TokenId(special[bestSpecial]);
            if (tokenId < 0)
                throw new InvalidOperationException($"Tokenizer is missing required special token '{special[bestSpecial]}'.");
            ids.Add(tokenId);
            pos = bestIndex + special[bestSpecial].Length;
        }

        return ids;
    }

    /// <summary>Decodes token ids to text.</summary>
    public string Decode(IReadOnlyList<int> ids)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var text = new System.Text.StringBuilder();
        foreach (var id in ids)
            text.Append(Tokenizer.Decode([id]));
        return text.ToString();
    }

    /// <summary>Decodes one token id to text.</summary>
    public string DecodeToken(int tokenId) => Tokenizer.Decode([tokenId]);

    /// <summary>Returns true when the token is a configured stop token.</summary>
    public bool IsStopToken(int tokenId) => isStopToken(tokenId);

    /// <summary>Runs prefill and returns logits.</summary>
    public float[] Prefill(int[] promptIds) => prefill(promptIds);

    /// <summary>Runs cached decode and returns logits.</summary>
    public float[] DecodeCached(int tokenId, int position) => cached(tokenId, position);

    /// <summary>Runs a full forward and returns last-position logits.</summary>
    public float[] LastLogits(int[] tokenIds) => lastLogits(tokenIds);

    /// <summary>Resets the KV cache.</summary>
    public void ResetCache() => resetCache();

    /// <summary>Runs prefill and returns argmax (if available).</summary>
    public int? PrefillArgmax(int[] promptIds) => prefillArgmax?.Invoke(promptIds);

    /// <summary>Runs cached decode and returns argmax (if available).</summary>
    public int? DecodeCachedArgmax(int tokenId, int position) => cachedArgmax?.Invoke(tokenId, position);

    /// <summary>Runs full forward and returns last-token argmax (if available).</summary>
    public int? LastLogitsArgmax(int[] tokenIds) => lastLogitsArgmax?.Invoke(tokenIds);

    /// <inheritdoc />
    public void Dispose() => dispose();
}

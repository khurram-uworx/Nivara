namespace Nivara.AI;

/// <summary>
/// Shared autoregressive generation loop for causal LMs. Works over a <see cref="CausalLmOps"/>
/// bundle so improvements (sampling, overflow) propagate once.
/// </summary>
public static class CausalLmGenerator
{
    /// <summary>Generates token ids autoregressively.</summary>
    public static IEnumerable<int> Generate(
        CausalLmOps ops,
        IReadOnlyList<int> promptIds,
        int maxNewTokens,
        float temperature,
        float topP,
        Random rng,
        bool useKvCache,
        CancellationToken cancellationToken,
        bool windowPrompt = true,
        bool windowNonCached = true,
        int overflowKeep = 0,
        bool breakOnContextLimit = false)
    {
        var ids = new List<int>(promptIds);
        int maxNew = maxNewTokens > 0 ? maxNewTokens : 1;
        bool greedy = temperature <= 0f;

        if (useKvCache)
        {
            ops.ResetCache();

            int seqLen = windowPrompt
                ? Math.Min(ids.Count, ops.MaxSequenceLength)
                : ids.Count;
            if (seqLen < 1) seqLen = 1;

            var window = ids.GetRange(ids.Count - seqLen, seqLen).ToArray();
            int? prefillArgmax = greedy ? ops.PrefillArgmax?.Invoke(window) : null;
            bool greedyCached = prefillArgmax.HasValue && ops.CachedArgmax is not null;
            float[]? logits = null;
            int next;

            if (greedyCached)
            {
                next = prefillArgmax!.Value;
            }
            else
            {
                logits = ops.Prefill(window);
                next = TokenSampling.Sample(logits.AsSpan(), ops.VocabSize, temperature, topP, rng);
            }

            int position = window.Length;
            int generated = 0;
            while (generated < maxNew)
            {
                cancellationToken.ThrowIfCancellationRequested();

                if (ops.IsStopToken(next))
                    yield break;

                ids.Add(next);
                generated++;
                yield return next;

                if (overflowKeep > 0 && position >= ops.MaxSequenceLength)
                {
                    int keep = overflowKeep;
                    var w = ids.GetRange(ids.Count - 1 - keep, keep).ToArray();
                    ops.ResetCache();
                    if (greedyCached)
                    {
                        // Rebuild cache state for the kept window; result unused because next is selected via CachedArgmax.
                        _ = ops.PrefillArgmax!(w);
                    }
                    else
                    {
                        logits = ops.Prefill(w);
                    }
                    position = keep;
                }

                if (greedyCached)
                {
                    var a = ops.CachedArgmax!(next, position++);
                    if (a.HasValue)
                    {
                        next = a.Value;
                    }
                    else
                    {
                        logits = ops.Cached(next, position - 1);
                        next = TokenSampling.Sample(logits.AsSpan(), ops.VocabSize, temperature, topP, rng);
                        greedyCached = false;
                    }
                }
                else
                {
                    logits = ops.Cached(next, position++);
                    next = TokenSampling.Sample(logits.AsSpan(), ops.VocabSize, temperature, topP, rng);
                }
            }
        }
        else
        {
            int position = ids.Count;
            int generated = 0;
            while (generated < maxNew)
            {
                cancellationToken.ThrowIfCancellationRequested();

                int seqLen = windowNonCached
                    ? Math.Min(ids.Count, ops.MaxSequenceLength)
                    : ids.Count;
                if (seqLen < 1) seqLen = 1;

                var window = ids.GetRange(ids.Count - seqLen, seqLen).ToArray();
                int next;
                if (greedy && ops.LastLogitsArgmax is not null)
                {
                    var a = ops.LastLogitsArgmax(window);
                    if (a.HasValue)
                        next = a.Value;
                    else
                    {
                        var logits = ops.LastLogits(window);
                        next = TokenSampling.Sample(logits.AsSpan(), ops.VocabSize, 0f, topP, rng);
                    }
                }
                else
                {
                    var logits = ops.LastLogits(window);
                    next = TokenSampling.Sample(logits.AsSpan(), ops.VocabSize, temperature, topP, rng);
                }

                if (ops.IsStopToken(next))
                    yield break;

                ids.Add(next);
                generated++;
                yield return next;

                if (breakOnContextLimit && generated >= ops.MaxSequenceLength - position)
                    yield break;
            }
        }
    }
}

namespace Nivara.AI;

/// <summary>
/// A compositional bundle of the operations a causal-LM session exposes to the shared
/// generation loop.
/// </summary>
public readonly record struct CausalLmOps(
    Func<int[], float[]> Prefill,
    Func<int, int, float[]> Cached,
    Func<int[], float[]> LastLogits,
    Action ResetCache,
    Func<int, bool> IsStopToken,
    int VocabSize,
    int EosTokenId,
    int MaxSequenceLength,
    Func<int[], int?>? PrefillArgmax = null,
    Func<int, int, int?>? CachedArgmax = null,
    Func<int[], int?>? LastLogitsArgmax = null);

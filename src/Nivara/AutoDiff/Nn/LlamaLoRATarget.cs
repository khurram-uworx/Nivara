namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Selects which causal-LM projections receive a <see cref="LoRALinear{TModel, TWeight}"/> adapter.
/// </summary>
[Flags]
public enum LlamaLoRATarget
{
    /// <summary>No adapter targets.</summary>
    None = 0,
    /// <summary>Query projection.</summary>
    Q = 1,
    /// <summary>Key projection.</summary>
    K = 2,
    /// <summary>Value projection.</summary>
    V = 4,
    /// <summary>Output projection.</summary>
    O = 8,
    /// <summary>Feed-forward projections (gate, up, down) as a unit.</summary>
    FFN = 16,
}

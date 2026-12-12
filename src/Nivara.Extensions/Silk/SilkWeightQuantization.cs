namespace Nivara.Silk;

/// <summary>Weight storage mode for Silk inference runners.</summary>
public enum SilkWeightQuantization
{
    /// <summary>Use the checkpoint's native storage (F32 or BF16) without quantization.</summary>
    None = 0,
    /// <summary>Quantize decode weights to INT8 block-32 with in-kernel dequant (issue #1469).</summary>
    Int8Block32 = 1,
    /// <summary>Experimental: quantize decode weights to INT4 block-32 with in-kernel dequant (synthetic probe / perf viability).</summary>
    Int4Block32 = 2,
    /// <summary>Native GGUF Q4_K super-block weights (256 elements / 144-byte block_q4_K). Execution kernels land in #1816; selection/plumbing is explicit.</summary>
    Q4K = 3,
}

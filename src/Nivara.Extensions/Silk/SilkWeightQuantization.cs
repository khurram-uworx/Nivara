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
    /// <summary>GGUF raw quantized-weight path (used by OpenGguf): keeps Q4_K/Q5_0/Q6_K/Q8_0 projection tensors in native form and intentionally executes F16/BF16/Q4_0 as dequantized F32. Other tensor types fail loudly.</summary>
    GgufRawQuantized = 3,
}

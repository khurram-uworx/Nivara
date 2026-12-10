namespace Nivara.AI;

/// <summary>
/// Selects the numeric dtype used for GGUF LoRA adapter tensor weights.
/// </summary>
/// <remarks>
/// Quantized GGUF tensor types are not supported for LoRA adapter import/export.
/// </remarks>
public enum GgufLoraWeightDType
{
    /// <summary>32-bit floating point (default, lossless for Nivara float32 adapters).</summary>
    Float32 = 0,

    /// <summary>16-bit IEEE floating point.</summary>
    Float16 = 1,

    /// <summary>16-bit bfloat16 floating point.</summary>
    BFloat16 = 2
}

namespace Nivara.AI;

/// <summary>
/// Selects the numeric dtype used for GGUF LoRA adapter tensor weights.
/// </summary>
/// <remarks>
/// <para>Supported GGUF tensor types: <see cref="Float32"/>, <see cref="Float16"/>,
/// <see cref="BFloat16"/>, <see cref="Q4_0"/> and <see cref="Q8_0"/>. The quantized types are lossy
/// and require both adapter matrix dimensions along <c>ne0</c> to be multiples of the 32-element
/// block. Other GGUF quantized types are not supported for LoRA adapter import/export.</para>
/// </remarks>
public enum GgufLoraWeightDType
{
    /// <summary>32-bit floating point (default, lossless for Nivara float32 adapters).</summary>
    Float32 = 0,

    /// <summary>16-bit IEEE floating point.</summary>
    Float16 = 1,

    /// <summary>16-bit bfloat16 floating point.</summary>
    BFloat16 = 2,

    /// <summary>GGUF Q4_0: 32-element blocks with an fp16 scale and 4-bit weights.</summary>
    Q4_0 = 3,

    /// <summary>GGUF Q8_0: 32-element blocks with an fp16 scale and 8-bit weights.</summary>
    Q8_0 = 4
}

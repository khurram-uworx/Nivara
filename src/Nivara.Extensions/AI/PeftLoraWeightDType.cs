namespace Nivara.AI;

/// <summary>
/// Selects the numeric dtype used for PEFT LoRA adapter weights in <c>adapter_model.safetensors</c>.
/// </summary>
public enum PeftLoraWeightDType
{
    /// <summary>32-bit floating point (default, lossless for Nivara float32 adapters).</summary>
    Float32 = 0,

    /// <summary>16-bit IEEE floating point (ecosystem-friendly, lossy vs float32).</summary>
    Float16 = 1,

    /// <summary>16-bit bfloat16 floating point (lossy vs float32).</summary>
    BFloat16 = 2
}

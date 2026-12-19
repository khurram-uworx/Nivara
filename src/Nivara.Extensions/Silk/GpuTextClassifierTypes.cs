namespace Nivara.Silk;

/// <summary>Compute/storage precision for GPU text classifiers.</summary>
public enum GpuTextClassifierPrecision
{
    /// <summary>32-bit float (default).</summary>
    F32 = 0,
    /// <summary>16-bit float (IEEE 754 binary16).</summary>
    F16 = 1,
    /// <summary>Brain float 16.</summary>
    BF16 = 2,
}

/// <summary>Weight quantization for GPU text classifiers.</summary>
public enum GpuTextClassifierQuantization
{
    /// <summary>No quantization.</summary>
    None = 0,
    /// <summary>Weight-only INT8 block-32 quantization (weights stored quantized, dequantized for compute).</summary>
    Int8Block32 = 1,
}

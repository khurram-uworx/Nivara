namespace Nivara.Silk;

/// <summary>
/// Silk GGUF raw-path execution policy for decoder-supported tensor types (#2140).
/// Q4_K/Q5_0/Q6_K/Q8_0 keep raw quantized buffers plus an F32 prefill copy.
/// Q4_0 keeps raw bytes and executes through <c>gemm_q4_0</c>.
/// F16/BF16 keep transposed 16-bit buffers and execute through the existing narrow GEMMs.
/// Gather of those embeddings still uses a dequantized F32 table. Other types fail loudly.
/// </summary>
static class GgufRawWeightPolicy
{
    internal static bool KeepsNativeQuantizedBuffer(Nivara.AI.GgmlType type)
        => type is Nivara.AI.GgmlType.Q4_K or Nivara.AI.GgmlType.Q5_0 or Nivara.AI.GgmlType.Q6_K or Nivara.AI.GgmlType.Q8_0;

    internal static bool KeepsNativeQ4_0Buffer(Nivara.AI.GgmlType type)
        => type == Nivara.AI.GgmlType.Q4_0;

    internal static bool KeepsNativeNarrowBuffer(Nivara.AI.GgmlType type)
        => type is Nivara.AI.GgmlType.F16 or Nivara.AI.GgmlType.BF16;

    internal static bool KeepsNativeRawBuffer(Nivara.AI.GgmlType type)
        => KeepsNativeQuantizedBuffer(type) || KeepsNativeQ4_0Buffer(type);

    internal static bool ExecutesThroughF32Buffer(Nivara.AI.GgmlType type)
        => type == Nivara.AI.GgmlType.F32;

    internal static void RequireF32BufferExecution(Nivara.AI.GgmlType type, string tensorName)
    {
        if (ExecutesThroughF32Buffer(type))
            return;

        throw new NotSupportedException(
            $"GGUF tensor '{tensorName}' type {type} ({(uint)type}) has no Silk raw F32 execution policy. Native raw buffers are Q4_K, Q5_0, Q6_K, Q8_0, Q4_0. Native narrow buffers are F16, BF16.");
    }
}

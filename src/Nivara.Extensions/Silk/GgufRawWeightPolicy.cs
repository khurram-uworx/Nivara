namespace Nivara.Silk;

/// <summary>
/// Silk GGUF raw-path execution policy for decoder-supported tensor types (#2140).
/// Native quantized buffers exist only for types with a complete prefill GEMM and fused decode GEMV family.
/// F16, BF16, and Q4_0 stay decoder-supported and are intentionally executed as dequantized F32:
/// F16 has prefill GEMM but no fused decode family, BF16 kernels exist only on the whole-model safetensors path and have no GGUF witness, and Q4_0 has no Silk kernel family.
/// Types outside this policy must fail loudly; they are not silently dequantized.
/// </summary>
static class GgufRawWeightPolicy
{
    internal static bool KeepsNativeQuantizedBuffer(Nivara.AI.GgmlType type)
        => type is Nivara.AI.GgmlType.Q4_K or Nivara.AI.GgmlType.Q5_0 or Nivara.AI.GgmlType.Q6_K or Nivara.AI.GgmlType.Q8_0;

    internal static bool ExecutesAsDequantizedF32(Nivara.AI.GgmlType type)
        => type is Nivara.AI.GgmlType.F16 or Nivara.AI.GgmlType.BF16 or Nivara.AI.GgmlType.Q4_0;

    internal static bool ExecutesThroughF32Buffer(Nivara.AI.GgmlType type)
        => type == Nivara.AI.GgmlType.F32 || ExecutesAsDequantizedF32(type);

    internal static void RequireF32BufferExecution(Nivara.AI.GgmlType type, string tensorName)
    {
        if (ExecutesThroughF32Buffer(type))
            return;

        throw new NotSupportedException(
            $"GGUF tensor '{tensorName}' type {type} ({(uint)type}) has no Silk raw F32 execution policy. Native quantized buffers are Q4_K, Q5_0, Q6_K, Q8_0. Intentional dequantized-F32 execution is F16, BF16, Q4_0.");
    }
}

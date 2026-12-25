namespace Nivara.Silk;

using Nivara.AutoDiff.Nn;

/// <summary>
/// Host-side conversion from F32/BF16 weight tensors to the Silk INT8 block-32 quantized format.
/// Delegates to <see cref="Nivara.AutoDiff.Nn.Int8Block32Quantizer"/> (single source of truth).
/// See docs/SILK.md.
/// </summary>
internal static class SilkInt8Quantizer
{
    public const int BlockSize = Int8Block32Quantizer.BlockSize;

    public static (sbyte[] Weights, float[] Scales) Quantize(ReadOnlySpan<float> transposedWeights, int inDim, int outDim)
        => Int8Block32Quantizer.Quantize(transposedWeights, inDim, outDim);

    public static (sbyte[] Weights, float[] Scales) QuantizeFromCheckpoint(ReadOnlySpan<float> checkpointWeights, int outDim, int inDim)
        => Int8Block32Quantizer.QuantizeFromCheckpoint(checkpointWeights, outDim, inDim);

    public static (sbyte[] Weights, float[] Scales) QuantizeFromBf16(ReadOnlySpan<ushort> checkpointWeights, int outDim, int inDim)
        => Int8Block32Quantizer.QuantizeFromBf16(checkpointWeights, outDim, inDim);

    public static float[] Dequantize(ReadOnlySpan<sbyte> weights, ReadOnlySpan<float> scales, int inDim, int outDim)
        => Int8Block32Quantizer.Dequantize(weights, scales, inDim, outDim);

    /// <summary>
    /// Quantizes a transposed <c>[inDim, outDim]</c> matrix and uploads the packed bytes, the
    /// scales, and the dequantized F32 copy. Prefill reads the dequantized copy. Decode reads the pack.
    /// </summary>
    public static (nint Packed, nint Scale, nint Dequantized) Upload(SilkRuntime runtime, ReadOnlySpan<float> transposed, int inDim)
    {
        if (inDim <= 0 || transposed.Length % inDim != 0)
            throw new ArgumentException("transposed length must be a positive multiple of inDim", nameof(transposed));
        int outDim = transposed.Length / inDim;
        var (qw, sc) = Quantize(transposed, inDim, outDim);
        nint packed = runtime.AllocateBytes((ulong)qw.Length);
        runtime.Upload(packed, qw.AsSpan());
        nint scale = runtime.Allocate(sc.Length);
        runtime.Upload(scale, sc);
        nint dequantized = runtime.Allocate(transposed.Length);
        runtime.Upload(dequantized, Dequantize(qw, sc, inDim, outDim));
        return (packed, scale, dequantized);
    }

    public static (nint Packed, nint Scale, nint Dequantized) UploadWidened<T>(SilkRuntime runtime, ReadOnlySpan<T> transposed, int inDim, Func<T, float> widen)
    {
        var f = new float[transposed.Length];
        for (int i = 0; i < transposed.Length; i++) f[i] = widen(transposed[i]);
        return Upload(runtime, f, inDim);
    }
}

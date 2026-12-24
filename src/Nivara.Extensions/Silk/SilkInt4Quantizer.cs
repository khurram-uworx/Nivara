namespace Nivara.Silk;

using Nivara.AutoDiff.Nn;

/// <summary>
/// Host-side conversion from F32/BF16 weight tensors to the Silk INT4 block-32 quantized format.
/// Delegates to <see cref="Int4Block32Quantizer"/> (single source of truth).
/// </summary>
internal static class SilkInt4Quantizer
{
    public const int BlockSize = Int4Block32Quantizer.BlockSize;

    public static (byte[] Weights, float[] Scales) Quantize(ReadOnlySpan<float> transposedWeights, int inDim, int outDim)
        => Int4Block32Quantizer.Quantize(transposedWeights, inDim, outDim);

    public static (byte[] Weights, float[] Scales) QuantizeFromCheckpoint(ReadOnlySpan<float> checkpointWeights, int outDim, int inDim)
        => Int4Block32Quantizer.QuantizeFromCheckpoint(checkpointWeights, outDim, inDim);

    public static (byte[] Weights, float[] Scales) QuantizeFromBf16(ReadOnlySpan<ushort> checkpointWeights, int outDim, int inDim)
        => Int4Block32Quantizer.QuantizeFromBf16(checkpointWeights, outDim, inDim);

    public static float[] Dequantize(ReadOnlySpan<byte> packedWeights, ReadOnlySpan<float> scales, int inDim, int outDim)
        => Int4Block32Quantizer.Dequantize(packedWeights, scales, inDim, outDim);
}

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Host-side conversion from F32/BF16 weight tensors to the INT4 block-32 quantized format
/// (symmetric, no zero point, one F32 scale per 32-element block along the reduction dimension).
/// Format: <c>SilkInt4Block32 v1</c>.
/// </summary>
/// <remarks>
/// <para>Packing: two signed 4-bit values per byte. Low nibble = element at even offset within the
/// packed pair, high nibble = element at odd offset. Each nibble stores a two's-complement signed
/// value in range [-8, 7].</para>
/// <para>Layout mirrors <see cref="Int8Block32Quantizer"/>: weights are stored as
/// <c>[inDim, outDim]</c> (transposed) and scales as <c>[outDim, numBlocks]</c>.</para>
/// </remarks>
internal static class Int4Block32Quantizer
{
    public const int BlockSize = 32;

    /// <summary>
    /// Quantizes a transposed weight matrix <c>[inDim, outDim]</c> (F32) into packed INT4 blocks + F32 scales.
    /// Returns (packedWeights of length inDim*outDim/2, scales of length outDim*numBlocks).
    /// </summary>
    public static (byte[] Weights, float[] Scales) Quantize(ReadOnlySpan<float> transposedWeights, int inDim, int outDim)
    {
        if (transposedWeights.Length != inDim * outDim)
            throw new ArgumentException("transposedWeights length must equal inDim*outDim", nameof(transposedWeights));
        if (inDim <= 0 || outDim <= 0)
            throw new ArgumentOutOfRangeException("dimensions must be positive");
        if ((inDim % 2) != 0)
            throw new ArgumentException("inDim must be even for INT4 nibble packing", nameof(inDim));

        int numBlocks = (inDim + BlockSize - 1) / BlockSize;
        var weights = new byte[(inDim * outDim) / 2];
        var scales = new float[outDim * numBlocks];

        for (int col = 0; col < outDim; col++)
        {
            for (int b = 0; b < numBlocks; b++)
            {
                int kStart = b * BlockSize;
                int kEnd = Math.Min(kStart + BlockSize, inDim);
                float maxAbs = 0f;
                for (int k = kStart; k < kEnd; k++)
                {
                    float v = transposedWeights[k * outDim + col];
                    float a = v < 0 ? -v : v;
                    if (a > maxAbs) maxAbs = a;
                }

                float scale = maxAbs > 0f ? maxAbs / 7f : 1f;
                scales[col * numBlocks + b] = scale;
                float inv = 1f / scale;
                for (int k = kStart; k < kEnd; k++)
                {
                    float v = transposedWeights[k * outDim + col];
                    int q = (int)MathF.Round(v * inv);
                    if (q > 7) q = 7;
                    if (q < -8) q = -8;
                    int linearIndex = k * outDim + col;
                    int packedIndex = linearIndex / 2;
                    int nibble = q & 0xF;
                    if ((linearIndex & 1) == 0)
                        weights[packedIndex] = (byte)((weights[packedIndex] & 0xF0) | nibble);
                    else
                        weights[packedIndex] = (byte)((weights[packedIndex] & 0x0F) | (nibble << 4));
                }
            }
        }

        return (weights, scales);
    }

    /// <summary>
    /// Convenience: quantize from a checkpoint-style <c>[out, in]</c> F32 matrix by transposing first.
    /// </summary>
    public static (byte[] Weights, float[] Scales) QuantizeFromCheckpoint(ReadOnlySpan<float> checkpointWeights, int outDim, int inDim)
    {
        if (checkpointWeights.Length != outDim * inDim)
            throw new ArgumentException("checkpointWeights length must equal outDim*inDim", nameof(checkpointWeights));
        var transposed = new float[inDim * outDim];
        for (int r = 0; r < outDim; r++)
            for (int c = 0; c < inDim; c++)
                transposed[c * outDim + r] = checkpointWeights[r * inDim + c];
        return Quantize(transposed, inDim, outDim);
    }

    /// <summary>
    /// Quantizes from BF16 (as ushort bit patterns) checkpoint weights.
    /// </summary>
    public static (byte[] Weights, float[] Scales) QuantizeFromBf16(ReadOnlySpan<ushort> checkpointWeights, int outDim, int inDim)
    {
        if (checkpointWeights.Length != outDim * inDim)
            throw new ArgumentException("checkpointWeights length must equal outDim*inDim", nameof(checkpointWeights));
        var f = new float[outDim * inDim];
        for (int i = 0; i < f.Length; i++)
            f[i] = BitConverter.Int32BitsToSingle(checkpointWeights[i] << 16);
        return QuantizeFromCheckpoint(f, outDim, inDim);
    }

    /// <summary>
    /// Dequantizes packed INT4 weights back to F32 in transposed <c>[inDim, outDim]</c> layout.
    /// Intended for tests/probes (not hot path).
    /// </summary>
    public static float[] Dequantize(ReadOnlySpan<byte> packedWeights, ReadOnlySpan<float> scales, int inDim, int outDim)
    {
        if ((inDim % 2) != 0)
            throw new ArgumentException("inDim must be even for INT4 nibble packing", nameof(inDim));
        if (packedWeights.Length != (inDim * outDim) / 2)
            throw new ArgumentException("packedWeights length mismatch", nameof(packedWeights));

        int numBlocks = (inDim + BlockSize - 1) / BlockSize;
        if (scales.Length != outDim * numBlocks)
            throw new ArgumentException("scales length mismatch", nameof(scales));

        var values = new float[inDim * outDim];
        for (int col = 0; col < outDim; col++)
        {
            for (int k = 0; k < inDim; k++)
            {
                int linearIndex = k * outDim + col;
                int packedIndex = linearIndex / 2;
                byte b = packedWeights[packedIndex];
                int nibble = (linearIndex & 1) == 0 ? (b & 0xF) : ((b >> 4) & 0xF);
                int q = (nibble >= 8) ? (nibble - 16) : nibble;
                float scale = scales[col * numBlocks + (k / BlockSize)];
                values[linearIndex] = q * scale;
            }
        }

        return values;
    }

    /// <summary>Wraps a quantized payload into an <see cref="Int4Block32Weight"/>.</summary>
    public static Int4Block32Weight ToWeight(byte[] data, float[] scales, int inCols, int outCols)
    {
        var w = new Int4Block32Weight { Data = data, Scales = scales, InCols = inCols, OutCols = outCols };
        w.Validate();
        return w;
    }
}

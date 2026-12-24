namespace Nivara.AutoDiff.Nn;

/// <summary>
/// CPU INT4 block-32 fused matmul kernel (format <c>SilkInt4Block32 v1</c>). Dequantization is
/// fused per element (nibble unpack + scale) and accumulated into a single float accumulator per
/// output in ascending k order. Weights stay INT4-packed; no dequant buffer is materialized.
/// </summary>
/// <remarks>
/// Mirrors the INT8 kernel's flat full-K accumulation (issue #2039): no per-32-block intermediate
/// sum and no TensorPrimitives.Dot reduction-order difference vs the Silk <c>gemm_int4</c> path.
/// </remarks>
internal static class Int4Block32Kernels
{
    public static void MatMulTransposedB(ReadOnlySpan<float> a, Int4Block32Weight w, Span<float> output,
        int aRows, int aCols, int bCols)
    {
        if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
        if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
        if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
        if (a.Length < aRows * aCols) throw new ArgumentException("a too small", nameof(a));
        if (output.Length < aRows * bCols) throw new ArgumentException("output too small", nameof(output));
        if (w.InCols != aCols) throw new ArgumentException("InCols mismatch", nameof(w));
        if (w.OutCols != bCols) throw new ArgumentException("OutCols mismatch", nameof(w));

        int numBlocks = w.NumBlocks;
        int blockSize = Int4Block32Weight.BlockSize;
        float[] scaleScratch = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
        try
        {
            for (int r = 0; r < aRows; r++)
            {
                ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
                Span<float> outRow = output.Slice(r * bCols, bCols);
                outRow.Clear();

                for (int kb = 0; kb < numBlocks; kb++)
                {
                    int kStart = kb * blockSize;
                    int kEnd = Math.Min(kStart + blockSize, aCols);
                    for (int c = 0; c < bCols; c++)
                        scaleScratch[c] = w.Scales[c * numBlocks + kb];

                    for (int k = kStart; k < kEnd; k++)
                    {
                        float av = aRow[k];
                        int baseIdx = k * bCols;
                        for (int c = 0; c < bCols; c++)
                        {
                            int linearIndex = baseIdx + c;
                            byte packed = w.Data[linearIndex / 2];
                            int nibble = (linearIndex & 1) == 0 ? (packed & 0xF) : ((packed >> 4) & 0xF);
                            int q = nibble >= 8 ? nibble - 16 : nibble;
                            outRow[c] += av * (q * scaleScratch[c]);
                        }
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
        }
    }
}

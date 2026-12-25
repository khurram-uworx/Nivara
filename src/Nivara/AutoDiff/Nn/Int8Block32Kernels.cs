namespace Nivara.AutoDiff.Nn;

/// <summary>
/// CPU INT8 block-32 fused matmul kernel (format <c>SilkInt8Block32 v1</c>). Dequantization is
/// fused per element (<c>(float)sbyte * scale</c>) and accumulated into a single float accumulator
/// per output in ascending k order. Weights stay INT8; no dequant buffer is materialized.
/// </summary>
/// <remarks>
/// Accumulation is intentionally flat across the full K dimension (no per-32-block intermediate
/// sum) and uses plain mul+add (no FMA) to match the Silk <c>gemm_int8</c> structure
/// (<c>GEMM_ROW4_ACCUMULATE_INT8</c> / <c>GEMM_ACCUMULATE_CORE</c>, FP contract off). The previous
/// block-boundary sum + TensorPrimitives.Dot reduction produced 1-3% prefill logit drift vs Silk
/// on real checkpoints (issue #2039). SIMD dequant-row/TensorPrimitives split candidates were
/// bitwise but shape-mixed and regressed badly on qwen down/gate-up (up to ~2.3x) in the
/// #2043 probe (<c>tests/Nivara.SimdProbe -- int8-int4-prefill</c>); keep this scalar path
/// unless a new candidate is bitwise and wins on the probe.
/// </remarks>
internal static class Int8Block32Kernels
{
    public static void MatMulTransposedB(ReadOnlySpan<float> a, Int8Block32Weight w, Span<float> output,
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
        int blockSize = Int8Block32Weight.BlockSize;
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
                            outRow[c] += av * ((float)w.Data[baseIdx + c] * scaleScratch[c]);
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

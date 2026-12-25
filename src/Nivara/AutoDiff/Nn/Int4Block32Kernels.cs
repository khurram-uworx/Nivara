using System.Numerics.Tensors;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// CPU INT4 block-32 fused matmul kernel (format <c>SilkInt4Block32 v1</c>). Dequantization is
/// fused per row (branchless nibble unpack + scale) and accumulated into a single float
/// accumulator per output in ascending k order. Weights stay INT4-packed; no full dequant
/// buffer is materialized.
/// </summary>
/// <remarks>
/// Mirrors the INT8 kernel's flat full-K accumulation (issue #2039): no per-32-block intermediate
/// sum and no TensorPrimitives.Dot reduction-order difference vs the Silk <c>gemm_int4</c> path.
/// The inner row path uses branchless two-nibble unpack plus separate TensorPrimitives
/// multiply/add passes (no FMA) to keep the #2039 flat-order contract while reducing unpack
/// overhead (issue #2043 probe).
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
        float[] dequantRow = System.Buffers.ArrayPool<float>.Shared.Rent(bCols);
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

                        int c = 0;
                        int linearBase = baseIdx;
                        if ((linearBase & 1) != 0 && c < bCols)
                        {
                            byte packed = w.Data[linearBase / 2];
                            int nibble = (packed >> 4) & 0xF;
                            int q = nibble - ((nibble >> 3) * 16);
                            dequantRow[c] = q * scaleScratch[c];
                            c++;
                        }
                        for (; c + 1 < bCols; c += 2)
                        {
                            int linearIndex = linearBase + c;
                            byte packed = w.Data[linearIndex / 2];
                            int lo = packed & 0xF;
                            int hi = (packed >> 4) & 0xF;
                            dequantRow[c] = (lo - ((lo >> 3) * 16)) * scaleScratch[c];
                            dequantRow[c + 1] = (hi - ((hi >> 3) * 16)) * scaleScratch[c + 1];
                        }
                        if (c < bCols)
                        {
                            int linearIndex = linearBase + c;
                            byte packed = w.Data[linearIndex / 2];
                            int lo = packed & 0xF;
                            dequantRow[c] = (lo - ((lo >> 3) * 16)) * scaleScratch[c];
                        }

                        // Flat full-K accumulation (#2039): separate passes, no FMA (#2043).
                        TensorPrimitives.Multiply(new ReadOnlySpan<float>(dequantRow, 0, bCols), av, new Span<float>(dequantRow, 0, bCols));
                        TensorPrimitives.Add(outRow, new ReadOnlySpan<float>(dequantRow, 0, bCols), outRow);
                    }
                }
            }
        }
        finally
        {
            System.Buffers.ArrayPool<float>.Shared.Return(scaleScratch);
            System.Buffers.ArrayPool<float>.Shared.Return(dequantRow);
        }
    }
}

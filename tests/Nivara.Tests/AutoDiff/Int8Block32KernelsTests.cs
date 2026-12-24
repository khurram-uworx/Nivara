using Nivara.AutoDiff.Nn;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

public class Int8Block32KernelsTests
{
    static float[] FlatScalarReference(ReadOnlySpan<float> a, Int8Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        int numBlocks = w.NumBlocks;
        for (int r = 0; r < aRows; r++)
        {
            ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
            Span<float> outRow = output.AsSpan(r * bCols, bCols);
            for (int k = 0; k < aCols; k++)
            {
                float av = aRow[k];
                int baseIdx = k * bCols;
                int kb = k / Int8Block32Weight.BlockSize;
                for (int c = 0; c < bCols; c++)
                    outRow[c] += av * ((float)w.Data[baseIdx + c] * w.Scales[c * numBlocks + kb]);
            }
        }

        return output;
    }

    static float[] BlockBoundaryReference(ReadOnlySpan<float> a, Int8Block32Weight w, int aRows, int aCols, int bCols)
    {
        var output = new float[aRows * bCols];
        int numBlocks = w.NumBlocks;
        int blockSize = Int8Block32Weight.BlockSize;
        for (int r = 0; r < aRows; r++)
        {
            ReadOnlySpan<float> aRow = a.Slice(r * aCols, aCols);
            Span<float> outRow = output.AsSpan(r * bCols, bCols);
            for (int kb = 0; kb < numBlocks; kb++)
            {
                int kStart = kb * blockSize;
                int kEnd = Math.Min(kStart + blockSize, aCols);
                var blockResult = new float[bCols];
                for (int k = kStart; k < kEnd; k++)
                {
                    float av = aRow[k];
                    int baseIdx = k * bCols;
                    for (int c = 0; c < bCols; c++)
                        blockResult[c] += av * ((float)w.Data[baseIdx + c] * w.Scales[c * numBlocks + kb]);
                }

                for (int c = 0; c < bCols; c++) outRow[c] += blockResult[c];
            }
        }

        return output;
    }

    [Test]
    public void MatMulTransposedB_MatchesDenseFloatReference()
    {
        const int aRows = 2;
        const int aCols = 40;
        const int bCols = 7;

        var rng = new Random(42);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);

        // dense float weights [bCols, aCols]
        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)(rng.NextDouble() * 2 - 1);

        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        var expected = new float[aRows * bCols];
        // dense reference: a @ dense^T
        for (int r = 0; r < aRows; r++)
            for (int c = 0; c < bCols; c++)
            {
                float acc = 0f;
                for (int k = 0; k < aCols; k++) acc += a[r * aCols + k] * dense[c * aCols + k];
                expected[r * bCols + c] = acc;
            }

        var actual = new float[aRows * bCols];
        Int8Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);

        for (int i = 0; i < expected.Length; i++)
        {
            // quantization introduces error; allow relative tolerance
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(Math.Max(1e-2f, Math.Abs(expected[i]) * 0.05f)),
                $"index {i}: actual={actual[i]} expected={expected[i]}");
        }
    }

    [Test]
    public void MatMulTransposedB_QuantizationError_Bounded()
    {
        // single row, single output, verify dequant round-trip error is small
        const int aCols = 32;
        const int bCols = 1;
        var a = new float[aCols];
        for (int i = 0; i < aCols; i++) a[i] = 1f;
        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = 0.5f;

        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        var actual = new float[bCols];
        Int8Block32Kernels.MatMulTransposedB(a, w, actual, 1, aCols, bCols);

        // expected: 32 * (0.5 * 1.0) = 16
        Assert.That(actual[0], Is.EqualTo(16f).Within(0.2f));
    }

    [Test]
    public void MatMulTransposedB_PrefillShape_MatchesFlatScalarReference()
    {
        // Prefill-like shape (aRows>1): SmolLM-ish projection dims, deterministic.
        // CPU kernel must match flat full-K scalar accumulation (same structure as GPU
        // gemm_int8: ascending k, one accumulator per output, no per-block boundary sum).
        const int aRows = 8;
        const int aCols = 576;
        const int bCols = 576;

        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);

        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        float[] expected = FlatScalarReference(a, w, aRows, aCols, bCols);
        var actual = new float[aRows * bCols];
        Int8Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.That(BitConverter.SingleToInt32Bits(actual[i]), Is.EqualTo(BitConverter.SingleToInt32Bits(expected[i])),
                $"index {i}: actual={actual[i]:G9} ({BitConverter.SingleToInt32Bits(actual[i])}) expected={expected[i]:G9} ({BitConverter.SingleToInt32Bits(expected[i])})");
        }
    }

    [Test]
    public void MatMulTransposedB_BlockBoundaryAccumulation_DiffersFromFlat_ForEvidence()
    {
        // Evidence for #2039: per-32-block dequant+dot then summing block results (old CPU
        // structure) differs from flat full-K scalar accumulation (GPU structure). The delta
        // is the accumulation-structure drift, not quantization error.
        const int aRows = 8;
        const int aCols = 576;
        const int bCols = 576;

        var rng = new Random(2039);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * 0.5);

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)((rng.NextDouble() * 2 - 1) * 0.1);

        var (qw, qs) = Int8Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int8Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        float[] flat = FlatScalarReference(a, w, aRows, aCols, bCols);
        float[] blockBoundary = BlockBoundaryReference(a, w, aRows, aCols, bCols);

        double maxAbs = 0;
        int diffCount = 0;
        for (int i = 0; i < flat.Length; i++)
        {
            double d = Math.Abs((double)flat[i] - blockBoundary[i]);
            if (d > maxAbs) maxAbs = d;
            if (BitConverter.SingleToInt32Bits(flat[i]) != BitConverter.SingleToInt32Bits(blockBoundary[i])) diffCount++;
        }

        Assert.That(diffCount, Is.GreaterThan(0), "Expected structural accumulation difference (flat vs block-boundary) for #2039 evidence.");
        TestContext.Out.WriteLine($"#2039 evidence (aRows={aRows}, aCols={aCols}, bCols={bCols}, blocks={w.NumBlocks}): diffCount={diffCount}/{flat.Length}, maxAbs={maxAbs:G9}");
    }
}

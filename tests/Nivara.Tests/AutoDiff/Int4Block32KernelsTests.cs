using Nivara.AutoDiff.Nn;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

public class Int4Block32KernelsTests
{
    [Test]
    public void MatMulTransposedB_MatchesDequantizedReference()
    {
        const int aRows = 2;
        const int aCols = 40;
        const int bCols = 7;

        var rng = new Random(42);
        var a = new float[aRows * aCols];
        for (int i = 0; i < a.Length; i++) a[i] = (float)(rng.NextDouble() * 2 - 1);

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)(rng.NextDouble() * 2 - 1);

        var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int4Block32Quantizer.ToWeight(qw, qs, aCols, bCols);
        var dequant = Int4Block32Quantizer.Dequantize(qw, qs, aCols, bCols);

        var expected = new float[aRows * bCols];
        for (int r = 0; r < aRows; r++)
            for (int c = 0; c < bCols; c++)
            {
                float acc = 0f;
                for (int k = 0; k < aCols; k++) acc += a[r * aCols + k] * dequant[k * bCols + c];
                expected[r * bCols + c] = acc;
            }

        var actual = new float[aRows * bCols];
        Int4Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(1e-4f),
                $"index {i}: actual={actual[i]} expected={expected[i]}");
        }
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

        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = (float)(rng.NextDouble() * 2 - 1);

        var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int4Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        var expected = new float[aRows * bCols];
        for (int r = 0; r < aRows; r++)
            for (int c = 0; c < bCols; c++)
            {
                float acc = 0f;
                for (int k = 0; k < aCols; k++) acc += a[r * aCols + k] * dense[c * aCols + k];
                expected[r * bCols + c] = acc;
            }

        var actual = new float[aRows * bCols];
        Int4Block32Kernels.MatMulTransposedB(a, w, actual, aRows, aCols, bCols);

        for (int i = 0; i < expected.Length; i++)
        {
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(Math.Max(0.15f, Math.Abs(expected[i]) * 0.35f)),
                $"index {i}: actual={actual[i]} expected={expected[i]}");
        }
    }

    [Test]
    public void MatMulTransposedB_QuantizationError_Bounded()
    {
        const int aCols = 32;
        const int bCols = 1;
        var a = new float[aCols];
        for (int i = 0; i < aCols; i++) a[i] = 1f;
        var dense = new float[bCols * aCols];
        for (int i = 0; i < dense.Length; i++) dense[i] = 0.5f;

        var (qw, qs) = Int4Block32Quantizer.QuantizeFromCheckpoint(dense, bCols, aCols);
        var w = Int4Block32Quantizer.ToWeight(qw, qs, aCols, bCols);

        var actual = new float[bCols];
        Int4Block32Kernels.MatMulTransposedB(a, w, actual, 1, aCols, bCols);

        Assert.That(actual[0], Is.EqualTo(16f).Within(0.5f));
    }
}

using Nivara.Tensors;
using NUnit.Framework;

namespace Nivara.Tests.Blas;

[NonParallelizable]
public class BlasDispatchTests
{
    [Test]
    public void MultiplyCore_RegisteredFloatGemm_CountsOneCallAndShape()
    {
        BlasDispatch.Reset();
        ProviderRegistration? previous = ProviderRegistry.Current;
        try
        {
            ProviderRegistry.Current = new ProviderRegistration(new RecordingGemmProvider(), gemv: null);
            float[] a = new float[4];
            float[] b = new float[4];
            float[] result = new float[4];

            TensorsHelper.MultiplyCore(a, b, result, aRows: 2, aCols: 2, bCols: 2);

            BlasDispatchStats stats = BlasDispatch.Snapshot();
            Assert.That(stats.GemmCalls, Is.EqualTo(1));
            Assert.That(stats.GemvCalls, Is.EqualTo(0));
            Assert.That(stats.LastM, Is.EqualTo(2));
            Assert.That(stats.LastN, Is.EqualTo(2));
            Assert.That(stats.LastK, Is.EqualTo(2));
            Assert.That(result[0], Is.EqualTo(1f));
        }
        finally
        {
            ProviderRegistry.Current = previous;
            BlasDispatch.Reset();
        }
    }

    [Test]
    public void MultiplyCore_SingleRowWithoutGemvProvider_DoesNotCountGemm()
    {
        BlasDispatch.Reset();
        ProviderRegistration? previous = ProviderRegistry.Current;
        try
        {
            ProviderRegistry.Current = new ProviderRegistration(new RecordingGemmProvider(), gemv: null);
            float[] a = new float[2];
            float[] b = new float[4];
            float[] result = new float[2];

            TensorsHelper.MultiplyCore(a, b, result, aRows: 1, aCols: 2, bCols: 2, bTransposed: true);

            BlasDispatchStats stats = BlasDispatch.Snapshot();
            Assert.That(stats.GemmCalls, Is.EqualTo(0));
            Assert.That(stats.GemvCalls, Is.EqualTo(0));
        }
        finally
        {
            ProviderRegistry.Current = previous;
            BlasDispatch.Reset();
        }
    }

    [Test]
    public void Reset_ClearsCountsAndShape()
    {
        BlasDispatch.Reset();
        ProviderRegistration? previous = ProviderRegistry.Current;
        try
        {
            ProviderRegistry.Current = new ProviderRegistration(new RecordingGemmProvider(), gemv: null);
            float[] a = new float[4];
            float[] b = new float[4];
            float[] result = new float[4];
            TensorsHelper.MultiplyCore(a, b, result, aRows: 2, aCols: 2, bCols: 2);

            BlasDispatch.Reset();

            BlasDispatchStats stats = BlasDispatch.Snapshot();
            Assert.That(stats.GemmCalls, Is.EqualTo(0));
            Assert.That(stats.LastM, Is.EqualTo(0));
            Assert.That(stats.LastN, Is.EqualTo(0));
            Assert.That(stats.LastK, Is.EqualTo(0));
        }
        finally
        {
            ProviderRegistry.Current = previous;
            BlasDispatch.Reset();
        }
    }

    sealed class RecordingGemmProvider : IGemmProvider
    {
        public void MatMul(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n, bool bTransposed)
            => c[0] = 1f;

        public void MatMul(ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> c, int m, int k, int n, bool bTransposed)
            => c[0] = 1d;
    }
}

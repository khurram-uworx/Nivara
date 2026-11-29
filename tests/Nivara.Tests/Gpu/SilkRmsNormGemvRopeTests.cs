using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity tests for #1461: fused RMSNorm+GEMV+RoPE on Q/K must match the separate
/// RmsNormGemv + RotaryQk path bit-for-bit in effect (within fp32 kernel tolerance).
/// </summary>
[Category("Gpu")]
public sealed class SilkRmsNormGemvRopeTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk RoPE fusion verification."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    static int[] PosIds(int rows, int startPos)
    {
        var ids = new int[rows];
        for (int i = 0; i < rows; i++) ids[i] = startPos + i;
        return ids;
    }

    static void RopeTables(int maxPos, int halfDim, float theta, out float[] cos, out float[] sin)
    {
        cos = new float[maxPos * halfDim];
        sin = new float[maxPos * halfDim];
        for (int p = 0; p < maxPos; p++)
        {
            for (int i = 0; i < halfDim; i++)
            {
                float freq = 1f / MathF.Pow(theta, (2f * i) / (halfDim * 2f));
                float angle = p * freq;
                cos[p * halfDim + i] = MathF.Cos(angle);
                sin[p * halfDim + i] = MathF.Sin(angle);
            }
        }
    }

    static void AssertClose(float[] actual, float[] expected, string label, float tol = 1e-5f)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            float scale = MathF.Max(1f, MathF.Max(MathF.Abs(actual[i]), MathF.Abs(expected[i])));
            Assert.That(diff / scale, Is.LessThanOrEqualTo(tol), $"{label}[{i}]: expected {expected[i]}, got {actual[i]}");
        }
    }

    [Test]
    public void RmsNormGemvRope_F32_MatchesSeparatePath()
    {
        (int numHeadsQ, int numHeadsK, int headDim, int hiddenDim, bool hasBias)[] cases =
        [
            (4, 2, 64, 128, false),
            (4, 2, 64, 128, true),
            (8, 2, 64, 256, false), // GQA
            (9, 3, 64, 576, true),  // SmolLM-like
        ];

        foreach (var (numHeadsQ, numHeadsK, headDim, hiddenDim, hasBias) in cases)
            AssertFusedMatchesSeparate(numHeadsQ, numHeadsK, headDim, hiddenDim, hasBias);
    }

    static void AssertFusedMatchesSeparate(int numHeadsQ, int numHeadsK, int headDim, int hiddenDim, bool hasBias)
    {
        int qDim = numHeadsQ * headDim;
        int kvDim = numHeadsK * headDim;
        int halfDim = headDim / 2;
        int pos = 7;

        using var silk = Device();

        float[] x = Randoms(hiddenDim, 0x14610001);
        float[] gamma = Randoms(hiddenDim, 0x14610002);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = MathF.Abs(gamma[i]) + 0.1f;
        float[] wq = Randoms(hiddenDim * qDim, 0x14610003);
        float[] wk = Randoms(hiddenDim * kvDim, 0x14610004);
        float[] wv = Randoms(hiddenDim * kvDim, 0x14610005);
        float[] bq = hasBias ? Randoms(qDim, 0x14610006) : [];
        float[] bk = hasBias ? Randoms(kvDim, 0x14610007) : [];
        float[] bv = hasBias ? Randoms(kvDim, 0x14610008) : [];
        RopeTables(pos + 1, halfDim, 10000f, out float[] cos, out float[] sin);
        int[] posIds = PosIds(1, pos);

        nint hX = silk.Allocate(hiddenDim);
        nint hG = silk.Allocate(hiddenDim);
        nint hWq = silk.Allocate(wq.Length);
        nint hWk = silk.Allocate(wk.Length);
        nint hWv = silk.Allocate(wv.Length);
        nint hBq = hasBias ? silk.Allocate(qDim) : 0;
        nint hBk = hasBias ? silk.Allocate(kvDim) : 0;
        nint hBv = hasBias ? silk.Allocate(kvDim) : 0;
        nint hQ1 = silk.Allocate(qDim);
        nint hK1 = silk.Allocate(kvDim);
        nint hV1 = silk.Allocate(kvDim);
        nint hQ2 = silk.Allocate(qDim);
        nint hK2 = silk.Allocate(kvDim);
        nint hV2 = silk.Allocate(kvDim);
        nint hPos = silk.Allocate(1);
        nint hCos = silk.Allocate(cos.Length);
        nint hSin = silk.Allocate(sin.Length);

        silk.Upload(hX, x);
        silk.Upload(hG, gamma);
        silk.Upload(hWq, wq);
        silk.Upload(hWk, wk);
        silk.Upload(hWv, wv);
        if (hasBias) { silk.Upload(hBq, bq); silk.Upload(hBk, bk); silk.Upload(hBv, bv); }
        silk.Upload(hPos, posIds);
        silk.Upload(hCos, cos);
        silk.Upload(hSin, sin);

        SilkLauncher.RmsNormGemvSubgroup(silk, hX, hG,
        [
            new(hWq, hBq, hQ1, qDim),
            new(hWk, hBk, hK1, kvDim),
            new(hWv, hBv, hV1, kvDim),
        ], hasBias, 1, hiddenDim, 1e-5f);
        SilkLauncher.RotaryQk(silk, hQ1, hK1, hPos, hCos, hSin, 1, numHeadsQ, numHeadsK, headDim, halfDim);
        silk.Finish();
        float[] q1 = silk.Download(hQ1, qDim);
        float[] k1 = silk.Download(hK1, kvDim);
        float[] v1 = silk.Download(hV1, kvDim);

        SilkLauncher.RmsNormGemvSubgroupRope(silk, hX, hG,
        [
            new(hWq, hBq, hQ2, qDim),
            new(hWk, hBk, hK2, kvDim),
            new(hWv, hBv, hV2, kvDim),
        ], hasBias, 1, hiddenDim, 1e-5f, hPos, hCos, hSin, numHeadsQ, numHeadsK, headDim);
        silk.Finish();
        float[] q2 = silk.Download(hQ2, qDim);
        float[] k2 = silk.Download(hK2, kvDim);
        float[] v2 = silk.Download(hV2, kvDim);

        string label = $"heads={numHeadsQ}/{numHeadsK} headDim={headDim} hidden={hiddenDim} bias={hasBias}";
        AssertClose(q2, q1, $"{label} Q");
        AssertClose(k2, k1, $"{label} K");
        AssertClose(v2, v1, $"{label} V");

        silk.Release(hX); silk.Release(hG); silk.Release(hWq); silk.Release(hWk); silk.Release(hWv);
        if (hasBias) { silk.Release(hBq); silk.Release(hBk); silk.Release(hBv); }
        silk.Release(hQ1); silk.Release(hK1); silk.Release(hV1); silk.Release(hQ2); silk.Release(hK2); silk.Release(hV2);
        silk.Release(hPos); silk.Release(hCos); silk.Release(hSin);
    }
}

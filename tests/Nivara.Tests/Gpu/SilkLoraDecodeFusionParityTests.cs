using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity coverage for LoRA-active decode fusions (#1545): compares optimized
/// fused-base + LoRA-delta compositions against the unfused LoRA fallback path.
/// </summary>
[Category("Gpu")]
public sealed class SilkLoraDecodeFusionParityTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk LoRA decode fusion parity."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    static void AssertClose(float[] expected, float[] actual, float absTol, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), context);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(expected[i] - actual[i]);
            float scale = MathF.Max(1f, MathF.Abs(expected[i]));
            Assert.That(diff / scale, Is.LessThanOrEqualTo(absTol),
                $"{context} element {i}: expected {expected[i]:G9}, actual {actual[i]:G9}, diff {diff:G9}");
        }
    }

    static void GemmWithLoraReference(
        SilkRuntime runtime,
        nint input,
        nint baseWeight,
        nint loraA,
        nint loraB,
        nint output,
        nint loraTmp,
        int rows,
        int inFeatures,
        int outFeatures,
        int rank,
        float loraScale)
    {
        SilkLauncher.Gemm(runtime, input, baseWeight, output, rows, inFeatures, outFeatures);
        if (loraA == 0) return;
        SilkLauncher.Gemm(runtime, input, loraA, loraTmp, rows, inFeatures, rank);
        if (rows == 1)
            SilkLauncher.GemmGemvScaledAdd(runtime, loraTmp, loraB, output, loraScale, rank, outFeatures);
        else
            SilkLauncher.GemmScaledAdd(runtime, loraTmp, loraB, output, loraScale, rows, rank, outFeatures);
    }

    [Test]
    public void DecodeOproj_LoraActive_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int numHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 8;
        const int qDim = numHeads * headDim;
        const int kvDim = numKvHeads * headDim;
        const int rank = 4;
        const float loraScale = 0.5f;
        float scale = 1f / MathF.Sqrt(headDim);
        int[] kvLens = [1, 7, 16];
        int[] hiddenDims = [25, 32];

        foreach (int kvLen in kvLens)
            foreach (int hiddenDim in hiddenDims)
            {
                float[] q = Randoms(qDim, 0x15450001u);
                float[] kc = Randoms(kvLen * kvDim, 0x15450002u);
                float[] vc = Randoms(kvLen * kvDim, 0x15450003u);
                float[] wo = Randoms(qDim * hiddenDim, 0x15450004u);
                float[] res = Randoms(hiddenDim, 0x15450005u);
                float[] loraA = Randoms(qDim * rank, 0x15450006u);
                float[] loraB = Randoms(rank * hiddenDim, 0x15450007u);

                nint sq = silk.Allocate(q.Length);
                nint skc = silk.Allocate(kc.Length);
                nint svc = silk.Allocate(vc.Length);
                nint swo = silk.Allocate(wo.Length);
                nint sres = silk.Allocate(res.Length);
                nint sA = silk.Allocate(loraA.Length);
                nint sB = silk.Allocate(loraB.Length);
                nint sctx = silk.Allocate(qDim);
                nint stmp = silk.Allocate(rank);
                nint sproj = silk.Allocate(hiddenDim);
                nint expectedOut = silk.Allocate(hiddenDim);
                nint actualOut = silk.Allocate(hiddenDim);

                silk.Upload(sq, q);
                silk.Upload(skc, kc);
                silk.Upload(svc, vc);
                silk.Upload(swo, wo);
                silk.Upload(sres, res);
                silk.Upload(sA, loraA);
                silk.Upload(sB, loraB);

                // Reference: unfused DecodeGqaAttention + GemmWithLora + Add
                SilkLauncher.DecodeGqaAttention(silk, sq, skc, svc, sctx, kvLen, numHeads, numKvHeads, headDim, scale);
                GemmWithLoraReference(silk, sctx, swo, sA, sB, sproj, stmp, 1, qDim, hiddenDim, rank, loraScale);
                SilkLauncher.Add(silk, sres, sproj, expectedOut, hiddenDim);

                // Actual: fused base + LoRA delta
                SilkLauncher.DecodeGqaAttention(silk, sq, skc, svc, sctx, kvLen, numHeads, numKvHeads, headDim, scale);
                SilkLauncher.GemmGemvAdd(silk, sctx, swo, actualOut, sres, qDim, hiddenDim);
                SilkLauncher.Gemm(silk, sctx, sA, stmp, 1, qDim, rank);
                SilkLauncher.GemmGemvScaledAdd(silk, stmp, sB, actualOut, loraScale, rank, hiddenDim);
                silk.Finish();

                AssertClose(silk.Download(expectedOut, hiddenDim), silk.Download(actualOut, hiddenDim), 1e-5f,
                    $"DecodeOproj kvLen={kvLen} hiddenDim={hiddenDim}");

                silk.Release(sq); silk.Release(skc); silk.Release(svc); silk.Release(swo); silk.Release(sres);
                silk.Release(sA); silk.Release(sB); silk.Release(sctx); silk.Release(stmp);
                silk.Release(sproj); silk.Release(expectedOut); silk.Release(actualOut);
            }
    }

    [Test]
    public void MlpBlock_DownLoraOnly_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.5f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15450101u);
        float[] gamma = Randoms(hidden, 0x15450102u);
        float[] wg = Randoms(hidden * inter, 0x15450103u);
        float[] wu = Randoms(hidden * inter, 0x15450104u);
        float[] wd = Randoms(inter * hidden, 0x15450105u);
        float[] res = Randoms(hidden, 0x15450106u);
        float[] dA = Randoms(inter * rank, 0x15450107u);
        float[] dB = Randoms(rank * hidden, 0x15450108u);

        nint sx = silk.Allocate(x.Length);
        nint sgamma = silk.Allocate(gamma.Length);
        nint swg = silk.Allocate(wg.Length);
        nint swu = silk.Allocate(wu.Length);
        nint swd = silk.Allocate(wd.Length);
        nint sres = silk.Allocate(res.Length);
        nint sdA = silk.Allocate(dA.Length);
        nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden);
        nint sgate = silk.Allocate(inter);
        nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter);
        nint sproj = silk.Allocate(hidden);
        nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden);
        nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, wg); silk.Upload(swu, wu); silk.Upload(swd, wd);
        silk.Upload(sres, res); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        // Reference: unfused RmsNorm + Gemm(gate) + Gemm(up) + SwiGlu + GemmWithLora(down) + Add
        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        SilkLauncher.Gemm(silk, snormed, swg, sgate, 1, hidden, inter);
        SilkLauncher.Gemm(silk, snormed, swu, sup, 1, hidden, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        GemmWithLoraReference(silk, smlp, swd, sdA, sdB, sproj, stmp, 1, inter, hidden, rank, loraScale);
        SilkLauncher.Add(silk, sres, sproj, expectedOut, hidden);

        // Actual: fused base norm+gate+up+swiglu and down+residual, plus down LoRA delta
        SilkLauncher.RmsNormGemvSwiGlu(silk, sx, sgamma, swg, swu, smlp, hidden, inter, eps);
        SilkLauncher.GemmGemvAddSubgroup(silk, smlp, swd, actualOut, sres, inter, hidden);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, actualOut, loraScale, rank, hidden);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 1e-4f,
            "MLP down-LoRA-only");

        nint[] bufs = [sx, sgamma, swg, swu, swd, sres, sdA, sdB, snormed, sgate, sup, smlp, sproj, stmp, expectedOut, actualOut];
        foreach (var b in bufs) silk.Release(b);
    }

    [Test]
    public void MlpBlock_GateUpDownLora_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.25f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15450201u);
        float[] gamma = Randoms(hidden, 0x15450202u);
        float[] wg = Randoms(hidden * inter, 0x15450203u);
        float[] wu = Randoms(hidden * inter, 0x15450204u);
        float[] wd = Randoms(inter * hidden, 0x15450205u);
        float[] res = Randoms(hidden, 0x15450206u);
        float[] gA = Randoms(hidden * rank, 0x15450207u); float[] gB = Randoms(rank * inter, 0x15450208u);
        float[] uA = Randoms(hidden * rank, 0x15450209u); float[] uB = Randoms(rank * inter, 0x1545020Au);
        float[] dA = Randoms(inter * rank, 0x1545020Bu); float[] dB = Randoms(rank * hidden, 0x1545020Cu);

        nint sx = silk.Allocate(hidden); nint sgamma = silk.Allocate(hidden);
        nint swg = silk.Allocate(wg.Length); nint swu = silk.Allocate(wu.Length); nint swd = silk.Allocate(wd.Length);
        nint sres = silk.Allocate(hidden);
        nint sgA = silk.Allocate(gA.Length); nint sgB = silk.Allocate(gB.Length);
        nint suA = silk.Allocate(uA.Length); nint suB = silk.Allocate(uB.Length);
        nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint sproj = silk.Allocate(hidden); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, wg); silk.Upload(swu, wu); silk.Upload(swd, wd); silk.Upload(sres, res);
        silk.Upload(sgA, gA); silk.Upload(sgB, gB); silk.Upload(suA, uA); silk.Upload(suB, uB);
        silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        // Reference: unfused path
        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        GemmWithLoraReference(silk, snormed, swg, sgA, sgB, sgate, stmp, 1, hidden, inter, rank, loraScale);
        GemmWithLoraReference(silk, snormed, swu, suA, suB, sup, stmp, 1, hidden, inter, rank, loraScale);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        GemmWithLoraReference(silk, smlp, swd, sdA, sdB, sproj, stmp, 1, inter, hidden, rank, loraScale);
        SilkLauncher.Add(silk, sres, sproj, expectedOut, hidden);

        // Actual: gate/up LoRA pre-SwiGLU, down base fused+residual + down LoRA delta
        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        GemmWithLoraReference(silk, snormed, swg, sgA, sgB, sgate, stmp, 1, hidden, inter, rank, loraScale);
        GemmWithLoraReference(silk, snormed, swu, suA, suB, sup, stmp, 1, hidden, inter, rank, loraScale);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        SilkLauncher.GemmGemvAddSubgroup(silk, smlp, swd, actualOut, sres, inter, hidden);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, actualOut, loraScale, rank, hidden);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 1e-4f,
            "MLP gate+up+down LoRA");

        nint[] bufs = [sx, sgamma, swg, swu, swd, sres, sgA, sgB, suA, suB, sdA, sdB, snormed, sgate, sup, smlp, sproj, stmp, expectedOut, actualOut];
        foreach (var b in bufs) silk.Release(b);
    }
}

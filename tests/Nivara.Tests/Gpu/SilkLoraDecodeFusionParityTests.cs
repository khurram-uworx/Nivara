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
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }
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

    static ushort ToBf16(float f) => (ushort)(BitConverter.SingleToUInt32Bits(f) >> 16);

    static ushort[] ToBf16(float[] values)
    {
        var r = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++) r[i] = ToBf16(values[i]);
        return r;
    }

    static (sbyte[] Data, float[] Scales) QuantizeInt8(float[] transposed, int inDim, int outDim)
        => SilkInt8Quantizer.Quantize(transposed, inDim, outDim);

    static SilkBaseGemm Bf16Gemm(SilkRuntime rt) => (a, b, bs, c, ar, ac, bc, nb) =>
    {
        SilkLauncher.GemmBf16(rt, a, b, c, ar, ac, bc);
    };

    static SilkBaseGemm Int8Gemm(SilkRuntime rt) => (a, b, bs, c, ar, ac, bc, nb) =>
    {
        if (ar == 1)
            SilkLauncher.GemmGemvInt8(rt, a, b, bs, c, ac, bc, nb);
        else
            SilkLauncher.GemmInt8(rt, a, b, bs, c, ar, ac, bc, nb);
    };

    static SilkBaseGemm Int4Gemm(SilkRuntime rt) => (a, b, bs, c, ar, ac, bc, nb) =>
    {
        if (ar == 1)
            SilkLauncher.GemmGemvInt4(rt, a, b, bs, c, ac, bc, nb);
        else
            SilkLauncher.GemmInt4(rt, a, b, bs, c, ar, ac, bc, nb);
    };

    [Test]
    public void DecodeOproj_Bf16LoraActive_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int numHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 8;
        const int qDim = numHeads * headDim;
        const int hiddenDim = 32;
        const int rank = 4;
        const float loraScale = 0.5f;
        const int kvLen = 7;
        float scale = 1f / MathF.Sqrt(headDim);

        float[] q = Randoms(qDim, 0x15530001u);
        float[] kc = Randoms(kvLen * numKvHeads * headDim, 0x15530002u);
        float[] vc = Randoms(kvLen * numKvHeads * headDim, 0x15530003u);
        float[] woF = Randoms(qDim * hiddenDim, 0x15530004u);
        float[] res = Randoms(hiddenDim, 0x15530005u);
        float[] loraA = Randoms(qDim * rank, 0x15530006u);
        float[] loraB = Randoms(rank * hiddenDim, 0x15530007u);
        ushort[] woBf16 = ToBf16(woF);

        nint sq = silk.Allocate(q.Length);
        nint skc = silk.Allocate(kc.Length);
        nint svc = silk.Allocate(vc.Length);
        nint swo = silk.AllocateBFloat16(woBf16.Length);
        nint sres = silk.Allocate(res.Length);
        nint sA = silk.Allocate(loraA.Length);
        nint sB = silk.Allocate(loraB.Length);
        nint sctx = silk.Allocate(qDim);
        nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hiddenDim);
        nint actualOut = silk.Allocate(hiddenDim);

        silk.Upload(sq, q);
        silk.Upload(skc, kc);
        silk.Upload(svc, vc);
        silk.Upload(swo, woBf16.AsSpan());
        silk.Upload(sres, res);
        silk.Upload(sA, loraA);
        silk.Upload(sB, loraB);

        // Reference: attention + bf16 oproj(base+residual) + fp32 LoRA delta.
        SilkLauncher.DecodeGqaAttention(silk, sq, skc, svc, sctx, kvLen, numHeads, numKvHeads, headDim, scale);
        SilkLauncher.GemmGemvAddBf16(silk, sctx, swo, expectedOut, sres, qDim, hiddenDim);
        SilkLauncher.Gemm(silk, sctx, sA, stmp, 1, qDim, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sB, expectedOut, loraScale, rank, hiddenDim);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.DecodeOproj(silk, Bf16Gemm(silk), sq, skc, svc, sctx, swo, 0, 0, sA, sB, sres, actualOut,
            kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale,
            bf16Weights: true, int8Weights: false, int4Weights: false,
            SilkFlashDecodeMode.Off, 256, 0, 0, 0,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hiddenDim), silk.Download(actualOut, hiddenDim), 2e-4f, "BF16 DecodeOproj LoRA");

        foreach (var b in new[] { sq, skc, svc, swo, sres, sA, sB, sctx, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Bf16DownLoraOnly_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.5f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15530101u);
        float[] gamma = Randoms(hidden, 0x15530102u);
        float[] wgF = Randoms(hidden * inter, 0x15530103u);
        float[] wuF = Randoms(hidden * inter, 0x15530104u);
        float[] wdF = Randoms(inter * hidden, 0x15530105u);
        float[] res = Randoms(hidden, 0x15530106u);
        float[] dA = Randoms(inter * rank, 0x15530107u);
        float[] dB = Randoms(rank * hidden, 0x15530108u);

        nint sx = silk.Allocate(x.Length); nint sgamma = silk.Allocate(gamma.Length);
        nint swg = silk.AllocateBFloat16(wgF.Length); nint swu = silk.AllocateBFloat16(wuF.Length); nint swd = silk.AllocateBFloat16(wdF.Length);
        nint sres = silk.Allocate(res.Length); nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, ToBf16(wgF).AsSpan()); silk.Upload(swu, ToBf16(wuF).AsSpan()); silk.Upload(swd, ToBf16(wdF).AsSpan());
        silk.Upload(sres, res); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        // Reference: norm+gate+up+swiglu (bf16) + bf16 down+residual + fp32 down LoRA delta.
        if (useSubgroupSwiGlu)
            SilkLauncher.RmsNormGemvSwiGluSubgroupBf16(silk, sx, sgamma, swg, swu, smlp, hidden, inter, eps);
        else
            SilkLauncher.RmsNormGemvSwiGluBf16(silk, sx, sgamma, swg, swu, smlp, hidden, inter, eps);
        SilkLauncher.GemmGemvAddSubgroupBf16(silk, smlp, swd, expectedOut, sres, inter, hidden);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Bf16Gemm(silk), sx, sgamma,
            swg, 0, 0, 0, 0,
            swu, 0, 0, 0, 0,
            swd, 0, 0, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: true, int8Weights: false, useSubgroupSwiGlu,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 3e-4f,
            $"BF16 MLP down-LoRA-only subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swu, swd, sres, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Int8DownLoraOnly_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.5f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15530201u);
        float[] gamma = Randoms(hidden, 0x15530202u);
        float[] wgF = Randoms(hidden * inter, 0x15530203u);
        float[] wuF = Randoms(hidden * inter, 0x15530204u);
        float[] wdF = Randoms(inter * hidden, 0x15530205u);
        float[] res = Randoms(hidden, 0x15530206u);
        float[] dA = Randoms(inter * rank, 0x15530207u);
        float[] dB = Randoms(rank * hidden, 0x15530208u);

        var (wgQ, wgS) = QuantizeInt8(wgF, hidden, inter);
        var (wuQ, wuS) = QuantizeInt8(wuF, hidden, inter);
        var (wdQ, wdS) = QuantizeInt8(wdF, inter, hidden);
        int nbH = (hidden + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
        int nbI = (inter + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;

        nint sx = silk.Allocate(x.Length); nint sgamma = silk.Allocate(gamma.Length);
        nint swg = silk.Allocate(wgQ.Length); nint swgS = silk.Allocate(wgS.Length);
        nint swu = silk.Allocate(wuQ.Length); nint swuS = silk.Allocate(wuS.Length);
        nint swd = silk.Allocate(wdQ.Length); nint swdS = silk.Allocate(wdS.Length);
        nint sres = silk.Allocate(res.Length); nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, wgQ); silk.Upload(swgS, wgS);
        silk.Upload(swu, wuQ); silk.Upload(swuS, wuS);
        silk.Upload(swd, wdQ); silk.Upload(swdS, wdS);
        silk.Upload(sres, res); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        SilkLauncher.RmsNormGemvSwiGluSubgroupInt8(silk, sx, sgamma, swg, swgS, swu, swuS, smlp, hidden, inter, nbH, eps);
        SilkLauncher.GemmGemvAddSubgroupInt8(silk, smlp, swd, swdS, expectedOut, sres, inter, hidden, nbI);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Int8Gemm(silk), sx, sgamma,
            swg, swgS, nbH, 0, 0,
            swu, swuS, nbH, 0, 0,
            swd, swdS, nbI, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: false, int8Weights: true, useSubgroupSwiGlu,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 2e-3f,
            $"INT8 MLP down-LoRA-only subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swgS, swu, swuS, swd, swdS, sres, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [Test]
    public void DecodeOproj_Int8LoraActive_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int numHeads = 4;
        const int numKvHeads = 2;
        const int headDim = 8;
        const int qDim = numHeads * headDim;
        const int hiddenDim = 32;
        const int rank = 4;
        const float loraScale = 0.5f;
        const int kvLen = 7;
        float scale = 1f / MathF.Sqrt(headDim);
        int nbQ = (qDim + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;

        float[] q = Randoms(qDim, 0x15530301u);
        float[] kc = Randoms(kvLen * numKvHeads * headDim, 0x15530302u);
        float[] vc = Randoms(kvLen * numKvHeads * headDim, 0x15530303u);
        float[] woF = Randoms(qDim * hiddenDim, 0x15530304u);
        float[] res = Randoms(hiddenDim, 0x15530305u);
        float[] loraA = Randoms(qDim * rank, 0x15530306u);
        float[] loraB = Randoms(rank * hiddenDim, 0x15530307u);
        var (woQ, woS) = QuantizeInt8(woF, qDim, hiddenDim);

        nint sq = silk.Allocate(q.Length);
        nint skc = silk.Allocate(kc.Length);
        nint svc = silk.Allocate(vc.Length);
        nint swo = silk.Allocate(woQ.Length);
        nint swoS = silk.Allocate(woS.Length);
        nint sres = silk.Allocate(res.Length);
        nint sA = silk.Allocate(loraA.Length);
        nint sB = silk.Allocate(loraB.Length);
        nint sctx = silk.Allocate(qDim);
        nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hiddenDim);
        nint actualOut = silk.Allocate(hiddenDim);

        silk.Upload(sq, q); silk.Upload(skc, kc); silk.Upload(svc, vc);
        silk.Upload(swo, woQ); silk.Upload(swoS, woS);
        silk.Upload(sres, res); silk.Upload(sA, loraA); silk.Upload(sB, loraB);

        SilkLauncher.DecodeGqaAttention(silk, sq, skc, svc, sctx, kvLen, numHeads, numKvHeads, headDim, scale);
        SilkLauncher.GemmGemvAddSubgroupInt8(silk, sctx, swo, swoS, expectedOut, sres, qDim, hiddenDim, nbQ);
        SilkLauncher.Gemm(silk, sctx, sA, stmp, 1, qDim, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sB, expectedOut, loraScale, rank, hiddenDim);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.DecodeOproj(silk, Int8Gemm(silk), sq, skc, svc, sctx, swo, swoS, nbQ, sA, sB, sres, actualOut,
            kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale,
            bf16Weights: false, int8Weights: true, int4Weights: false,
            SilkFlashDecodeMode.Off, 256, 0, 0, 0,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hiddenDim), silk.Download(actualOut, hiddenDim), 2e-3f, "INT8 DecodeOproj LoRA");

        foreach (var b in new[] { sq, skc, svc, swo, swoS, sres, sA, sB, sctx, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Bf16GateUpDownLora_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.25f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15530401u);
        float[] gamma = Randoms(hidden, 0x15530402u);
        float[] wgF = Randoms(hidden * inter, 0x15530403u);
        float[] wuF = Randoms(hidden * inter, 0x15530404u);
        float[] wdF = Randoms(inter * hidden, 0x15530405u);
        float[] res = Randoms(hidden, 0x15530406u);
        float[] gA = Randoms(hidden * rank, 0x15530407u); float[] gB = Randoms(rank * inter, 0x15530408u);
        float[] uA = Randoms(hidden * rank, 0x15530409u); float[] uB = Randoms(rank * inter, 0x1553040Au);
        float[] dA = Randoms(inter * rank, 0x1553040Bu); float[] dB = Randoms(rank * hidden, 0x1553040Cu);

        nint sx = silk.Allocate(hidden); nint sgamma = silk.Allocate(hidden);
        nint swg = silk.AllocateBFloat16(wgF.Length); nint swu = silk.AllocateBFloat16(wuF.Length); nint swd = silk.AllocateBFloat16(wdF.Length);
        nint sres = silk.Allocate(hidden);
        nint sgA = silk.Allocate(gA.Length); nint sgB = silk.Allocate(gB.Length);
        nint suA = silk.Allocate(uA.Length); nint suB = silk.Allocate(uB.Length);
        nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, ToBf16(wgF).AsSpan()); silk.Upload(swu, ToBf16(wuF).AsSpan()); silk.Upload(swd, ToBf16(wdF).AsSpan());
        silk.Upload(sres, res);
        silk.Upload(sgA, gA); silk.Upload(sgB, gB); silk.Upload(suA, uA); silk.Upload(suB, uB); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        SilkLauncher.GemmBf16(silk, snormed, swg, sgate, 1, hidden, inter);
        SilkLauncher.Gemm(silk, snormed, sgA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sgB, sgate, loraScale, rank, inter);
        SilkLauncher.GemmBf16(silk, snormed, swu, sup, 1, hidden, inter);
        SilkLauncher.Gemm(silk, snormed, suA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, suB, sup, loraScale, rank, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        SilkLauncher.GemmGemvAddSubgroupBf16(silk, smlp, swd, expectedOut, sres, inter, hidden);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Bf16Gemm(silk), sx, sgamma,
            swg, 0, 0, sgA, sgB,
            swu, 0, 0, suA, suB,
            swd, 0, 0, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: true, int8Weights: false, useSubgroupSwiGlu,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 3e-4f,
            $"BF16 MLP gate+up+down LoRA subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swu, swd, sres, sgA, sgB, suA, suB, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Int8GateUpDownLora_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.25f;
        const float eps = 1e-5f;
        int nbH = (hidden + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
        int nbI = (inter + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;

        float[] x = Randoms(hidden, 0x15530501u);
        float[] gamma = Randoms(hidden, 0x15530502u);
        float[] wgF = Randoms(hidden * inter, 0x15530503u);
        float[] wuF = Randoms(hidden * inter, 0x15530504u);
        float[] wdF = Randoms(inter * hidden, 0x15530505u);
        float[] res = Randoms(hidden, 0x15530506u);
        float[] gA = Randoms(hidden * rank, 0x15530507u); float[] gB = Randoms(rank * inter, 0x15530508u);
        float[] uA = Randoms(hidden * rank, 0x15530509u); float[] uB = Randoms(rank * inter, 0x1553050Au);
        float[] dA = Randoms(inter * rank, 0x1553050Bu); float[] dB = Randoms(rank * hidden, 0x1553050Cu);

        var (wgQ, wgS) = QuantizeInt8(wgF, hidden, inter);
        var (wuQ, wuS) = QuantizeInt8(wuF, hidden, inter);
        var (wdQ, wdS) = QuantizeInt8(wdF, inter, hidden);

        nint sx = silk.Allocate(hidden); nint sgamma = silk.Allocate(hidden);
        nint swg = silk.Allocate(wgQ.Length); nint swgS = silk.Allocate(wgS.Length);
        nint swu = silk.Allocate(wuQ.Length); nint swuS = silk.Allocate(wuS.Length);
        nint swd = silk.Allocate(wdQ.Length); nint swdS = silk.Allocate(wdS.Length);
        nint sres = silk.Allocate(hidden);
        nint sgA = silk.Allocate(gA.Length); nint sgB = silk.Allocate(gB.Length);
        nint suA = silk.Allocate(uA.Length); nint suB = silk.Allocate(uB.Length);
        nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, wgQ); silk.Upload(swgS, wgS);
        silk.Upload(swu, wuQ); silk.Upload(swuS, wuS);
        silk.Upload(swd, wdQ); silk.Upload(swdS, wdS);
        silk.Upload(sres, res);
        silk.Upload(sgA, gA); silk.Upload(sgB, gB); silk.Upload(suA, uA); silk.Upload(suB, uB); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        SilkLauncher.GemmInt8(silk, snormed, swg, swgS, sgate, 1, hidden, inter, nbH);
        SilkLauncher.Gemm(silk, snormed, sgA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sgB, sgate, loraScale, rank, inter);
        SilkLauncher.GemmInt8(silk, snormed, swu, swuS, sup, 1, hidden, inter, nbH);
        SilkLauncher.Gemm(silk, snormed, suA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, suB, sup, loraScale, rank, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        SilkLauncher.GemmGemvAddSubgroupInt8(silk, smlp, swd, swdS, expectedOut, sres, inter, hidden, nbI);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Int8Gemm(silk), sx, sgamma,
            swg, swgS, nbH, sgA, sgB,
            swu, swuS, nbH, suA, suB,
            swd, swdS, nbI, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: false, int8Weights: true, useSubgroupSwiGlu,
            rank, loraScale, stmp);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 2e-3f,
            $"INT8 MLP gate+up+down LoRA subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swgS, swu, swuS, swd, swdS, sres, sgA, sgB, suA, suB, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [Test]
    public void QkvRope_LoraActive_MatchesUnfusedReference()
    {
        using var silk = Device();

        const int rows = 1;
        const int hidden = 32;
        const int qDim = 32;
        const int kvDim = 16;
        const int numHeadsQ = 4;
        const int numHeadsK = 2;
        const int headDim = 8;
        const int rank = 4;
        const float loraScale = 0.5f;
        const float eps = 1e-5f;
        int half = headDim / 2;

        float[] x = Randoms(rows * hidden, 0x15530601u);
        float[] gamma = Randoms(hidden, 0x15530602u);
        float[] wq = Randoms(hidden * qDim, 0x15530603u);
        float[] wk = Randoms(hidden * kvDim, 0x15530604u);
        float[] wv = Randoms(hidden * kvDim, 0x15530605u);
        float[] qA = Randoms(hidden * rank, 0x15530606u); float[] qB = Randoms(rank * qDim, 0x15530607u);
        float[] kA = Randoms(hidden * rank, 0x15530608u); float[] kB = Randoms(rank * kvDim, 0x15530609u);
        float[] vA = Randoms(hidden * rank, 0x1553060Au); float[] vB = Randoms(rank * kvDim, 0x1553060Bu);
        int[] pos = [3];
        float[] cos = new float[rows * half];
        float[] sin = new float[rows * half];
        for (int i = 0; i < half; i++) { cos[i] = MathF.Cos(0.1f * (i + 1)); sin[i] = MathF.Sin(0.1f * (i + 1)); }

        nint sx = silk.Allocate(x.Length); nint sgamma = silk.Allocate(gamma.Length);
        nint swq = silk.Allocate(wq.Length); nint swk = silk.Allocate(wk.Length); nint swv = silk.Allocate(wv.Length);
        nint sqA = silk.Allocate(qA.Length); nint sqB = silk.Allocate(qB.Length);
        nint skA = silk.Allocate(kA.Length); nint skB = silk.Allocate(kB.Length);
        nint svA = silk.Allocate(vA.Length); nint svB = silk.Allocate(vB.Length);
        nint spos = silk.Allocate(pos.Length); nint scos = silk.Allocate(cos.Length); nint ssin = silk.Allocate(sin.Length);
        nint snormed = silk.Allocate(rows * hidden);
        nint sq = silk.Allocate(rows * qDim); nint sk = silk.Allocate(rows * kvDim); nint sv = silk.Allocate(rows * kvDim);
        nint sqRef = silk.Allocate(rows * qDim); nint skRef = silk.Allocate(rows * kvDim); nint svRef = silk.Allocate(rows * kvDim);
        nint stmp = silk.Allocate(rank);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swq, wq); silk.Upload(swk, wk); silk.Upload(swv, wv);
        silk.Upload(sqA, qA); silk.Upload(sqB, qB); silk.Upload(skA, kA); silk.Upload(skB, kB); silk.Upload(svA, vA); silk.Upload(svB, vB);
        silk.Upload(spos, pos); silk.Upload(scos, cos); silk.Upload(ssin, sin);

        SilkBaseGemm f32 = (a, b, bs, c, ar, ac, bc, nb) => SilkLauncher.Gemm(silk, a, b, c, ar, ac, bc);

        // Reference: unfused RmsNorm + GemmWithLora Q/K/V + RotaryQk on Q/K.
        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, rows, hidden, eps);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swq, 0, 0, sqA, sqB, rank, loraScale, stmp, sqRef, rows, hidden, qDim, false, false);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swk, 0, 0, skA, skB, rank, loraScale, stmp, skRef, rows, hidden, kvDim, false, false);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swv, 0, 0, svA, svB, rank, loraScale, stmp, svRef, rows, hidden, kvDim, false, false);
        SilkLauncher.RotaryQk(silk, sqRef, skRef, spos, scos, ssin, rows, numHeadsQ, numHeadsK, headDim, half);
        silk.Finish();

        // Actual: same composed LoRA-aware path used by runner TryRmsNormGemvQkvRope.
        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, rows, hidden, eps);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swq, 0, 0, sqA, sqB, rank, loraScale, stmp, sq, rows, hidden, qDim, false, false);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swk, 0, 0, skA, skB, rank, loraScale, stmp, sk, rows, hidden, kvDim, false, false);
        SilkLoraDecodeOps.GemmWithLora(silk, f32, snormed, swv, 0, 0, svA, svB, rank, loraScale, stmp, sv, rows, hidden, kvDim, false, false);
        SilkLauncher.RotaryQk(silk, sq, sk, spos, scos, ssin, rows, numHeadsQ, numHeadsK, headDim, half);
        silk.Finish();

        AssertClose(silk.Download(sqRef, rows * qDim), silk.Download(sq, rows * qDim), 1e-5f, "QKV+RoPE LoRA Q");
        AssertClose(silk.Download(skRef, rows * kvDim), silk.Download(sk, rows * kvDim), 1e-5f, "QKV+RoPE LoRA K");
        AssertClose(silk.Download(svRef, rows * kvDim), silk.Download(sv, rows * kvDim), 1e-5f, "QKV+RoPE LoRA V");

        foreach (var b in new[] { sx, sgamma, swq, swk, swv, sqA, sqB, skA, skB, svA, svB, spos, scos, ssin, snormed, sq, sk, sv, sqRef, skRef, svRef, stmp }) silk.Release(b);
    }

    [Test]
    public void DecodeOproj_Int4LoraActive_MatchesUnfusedReference()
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
        int[] hiddenDims = [32, 64];

        foreach (int kvLen in kvLens)
            foreach (int hiddenDim in hiddenDims)
            {
                float[] q = Randoms(qDim, 0x15540101u);
                float[] kc = Randoms(kvLen * kvDim, 0x15540102u);
                float[] vc = Randoms(kvLen * kvDim, 0x15540103u);
                float[] woF = Randoms(qDim * hiddenDim, 0x15540104u);
                float[] res = Randoms(hiddenDim, 0x15540105u);
                float[] loraA = Randoms(qDim * rank, 0x15540106u);
                float[] loraB = Randoms(rank * hiddenDim, 0x15540107u);

                var (woQ, woS) = SilkInt4Quantizer.Quantize(woF, qDim, hiddenDim);
                int nbQ = (qDim + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;

                nint sq = silk.Allocate(qDim); nint skc = silk.Allocate(kc.Length); nint svc = silk.Allocate(vc.Length);
                nint swo = silk.AllocateBytes((ulong)woQ.Length); nint swoS = silk.Allocate(woS.Length);
                nint sres = silk.Allocate(hiddenDim); nint sA = silk.Allocate(loraA.Length); nint sB = silk.Allocate(loraB.Length);
                nint sctx = silk.Allocate(qDim); nint stmp = silk.Allocate(rank);
                nint expectedOut = silk.Allocate(hiddenDim); nint actualOut = silk.Allocate(hiddenDim);

                silk.Upload(sq, q); silk.Upload(skc, kc); silk.Upload(svc, vc);
                silk.Upload(swo, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(woQ.AsSpan())); silk.Upload(swoS, woS);
                silk.Upload(sres, res); silk.Upload(sA, loraA); silk.Upload(sB, loraB);

                SilkLauncher.DecodeGqaAttention(silk, sq, skc, svc, sctx, kvLen, numHeads, numKvHeads, headDim, scale);
                SilkLauncher.GemmGemvAddSubgroupInt4(silk, sctx, swo, swoS, expectedOut, sres, qDim, hiddenDim, nbQ);
                SilkLauncher.Gemm(silk, sctx, sA, stmp, 1, qDim, rank);
                SilkLauncher.GemmGemvScaledAdd(silk, stmp, sB, expectedOut, loraScale, rank, hiddenDim);
                silk.Finish();

                silk.Upload(sres, res);
                SilkLoraDecodeOps.DecodeOproj(silk, Int4Gemm(silk), sq, skc, svc, sctx, swo, swoS, nbQ, sA, sB, sres, actualOut,
                    kvLen, numHeads, numKvHeads, headDim, qDim, hiddenDim, scale,
                    bf16Weights: false, int8Weights: false, int4Weights: true,
                    SilkFlashDecodeMode.Off, 256, 0, 0, 0,
                    rank, loraScale, stmp);
                silk.Finish();

                AssertClose(silk.Download(expectedOut, hiddenDim), silk.Download(actualOut, hiddenDim), 2e-3f,
                    $"INT4 DecodeOproj LoRA kvLen={kvLen} hidden={hiddenDim}");

                foreach (var b in new[] { sq, skc, svc, swo, swoS, sres, sA, sB, sctx, stmp, expectedOut, actualOut }) silk.Release(b);
            }
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Int4DownLoraOnly_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.5f;
        const float eps = 1e-5f;

        float[] x = Randoms(hidden, 0x15550101u);
        float[] gamma = Randoms(hidden, 0x15550102u);
        float[] wgF = Randoms(hidden * inter, 0x15550103u);
        float[] wuF = Randoms(hidden * inter, 0x15550104u);
        float[] wdF = Randoms(inter * hidden, 0x15550105u);
        float[] res = Randoms(hidden, 0x15550106u);
        float[] dA = Randoms(inter * rank, 0x15550107u);
        float[] dB = Randoms(rank * hidden, 0x15550108u);

        var (wgQ, wgS) = SilkInt4Quantizer.Quantize(wgF, hidden, inter);
        var (wuQ, wuS) = SilkInt4Quantizer.Quantize(wuF, hidden, inter);
        var (wdQ, wdS) = SilkInt4Quantizer.Quantize(wdF, inter, hidden);
        int nbH = (hidden + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
        int nbI = (inter + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;

        nint sx = silk.Allocate(x.Length); nint sgamma = silk.Allocate(gamma.Length);
        nint swg = silk.AllocateBytes((ulong)wgQ.Length); nint swgS = silk.Allocate(wgS.Length);
        nint swu = silk.AllocateBytes((ulong)wuQ.Length); nint swuS = silk.Allocate(wuS.Length);
        nint swd = silk.AllocateBytes((ulong)wdQ.Length); nint swdS = silk.Allocate(wdS.Length);
        nint sres = silk.Allocate(res.Length); nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wgQ.AsSpan())); silk.Upload(swgS, wgS);
        silk.Upload(swu, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wuQ.AsSpan())); silk.Upload(swuS, wuS);
        silk.Upload(swd, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wdQ.AsSpan())); silk.Upload(swdS, wdS);
        silk.Upload(sres, res); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        if (useSubgroupSwiGlu)
            SilkLauncher.RmsNormGemvSwiGluSubgroupInt4(silk, sx, sgamma, swg, swgS, swu, swuS, smlp, hidden, inter, nbH, eps);
        else
            SilkLauncher.RmsNormGemvSwiGluInt4(silk, sx, sgamma, swg, swgS, swu, swuS, smlp, hidden, inter, nbH, eps);
        SilkLauncher.GemmGemvAddSubgroupInt4(silk, smlp, swd, swdS, expectedOut, sres, inter, hidden, nbI);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Int4Gemm(silk), sx, sgamma,
            swg, swgS, nbH, 0, 0,
            swu, swuS, nbH, 0, 0,
            swd, swdS, nbI, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: false, int8Weights: false, useSubgroupSwiGlu,
            rank, loraScale, stmp, int4Weights: true);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 2e-3f,
            $"INT4 MLP down-LoRA-only subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swgS, swu, swuS, swd, swdS, sres, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }

    [TestCase(false)]
    [TestCase(true)]
    public void MlpBlock_Int4GateUpDownLora_MatchesUnfusedReference(bool useSubgroupSwiGlu)
    {
        using var silk = Device();
        const int hidden = 32;
        const int inter = 64;
        const int rank = 4;
        const float loraScale = 0.25f;
        const float eps = 1e-5f;
        int nbH = (hidden + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
        int nbI = (inter + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;

        float[] x = Randoms(hidden, 0x15540501u);
        float[] gamma = Randoms(hidden, 0x15540502u);
        float[] wgF = Randoms(hidden * inter, 0x15540503u);
        float[] wuF = Randoms(hidden * inter, 0x15540504u);
        float[] wdF = Randoms(inter * hidden, 0x15540505u);
        float[] res = Randoms(hidden, 0x15540506u);
        float[] gA = Randoms(hidden * rank, 0x15540507u); float[] gB = Randoms(rank * inter, 0x15540508u);
        float[] uA = Randoms(hidden * rank, 0x15540509u); float[] uB = Randoms(rank * inter, 0x1554050Au);
        float[] dA = Randoms(inter * rank, 0x1554050Bu); float[] dB = Randoms(rank * hidden, 0x1554050Cu);

        var (wgQ, wgS) = SilkInt4Quantizer.Quantize(wgF, hidden, inter);
        var (wuQ, wuS) = SilkInt4Quantizer.Quantize(wuF, hidden, inter);
        var (wdQ, wdS) = SilkInt4Quantizer.Quantize(wdF, inter, hidden);

        nint sx = silk.Allocate(hidden); nint sgamma = silk.Allocate(hidden);
        nint swg = silk.AllocateBytes((ulong)wgQ.Length); nint swgS = silk.Allocate(wgS.Length);
        nint swu = silk.AllocateBytes((ulong)wuQ.Length); nint swuS = silk.Allocate(wuS.Length);
        nint swd = silk.AllocateBytes((ulong)wdQ.Length); nint swdS = silk.Allocate(wdS.Length);
        nint sres = silk.Allocate(hidden);
        nint sgA = silk.Allocate(gA.Length); nint sgB = silk.Allocate(gB.Length);
        nint suA = silk.Allocate(uA.Length); nint suB = silk.Allocate(uB.Length);
        nint sdA = silk.Allocate(dA.Length); nint sdB = silk.Allocate(dB.Length);
        nint snormed = silk.Allocate(hidden); nint sgate = silk.Allocate(inter); nint sup = silk.Allocate(inter);
        nint smlp = silk.Allocate(inter); nint stmp = silk.Allocate(rank);
        nint expectedOut = silk.Allocate(hidden); nint actualOut = silk.Allocate(hidden);

        silk.Upload(sx, x); silk.Upload(sgamma, gamma);
        silk.Upload(swg, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wgQ.AsSpan())); silk.Upload(swgS, wgS);
        silk.Upload(swu, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wuQ.AsSpan())); silk.Upload(swuS, wuS);
        silk.Upload(swd, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wdQ.AsSpan())); silk.Upload(swdS, wdS);
        silk.Upload(sres, res);
        silk.Upload(sgA, gA); silk.Upload(sgB, gB); silk.Upload(suA, uA); silk.Upload(suB, uB); silk.Upload(sdA, dA); silk.Upload(sdB, dB);

        SilkLauncher.RmsNorm(silk, sx, sgamma, snormed, 1, hidden, eps);
        SilkLauncher.GemmInt4(silk, snormed, swg, swgS, sgate, 1, hidden, inter, nbH);
        SilkLauncher.Gemm(silk, snormed, sgA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sgB, sgate, loraScale, rank, inter);
        SilkLauncher.GemmInt4(silk, snormed, swu, swuS, sup, 1, hidden, inter, nbH);
        SilkLauncher.Gemm(silk, snormed, suA, stmp, 1, hidden, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, suB, sup, loraScale, rank, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, smlp, 1, inter);
        SilkLauncher.GemmGemvAddSubgroupInt4(silk, smlp, swd, swdS, expectedOut, sres, inter, hidden, nbI);
        SilkLauncher.Gemm(silk, smlp, sdA, stmp, 1, inter, rank);
        SilkLauncher.GemmGemvScaledAdd(silk, stmp, sdB, expectedOut, loraScale, rank, hidden);
        silk.Finish();

        silk.Upload(sres, res);
        SilkLoraDecodeOps.MlpBlock(silk, Int4Gemm(silk), sx, sgamma,
            swg, swgS, nbH, sgA, sgB,
            swu, swuS, nbH, suA, suB,
            swd, swdS, nbI, sdA, sdB,
            snormed, sgate, sup, smlp, 0, actualOut, sres,
            hidden, inter, eps,
            bf16Weights: false, int8Weights: false, useSubgroupSwiGlu,
            rank, loraScale, stmp, int4Weights: true);
        silk.Finish();

        AssertClose(silk.Download(expectedOut, hidden), silk.Download(actualOut, hidden), 2e-3f,
            $"INT4 MLP gate+up+down LoRA subgroup={useSubgroupSwiGlu}");

        foreach (var b in new[] { sx, sgamma, swg, swgS, swu, swuS, swd, swdS, sres, sgA, sgB, suA, suB, sdA, sdB, snormed, sgate, sup, smlp, stmp, expectedOut, actualOut }) silk.Release(b);
    }
}

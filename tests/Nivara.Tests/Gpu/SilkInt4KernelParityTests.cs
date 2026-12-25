using Nivara.AutoDiff.Nn;
using Nivara.Silk;
using NUnit.Framework;
using System.Runtime.InteropServices;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Pins the Silk INT4 tile and decode GEMV paths against <see cref="Int4Block32Kernels"/>.
/// The prefill bug was <c>gemm_int4</c> treating <c>GemmGrid</c> dim1 as a column index;
/// a shape whose width is not that thread count leaves the tail columns untouched.
/// </summary>
[Category("Gpu")]
public sealed class SilkInt4KernelParityTests
{
    const float ScaledResidual = 1e-3f;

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

    [Test]
    public void GemmInt4_MatchesCpuKernel_WhenColsAreNotTheTiledThreadCount()
    {
        RunGemm(8, 64, 96, 0x20340001u);
        RunGemm(2, 40, 70, 0x20340002u);
        RunGemm(4, 576, 576, 0x20340003u);
    }

    [Test]
    public void GemmGemvInt4_MatchesCpuKernel()
    {
        RunGemv(64, 96, 0x20341001u);
        RunGemv(576, 192, 0x20341002u);
    }

    [Test]
    public void GemmGemvAddInt4_MatchesCpuKernelPlusResidual()
    {
        RunGemvAdd(64, 96, 0x20342001u);
        RunGemvAdd(192, 576, 0x20342002u);
    }

    [Test]
    public void RmsNormLmHeadInt4_MatchesHostNormThenCpuKernel()
    {
        RunLmHead(64, 96, 0x20343001u);
        RunLmHead(128, 256, 0x20343002u);
    }

    [Test]
    public void RmsNormGemvInt4Rope_MatchesHost_SmolLmHeadShape()
    {
        RunRope(hidden: 576, nHeadsQ: 9, nHeadsK: 3, headDim: 64, position: 3, seed: 0x20344001u);
    }

    [Test]
    public void RmsNormGemvSubgroupInt4_MatchesCpuKernel()
    {
        RunSubgroupGemv(64, 96, hasBias: true, 0x20451001u);
        RunSubgroupGemv(576, 192, hasBias: false, 0x20451002u);
        RunSubgroupGemv(64, 97, hasBias: true, 0x20451003u);
        RunSubgroupGemv(4128, 8, hasBias: false, 0x20451004u);
    }

    [Test]
    public void RmsNormGemvSubgroupInt4Rope_MatchesHost_SmolLmHeadShape()
    {
        RunSubgroupRope(hidden: 576, nHeadsQ: 9, nHeadsK: 3, headDim: 64, position: 3, seed: 0x20452001u);
        RunSubgroupRope(hidden: 32, nHeadsQ: 1, nHeadsK: 1, headDim: 4, position: 1, seed: 0x20452002u);
    }

    [Test]
    public void RmsNormGemvSwiGluSubgroupInt4_MatchesHostSilu()
    {
        RunSubgroupSwiGlu(64, 96, 0x20453001u);
        RunSubgroupSwiGlu(64, 97, 0x20453002u);
        RunSubgroupSwiGlu(4128, 8, 0x20453003u);
    }

    [Test]
    public void SubgroupInt4Launchers_ForceDisabled_FallBackBitForBit()
    {
        SilkRuntime silk;
        try { silk = new SilkRuntime(enableSubgroups: false); }
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }

        using (silk)
        {
            Assert.That(silk.SupportsSubgroups, Is.False);
            Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvSubgroupInt4), Is.False);
            Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvSubgroupInt4Rope), Is.False);
            Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvSwiGluSubgroupInt4), Is.False);

            const int k = 64;
            const int cols = 97;
            const float eps = 1e-5f;
            float[] x = Randoms(k, 0x20454001u);
            float[] gamma = Randoms(k, 0x20454002u);
            var weight = Quantize(Randoms(k * cols, 0x20454003u), k, cols);
            float[] bias = Randoms(cols, 0x20454004u);

            nint sx = silk.Allocate(k);
            nint sg = silk.Allocate(k);
            nint sw = UploadPacked(silk, weight.Data);
            nint ss = silk.Allocate(weight.Scales.Length);
            nint sb = silk.Allocate(cols);
            nint sBase = silk.Allocate(cols);
            nint sSub = silk.Allocate(cols);
            silk.Upload(sx, x);
            silk.Upload(sg, gamma);
            silk.Upload(ss, weight.Scales);
            silk.Upload(sb, bias);
            SilkLauncher.Fill(silk, sBase, 0f, cols);
            SilkLauncher.Fill(silk, sSub, 0f, cols);

            SilkLauncher.GemvSlot[] slots(nint output) => [new SilkLauncher.GemvSlot(sw, sb, output, cols, ss)];
            SilkLauncher.RmsNormGemvInt4(silk, sx, sg, slots(sBase), true, 1, k, weight.NumBlocks, eps);
            SilkLauncher.RmsNormGemvSubgroupInt4(silk, sx, sg, slots(sSub), true, 1, k, weight.NumBlocks, eps);
            silk.Finish();
            AssertBitsEqual(silk.Download(sBase, cols), silk.Download(sSub, cols), "subgroup int4 gemv fallback");

            SilkLauncher.Fill(silk, sBase, 0f, cols);
            SilkLauncher.Fill(silk, sSub, 0f, cols);
            SilkLauncher.RmsNormGemvSwiGluInt4(silk, sx, sg, sw, ss, sw, ss, sBase, k, cols, weight.NumBlocks, eps);
            SilkLauncher.RmsNormGemvSwiGluSubgroupInt4(silk, sx, sg, sw, ss, sw, ss, sSub, k, cols, weight.NumBlocks, eps);
            silk.Finish();
            AssertBitsEqual(silk.Download(sBase, cols), silk.Download(sSub, cols), "subgroup int4 swiglu fallback");

            const int ropeHidden = 32;
            const int ropeHeads = 1;
            const int headDim = 4;
            const int ropeCols = ropeHeads * headDim;
            const int position = 1;
            int table = (position + 1) * (headDim / 2);
            var ropeWeight = Quantize(Randoms(ropeHidden * ropeCols, 0x20454005u), ropeHidden, ropeCols);
            float[] ropeX = Randoms(ropeHidden, 0x20454006u);
            float[] ropeGamma = Randoms(ropeHidden, 0x20454007u);
            float[] cos = new float[table];
            float[] sin = new float[table];
            for (int i = 0; i < table; i++)
            {
                cos[i] = 0.5f;
                sin[i] = 0.5f;
            }
            nint rsx = silk.Allocate(ropeHidden);
            nint rsg = silk.Allocate(ropeHidden);
            nint rsw = UploadPacked(silk, ropeWeight.Data);
            nint rss = silk.Allocate(ropeWeight.Scales.Length);
            nint rsb = silk.Allocate(ropeCols);
            nint rBase = silk.Allocate(ropeCols);
            nint rSub = silk.Allocate(ropeCols);
            nint spos = silk.Allocate(1);
            nint scos = silk.Allocate(table);
            nint ssin = silk.Allocate(table);
            silk.Upload(rsx, ropeX);
            silk.Upload(rsg, ropeGamma);
            silk.Upload(rss, ropeWeight.Scales);
            silk.Upload(rsb, Randoms(ropeCols, 0x20454008u));
            silk.Upload(spos, new[] { position });
            silk.Upload(scos, cos);
            silk.Upload(ssin, sin);
            SilkLauncher.Fill(silk, rBase, 0f, ropeCols);
            SilkLauncher.Fill(silk, rSub, 0f, ropeCols);
            SilkLauncher.GemvSlot[] ropeSlots(nint output) => [new SilkLauncher.GemvSlot(rsw, rsb, output, ropeCols, rss)];
            SilkLauncher.RmsNormGemvInt4Rope(silk, rsx, rsg, ropeSlots(rBase), true, 1, ropeHidden, ropeWeight.NumBlocks, eps, spos, scos, ssin, ropeHeads, 0, headDim);
            SilkLauncher.RmsNormGemvSubgroupInt4Rope(silk, rsx, rsg, ropeSlots(rSub), true, 1, ropeHidden, ropeWeight.NumBlocks, eps, spos, scos, ssin, ropeHeads, 0, headDim);
            silk.Finish();
            AssertBitsEqual(silk.Download(rBase, ropeCols), silk.Download(rSub, ropeCols), "subgroup int4 rope fallback");

            silk.Release(sx); silk.Release(sg); silk.Release(sw); silk.Release(ss); silk.Release(sb);
            silk.Release(sBase); silk.Release(sSub);
            silk.Release(rsx); silk.Release(rsg); silk.Release(rsw); silk.Release(rss); silk.Release(rsb);
            silk.Release(rBase); silk.Release(rSub); silk.Release(spos); silk.Release(scos); silk.Release(ssin);
        }
    }

    static void RunGemm(int rows, int k, int cols, uint seed)
    {
        using var silk = Device();
        float[] a = Randoms(rows * k, seed);
        var weight = Quantize(Randoms(k * cols, seed + 1), k, cols);
        float[] expected = new float[rows * cols];
        Int4Block32Kernels.MatMulTransposedB(a, weight, expected, rows, k, cols);

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, weight.Data);
        nint ss = silk.Allocate(weight.Scales.Length);
        nint sc = silk.Allocate(expected.Length);
        silk.Upload(sa, a);
        silk.Upload(ss, weight.Scales);
        SilkLauncher.Fill(silk, sc, 0f, expected.Length);
        SilkLauncher.GemmInt4(silk, sa, sw, ss, sc, rows, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, expected.Length), expected, $"gemm_int4 {rows}x{k}x{cols}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sc);
    }

    static void RunGemv(int k, int cols, uint seed)
    {
        using var silk = Device();
        float[] a = Randoms(k, seed);
        var weight = Quantize(Randoms(k * cols, seed + 1), k, cols);
        float[] expected = new float[cols];
        Int4Block32Kernels.MatMulTransposedB(a, weight, expected, 1, k, cols);

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, weight.Data);
        nint ss = silk.Allocate(weight.Scales.Length);
        nint sc = silk.Allocate(cols);
        silk.Upload(sa, a);
        silk.Upload(ss, weight.Scales);
        SilkLauncher.Fill(silk, sc, 0f, cols);
        SilkLauncher.GemmGemvInt4(silk, sa, sw, ss, sc, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, cols), expected, $"gemm_gemv_int4 {k}x{cols}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sc);
    }

    static void RunGemvAdd(int k, int cols, uint seed)
    {
        using var silk = Device();
        float[] a = Randoms(k, seed);
        float[] residual = Randoms(cols, seed + 2);
        var weight = Quantize(Randoms(k * cols, seed + 1), k, cols);
        float[] expected = new float[cols];
        Int4Block32Kernels.MatMulTransposedB(a, weight, expected, 1, k, cols);
        for (int i = 0; i < cols; i++) expected[i] += residual[i];

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, weight.Data);
        nint ss = silk.Allocate(weight.Scales.Length);
        nint sr = silk.Allocate(cols);
        nint sc = silk.Allocate(cols);
        silk.Upload(sa, a);
        silk.Upload(ss, weight.Scales);
        silk.Upload(sr, residual);
        SilkLauncher.Fill(silk, sc, 0f, cols);
        SilkLauncher.GemmGemvAddSubgroupInt4(silk, sa, sw, ss, sc, sr, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, cols), expected, $"gemm_gemv_add_int4 {k}x{cols}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sr); silk.Release(sc);
    }

    static void RunLmHead(int k, int cols, uint seed)
    {
        using var silk = Device();
        const float eps = 1e-5f;
        float[] x = Randoms(k, seed);
        float[] gamma = Randoms(k, seed + 2);
        var weight = Quantize(Randoms(k * cols, seed + 1), k, cols);
        float[] normed = RmsNorm(x, gamma, eps);
        float[] expected = new float[cols];
        Int4Block32Kernels.MatMulTransposedB(normed, weight, expected, 1, k, cols);

        nint sx = silk.Allocate(k);
        nint sg = silk.Allocate(k);
        nint sw = UploadPacked(silk, weight.Data);
        nint ss = silk.Allocate(weight.Scales.Length);
        nint sc = silk.Allocate(cols);
        silk.Upload(sx, x);
        silk.Upload(sg, gamma);
        silk.Upload(ss, weight.Scales);
        SilkLauncher.Fill(silk, sc, 0f, cols);
        SilkLauncher.RmsNormLmHeadInt4(silk, sx, sg, sw, ss, sc, k, cols, weight.NumBlocks, eps);
        silk.Finish();

        AssertScaled(silk.Download(sc, cols), expected, $"rms_norm_lm_head_int4 {k}x{cols}");
        silk.Release(sx); silk.Release(sg); silk.Release(sw); silk.Release(ss); silk.Release(sc);
    }

    static void RunRope(int hidden, int nHeadsQ, int nHeadsK, int headDim, int position, uint seed)
    {
        using var silk = Device();
        const float eps = 1e-5f;
        int qCols = nHeadsQ * headDim;
        int kCols = nHeadsK * headDim;
        int half = headDim / 2;
        float[] x = Randoms(hidden, seed);
        float[] gamma = Randoms(hidden, seed + 1);
        var wq = Quantize(Randoms(hidden * qCols, seed + 2), hidden, qCols);
        var wk = Quantize(Randoms(hidden * kCols, seed + 3), hidden, kCols);
        var wv = Quantize(Randoms(hidden * kCols, seed + 4), hidden, kCols);
        float[] normed = RmsNorm(x, gamma, eps);
        float[] q = new float[qCols];
        float[] k = new float[kCols];
        float[] v = new float[kCols];
        Int4Block32Kernels.MatMulTransposedB(normed, wq, q, 1, hidden, qCols);
        Int4Block32Kernels.MatMulTransposedB(normed, wk, k, 1, hidden, kCols);
        Int4Block32Kernels.MatMulTransposedB(normed, wv, v, 1, hidden, kCols);

        int table = (position + 1) * half;
        float[] cos = new float[table];
        float[] sin = new float[table];
        for (int i = 0; i < table; i++)
        {
            float angle = 0.01f * (i + 1);
            cos[i] = MathF.Cos(angle);
            sin[i] = MathF.Sin(angle);
        }
        ApplyRope(q, nHeadsQ, headDim, position, cos, sin);
        ApplyRope(k, nHeadsK, headDim, position, cos, sin);

        nint sx = silk.Allocate(hidden);
        nint sg = silk.Allocate(hidden);
        nint swq = UploadPacked(silk, wq.Data);
        nint ssq = silk.Allocate(wq.Scales.Length);
        nint swk = UploadPacked(silk, wk.Data);
        nint ssk = silk.Allocate(wk.Scales.Length);
        nint swv = UploadPacked(silk, wv.Data);
        nint ssv = silk.Allocate(wv.Scales.Length);
        nint bias = silk.Allocate(Math.Max(qCols, kCols));
        nint sq = silk.Allocate(qCols);
        nint sk = silk.Allocate(kCols);
        nint sv = silk.Allocate(kCols);
        nint spos = silk.Allocate(1);
        nint scos = silk.Allocate(table);
        nint ssin = silk.Allocate(table);
        silk.Upload(sx, x);
        silk.Upload(sg, gamma);
        silk.Upload(ssq, wq.Scales);
        silk.Upload(ssk, wk.Scales);
        silk.Upload(ssv, wv.Scales);
        silk.Upload(spos, new[] { position });
        silk.Upload(scos, cos);
        silk.Upload(ssin, sin);
        SilkLauncher.Fill(silk, sq, 0f, qCols);
        SilkLauncher.Fill(silk, sk, 0f, kCols);
        SilkLauncher.Fill(silk, sv, 0f, kCols);
        SilkLauncher.RmsNormGemvInt4Rope(silk, sx, sg,
            [
                new SilkLauncher.GemvSlot(swq, bias, sq, qCols, ssq),
                new SilkLauncher.GemvSlot(swk, bias, sk, kCols, ssk),
                new SilkLauncher.GemvSlot(swv, bias, sv, kCols, ssv),
            ],
            hasBias: false, aRows: 1, aCols: hidden, numBlocks: wq.NumBlocks, eps: eps,
            spos, scos, ssin, nHeadsQ, nHeadsK, headDim);
        silk.Finish();

        Assert.That(wq.NumBlocks, Is.EqualTo(wk.NumBlocks));
        AssertScaled(silk.Download(sq, qCols), q, "int4 rope Q");
        AssertScaled(silk.Download(sk, kCols), k, "int4 rope K");
        AssertScaled(silk.Download(sv, kCols), v, "int4 rope V");

        nint[] bufs = [sx, sg, swq, ssq, swk, ssk, swv, ssv, bias, sq, sk, sv, spos, scos, ssin];
        foreach (nint b in bufs) silk.Release(b);
    }

    [Test]
    public void Conv2dInt4_MatchesCpuReference()
    {
        RunConv2d(1, 2, 5, 5, 3, 3, 3, 1, 1, 1, 0x20347001u);
    }

    [Test]
    public void GemmNtInt4_MatchesCpuReference()
    {
        RunGemmNt(8, 64, 96, 0x20345001u);
        RunGemmNt(2, 40, 70, 0x20345002u);
    }

    [Test]
    public void GemmNtResidualInt4_MatchesCpuReference()
    {
        RunGemmNtResidual(8, 64, 96, 0x20346001u);
        RunGemmNtResidual(2, 40, 70, 0x20346002u);
    }

    [Test]
    public void GemmEpilogueInt4_BiasReluAdd_MatchCpuReference()
    {
        RunGemmEpilogue(8, 64, 96, relu: false, hasResidual: false, 0x2034A001u);
        RunGemmEpilogue(8, 64, 96, relu: true, hasResidual: false, 0x2034A002u);
        RunGemmEpilogue(8, 64, 96, relu: false, hasResidual: true, 0x2034A003u);
    }

    [Test]
    public void Conv2dBackwardInputInt4_MatchesCpuReference()
    {
        RunConv2dBackwardInput(1, 2, 5, 5, 3, 3, 3, 1, 1, 1, 0x20348001u);
    }

    static void RunGemmNtResidual(int rows, int k, int cols, uint seed)
    {
        using var silk = Device();
        float[] a = Randoms(rows * k, seed);
        float[] bNk = Randoms(cols * k, seed + 1); // [N,K]
        float[] residual = Randoms(rows * cols, seed + 2);
        var (packed, scales) = Int4Block32Quantizer.Quantize(bNk, cols, k);
        var weight = Int4Block32Quantizer.ToWeight(packed, scales, cols, k);
        float[] deq = Int4Block32Quantizer.Dequantize(packed, scales, cols, k); // [N,K]
        float[] expected = new float[rows * cols];
        for (int m = 0; m < rows; m++)
            for (int n = 0; n < cols; n++)
            {
                float acc = residual[m * cols + n];
                for (int kk = 0; kk < k; kk++) acc += a[m * k + kk] * deq[n * k + kk];
                expected[m * cols + n] = acc;
            }

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, packed);
        nint ss = silk.Allocate(scales.Length);
        nint sr = silk.Allocate(residual.Length);
        nint sc = silk.Allocate(expected.Length);
        silk.Upload(sa, a); silk.Upload(ss, scales); silk.Upload(sr, residual);
        SilkLauncher.GemmNtResidualInt4(silk, sa, sw, ss, sc, sr, rows, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, expected.Length), expected, $"gemm_nt_residual_int4 {rows}x{k}x{cols}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sr); silk.Release(sc);
    }

    static void RunGemmEpilogue(int rows, int k, int cols, bool relu, bool hasResidual, uint seed)
    {
        using var silk = Device();
        float[] a = Randoms(rows * k, seed);
        float[] bT = Randoms(k * cols, seed + 1); // transposed layout [K,N] as GemmRow4 expects
        float[] bias = Randoms(cols, seed + 2);
        float[] residual = hasResidual ? Randoms(rows * cols, seed + 3) : Array.Empty<float>();
        // quantize in transposed form: [inDim=k, outDim=cols]
        var (packed, scales) = Int4Block32Quantizer.Quantize(bT, k, cols);
        var weight = Int4Block32Quantizer.ToWeight(packed, scales, k, cols);
        float[] deq = Int4Block32Quantizer.Dequantize(packed, scales, k, cols);

        float[] expected = new float[rows * cols];
        for (int m = 0; m < rows; m++)
            for (int n = 0; n < cols; n++)
            {
                float acc = 0f;
                for (int kk = 0; kk < k; kk++) acc += a[m * k + kk] * deq[kk * cols + n];
                if (hasResidual)
                    acc += residual[m * cols + n];
                else
                {
                    acc += bias[n];
                    if (relu) acc = MathF.Max(acc, 0f);
                }
                expected[m * cols + n] = acc;
            }

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, packed);
        nint ss = silk.Allocate(scales.Length);
        nint sc = silk.Allocate(expected.Length);
        nint sb = silk.Allocate(bias.Length);
        nint sr = hasResidual ? silk.Allocate(residual.Length) : 0;
        silk.Upload(sa, a); silk.Upload(ss, scales); silk.Upload(sb, bias);
        if (hasResidual) silk.Upload(sr, residual);

        if (hasResidual)
            SilkLauncher.GemmAddInt4(silk, sa, sw, ss, sc, sr, rows, k, cols, weight.NumBlocks);
        else if (relu)
            SilkLauncher.GemmEpilogueInt4(silk, SilkKernels.GemmReluInt4, sa, sw, ss, sc, sb, rows, k, cols, weight.NumBlocks);
        else
            SilkLauncher.GemmEpilogueInt4(silk, SilkKernels.GemmBiasInt4, sa, sw, ss, sc, sb, rows, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, expected.Length), expected, $"gemm_epilogue_int4 relu={relu} residual={hasResidual}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sb); silk.Release(sc);
        if (hasResidual) silk.Release(sr);
    }

    static void RunConv2dBackwardInput(int n, int cIn, int h, int w, int cOut, int kH, int kW, int stride, int pad, int groups, uint seed)
    {
        using var silk = Device();
        int oH = (h + 2 * pad - kH) / stride + 1;
        int oW = (w + 2 * pad - kW) / stride + 1;
        int inCPerGroup = cIn / groups;
        float[] dA = Randoms(n * cOut * oH * oW, seed);
        float[] weightF = Randoms(cOut * inCPerGroup * kH * kW, seed + 1);
        var (packed, scales) = Int4Block32Quantizer.Quantize(weightF, weightF.Length, 1);
        float[] deqW = Int4Block32Quantizer.Dequantize(packed, scales, weightF.Length, 1);

        float[] expected = new float[n * cIn * h * w];
        for (int nn = 0; nn < n; nn++)
            for (int ic = 0; ic < cIn; ic++)
            {
                int g = ic / inCPerGroup;
                int icg = ic - g * inCPerGroup;
                for (int ih = 0; ih < h; ih++)
                    for (int iw = 0; iw < w; iw++)
                    {
                        float acc = 0f;
                        for (int ocg = 0; ocg < cOut / groups; ocg++)
                        {
                            int oc = g * (cOut / groups) + ocg;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ohRaw = ih + pad - kh;
                                if (ohRaw < 0 || ohRaw % stride != 0) continue;
                                int oh = ohRaw / stride;
                                if (oh >= oH) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int owRaw = iw + pad - kw;
                                    if (owRaw < 0 || owRaw % stride != 0) continue;
                                    int ow = owRaw / stride;
                                    if (ow >= oW) continue;
                                    int dIdx = ((nn * cOut + oc) * oH + oh) * oW + ow;
                                    int wIdx = ((oc * inCPerGroup) + icg) * kH * kW + kh * kW + kw;
                                    acc += dA[dIdx] * deqW[wIdx];
                                }
                            }
                        }
                        expected[((nn * cIn + ic) * h + ih) * w + iw] = acc;
                    }
            }

        nint sd = silk.Allocate(dA.Length);
        nint sw = UploadPacked(silk, packed);
        nint ss = silk.Allocate(scales.Length);
        nint sx = silk.Allocate(expected.Length);
        silk.Upload(sd, dA); silk.Upload(ss, scales);
        SilkLauncher.Fill(silk, sx, 0f, expected.Length);
        SilkLauncher.Conv2dBackwardInputInt4(silk, sd, sw, ss, sx, n, cIn, h, w, cOut, kH, kW, stride, stride, pad, pad, groups, oH, oW);
        silk.Finish();

        AssertScaled(silk.Download(sx, expected.Length), expected, "conv2d_backward_input_int4");
        silk.Release(sd); silk.Release(sw); silk.Release(ss); silk.Release(sx);
    }

    static void RunConv2d(int n, int cIn, int h, int w, int cOut, int kH, int kW, int stride, int pad, int groups, uint seed)
    {
        using var silk = Device();
        int oH = (h + 2 * pad - kH) / stride + 1;
        int oW = (w + 2 * pad - kW) / stride + 1;
        int inCPerGroup = cIn / groups;
        float[] input = Randoms(n * cIn * h * w, seed);
        float[] weightF = Randoms(cOut * inCPerGroup * kH * kW, seed + 1);
        float[] bias = Randoms(cOut, seed + 2);
        // Flat block-32 quantization: inDim=total, outDim=1 => one block per 32 flat elements.
        var (packed, scales) = Int4Block32Quantizer.Quantize(weightF, weightF.Length, 1);
        float[] deqW = Int4Block32Quantizer.Dequantize(packed, scales, weightF.Length, 1);

        float[] expected = new float[n * cOut * oH * oW];
        for (int nn = 0; nn < n; nn++)
            for (int oc = 0; oc < cOut; oc++)
            {
                int g = oc / (cOut / groups);
                for (int oh = 0; oh < oH; oh++)
                    for (int ow = 0; ow < oW; ow++)
                    {
                        float acc = bias[oc];
                        for (int icg = 0; icg < inCPerGroup; icg++)
                        {
                            int ic = g * inCPerGroup + icg;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * stride + kh - pad;
                                if (ih < 0 || ih >= h) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * stride + kw - pad;
                                    if (iw < 0 || iw >= w) continue;
                                    int inIdx = ((nn * cIn + ic) * h + ih) * w + iw;
                                    int wIdx = ((oc * inCPerGroup + icg) * kH + kh) * kW + kw;
                                    acc += input[inIdx] * deqW[wIdx];
                                }
                            }
                        }
                        expected[((nn * cOut + oc) * oH + oh) * oW + ow] = acc;
                    }
            }

        nint si = silk.Allocate(input.Length);
        nint sw = UploadPacked(silk, packed);
        nint ss = silk.Allocate(scales.Length);
        nint sb = silk.Allocate(bias.Length);
        nint so = silk.Allocate(expected.Length);
        silk.Upload(si, input); silk.Upload(ss, scales); silk.Upload(sb, bias);
        SilkLauncher.Conv2dInt4(silk, si, sw, ss, sb, so, n, cIn, h, w, cOut, kH, kW, stride, stride, pad, pad, pad, pad, groups, true, oH, oW);
        silk.Finish();

        AssertScaled(silk.Download(so, expected.Length), expected, "conv2d_int4");
        silk.Release(si); silk.Release(sw); silk.Release(ss); silk.Release(sb); silk.Release(so);
    }

    static void RunGemmNt(int rows, int k, int cols, uint seed)
    {
        // NT: C[M,N] = A[M,K] * B[N,K]^T, where B is stored row-major [N,K] ([bCols,aCols]).
        // Quantize with inDim=bCols (N) and outDim=aCols (K) so scales are [aCols, ceil(bCols/32)].
        using var silk = Device();
        float[] a = Randoms(rows * k, seed);
        float[] bNk = Randoms(cols * k, seed + 1); // [N,K]
        var (packed, scales) = Int4Block32Quantizer.Quantize(bNk, cols, k);
        var weight = Int4Block32Quantizer.ToWeight(packed, scales, cols, k);
        float[] deq = Int4Block32Quantizer.Dequantize(packed, scales, cols, k); // [N,K]
        float[] expected = new float[rows * cols];
        for (int m = 0; m < rows; m++)
            for (int n = 0; n < cols; n++)
            {
                float acc = 0f;
                for (int kk = 0; kk < k; kk++) acc += a[m * k + kk] * deq[n * k + kk];
                expected[m * cols + n] = acc;
            }

        nint sa = silk.Allocate(a.Length);
        nint sw = UploadPacked(silk, packed);
        nint ss = silk.Allocate(scales.Length);
        nint sc = silk.Allocate(expected.Length);
        silk.Upload(sa, a); silk.Upload(ss, scales);
        SilkLauncher.Fill(silk, sc, 0f, expected.Length);
        SilkLauncher.GemmNtInt4(silk, sa, sw, ss, sc, rows, k, cols, weight.NumBlocks);
        silk.Finish();

        AssertScaled(silk.Download(sc, expected.Length), expected, $"gemm_nt_int4 {rows}x{k}x{cols}");
        silk.Release(sa); silk.Release(sw); silk.Release(ss); silk.Release(sc);
    }

    static void RequireSubgroup(SilkRuntime silk, string kernel)
    {
        if (!silk.SupportsSubgroups)
            Assert.Ignore("Subgroups not supported on this device; skipping INT4 subgroup parity.");
        Assert.That(silk.HasKernel(kernel), Is.True, $"{kernel} was not built on a subgroup device.");
    }

    static void RunSubgroupGemv(int k, int cols, bool hasBias, uint seed)
    {
        using var silk = Device();
        RequireSubgroup(silk, SilkKernels.RmsNormGemvSubgroupInt4);
        const float eps = 1e-5f;
        float[] x = Randoms(k, seed);
        float[] gamma = Randoms(k, seed + 1);
        float[] bias = hasBias ? Randoms(cols, seed + 2) : new float[cols];
        var weight = Quantize(Randoms(k * cols, seed + 3), k, cols);
        float[] normed = RmsNorm(x, gamma, eps);
        float[] expected = new float[cols];
        Int4Block32Kernels.MatMulTransposedB(normed, weight, expected, 1, k, cols);
        if (hasBias)
            for (int i = 0; i < cols; i++) expected[i] += bias[i];

        nint sx = silk.Allocate(k);
        nint sg = silk.Allocate(k);
        nint sw = UploadPacked(silk, weight.Data);
        nint ss = silk.Allocate(weight.Scales.Length);
        nint sb = silk.Allocate(cols);
        nint sc = silk.Allocate(cols);
        silk.Upload(sx, x);
        silk.Upload(sg, gamma);
        silk.Upload(ss, weight.Scales);
        silk.Upload(sb, bias);
        SilkLauncher.Fill(silk, sc, 0f, cols);
        SilkLauncher.RmsNormGemvSubgroupInt4(silk, sx, sg,
            [new SilkLauncher.GemvSlot(sw, sb, sc, cols, ss)],
            hasBias, 1, k, weight.NumBlocks, eps);
        silk.Finish();

        AssertScaled(silk.Download(sc, cols), expected, $"rms_norm_gemv_subgroup_int4 {k}x{cols} bias={hasBias}");
        silk.Release(sx); silk.Release(sg); silk.Release(sw); silk.Release(ss); silk.Release(sb); silk.Release(sc);
    }

    static void RunSubgroupRope(int hidden, int nHeadsQ, int nHeadsK, int headDim, int position, uint seed)
    {
        using var silk = Device();
        RequireSubgroup(silk, SilkKernels.RmsNormGemvSubgroupInt4Rope);
        const float eps = 1e-5f;
        int qCols = nHeadsQ * headDim;
        int kCols = nHeadsK * headDim;
        int half = headDim / 2;
        float[] x = Randoms(hidden, seed);
        float[] gamma = Randoms(hidden, seed + 1);
        var wq = Quantize(Randoms(hidden * qCols, seed + 2), hidden, qCols);
        var wk = Quantize(Randoms(hidden * kCols, seed + 3), hidden, kCols);
        var wv = Quantize(Randoms(hidden * kCols, seed + 4), hidden, kCols);
        float[] normed = RmsNorm(x, gamma, eps);
        float[] q = new float[qCols];
        float[] k = new float[kCols];
        float[] v = new float[kCols];
        Int4Block32Kernels.MatMulTransposedB(normed, wq, q, 1, hidden, qCols);
        Int4Block32Kernels.MatMulTransposedB(normed, wk, k, 1, hidden, kCols);
        Int4Block32Kernels.MatMulTransposedB(normed, wv, v, 1, hidden, kCols);

        int table = (position + 1) * half;
        float[] cos = new float[table];
        float[] sin = new float[table];
        for (int i = 0; i < table; i++)
        {
            float angle = 0.01f * (i + 1);
            cos[i] = MathF.Cos(angle);
            sin[i] = MathF.Sin(angle);
        }
        ApplyRope(q, nHeadsQ, headDim, position, cos, sin);
        ApplyRope(k, nHeadsK, headDim, position, cos, sin);

        nint sx = silk.Allocate(hidden);
        nint sg = silk.Allocate(hidden);
        nint swq = UploadPacked(silk, wq.Data);
        nint ssq = silk.Allocate(wq.Scales.Length);
        nint swk = UploadPacked(silk, wk.Data);
        nint ssk = silk.Allocate(wk.Scales.Length);
        nint swv = UploadPacked(silk, wv.Data);
        nint ssv = silk.Allocate(wv.Scales.Length);
        nint bias = silk.Allocate(Math.Max(qCols, kCols));
        nint sq = silk.Allocate(qCols);
        nint sk = silk.Allocate(kCols);
        nint sv = silk.Allocate(kCols);
        nint spos = silk.Allocate(1);
        nint scos = silk.Allocate(table);
        nint ssin = silk.Allocate(table);
        silk.Upload(sx, x);
        silk.Upload(sg, gamma);
        silk.Upload(ssq, wq.Scales);
        silk.Upload(ssk, wk.Scales);
        silk.Upload(ssv, wv.Scales);
        silk.Upload(spos, new[] { position });
        silk.Upload(scos, cos);
        silk.Upload(ssin, sin);
        SilkLauncher.Fill(silk, sq, 0f, qCols);
        SilkLauncher.Fill(silk, sk, 0f, kCols);
        SilkLauncher.Fill(silk, sv, 0f, kCols);
        SilkLauncher.RmsNormGemvSubgroupInt4Rope(silk, sx, sg,
            [
                new SilkLauncher.GemvSlot(swq, bias, sq, qCols, ssq),
                new SilkLauncher.GemvSlot(swk, bias, sk, kCols, ssk),
                new SilkLauncher.GemvSlot(swv, bias, sv, kCols, ssv),
            ],
            hasBias: false, aRows: 1, aCols: hidden, numBlocks: wq.NumBlocks, eps: eps,
            spos, scos, ssin, nHeadsQ, nHeadsK, headDim);
        silk.Finish();

        Assert.That(wq.NumBlocks, Is.EqualTo(wk.NumBlocks));
        AssertScaled(silk.Download(sq, qCols), q, "int4 subgroup rope Q");
        AssertScaled(silk.Download(sk, kCols), k, "int4 subgroup rope K");
        AssertScaled(silk.Download(sv, kCols), v, "int4 subgroup rope V");

        nint[] bufs = [sx, sg, swq, ssq, swk, ssk, swv, ssv, bias, sq, sk, sv, spos, scos, ssin];
        foreach (nint b in bufs) silk.Release(b);
    }

    static void RunSubgroupSwiGlu(int k, int cols, uint seed)
    {
        using var silk = Device();
        RequireSubgroup(silk, SilkKernels.RmsNormGemvSwiGluSubgroupInt4);
        const float eps = 1e-5f;
        float[] x = Randoms(k, seed);
        float[] gamma = Randoms(k, seed + 1);
        var gate = Quantize(Randoms(k * cols, seed + 2), k, cols);
        var up = Quantize(Randoms(k * cols, seed + 3), k, cols);
        float[] normed = RmsNorm(x, gamma, eps);
        float[] g = new float[cols];
        float[] u = new float[cols];
        Int4Block32Kernels.MatMulTransposedB(normed, gate, g, 1, k, cols);
        Int4Block32Kernels.MatMulTransposedB(normed, up, u, 1, k, cols);
        var expected = new float[cols];
        for (int i = 0; i < cols; i++)
            expected[i] = g[i] * (1f / (1f + MathF.Exp(-g[i]))) * u[i];

        nint sx = silk.Allocate(k);
        nint sg = silk.Allocate(k);
        nint swg = UploadPacked(silk, gate.Data);
        nint ssg = silk.Allocate(gate.Scales.Length);
        nint swu = UploadPacked(silk, up.Data);
        nint ssu = silk.Allocate(up.Scales.Length);
        nint so = silk.Allocate(cols);
        silk.Upload(sx, x);
        silk.Upload(sg, gamma);
        silk.Upload(ssg, gate.Scales);
        silk.Upload(ssu, up.Scales);
        SilkLauncher.Fill(silk, so, 0f, cols);
        SilkLauncher.RmsNormGemvSwiGluSubgroupInt4(silk, sx, sg, swg, ssg, swu, ssu, so, k, cols, gate.NumBlocks, eps);
        silk.Finish();

        Assert.That(gate.NumBlocks, Is.EqualTo(up.NumBlocks));
        AssertScaled(silk.Download(so, cols), expected, $"rms_norm_gemv_swiglu_subgroup_int4 {k}x{cols}");
        silk.Release(sx); silk.Release(sg); silk.Release(swg); silk.Release(ssg); silk.Release(swu); silk.Release(ssu); silk.Release(so);
    }

    static void AssertBitsEqual(float[] actual, float[] expected, string label)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.That(BitConverter.SingleToInt32Bits(actual[i]),
                Is.EqualTo(BitConverter.SingleToInt32Bits(expected[i])),
                $"{label} element {i}");
        }
    }

    static Int4Block32Weight Quantize(float[] transposed, int inDim, int outDim)
    {
        var (packed, scales) = Int4Block32Quantizer.Quantize(transposed, inDim, outDim);
        return Int4Block32Quantizer.ToWeight(packed, scales, inDim, outDim);
    }

    static nint UploadPacked(SilkRuntime silk, byte[] packed)
    {
        nint buf = silk.AllocateBytes((ulong)packed.Length);
        silk.Upload(buf, MemoryMarshal.Cast<byte, sbyte>(packed));
        return buf;
    }

    static float[] RmsNorm(float[] x, float[] gamma, float eps)
    {
        double ssq = 0;
        for (int i = 0; i < x.Length; i++) ssq += (double)x[i] * x[i];
        float scale = 1f / MathF.Sqrt((float)(ssq / x.Length) + eps);
        var y = new float[x.Length];
        for (int i = 0; i < x.Length; i++) y[i] = x[i] * scale * gamma[i];
        return y;
    }

    static void ApplyRope(float[] values, int heads, int headDim, int position, float[] cos, float[] sin)
    {
        int half = headDim / 2;
        for (int h = 0; h < heads; h++)
        {
            for (int i = 0; i < half; i++)
            {
                int ac = h * headDim + i;
                int uc = ac + half;
                int t = position * half + i;
                float lo = values[ac];
                float hi = values[uc];
                values[ac] = lo * cos[t] - hi * sin[t];
                values[uc] = lo * sin[t] + hi * cos[t];
            }
        }
    }

    static void AssertScaled(float[] actual, float[] expected, string label)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        float maxScaled = 0f;
        int worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float scaled = MathF.Abs(actual[i] - expected[i]) / (1f + MathF.Abs(expected[i]));
            if (scaled > maxScaled) { maxScaled = scaled; worst = i; }
        }
        Assert.That(maxScaled, Is.LessThanOrEqualTo(ScaledResidual),
            $"{label}: max scaled residual {maxScaled:E3} at [{worst}] actual={actual[worst]} expected={expected[worst]}");
    }
}

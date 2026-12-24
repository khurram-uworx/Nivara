using System.Runtime.InteropServices;
using Nivara.AutoDiff.Nn;
using Nivara.Silk;
using NUnit.Framework;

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
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk INT4 kernel parity tests."); throw; }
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

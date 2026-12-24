using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity pins for true single-kernel base+LoRA GEMV fusion (#1546).
/// Fused kernels must reproduce the unfused reference: base projection + LoRA A GEMM +
/// GemmGemvScaledAdd, with identical floating-point accumulation order.
/// </summary>
[Category("Gpu")]
public sealed class SilkGemmGemvLoraTests
{
    const int ACols = 40;

    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GEMV LoRA fusion verification."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    static ushort[] ToBf16(float[] values)
    {
        var result = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++)
            result[i] = (ushort)(BitConverter.SingleToInt32Bits(values[i]) >> 16);
        return result;
    }

    static (sbyte[] Data, float[] Scales) QuantizeInt8(float[] values, int inDim, int outDim)
        => SilkInt8Quantizer.Quantize(values, inDim, outDim);

    static void AssertBitwiseEqual(float[] expected, float[] actual, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), context);
        for (int i = 0; i < expected.Length; i++)
        {
            int want = BitConverter.SingleToInt32Bits(expected[i]);
            int got = BitConverter.SingleToInt32Bits(actual[i]);
            Assert.That(got, Is.EqualTo(want),
                $"{context} element {i} differs: expected 0x{want:X8}, got 0x{got:X8}");
        }
    }

    [Test]
    public void GemmGemvLora_F32_MatchesUnfused_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15460001u);
                    float[] w = Randoms(ACols * bCols, 0x15460002u);
                    float[] loraA = Randoms(ACols * rank, 0x15460003u);
                    float[] loraB = Randoms(rank * bCols, 0x15460004u);

                    nint sa = silk.Allocate(a.Length);
                    nint sw = silk.Allocate(w.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(sw, w);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);

                    // Unfused reference: base GEMM (rows==1) + LoRA A GEMM + GemmGemvScaledAdd
                    SilkLauncher.Gemm(silk, sa, sw, sRef, 1, ACols, bCols);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvLora(silk, sa, sw, slA, slB, sFused, scale, ACols, bCols, rank);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"F32 bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(sw); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvAddLora_F32_MatchesUnfused_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15461001u);
                    float[] w = Randoms(ACols * bCols, 0x15461002u);
                    float[] loraA = Randoms(ACols * rank, 0x15461003u);
                    float[] loraB = Randoms(rank * bCols, 0x15461004u);
                    float[] residual = Randoms(bCols, 0x15461005u);

                    nint sa = silk.Allocate(a.Length);
                    nint sw = silk.Allocate(w.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRes = silk.Allocate(residual.Length);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(sw, w);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);
                    silk.Upload(sRes, residual);

                    SilkLauncher.GemmGemvAdd(silk, sa, sw, sRef, sRes, ACols, bCols);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvAddLora(silk, sa, sw, slA, slB, sFused, sRes, scale, ACols, bCols, rank);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"F32 residual bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(sw); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRes); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvLora_Bf16_MatchesUnfused_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15462001u);
                    ushort[] w = ToBf16(Randoms(ACols * bCols, 0x15462002u));
                    float[] loraA = Randoms(ACols * rank, 0x15462003u);
                    float[] loraB = Randoms(rank * bCols, 0x15462004u);

                    nint sa = silk.Allocate(a.Length);
                    nint sw = silk.Allocate(w.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(sw, w);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);

                    // Reference: BF16 base GEMM (rows==1) + LoRA A GEMM + GemmGemvScaledAdd
                    SilkLauncher.GemmBf16(silk, sa, sw, sRef, 1, ACols, bCols);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvLoraBf16(silk, sa, sw, slA, slB, sFused, scale, ACols, bCols, rank);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"BF16 bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(sw); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvAddLora_Bf16_MatchesUnfused_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15463001u);
                    ushort[] w = ToBf16(Randoms(ACols * bCols, 0x15463002u));
                    float[] loraA = Randoms(ACols * rank, 0x15463003u);
                    float[] loraB = Randoms(rank * bCols, 0x15463004u);
                    float[] residual = Randoms(bCols, 0x15463005u);

                    nint sa = silk.Allocate(a.Length);
                    nint sw = silk.Allocate(w.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRes = silk.Allocate(residual.Length);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(sw, w);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);
                    silk.Upload(sRes, residual);

                    SilkLauncher.GemmGemvAddBf16(silk, sa, sw, sRef, sRes, ACols, bCols);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvAddLoraBf16(silk, sa, sw, slA, slB, sFused, sRes, scale, ACols, bCols, rank);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"BF16 residual bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(sw); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRes); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvLora_Int8_MatchesUnfused_BitForBit()
    {
        int[] widths = [32, 64, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15464001u);
                    float[] wF = Randoms(ACols * bCols, 0x15464002u);
                    var (wQ, wS) = QuantizeInt8(wF, ACols, bCols);
                    int numBlocks = (ACols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
                    float[] loraA = Randoms(ACols * rank, 0x15464003u);
                    float[] loraB = Randoms(rank * bCols, 0x15464004u);

                    nint sa = silk.Allocate(a.Length);
                    nint swQ = silk.Allocate(wQ.Length);
                    nint swS = silk.Allocate(wS.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(swQ, wQ);
                    silk.Upload(swS, wS);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);

                    SilkLauncher.GemmGemvInt8(silk, sa, swQ, swS, sRef, ACols, bCols, numBlocks);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvLoraInt8(silk, sa, swQ, swS, slA, slB, sFused, scale, ACols, bCols, rank, numBlocks);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"INT8 bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(swQ); silk.Release(swS); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvAddLora_Int8_MatchesUnfused_BitForBit()
    {
        int[] widths = [32, 64, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15465001u);
                    float[] wF = Randoms(ACols * bCols, 0x15465002u);
                    var (wQ, wS) = QuantizeInt8(wF, ACols, bCols);
                    int numBlocks = (ACols + SilkInt8Quantizer.BlockSize - 1) / SilkInt8Quantizer.BlockSize;
                    float[] loraA = Randoms(ACols * rank, 0x15465003u);
                    float[] loraB = Randoms(rank * bCols, 0x15465004u);
                    float[] residual = Randoms(bCols, 0x15465005u);

                    nint sa = silk.Allocate(a.Length);
                    nint swQ = silk.Allocate(wQ.Length);
                    nint swS = silk.Allocate(wS.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRes = silk.Allocate(residual.Length);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(swQ, wQ);
                    silk.Upload(swS, wS);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);
                    silk.Upload(sRes, residual);

                    SilkLauncher.GemmGemvAddInt8(silk, sa, swQ, swS, sRef, sRes, ACols, bCols, numBlocks);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvAddLoraInt8(silk, sa, swQ, swS, slA, slB, sFused, sRes, scale, ACols, bCols, rank, numBlocks);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"INT8 residual bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(swQ); silk.Release(swS); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRes); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvLora_Int4_MatchesUnfused_BitForBit()
    {
        int[] widths = [32, 64, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15466001u);
                    float[] wF = Randoms(ACols * bCols, 0x15466002u);
                    var (wQ, wS) = SilkInt4Quantizer.Quantize(wF, ACols, bCols);
                    int numBlocks = (ACols + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
                    float[] loraA = Randoms(ACols * rank, 0x15466003u);
                    float[] loraB = Randoms(rank * bCols, 0x15466004u);

                    nint sa = silk.Allocate(a.Length);
                    nint swQ = silk.AllocateBytes((ulong)wQ.Length);
                    nint swS = silk.Allocate(wS.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(swQ, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wQ.AsSpan()));
                    silk.Upload(swS, wS);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);

                    SilkLauncher.GemmGemvInt4(silk, sa, swQ, swS, sRef, ACols, bCols, numBlocks);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvLoraInt4(silk, sa, swQ, swS, slA, slB, sFused, scale, ACols, bCols, rank, numBlocks);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"INT4 bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(swQ); silk.Release(swS); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRef); silk.Release(sFused);
                }
    }

    [Test]
    public void GemmGemvAddLora_Int4_MatchesUnfused_BitForBit()
    {
        int[] widths = [32, 64, 96];
        int[] ranks = [1, 4, 16];
        float[] scales = [1.0f, 0.5f, -0.75f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (int rank in ranks)
                foreach (float scale in scales)
                {
                    float[] a = Randoms(ACols, 0x15467001u);
                    float[] wF = Randoms(ACols * bCols, 0x15467002u);
                    var (wQ, wS) = SilkInt4Quantizer.Quantize(wF, ACols, bCols);
                    int numBlocks = (ACols + SilkInt4Quantizer.BlockSize - 1) / SilkInt4Quantizer.BlockSize;
                    float[] loraA = Randoms(ACols * rank, 0x15467003u);
                    float[] loraB = Randoms(rank * bCols, 0x15467004u);
                    float[] residual = Randoms(bCols, 0x15467005u);

                    nint sa = silk.Allocate(a.Length);
                    nint swQ = silk.AllocateBytes((ulong)wQ.Length);
                    nint swS = silk.Allocate(wS.Length);
                    nint slA = silk.Allocate(loraA.Length);
                    nint slB = silk.Allocate(loraB.Length);
                    nint sTmp = silk.Allocate(rank);
                    nint sRes = silk.Allocate(residual.Length);
                    nint sRef = silk.Allocate(bCols);
                    nint sFused = silk.Allocate(bCols);
                    silk.Upload(sa, a);
                    silk.Upload(swQ, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wQ.AsSpan()));
                    silk.Upload(swS, wS);
                    silk.Upload(slA, loraA);
                    silk.Upload(slB, loraB);
                    silk.Upload(sRes, residual);

                    SilkLauncher.GemmGemvAddInt4(silk, sa, swQ, swS, sRef, sRes, ACols, bCols, numBlocks);
                    SilkLauncher.Gemm(silk, sa, slA, sTmp, 1, ACols, rank);
                    SilkLauncher.GemmGemvScaledAdd(silk, sTmp, slB, sRef, scale, rank, bCols);

                    SilkLauncher.GemmGemvAddLoraInt4(silk, sa, swQ, swS, slA, slB, sFused, sRes, scale, ACols, bCols, rank, numBlocks);
                    silk.Finish();

                    AssertBitwiseEqual(silk.Download(sRef, bCols), silk.Download(sFused, bCols),
                        $"INT4 residual bCols={bCols} rank={rank} scale={scale}");

                    silk.Release(sa); silk.Release(swQ); silk.Release(swS); silk.Release(slA); silk.Release(slB); silk.Release(sTmp); silk.Release(sRes); silk.Release(sRef); silk.Release(sFused);
                }
    }
}

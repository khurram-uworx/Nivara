using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Pins the LoRA epilogue fusion kernels (issue #1462): GemmGemvScaledAdd and GemmScaledAdd
/// must reproduce the unfused reference (dot product + scaled accumulate) with the expected
/// floating-point semantics.
/// </summary>
[Category("Gpu")]
public sealed class SilkGemmScaledAddTests
{
    const int ACols = 40;

    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GEMM scaled-add verification."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    [Test]
    public void GemmGemvScaledAdd_MatchesGemmScaledAdd_Arows1_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        float[] scales = [1.0f, 0.5f, -0.75f, 2.0f];

        using var silk = Device();
        foreach (int bCols in widths)
            foreach (float scale in scales)
            {
                float[] a = Randoms(ACols, 0x14620001u);
                float[] b = Randoms(ACols * bCols, 0x14620002u);
                float[] initial = Randoms(bCols, 0x14620003u);

                nint sa = silk.Allocate(a.Length);
                nint sb = silk.Allocate(b.Length);
                nint scRow4 = silk.Allocate(bCols);
                nint scGemv = silk.Allocate(bCols);
                silk.Upload(sa, a);
                silk.Upload(sb, b);
                silk.Upload(scRow4, initial);
                silk.Upload(scGemv, initial);

                SilkLauncher.GemmScaledAdd(silk, sa, sb, scRow4, scale, 1, ACols, bCols);
                SilkLauncher.GemmGemvScaledAdd(silk, sa, sb, scGemv, scale, ACols, bCols);
                silk.Finish();

                float[] row4 = silk.Download(scRow4, bCols);
                float[] gemv = silk.Download(scGemv, bCols);

                for (int i = 0; i < bCols; i++)
                {
                    int want = BitConverter.SingleToInt32Bits(row4[i]);
                    int got = BitConverter.SingleToInt32Bits(gemv[i]);
                    Assert.That(got, Is.EqualTo(want),
                        $"bCols={bCols} scale={scale} element {i} differs: row4 0x{want:X8}, gemv 0x{got:X8}");
                }

                silk.Release(sa); silk.Release(sb); silk.Release(scRow4); silk.Release(scGemv);
            }
    }

    [Test]
    public void GemmScaledAdd_ScaleOne_MatchesGemmAdd_BitForBit()
    {
        int[] widths = [25, 26, 27, 96];
        int[] rows = [1, 2, 4, 7];

        using var silk = Device();
        foreach (int aRows in rows)
            foreach (int bCols in widths)
            {
                float[] a = Randoms(aRows * ACols, 0x14620011u);
                float[] b = Randoms(ACols * bCols, 0x14620012u);
                float[] initial = Randoms(aRows * bCols, 0x14620013u);
                int n = aRows * bCols;

                nint sa = silk.Allocate(a.Length);
                nint sb = silk.Allocate(b.Length);
                nint sinitial = silk.Allocate(initial.Length);
                nint scAdd = silk.Allocate(n);
                nint scScaled = silk.Allocate(n);
                silk.Upload(sa, a);
                silk.Upload(sb, b);
                silk.Upload(sinitial, initial);
                silk.Upload(scScaled, initial);

                SilkLauncher.GemmAdd(silk, sa, sb, scAdd, sinitial, aRows, ACols, bCols);
                SilkLauncher.GemmScaledAdd(silk, sa, sb, scScaled, 1.0f, aRows, ACols, bCols);
                silk.Finish();

                float[] add = silk.Download(scAdd, n);
                float[] scaled = silk.Download(scScaled, n);

                for (int i = 0; i < n; i++)
                {
                    int want = BitConverter.SingleToInt32Bits(add[i]);
                    int got = BitConverter.SingleToInt32Bits(scaled[i]);
                    Assert.That(got, Is.EqualTo(want),
                        $"aRows={aRows} bCols={bCols} element {i} differs: add 0x{want:X8}, scaled 0x{got:X8}");
                }

                silk.Release(sa); silk.Release(sb); silk.Release(sinitial); silk.Release(scAdd); silk.Release(scScaled);
            }
    }
}

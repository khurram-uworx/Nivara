using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity for tiled GEMM residual-add epilogues used by SmolLM/Qwen prefill (#1463):
/// <c>gemm_row4_add</c> and <c>gemm_row4_add_bf16</c> must match a CPU reference
/// computing <c>c = a*b + residual</c> with ascending-k accumulation, including the
/// in-place case <c>c == residual</c>.
/// </summary>
[Category("Gpu")]
public sealed class SilkGemmAddEpilogueTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GemmAdd epilogue verification."); throw; }
    }

    static ushort ToBf16(float f) => (ushort)(BitConverter.SingleToInt32Bits(f) >> 16);
    static float FromBf16(ushort b) => BitConverter.Int32BitsToSingle(((int)b) << 16);

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var v = new float[count];
        for (int i = 0; i < count; i++) v[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return v;
    }

    static float[] ReferenceF32(float[] a, float[] b, float[] residual, int rows, int aCols, int bCols)
    {
        var c = new float[rows * bCols];
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < bCols; j++)
            {
                float acc = 0f;
                int aBase = r * aCols;
                for (int k = 0; k < aCols; k++) acc += a[aBase + k] * b[k * bCols + j];
                c[r * bCols + j] = acc + residual[r * bCols + j];
            }
        }
        return c;
    }

    static float[] ReferenceBf16(float[] a, ushort[] b, float[] residual, int rows, int aCols, int bCols)
    {
        var c = new float[rows * bCols];
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < bCols; j++)
            {
                float acc = 0f;
                int aBase = r * aCols;
                for (int k = 0; k < aCols; k++) acc += a[aBase + k] * FromBf16(b[k * bCols + j]);
                c[r * bCols + j] = acc + residual[r * bCols + j];
            }
        }
        return c;
    }

    static void AssertBitEqual(float[] expected, float[] actual, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            int want = BitConverter.SingleToInt32Bits(expected[i]);
            int got = BitConverter.SingleToInt32Bits(actual[i]);
            Assert.That(got, Is.EqualTo(want),
                $"{context} element {i}: expected 0x{want:X8}, got 0x{got:X8}");
        }
    }

    [Test]
    public void GemmAdd_F32_MatchesReference()
    {
        using var silk = Device();
        foreach ((int rows, int aCols, int bCols) in new[] { (1, 40, 25), (1, 40, 96), (4, 32, 33), (7, 64, 64) })
        {
            float[] a = Randoms(rows * aCols, 0x14630001u);
            float[] b = Randoms(aCols * bCols, 0x14630002u);
            float[] residual = Randoms(rows * bCols, 0x14630003u);
            float[] expected = ReferenceF32(a, b, residual, rows, aCols, bCols);

            nint sa = silk.Allocate(a.Length); silk.Upload(sa, a);
            nint sb = silk.Allocate(b.Length); silk.Upload(sb, b);
            nint sres = silk.Allocate(residual.Length); silk.Upload(sres, residual);
            nint sout = silk.Allocate(expected.Length);

            SilkLauncher.GemmAdd(silk, sa, sb, sout, sres, rows, aCols, bCols);
            silk.Finish();
            float[] actual = silk.Download(sout, expected.Length);

            AssertBitEqual(expected, actual, $"F32 rows={rows} aCols={aCols} bCols={bCols}");

            silk.Release(sa); silk.Release(sb); silk.Release(sres); silk.Release(sout);
        }
    }

    [Test]
    public void GemmAddBf16_MatchesReference()
    {
        using var silk = Device();
        foreach ((int rows, int aCols, int bCols) in new[] { (1, 40, 25), (1, 40, 96), (4, 32, 33), (7, 64, 64) })
        {
            float[] a = Randoms(rows * aCols, 0x14630011u);
            float[] bFloat = Randoms(aCols * bCols, 0x14630012u);
            ushort[] b = new ushort[bFloat.Length];
            for (int i = 0; i < b.Length; i++) b[i] = ToBf16(bFloat[i]);
            float[] residual = Randoms(rows * bCols, 0x14630013u);
            float[] expected = ReferenceBf16(a, b, residual, rows, aCols, bCols);

            nint sa = silk.Allocate(a.Length); silk.Upload(sa, a);
            nint sb = silk.Allocate(b.Length); silk.Upload(sb, b);
            nint sres = silk.Allocate(residual.Length); silk.Upload(sres, residual);
            nint sout = silk.Allocate(expected.Length);

            SilkLauncher.GemmAddBf16(silk, sa, sb, sout, sres, rows, aCols, bCols);
            silk.Finish();
            float[] actual = silk.Download(sout, expected.Length);

            AssertBitEqual(expected, actual, $"BF16 rows={rows} aCols={aCols} bCols={bCols}");

            silk.Release(sa); silk.Release(sb); silk.Release(sres); silk.Release(sout);
        }
    }

    [Test]
    public void GemmAdd_F32_InPlaceResidual_MatchesReference()
    {
        using var silk = Device();
        foreach ((int rows, int aCols, int bCols) in new[] { (1, 40, 27), (4, 32, 33) })
        {
            float[] a = Randoms(rows * aCols, 0x14630021u);
            float[] b = Randoms(aCols * bCols, 0x14630022u);
            float[] residual = Randoms(rows * bCols, 0x14630023u);
            float[] expected = ReferenceF32(a, b, residual, rows, aCols, bCols);

            nint sa = silk.Allocate(a.Length); silk.Upload(sa, a);
            nint sb = silk.Allocate(b.Length); silk.Upload(sb, b);
            nint sc = silk.Allocate(residual.Length); silk.Upload(sc, residual);

            SilkLauncher.GemmAdd(silk, sa, sb, sc, sc, rows, aCols, bCols);
            silk.Finish();
            float[] actual = silk.Download(sc, expected.Length);

            AssertBitEqual(expected, actual, $"F32 in-place rows={rows} aCols={aCols} bCols={bCols}");

            silk.Release(sa); silk.Release(sb); silk.Release(sc);
        }
    }

    [Test]
    public void GemmAddBf16_InPlaceResidual_MatchesReference()
    {
        using var silk = Device();
        foreach ((int rows, int aCols, int bCols) in new[] { (1, 40, 27), (4, 32, 33) })
        {
            float[] a = Randoms(rows * aCols, 0x14630031u);
            float[] bFloat = Randoms(aCols * bCols, 0x14630032u);
            ushort[] b = new ushort[bFloat.Length];
            for (int i = 0; i < b.Length; i++) b[i] = ToBf16(bFloat[i]);
            float[] residual = Randoms(rows * bCols, 0x14630033u);
            float[] expected = ReferenceBf16(a, b, residual, rows, aCols, bCols);

            nint sa = silk.Allocate(a.Length); silk.Upload(sa, a);
            nint sb = silk.Allocate(b.Length); silk.Upload(sb, b);
            nint sc = silk.Allocate(residual.Length); silk.Upload(sc, residual);

            SilkLauncher.GemmAddBf16(silk, sa, sb, sc, sc, rows, aCols, bCols);
            silk.Finish();
            float[] actual = silk.Download(sc, expected.Length);

            AssertBitEqual(expected, actual, $"BF16 in-place rows={rows} aCols={aCols} bCols={bCols}");

            silk.Release(sa); silk.Release(sb); silk.Release(sc);
        }
    }
}

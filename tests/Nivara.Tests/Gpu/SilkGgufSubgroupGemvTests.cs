using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;
using System.Runtime.InteropServices;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity for the GGUF k-quant subgroup (K-split) decode kernels (#1843). Each variant is checked
/// twice: against the base GGUF kernel it replaces, and against a CPU reference decoded from the
/// same quantized bytes. The K-split variant accumulates in strided order, so parity with the base
/// kernel is tolerance-based rather than bit-exact; the CPU anchor is what keeps a decode defect
/// shared by both kernels from passing unnoticed.
/// </summary>
[Category("Gpu")]
public sealed class SilkGgufSubgroupGemvTests
{
    const float Eps = 1e-6f;

    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GGUF subgroup parity."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    static float[] PositiveRandoms(int count, uint seed)
    {
        var values = Randoms(count, seed);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Abs(values[i]) + 0.1f;
        return values;
    }

    /// <summary>Relative comparison, so a large logit does not need a looser absolute bound than a
    /// small one. Both operands near zero fall back to an absolute floor of 1.</summary>
    static void AssertClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, float tol, string label)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            float scale = MathF.Max(1f, MathF.Max(MathF.Abs(actual[i]), MathF.Abs(expected[i])));
            Assert.That(diff / scale, Is.LessThanOrEqualTo(tol),
                $"{label}[{i}]: expected {expected[i]}, got {actual[i]} (diff={diff}, scale={scale})");
        }
    }

    static float[] Decode(byte[] raw, GgmlType type, int outDim, int inDim)
    {
        var dims = new[] { (ulong)inDim, (ulong)outDim };
        var info = new GgufTensorInfo("w", dims, type, 0);
        return GgufTensorDecoder.Decode(info, raw, "test").Data;
    }

    static nint UploadBytes(SilkRuntime runtime, byte[] raw)
    {
        nint buffer = runtime.AllocateBytes((ulong)raw.Length);
        runtime.Upload(buffer, MemoryMarshal.Cast<byte, sbyte>(raw));
        return buffer;
    }

    [Test]
    public void RmsNormLmHeadQ8_0Subgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 128;
        const int bCols = 37;

        byte[] w = EncodeQ8_0(bCols, aCols);
        float[] x = Randoms(aCols, 0x18430001);
        float[] gamma = PositiveRandoms(aCols, 0x18430002);

        float[] refW = Decode(w, GgmlType.Q8_0, bCols, aCols);
        float[] expected = ReferenceLmHead(x, gamma, refW, aCols, bCols);

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        nint wb = UploadBytes(silk, w);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            SilkLauncher.RmsNormLmHeadQ8_0(silk, xb, gb, wb, baseOut, aCols, bCols, Eps);
            SilkLauncher.RmsNormLmHeadQ8_0Subgroup(silk, xb, gb, wb, subOut, aCols, bCols, Eps);

            float[] baseLogits = silk.Download(baseOut, bCols);
            float[] subLogits = silk.Download(subOut, bCols);

            AssertClose(baseLogits, expected, 5e-3f, "base");
            AssertClose(subLogits, expected, 5e-3f, "subgroup");
            AssertClose(subLogits, baseLogits, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { xb, gb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvSwiGluQ5_0Subgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 96;
        const int interCols = 40;

        byte[] wGate = EncodeQ5_0(interCols, aCols, 0x18430003);
        byte[] wUp = EncodeQ5_0(interCols, aCols, 0x18430004);
        float[] x = Randoms(aCols, 0x18430005);
        float[] gamma = PositiveRandoms(aCols, 0x18430006);

        float[] refGate = Decode(wGate, GgmlType.Q5_0, interCols, aCols);
        float[] refUp = Decode(wUp, GgmlType.Q5_0, interCols, aCols);
        float[] expected = ReferenceSwiGlu(x, gamma, refGate, refUp, aCols, interCols);

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        nint gateb = UploadBytes(silk, wGate);
        nint upb = UploadBytes(silk, wUp);
        nint baseOut = silk.Allocate(interCols);
        nint subOut = silk.Allocate(interCols);
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            SilkLauncher.RmsNormGemvSwiGluQ5_0(silk, xb, gb, gateb, upb, baseOut, aCols, interCols, Eps);
            SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup(silk, xb, gb, gateb, upb, subOut, aCols, interCols, Eps);

            float[] baseInter = silk.Download(baseOut, interCols);
            float[] subInter = silk.Download(subOut, interCols);

            AssertClose(baseInter, expected, 5e-3f, "base");
            AssertClose(subInter, expected, 5e-3f, "subgroup");
            AssertClose(subInter, baseInter, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { xb, gb, gateb, upb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvSwiGluQ5_0Subgroup_LockedShape_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 896;
        const int interCols = 256;

        byte[] wGate = EncodeQ5_0(interCols, aCols, 0x18860001);
        byte[] wUp = EncodeQ5_0(interCols, aCols, 0x18860002);
        float[] x = Randoms(aCols, 0x18860003);
        float[] gamma = PositiveRandoms(aCols, 0x18860004);

        float[] refGate = Decode(wGate, GgmlType.Q5_0, interCols, aCols);
        float[] refUp = Decode(wUp, GgmlType.Q5_0, interCols, aCols);
        float[] expected = ReferenceSwiGlu(x, gamma, refGate, refUp, aCols, interCols);

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        nint gateb = UploadBytes(silk, wGate);
        nint upb = UploadBytes(silk, wUp);
        nint baseOut = silk.Allocate(interCols);
        nint subOut = silk.Allocate(interCols);
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            SilkLauncher.RmsNormGemvSwiGluQ5_0(silk, xb, gb, gateb, upb, baseOut, aCols, interCols, Eps);
            SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup(silk, xb, gb, gateb, upb, subOut, aCols, interCols, Eps);

            float[] baseInter = silk.Download(baseOut, interCols);
            float[] subInter = silk.Download(subOut, interCols);

            AssertClose(baseInter, expected, 5e-3f, "base");
            AssertClose(subInter, expected, 5e-3f, "subgroup");
            AssertClose(subInter, baseInter, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { xb, gb, gateb, upb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void GemmGemvAddQ4KSubgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 512;
        const int bCols = 33;

        byte[] w = EncodeQ4K(bCols, aCols);
        float[] a = Randoms(aCols, 0x18430007);
        float[] residual = Randoms(bCols, 0x18430008);

        float[] refW = Decode(w, GgmlType.Q4_K, bCols, aCols);
        float[] expected = ReferenceGemvAdd(a, refW, residual, aCols, bCols);

        nint ab = silk.Allocate(aCols);
        nint rb = silk.Allocate(bCols);
        nint wb = UploadBytes(silk, w);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(ab, a);
            silk.Upload(rb, residual);
            SilkLauncher.GemmGemvAddQ4K(silk, ab, wb, baseOut, rb, aCols, bCols);
            SilkLauncher.GemmGemvAddQ4KSubgroup(silk, ab, wb, subOut, rb, aCols, bCols);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);

            AssertClose(baseC, expected, 5e-3f, "base");
            AssertClose(subC, expected, 5e-3f, "subgroup");
            AssertClose(subC, baseC, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { ab, rb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void GemmGemvAddQ6KSubgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 256;
        const int bCols = 19;

        byte[] w = EncodeQ6K(bCols, aCols);
        float[] a = Randoms(aCols, 0x18430009);
        float[] residual = Randoms(bCols, 0x1843000a);

        float[] refW = Decode(w, GgmlType.Q6_K, bCols, aCols);
        float[] expected = ReferenceGemvAdd(a, refW, residual, aCols, bCols);

        nint ab = silk.Allocate(aCols);
        nint rb = silk.Allocate(bCols);
        nint wb = UploadBytes(silk, w);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(ab, a);
            silk.Upload(rb, residual);
            SilkLauncher.GemmGemvAddQ6K(silk, ab, wb, baseOut, rb, aCols, bCols);
            SilkLauncher.GemmGemvAddQ6KSubgroup(silk, ab, wb, subOut, rb, aCols, bCols);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);

            AssertClose(baseC, expected, 5e-3f, "base");
            AssertClose(subC, expected, 5e-3f, "subgroup");
            AssertClose(subC, baseC, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { ab, rb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void GemmGemvAddQ8_0Subgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 128;
        const int bCols = 17;

        byte[] w = EncodeQ8_0(bCols, aCols);
        float[] a = Randoms(aCols, 0x18770001);
        float[] residual = Randoms(bCols, 0x18770002);

        float[] refW = Decode(w, GgmlType.Q8_0, bCols, aCols);
        float[] expected = ReferenceGemvAdd(a, refW, residual, aCols, bCols);

        nint ab = silk.Allocate(aCols);
        nint rb = silk.Allocate(bCols);
        nint wb = UploadBytes(silk, w);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(ab, a);
            silk.Upload(rb, residual);
            SilkLauncher.GemmGemvAddQ8_0(silk, ab, wb, baseOut, rb, aCols, bCols);
            SilkLauncher.GemmGemvAddQ8_0Subgroup(silk, ab, wb, subOut, rb, aCols, bCols);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);

            AssertClose(baseC, expected, 5e-3f, "base");
            AssertClose(subC, expected, 5e-3f, "subgroup");
            AssertClose(subC, baseC, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { ab, rb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void GemmGemvAddQ5_0Subgroup_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 128;
        const int bCols = 19;

        byte[] w = EncodeQ5_0(bCols, aCols, 0x18770003);
        float[] a = Randoms(aCols, 0x18770004);
        float[] residual = Randoms(bCols, 0x18770005);

        float[] refW = Decode(w, GgmlType.Q5_0, bCols, aCols);
        float[] expected = ReferenceGemvAdd(a, refW, residual, aCols, bCols);

        nint ab = silk.Allocate(aCols);
        nint rb = silk.Allocate(bCols);
        nint wb = UploadBytes(silk, w);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(ab, a);
            silk.Upload(rb, residual);
            SilkLauncher.GemmGemvAddQ5_0(silk, ab, wb, baseOut, rb, aCols, bCols);
            SilkLauncher.GemmGemvAddQ5_0Subgroup(silk, ab, wb, subOut, rb, aCols, bCols);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);

            AssertClose(baseC, expected, 5e-3f, "base");
            AssertClose(subC, expected, 5e-3f, "subgroup");
            AssertClose(subC, baseC, 1e-4f, "subgroup-vs-base");
        }
        finally
        {
            foreach (nint b in new[] { ab, rb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void GemmGemvAddQ8_0Subgroup_UnalignedReduction_FallsBackToBase()
    {
        using var silk = Device();
        const int aCols = 100;
        const int bCols = 9;

        float[] a = Randoms(aCols, 0x18770006);
        float[] residual = Randoms(bCols, 0x18770007);
        float[] w = Randoms(bCols * aCols, 0x18770008);

        nint ab = silk.Allocate(aCols);
        nint rb = silk.Allocate(bCols);
        nint wb = silk.Allocate(bCols * aCols);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(ab, a);
            silk.Upload(rb, residual);
            silk.Upload(wb, w);
            SilkLauncher.GemmGemvAddQ8_0(silk, ab, wb, baseOut, rb, aCols, bCols);
            SilkLauncher.GemmGemvAddQ8_0Subgroup(silk, ab, wb, subOut, rb, aCols, bCols);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);
            for (int i = 0; i < bCols; i++)
                Assert.That(subC[i], Is.EqualTo(baseC[i]), $"col[{i}]");
        }
        finally
        {
            foreach (nint b in new[] { ab, rb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    /// <summary>The subgroup geometry assumes a 32-element block per lane, so an unaligned
    /// reduction length must route to the base kernel. Comparing against the base launcher pins
    /// that: the fallback is the same kernel, so the output is bit-identical.</summary>
    [Test]
    public void RmsNormLmHeadQ8_0Subgroup_UnalignedReduction_FallsBackToBase()
    {
        using var silk = Device();
        const int aCols = 100;
        const int bCols = 9;

        float[] x = Randoms(aCols, 0x1843000b);
        float[] gamma = PositiveRandoms(aCols, 0x1843000c);
        float[] w = Randoms(bCols * aCols, 0x1843000d);

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        nint wb = silk.Allocate(bCols * aCols);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            silk.Upload(wb, w);
            SilkLauncher.RmsNormLmHeadQ8_0(silk, xb, gb, wb, baseOut, aCols, bCols, Eps);
            SilkLauncher.RmsNormLmHeadQ8_0Subgroup(silk, xb, gb, wb, subOut, aCols, bCols, Eps);

            float[] baseLogits = silk.Download(baseOut, bCols);
            float[] subLogits = silk.Download(subOut, bCols);
            for (int i = 0; i < bCols; i++)
                Assert.That(subLogits[i], Is.EqualTo(baseLogits[i]), $"logit[{i}]");
        }
        finally
        {
            foreach (nint b in new[] { xb, gb, wb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvQ8_0Subgroup_ThreeSlots_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 96;
        int[] cols = { 21, 13, 7 };

        var w = new byte[3][];
        for (int i = 0; i < 3; i++) w[i] = EncodeQ8_0(cols[i], aCols);
        float[] x = Randoms(aCols, 0x1843000e);
        float[] gamma = PositiveRandoms(aCols, 0x1843000f);
        var bias = new float[3][];
        for (int i = 0; i < 3; i++) bias[i] = Randoms(cols[i], (uint)(0x18430010 + i));

        var refW = new float[3][];
        var expected = new float[3][];
        for (int i = 0; i < 3; i++)
        {
            refW[i] = Decode(w[i], GgmlType.Q8_0, cols[i], aCols);
            expected[i] = ReferenceGemvSlot(x, gamma, refW[i], bias[i], aCols, cols[i]);
        }

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        var wb = new nint[3];
        var bb = new nint[3];
        var baseOut = new nint[3];
        var subOut = new nint[3];
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            for (int i = 0; i < 3; i++)
            {
                wb[i] = UploadBytes(silk, w[i]);
                bb[i] = silk.Allocate(cols[i]);
                silk.Upload(bb[i], bias[i]);
                baseOut[i] = silk.Allocate(cols[i]);
                subOut[i] = silk.Allocate(cols[i]);
            }

            var baseSlots = new SilkLauncher.GemvSlot[3];
            var subSlots = new SilkLauncher.GemvSlot[3];
            for (int i = 0; i < 3; i++)
            {
                baseSlots[i] = new SilkLauncher.GemvSlot(wb[i], bb[i], baseOut[i], cols[i]);
                subSlots[i] = new SilkLauncher.GemvSlot(wb[i], bb[i], subOut[i], cols[i]);
            }

            SilkLauncher.RmsNormGemvQ8_0(silk, xb, gb, baseSlots, hasBias: true, 1, aCols, Eps);
            SilkLauncher.RmsNormGemvQ8_0Subgroup(silk, xb, gb, subSlots, hasBias: true, 1, aCols, Eps);

            for (int i = 0; i < 3; i++)
            {
                float[] baseC = silk.Download(baseOut[i], cols[i]);
                float[] subC = silk.Download(subOut[i], cols[i]);
                AssertClose(baseC, expected[i], 5e-3f, $"base[{i}]");
                AssertClose(subC, expected[i], 5e-3f, $"subgroup[{i}]");
                AssertClose(subC, baseC, 1e-4f, $"subgroup-vs-base[{i}]");
            }
        }
        finally
        {
            foreach (nint b in new[] { xb, gb }) silk.Release(b);
            for (int i = 0; i < 3; i++) foreach (nint b in new[] { wb[i], bb[i], baseOut[i], subOut[i] }) silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvQ5_0Subgroup_ThreeSlots_MatchesBaseAndReference()
    {
        using var silk = Device();
        const int aCols = 96;
        int[] cols = { 21, 13, 7 };

        var w = new byte[3][];
        for (int i = 0; i < 3; i++) w[i] = EncodeQ5_0(cols[i], aCols, (uint)(0x18430020 + i));
        float[] x = Randoms(aCols, 0x18430023);
        float[] gamma = PositiveRandoms(aCols, 0x18430024);
        var bias = new float[3][];
        for (int i = 0; i < 3; i++) bias[i] = Randoms(cols[i], (uint)(0x18430025 + i));

        var refW = new float[3][];
        var expected = new float[3][];
        for (int i = 0; i < 3; i++)
        {
            refW[i] = Decode(w[i], GgmlType.Q5_0, cols[i], aCols);
            expected[i] = ReferenceGemvSlot(x, gamma, refW[i], bias[i], aCols, cols[i]);
        }

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        var wb = new nint[3];
        var bb = new nint[3];
        var baseOut = new nint[3];
        var subOut = new nint[3];
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            for (int i = 0; i < 3; i++)
            {
                wb[i] = UploadBytes(silk, w[i]);
                bb[i] = silk.Allocate(cols[i]);
                silk.Upload(bb[i], bias[i]);
                baseOut[i] = silk.Allocate(cols[i]);
                subOut[i] = silk.Allocate(cols[i]);
            }

            var baseSlots = new SilkLauncher.GemvSlot[3];
            var subSlots = new SilkLauncher.GemvSlot[3];
            for (int i = 0; i < 3; i++)
            {
                baseSlots[i] = new SilkLauncher.GemvSlot(wb[i], bb[i], baseOut[i], cols[i]);
                subSlots[i] = new SilkLauncher.GemvSlot(wb[i], bb[i], subOut[i], cols[i]);
            }

            SilkLauncher.RmsNormGemvQ5_0(silk, xb, gb, baseSlots, hasBias: true, 1, aCols, Eps);
            SilkLauncher.RmsNormGemvQ5_0Subgroup(silk, xb, gb, subSlots, hasBias: true, 1, aCols, Eps);

            for (int i = 0; i < 3; i++)
            {
                float[] baseC = silk.Download(baseOut[i], cols[i]);
                float[] subC = silk.Download(subOut[i], cols[i]);
                AssertClose(baseC, expected[i], 5e-3f, $"base[{i}]");
                AssertClose(subC, expected[i], 5e-3f, $"subgroup[{i}]");
                AssertClose(subC, baseC, 1e-4f, $"subgroup-vs-base[{i}]");
            }
        }
        finally
        {
            foreach (nint b in new[] { xb, gb }) silk.Release(b);
            for (int i = 0; i < 3; i++) foreach (nint b in new[] { wb[i], bb[i], baseOut[i], subOut[i] }) silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvQ8_0Subgroup_UnalignedReduction_FallsBackToBase()
    {
        using var silk = Device();
        const int aCols = 100;
        const int bCols = 9;

        float[] x = Randoms(aCols, 0x18430018);
        float[] gamma = PositiveRandoms(aCols, 0x18430019);
        float[] w = Randoms(bCols * aCols, 0x1843001a);
        float[] bias = Randoms(bCols, 0x1843001b);

        nint xb = silk.Allocate(aCols);
        nint gb = silk.Allocate(aCols);
        nint wb = silk.Allocate(bCols * aCols);
        nint bb = silk.Allocate(bCols);
        nint baseOut = silk.Allocate(bCols);
        nint subOut = silk.Allocate(bCols);
        try
        {
            silk.Upload(xb, x);
            silk.Upload(gb, gamma);
            silk.Upload(wb, w);
            silk.Upload(bb, bias);
            var baseSlot = new SilkLauncher.GemvSlot(wb, bb, baseOut, bCols);
            var subSlot = new SilkLauncher.GemvSlot(wb, bb, subOut, bCols);
            SilkLauncher.RmsNormGemvQ8_0(silk, xb, gb, [baseSlot], hasBias: true, 1, aCols, Eps);
            SilkLauncher.RmsNormGemvQ8_0Subgroup(silk, xb, gb, [subSlot], hasBias: true, 1, aCols, Eps);

            float[] baseC = silk.Download(baseOut, bCols);
            float[] subC = silk.Download(subOut, bCols);
            for (int i = 0; i < bCols; i++)
                Assert.That(subC[i], Is.EqualTo(baseC[i]), $"col[{i}]");
        }
        finally
        {
            foreach (nint b in new[] { xb, gb, wb, bb, baseOut, subOut }) silk.Release(b);
        }
    }

    [Test]
    public void ForceDisabled_GgufSubgroupKernelsAbsent()
    {
        using var silk = new SilkRuntime(enableSubgroups: false);
        Assert.That(silk.HasKernel(SilkKernels.RmsNormLmHeadQ8_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvQ8_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.RmsNormGemvQ5_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.GemmGemvAddQ8_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.GemmGemvAddQ5_0Subgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.GemmGemvAddQ4KSubgroup), Is.False);
        Assert.That(silk.HasKernel(SilkKernels.GemmGemvAddQ6KSubgroup), Is.False);
    }

    static float[] ReferenceGemvSlot(float[] x, float[] gamma, float[] w, float[] bias, int aCols, int bCols)
    {
        double ssq = 0.0;
        for (int k = 0; k < aCols; k++) ssq += (double)x[k] * x[k];
        float normScale = 1.0f / MathF.Sqrt((float)(ssq / aCols) + Eps);
        var expected = new float[bCols];
        for (int col = 0; col < bCols; col++)
        {
            double acc = 0.0;
            for (int k = 0; k < aCols; k++) acc += (double)(x[k] * normScale * gamma[k]) * w[col * aCols + k];
            expected[col] = (float)acc + bias[col];
        }
        return expected;
    }

    static float[] ReferenceLmHead(float[] x, float[] gamma, float[] w, int aCols, int bCols)
    {
        double ssq = 0.0;
        for (int k = 0; k < aCols; k++) ssq += (double)x[k] * x[k];
        float normScale = 1.0f / MathF.Sqrt((float)(ssq / aCols) + Eps);
        var expected = new float[bCols];
        for (int col = 0; col < bCols; col++)
        {
            double acc = 0.0;
            for (int k = 0; k < aCols; k++) acc += (double)(x[k] * normScale * gamma[k]) * w[col * aCols + k];
            expected[col] = (float)acc;
        }
        return expected;
    }

    static float[] ReferenceSwiGlu(float[] x, float[] gamma, float[] wGate, float[] wUp, int aCols, int interCols)
    {
        double ssq = 0.0;
        for (int k = 0; k < aCols; k++) ssq += (double)x[k] * x[k];
        float normScale = 1.0f / MathF.Sqrt((float)(ssq / aCols) + Eps);
        var expected = new float[interCols];
        for (int col = 0; col < interCols; col++)
        {
            double gate = 0.0, up = 0.0;
            for (int k = 0; k < aCols; k++)
            {
                float av = x[k] * normScale * gamma[k];
                gate += (double)av * wGate[col * aCols + k];
                up += (double)av * wUp[col * aCols + k];
            }
            float g = (float)gate;
            expected[col] = g / (1.0f + MathF.Exp(-g)) * (float)up;
        }
        return expected;
    }

    static float[] ReferenceGemvAdd(float[] a, float[] w, float[] residual, int aCols, int bCols)
    {
        var expected = new float[bCols];
        for (int col = 0; col < bCols; col++)
        {
            double acc = 0.0;
            for (int k = 0; k < aCols; k++) acc += (double)a[k] * w[col * aCols + k];
            expected[col] = (float)acc + residual[col];
        }
        return expected;
    }

    // ---- encoders: every block gets a distinct scale so block-offset bugs cannot cancel ----

    static byte[] EncodeQ8_0(int outDim, int inDim)
    {
        int blocksPerRow = inDim / 32;
        var bytes = new byte[outDim * blocksPerRow * 34];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 34;
                float d = 0.01f + (((row * 3 + b) % 7) * 0.003f);
                BitConverter.GetBytes((Half)d).CopyTo(bytes, off);
                for (int j = 0; j < 32; j++)
                {
                    int q = ((row * 11 + b * 7 + j * 5) % 255) - 127;
                    bytes[off + 2 + j] = unchecked((byte)(sbyte)q);
                }
            }
        }
        return bytes;
    }

    static byte[] EncodeQ5_0(int outDim, int inDim, uint seed)
    {
        int blocksPerRow = inDim / 32;
        var bytes = new byte[outDim * blocksPerRow * 22];
        var rng = new Random((int)seed);
        var q = new int[32];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 22;
                float d = 0.02f + (((row + b) % 3) * 0.005f);
                BitConverter.GetBytes((Half)d).CopyTo(bytes, off);
                for (int j = 0; j < 32; j++) q[j] = (rng.Next(32)) - 16;
                uint qh = 0;
                for (int j = 0; j < 32; j++)
                {
                    uint nib = (uint)(q[j] & 0x0F);
                    int hi = (q[j] >> 4) & 0x01;
                    if (j < 16) bytes[off + 6 + j] |= (byte)nib;
                    else bytes[off + 6 + (j - 16)] |= (byte)(nib << 4);
                    qh |= (uint)hi << j;
                }
                BitConverter.GetBytes(qh).CopyTo(bytes, off + 2);
            }
        }
        return bytes;
    }

    static byte[] EncodeQ4K(int outDim, int inDim)
    {
        int superBlocksPerRow = inDim / 256;
        var bytes = new byte[outDim * superBlocksPerRow * 144];
        var sc = new int[8];
        var mn = new int[8];
        for (int row = 0; row < outDim; row++)
        {
            for (int sb = 0; sb < superBlocksPerRow; sb++)
            {
                int off = (row * superBlocksPerRow + sb) * 144;
                float d = 0.005f + (((row + sb) % 5) * 0.002f);
                float dmin = 0.001f + (((row * 2 + sb) % 3) * 0.0005f);
                BitConverter.GetBytes((Half)d).CopyTo(bytes, off);
                BitConverter.GetBytes((Half)dmin).CopyTo(bytes, off + 2);

                for (int j = 0; j < 8; j++)
                {
                    sc[j] = ((row * 5 + sb * 3 + j) % 20) + 1;
                    mn[j] = ((row * 7 + sb + j * 2) % 12) + 1;
                }
                // ggml block_q4_K scale packing: the 6-bit scale/min of sub-blocks 4..7 are split
                // across the high bits of scales[0..3]/[4..7] and the nibbles of scales[8..11].
                for (int j = 0; j < 4; j++)
                {
                    bytes[off + 4 + j] = (byte)(sc[j] | ((sc[j + 4] & 0x30) << 2));
                    bytes[off + 8 + j] = (byte)(mn[j] | ((mn[j + 4] & 0x30) << 2));
                    bytes[off + 12 + j] = (byte)((sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4));
                }
                for (int i = 0; i < 128; i++)
                {
                    int lo = (row + sb + i) % 16;
                    int hi = (row * 2 + sb * 3 + i * 2) % 16;
                    bytes[off + 16 + i] = (byte)(lo | (hi << 4));
                }
            }
        }
        return bytes;
    }

    static byte[] EncodeQ6K(int outDim, int inDim)
    {
        int superBlocksPerRow = inDim / 256;
        var bytes = new byte[outDim * superBlocksPerRow * 210];
        for (int row = 0; row < outDim; row++)
        {
            for (int sb = 0; sb < superBlocksPerRow; sb++)
            {
                int off = (row * superBlocksPerRow + sb) * 210;
                float d = 0.004f + (((row + sb) % 4) * 0.0015f);
                for (int i = 0; i < 128; i++) bytes[off + i] = (byte)((row * 5 + sb + i) & 0xFF);
                for (int i = 0; i < 64; i++) bytes[off + 128 + i] = (byte)((row * 3 + sb * 7 + i * 3) & 0xFF);
                for (int i = 0; i < 16; i++) bytes[off + 192 + i] = unchecked((byte)(sbyte)((row + sb + i) % 11 - 5));
                BitConverter.GetBytes((Half)d).CopyTo(bytes, off + 208);
            }
        }
        return bytes;
    }
}

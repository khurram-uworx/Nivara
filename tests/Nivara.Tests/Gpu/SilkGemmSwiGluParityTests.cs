using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity tests for fused GemmSwiGlu forward/backward kernels (#1459).
/// Reference path is unfused Gemm(gate) + Gemm(up) + SwiGlu / SwiGluBackward.
/// </summary>
[Category("Gpu")]
public sealed class SilkGemmSwiGluParityTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GemmSwiGlu parity tests."); throw; }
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
        {
            uint bits = BitConverter.SingleToUInt32Bits(values[i]);
            result[i] = (ushort)(bits >> 16);
        }
        return result;
    }

    [Test]
    public void GemmSwiGlu_Forward_MatchesUnfused_F32()
    {
        RunForwardF32(1, 64, 128);
        RunForwardF32(4, 64, 128);
        RunForwardF32(1, 576, 1536); // SmolLM-135M shape
        RunForwardF32(2, 896, 4864); // Qwen2.5-0.5B shape (small rows)
    }

    [Test]
    public void GemmSwiGlu_Forward_MatchesUnfused_Bf16Weights()
    {
        RunForwardBf16(1, 64, 128);
        RunForwardBf16(4, 64, 128);
        RunForwardBf16(1, 576, 1536);
        RunForwardBf16(2, 896, 4864);
    }

    [Test]
    public void GemmSwiGlu_Backward_MatchesUnfused_F32()
    {
        RunBackwardF32(1, 64, 128);
        RunBackwardF32(4, 64, 128);
        RunBackwardF32(1, 576, 1536);
        RunBackwardF32(2, 896, 4864);
    }

    [Test]
    public void GemmSwiGlu_Backward_MatchesUnfused_Bf16Weights()
    {
        RunBackwardBf16(1, 64, 128);
        RunBackwardBf16(4, 64, 128);
        RunBackwardBf16(1, 576, 1536);
        RunBackwardBf16(2, 896, 4864);
    }

    static void RunForwardF32(int rows, int hidden, int inter)
    {
        using var silk = Device();

        float[] a = Randoms(rows * hidden, 0x14590001u);
        float[] wGate = Randoms(hidden * inter, 0x14590002u);
        float[] wUp = Randoms(hidden * inter, 0x14590003u);

        nint sa = silk.Allocate(a.Length);
        nint swg = silk.Allocate(wGate.Length);
        nint swu = silk.Allocate(wUp.Length);
        nint sgate = silk.Allocate(rows * inter);
        nint sup = silk.Allocate(rows * inter);
        nint sref = silk.Allocate(rows * inter);
        nint sfused = silk.Allocate(rows * inter);

        silk.Upload(sa, a);
        silk.Upload(swg, wGate);
        silk.Upload(swu, wUp);

        // Reference: Gemm + Gemm + SwiGlu
        SilkLauncher.Gemm(silk, sa, swg, sgate, rows, hidden, inter);
        SilkLauncher.Gemm(silk, sa, swu, sup, rows, hidden, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, sref, rows, inter);

        // Fused
        SilkLauncher.GemmSwiGlu(silk, sa, swg, swu, sfused, rows, hidden, inter);
        silk.Finish();

        AssertBitwiseEqual(silk, sref, sfused, rows * inter, $"F32 forward rows={rows} hidden={hidden} inter={inter}");

        silk.Release(sa); silk.Release(swg); silk.Release(swu);
        silk.Release(sgate); silk.Release(sup); silk.Release(sref); silk.Release(sfused);
    }

    static void RunForwardBf16(int rows, int hidden, int inter)
    {
        using var silk = Device();

        float[] a = Randoms(rows * hidden, 0x14591001u);
        ushort[] wGate = ToBf16(Randoms(hidden * inter, 0x14591002u));
        ushort[] wUp = ToBf16(Randoms(hidden * inter, 0x14591003u));

        nint sa = silk.Allocate(a.Length);
        nint swg = silk.Allocate(wGate.Length);
        nint swu = silk.Allocate(wUp.Length);
        nint sgate = silk.Allocate(rows * inter);
        nint sup = silk.Allocate(rows * inter);
        nint sref = silk.Allocate(rows * inter);
        nint sfused = silk.Allocate(rows * inter);

        silk.Upload(sa, a);
        silk.Upload(swg, wGate);
        silk.Upload(swu, wUp);

        SilkLauncher.GemmBf16(silk, sa, swg, sgate, rows, hidden, inter);
        SilkLauncher.GemmBf16(silk, sa, swu, sup, rows, hidden, inter);
        SilkLauncher.SwiGlu(silk, sgate, sup, sref, rows, inter);

        SilkLauncher.GemmSwiGluBf16(silk, sa, swg, swu, sfused, rows, hidden, inter);
        silk.Finish();

        AssertBitwiseEqual(silk, sref, sfused, rows * inter, $"BF16 forward rows={rows} hidden={hidden} inter={inter}");

        silk.Release(sa); silk.Release(swg); silk.Release(swu);
        silk.Release(sgate); silk.Release(sup); silk.Release(sref); silk.Release(sfused);
    }

    static void RunBackwardF32(int rows, int hidden, int inter)
    {
        using var silk = Device();

        float[] dy = Randoms(rows * inter, 0x14592001u);
        float[] a = Randoms(rows * hidden, 0x14592002u);
        float[] wGate = Randoms(hidden * inter, 0x14592003u);
        float[] wUp = Randoms(hidden * inter, 0x14592004u);

        nint sdy = silk.Allocate(dy.Length);
        nint sa = silk.Allocate(a.Length);
        nint swg = silk.Allocate(wGate.Length);
        nint swu = silk.Allocate(wUp.Length);
        nint sgate = silk.Allocate(rows * inter);
        nint sup = silk.Allocate(rows * inter);
        nint sdGateRef = silk.Allocate(rows * inter);
        nint sdUpRef = silk.Allocate(rows * inter);
        nint sdGateFused = silk.Allocate(rows * inter);
        nint sdUpFused = silk.Allocate(rows * inter);

        silk.Upload(sdy, dy);
        silk.Upload(sa, a);
        silk.Upload(swg, wGate);
        silk.Upload(swu, wUp);

        // Reference: materialize gate/up then SwiGluBackward
        SilkLauncher.Gemm(silk, sa, swg, sgate, rows, hidden, inter);
        SilkLauncher.Gemm(silk, sa, swu, sup, rows, hidden, inter);
        SilkLauncher.SwiGluBackward(silk, sdy, sgate, sup, sdGateRef, sdUpRef, rows, inter);

        // Fused: recompute gate/up inside kernel
        SilkLauncher.GemmSwiGluBackward(silk, sdy, sa, swg, swu, sdGateFused, sdUpFused, rows, hidden, inter);
        silk.Finish();

        AssertBitwiseEqual(silk, sdGateRef, sdGateFused, rows * inter, $"F32 backward dGate rows={rows} hidden={hidden} inter={inter}");
        AssertBitwiseEqual(silk, sdUpRef, sdUpFused, rows * inter, $"F32 backward dUp rows={rows} hidden={hidden} inter={inter}");

        silk.Release(sdy); silk.Release(sa); silk.Release(swg); silk.Release(swu);
        silk.Release(sgate); silk.Release(sup);
        silk.Release(sdGateRef); silk.Release(sdUpRef); silk.Release(sdGateFused); silk.Release(sdUpFused);
    }

    static void RunBackwardBf16(int rows, int hidden, int inter)
    {
        using var silk = Device();

        float[] dy = Randoms(rows * inter, 0x14593001u);
        float[] a = Randoms(rows * hidden, 0x14593002u);
        ushort[] wGate = ToBf16(Randoms(hidden * inter, 0x14593003u));
        ushort[] wUp = ToBf16(Randoms(hidden * inter, 0x14593004u));

        nint sdy = silk.Allocate(dy.Length);
        nint sa = silk.Allocate(a.Length);
        nint swg = silk.Allocate(wGate.Length);
        nint swu = silk.Allocate(wUp.Length);
        nint sgate = silk.Allocate(rows * inter);
        nint sup = silk.Allocate(rows * inter);
        nint sdGateRef = silk.Allocate(rows * inter);
        nint sdUpRef = silk.Allocate(rows * inter);
        nint sdGateFused = silk.Allocate(rows * inter);
        nint sdUpFused = silk.Allocate(rows * inter);

        silk.Upload(sdy, dy);
        silk.Upload(sa, a);
        silk.Upload(swg, wGate);
        silk.Upload(swu, wUp);

        SilkLauncher.GemmBf16(silk, sa, swg, sgate, rows, hidden, inter);
        SilkLauncher.GemmBf16(silk, sa, swu, sup, rows, hidden, inter);
        SilkLauncher.SwiGluBackward(silk, sdy, sgate, sup, sdGateRef, sdUpRef, rows, inter);

        SilkLauncher.GemmSwiGluBackwardBf16(silk, sdy, sa, swg, swu, sdGateFused, sdUpFused, rows, hidden, inter);
        silk.Finish();

        AssertBitwiseEqual(silk, sdGateRef, sdGateFused, rows * inter, $"BF16 backward dGate rows={rows} hidden={hidden} inter={inter}");
        AssertBitwiseEqual(silk, sdUpRef, sdUpFused, rows * inter, $"BF16 backward dUp rows={rows} hidden={hidden} inter={inter}");

        silk.Release(sdy); silk.Release(sa); silk.Release(swg); silk.Release(swu);
        silk.Release(sgate); silk.Release(sup);
        silk.Release(sdGateRef); silk.Release(sdUpRef); silk.Release(sdGateFused); silk.Release(sdUpFused);
    }

    static void AssertBitwiseEqual(SilkRuntime silk, nint expected, nint actual, int count, string label)
    {
        float[] exp = silk.Download(expected, count);
        float[] act = silk.Download(actual, count);
        for (int i = 0; i < count; i++)
        {
            int want = BitConverter.SingleToInt32Bits(exp[i]);
            int got = BitConverter.SingleToInt32Bits(act[i]);
            Assert.That(got, Is.EqualTo(want),
                $"{label} element {i} differs: expected 0x{want:X8}, got 0x{got:X8}, expected={exp[i]:G9}, got={act[i]:G9}");
        }
    }
}

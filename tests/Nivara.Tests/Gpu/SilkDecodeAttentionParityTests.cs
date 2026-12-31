using Nivara.AutoDiff.Operations;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Pins <c>decode_gqa_attention</c> against the CPU <c>AttentionKernels.DecodeAttention</c>
/// reference across small and large <c>kvLen</c>, including the reduction path that splits
/// <c>kvLen</c> across work-group lanes.
/// </summary>
[Category("Gpu")]
public sealed class SilkDecodeAttentionParityTests
{
    const int NumHeads = 14;
    const int NumKvHeads = 2;
    const int HeadDim = 64;
    const int HiddenDim = NumHeads * HeadDim; // qDim == hiddenDim for this shape

    static SilkRuntime Device()
    {
        try
        {
            return new SilkRuntime();
        }
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }
    }

    [Test]
    public void DecodeGqaAttention_MatchesCpu_AcrossKvLens()
    {
        using var silk = Device();
        float scale = 1f / MathF.Sqrt(HeadDim);
        int kvWidth = NumKvHeads * HeadDim;
        var rng = new Random(42);

        foreach (int kvLen in new[] { 1, 2, 64, 512, 1024, 4096 })
        {
            var q = new float[NumHeads * HeadDim];
            var kCache = new float[kvLen * kvWidth];
            var vCache = new float[kvLen * kvWidth];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

            var cpuOut = new float[NumHeads * HeadDim];
            AttentionKernels<float>.DecodeAttention(q, kCache, vCache, cpuOut, kvLen, NumHeads, NumKvHeads, HeadDim, scale);

            nint qBuf = silk.Allocate(q.Length);
            nint kBuf = silk.Allocate(kCache.Length);
            nint vBuf = silk.Allocate(vCache.Length);
            nint outBuf = silk.Allocate(cpuOut.Length);
            silk.Upload(qBuf, q);
            silk.Upload(kBuf, kCache);
            silk.Upload(vBuf, vCache);

            SilkLauncher.DecodeGqaAttention(silk, qBuf, kBuf, vBuf, outBuf, kvLen, NumHeads, NumKvHeads, HeadDim, scale);
            silk.Finish();
            var silkOut = silk.Download(outBuf, cpuOut.Length);

            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(outBuf);

            float maxAbs = 0f;
            float maxCpu = 0f;
            for (int i = 0; i < cpuOut.Length; i++)
            {
                maxAbs = MathF.Max(maxAbs, MathF.Abs(cpuOut[i] - silkOut[i]));
                maxCpu = MathF.Max(maxCpu, MathF.Abs(cpuOut[i]));
            }
            Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                $"kvLen={kvLen}: maxAbs={maxAbs}, scale={1f + maxCpu}");
        }
    }

    [Test]
    public void DecodeGqaAttentionOprojFused_MatchesCpu_AcrossKvLens()
    {
        using var silk = Device();
        if (!silk.CanFuseDecodeOproj(NumHeads, HeadDim))
        {
            Assert.Ignore($"Device cannot fuse decode O-proj (maxWG={silk.MaxWorkGroupSize}); skipping fused parity.");
            return;
        }

        float scale = 1f / MathF.Sqrt(HeadDim);
        int kvWidth = NumKvHeads * HeadDim;
        var rng = new Random(99);

        foreach (int kvLen in new[] { 1, 2, 64, 512, 1024, 4096 })
        {
            var q = new float[NumHeads * HeadDim];
            var kCache = new float[kvLen * kvWidth];
            var vCache = new float[kvLen * kvWidth];
            var Wo = new float[HiddenDim * HiddenDim];
            var residual = new float[HiddenDim];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < Wo.Length; i++) Wo[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < residual.Length; i++) residual[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

            // CPU reference: attention -> context, then O-proj GEMV + residual.
            var context = new float[NumHeads * HeadDim];
            AttentionKernels<float>.DecodeAttention(q, kCache, vCache, context, kvLen, NumHeads, NumKvHeads, HeadDim, scale);

            var cpuOut = new float[HiddenDim];
            for (int col = 0; col < HiddenDim; col++)
            {
                float acc = 0f;
                for (int k = 0; k < HiddenDim; k++)
                    acc += context[k] * Wo[k * HiddenDim + col];
                cpuOut[col] = acc + residual[col];
            }

            nint qBuf = silk.Allocate(q.Length);
            nint kBuf = silk.Allocate(kCache.Length);
            nint vBuf = silk.Allocate(vCache.Length);
            nint wBuf = silk.Allocate(Wo.Length);
            nint resBuf = silk.Allocate(residual.Length);
            nint outBuf = silk.Allocate(cpuOut.Length);
            silk.Upload(qBuf, q);
            silk.Upload(kBuf, kCache);
            silk.Upload(vBuf, vCache);
            silk.Upload(wBuf, Wo);
            silk.Upload(resBuf, residual);

            SilkLauncher.DecodeGqaAttentionOprojFused(silk, qBuf, kBuf, vBuf, wBuf, resBuf, outBuf, kvLen, NumHeads, NumKvHeads, HeadDim, HiddenDim, scale);
            silk.Finish();
            var silkOut = silk.Download(outBuf, cpuOut.Length);

            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(wBuf);
            silk.Release(resBuf);
            silk.Release(outBuf);

            float maxAbs = 0f;
            float maxCpu = 0f;
            for (int i = 0; i < cpuOut.Length; i++)
            {
                maxAbs = MathF.Max(maxAbs, MathF.Abs(cpuOut[i] - silkOut[i]));
                maxCpu = MathF.Max(maxCpu, MathF.Abs(cpuOut[i]));
            }
            Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                $"kvLen={kvLen}: maxAbs={maxAbs}, scale={1f + maxCpu}");
        }
    }

    [Test]
    public void DecodeGqaAttentionOproj_DefaultSelector_MatchesCpu_AcrossKvLens()
    {
        using var silk = Device();
        float scale = 1f / MathF.Sqrt(HeadDim);
        int kvWidth = NumKvHeads * HeadDim;
        var rng = new Random(1496);

        foreach (int kvLen in new[] { 1, 2, 64, 512, 1024, 4096 })
        {
            var q = new float[NumHeads * HeadDim];
            var kCache = new float[kvLen * kvWidth];
            var vCache = new float[kvLen * kvWidth];
            var Wo = new float[HiddenDim * HiddenDim];
            var residual = new float[HiddenDim];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < Wo.Length; i++) Wo[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < residual.Length; i++) residual[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

            var context = new float[NumHeads * HeadDim];
            AttentionKernels<float>.DecodeAttention(q, kCache, vCache, context, kvLen, NumHeads, NumKvHeads, HeadDim, scale);

            var cpuOut = new float[HiddenDim];
            for (int col = 0; col < HiddenDim; col++)
            {
                float acc = 0f;
                for (int k = 0; k < HiddenDim; k++)
                    acc += context[k] * Wo[k * HiddenDim + col];
                cpuOut[col] = acc + residual[col];
            }

            nint qBuf = silk.Allocate(q.Length);
            nint kBuf = silk.Allocate(kCache.Length);
            nint vBuf = silk.Allocate(vCache.Length);
            nint wBuf = silk.Allocate(Wo.Length);
            nint resBuf = silk.Allocate(residual.Length);
            nint contextBuf = silk.Allocate(context.Length);
            nint outBuf = silk.Allocate(cpuOut.Length);
            silk.Upload(qBuf, q);
            silk.Upload(kBuf, kCache);
            silk.Upload(vBuf, vCache);
            silk.Upload(wBuf, Wo);
            silk.Upload(resBuf, residual);

            // Default selector (issue #1496): must remain numerically correct on capable devices.
            SilkLauncher.DecodeGqaAttentionOproj(silk, qBuf, kBuf, vBuf, contextBuf, wBuf, resBuf, outBuf,
                kvLen, NumHeads, NumKvHeads, HeadDim, HiddenDim, HiddenDim, scale);
            silk.Finish();
            var silkOut = silk.Download(outBuf, cpuOut.Length);

            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(wBuf);
            silk.Release(resBuf);
            silk.Release(contextBuf);
            silk.Release(outBuf);

            float maxAbs = 0f;
            float maxCpu = 0f;
            for (int i = 0; i < cpuOut.Length; i++)
            {
                maxAbs = MathF.Max(maxAbs, MathF.Abs(cpuOut[i] - silkOut[i]));
                maxCpu = MathF.Max(maxCpu, MathF.Abs(cpuOut[i]));
            }
            Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                $"kvLen={kvLen}: maxAbs={maxAbs}, scale={1f + maxCpu}");
        }
    }

    [Test]
    public void DecodeGqaAttention_FlashDecode_MatchesCpu_AcrossKvLensAndChunkSizes()
    {
        using var silk = Device();
        float scale = 1f / MathF.Sqrt(HeadDim);
        int kvWidth = NumKvHeads * HeadDim;
        var rng = new Random(1497);

        foreach (int kvLen in new[] { 1, 2, 64, 127, 512, 1024, 4096 })
            foreach (int chunkSize in new[] { 1, 16, 64, 128, 256, 1024 })
            {
                if (chunkSize <= 0) continue;

                var q = new float[NumHeads * HeadDim];
                var kCache = new float[kvLen * kvWidth];
                var vCache = new float[kvLen * kvWidth];
                for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
                for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
                for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

                var cpuOut = new float[NumHeads * HeadDim];
                AttentionKernels<float>.DecodeAttention(q, kCache, vCache, cpuOut, kvLen, NumHeads, NumKvHeads, HeadDim, scale);

                int numChunks = SilkLauncher.GetFlashDecodeChunkCount(kvLen, chunkSize);
                int partialCount = NumHeads * numChunks;
                int partialAccvCount = partialCount * SilkKernels.MaxHeadDim;

                nint qBuf = silk.Allocate(q.Length);
                nint kBuf = silk.Allocate(kCache.Length);
                nint vBuf = silk.Allocate(vCache.Length);
                nint outBuf = silk.Allocate(cpuOut.Length);
                nint partialMx = silk.Allocate(partialCount);
                nint partialSum = silk.Allocate(partialCount);
                nint partialAccv = silk.Allocate(partialAccvCount);
                silk.Upload(qBuf, q);
                silk.Upload(kBuf, kCache);
                silk.Upload(vBuf, vCache);

                SilkLauncher.DecodeGqaAttention(silk, qBuf, kBuf, vBuf, outBuf,
                    kvLen, NumHeads, NumKvHeads, HeadDim, scale,
                    SilkFlashDecodeMode.On, chunkSize, partialMx, partialSum, partialAccv);
                silk.Finish();
                var silkOut = silk.Download(outBuf, cpuOut.Length);

                silk.Release(qBuf);
                silk.Release(kBuf);
                silk.Release(vBuf);
                silk.Release(outBuf);
                silk.Release(partialMx);
                silk.Release(partialSum);
                silk.Release(partialAccv);

                float maxAbs = 0f;
                float maxCpu = 0f;
                for (int i = 0; i < cpuOut.Length; i++)
                {
                    maxAbs = MathF.Max(maxAbs, MathF.Abs(cpuOut[i] - silkOut[i]));
                    maxCpu = MathF.Max(maxCpu, MathF.Abs(cpuOut[i]));
                }
                Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                    $"kvLen={kvLen}, chunkSize={chunkSize}, chunks={numChunks}: maxAbs={maxAbs}, scale={1f + maxCpu}");
            }
    }

    [Test]
    public void FlashDecode_InvalidConfig_FailsLoudly()
    {
        using var silk = Device();

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            SilkLauncher.ValidateFlashDecodeConfig(silk, NumHeads, NumKvHeads, HeadDim, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            SilkLauncher.ValidateFlashDecodeConfig(silk, NumHeads, NumKvHeads, HeadDim, -1));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            SilkLauncher.GetFlashDecodeChunkCount(128, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            SilkLauncher.GetFlashDecodeChunkCount(-1, 64));

        nint qBuf = silk.Allocate(NumHeads * HeadDim);
        nint kBuf = silk.Allocate(NumKvHeads * HeadDim);
        nint vBuf = silk.Allocate(NumKvHeads * HeadDim);
        nint outBuf = silk.Allocate(NumHeads * HeadDim);
        try
        {
            Assert.Throws<ArgumentException>(() =>
                SilkLauncher.DecodeGqaAttention(silk, qBuf, kBuf, vBuf, outBuf,
                    1, NumHeads, NumKvHeads, HeadDim, 1f / MathF.Sqrt(HeadDim),
                    SilkFlashDecodeMode.On, 64, 0, 0, 0));
        }
        finally
        {
            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(outBuf);
        }
    }

    [Test]
    public void DecodeGqaAttention_HeadDim128_MatchesCpu_AndGuardsAcceptMistralShape()
    {
        using var silk = Device();

        const int heads = 32;
        const int kvHeads = 8;
        const int headDim = 128;
        float scale = 1f / MathF.Sqrt(headDim);
        int kvWidth = kvHeads * headDim;
        var rng = new Random(2143);

        silk.EnsureAttentionLocalMemory(headDim);
        if (silk.CanFuseDecodeOproj(heads, headDim))
            silk.EnsureFusedDecodeOprojLocalMemory(heads, headDim);

        var ex = Assert.Throws<InvalidOperationException>(() => silk.EnsureAttentionLocalMemory(headDim + 1));
        Assert.That(ex!.Message, Does.Contain("headDim").IgnoreCase);

        var ctxEx = Assert.Throws<InvalidOperationException>(() => silk.EnsureFusedDecodeOprojLocalMemory(64, 128));
        Assert.That(ctxEx!.Message, Does.Contain("context elements").IgnoreCase);

        foreach (int kvLen in new[] { 1, 2, 64, 512, 1024 })
        {
            var q = new float[heads * headDim];
            var kCache = new float[kvLen * kvWidth];
            var vCache = new float[kvLen * kvWidth];
            for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
            for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

            var cpuOut = new float[heads * headDim];
            AttentionKernels<float>.DecodeAttention(q, kCache, vCache, cpuOut, kvLen, heads, kvHeads, headDim, scale);

            nint qBuf = silk.Allocate(q.Length);
            nint kBuf = silk.Allocate(kCache.Length);
            nint vBuf = silk.Allocate(vCache.Length);
            nint outBuf = silk.Allocate(cpuOut.Length);
            silk.Upload(qBuf, q);
            silk.Upload(kBuf, kCache);
            silk.Upload(vBuf, vCache);

            SilkLauncher.DecodeGqaAttention(silk, qBuf, kBuf, vBuf, outBuf, kvLen, heads, kvHeads, headDim, scale);
            silk.Finish();
            var silkOut = silk.Download(outBuf, cpuOut.Length);

            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(outBuf);

            float maxAbs = 0f;
            float maxCpu = 0f;
            for (int i = 0; i < cpuOut.Length; i++)
            {
                float abs = MathF.Abs(silkOut[i] - cpuOut[i]);
                if (abs > maxAbs) maxAbs = abs;
                float ac = MathF.Abs(cpuOut[i]);
                if (ac > maxCpu) maxCpu = ac;
            }

            Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                $"kvLen={kvLen}: maxAbs={maxAbs}, scale={1f + maxCpu}");
        }
    }

    [Test]
    public void DecodeGqaAttention_HeadDim128_FlashDecode_MatchesCpu()
    {
        using var silk = Device();

        const int heads = 32;
        const int kvHeads = 8;
        const int headDim = 128;
        float scale = 1f / MathF.Sqrt(headDim);
        int kvWidth = kvHeads * headDim;
        var rng = new Random(2144);

        foreach (int kvLen in new[] { 1, 2, 64, 127, 512, 1024 })
            foreach (int chunkSize in new[] { 16, 64, 256 })
            {
                var q = new float[heads * headDim];
                var kCache = new float[kvLen * kvWidth];
                var vCache = new float[kvLen * kvWidth];
                for (int i = 0; i < q.Length; i++) q[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
                for (int i = 0; i < kCache.Length; i++) kCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;
                for (int i = 0; i < vCache.Length; i++) vCache[i] = (float)(rng.NextDouble() - 0.5) * 0.1f;

                var cpuOut = new float[heads * headDim];
                AttentionKernels<float>.DecodeAttention(q, kCache, vCache, cpuOut, kvLen, heads, kvHeads, headDim, scale);

                int numChunks = SilkLauncher.GetFlashDecodeChunkCount(kvLen, chunkSize);
                int partialCount = heads * numChunks;
                int partialAccvCount = partialCount * SilkKernels.MaxHeadDim;

                nint qBuf = silk.Allocate(q.Length);
                nint kBuf = silk.Allocate(kCache.Length);
                nint vBuf = silk.Allocate(vCache.Length);
                nint outBuf = silk.Allocate(cpuOut.Length);
                nint partialMx = silk.Allocate(partialCount);
                nint partialSum = silk.Allocate(partialCount);
                nint partialAccv = silk.Allocate(partialAccvCount);
                silk.Upload(qBuf, q);
                silk.Upload(kBuf, kCache);
                silk.Upload(vBuf, vCache);

                SilkLauncher.DecodeGqaAttention(silk, qBuf, kBuf, vBuf, outBuf,
                    kvLen, heads, kvHeads, headDim, scale,
                    SilkFlashDecodeMode.On, chunkSize, partialMx, partialSum, partialAccv);
                silk.Finish();
                var silkOut = silk.Download(outBuf, cpuOut.Length);

                silk.Release(qBuf);
                silk.Release(kBuf);
                silk.Release(vBuf);
                silk.Release(outBuf);
                silk.Release(partialMx);
                silk.Release(partialSum);
                silk.Release(partialAccv);

                float maxAbs = 0f;
                float maxCpu = 0f;
                for (int i = 0; i < cpuOut.Length; i++)
                {
                    float abs = MathF.Abs(silkOut[i] - cpuOut[i]);
                    if (abs > maxAbs) maxAbs = abs;
                    float ac = MathF.Abs(cpuOut[i]);
                    if (ac > maxCpu) maxCpu = ac;
                }

                Assert.That(maxAbs, Is.LessThanOrEqualTo(1e-3f * (1f + maxCpu)),
                    $"kvLen={kvLen}, chunkSize={chunkSize}, chunks={numChunks}: maxAbs={maxAbs}, scale={1f + maxCpu}");
            }
    }
}

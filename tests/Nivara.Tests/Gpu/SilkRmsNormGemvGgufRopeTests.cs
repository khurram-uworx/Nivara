using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Parity tests for #1825: fused RMSNorm+GEMV+RoPE on Q/K must match the separate
/// RmsNormGemv{GGUF} + RotaryQk path for GGUF quantized weights (no dequant-to-F32 perf fallback).
/// </summary>
[Category("Gpu")]
public sealed class SilkRmsNormGemvGgufRopeTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk GGUF RoPE fusion verification."); throw; }
    }

    static float[] Randoms(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return values;
    }

    static void RopeTables(int maxPos, int halfDim, float theta, out float[] cos, out float[] sin)
    {
        cos = new float[maxPos * halfDim];
        sin = new float[maxPos * halfDim];
        for (int p = 0; p < maxPos; p++)
        {
            for (int i = 0; i < halfDim; i++)
            {
                float freq = 1f / MathF.Pow(theta, (2f * i) / (halfDim * 2f));
                float angle = p * freq;
                cos[p * halfDim + i] = MathF.Cos(angle);
                sin[p * halfDim + i] = MathF.Sin(angle);
            }
        }
    }

    static void AssertClose(float[] actual, float[] expected, string label, float tol = 2e-3f)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            float scale = MathF.Max(1f, MathF.Max(MathF.Abs(actual[i]), MathF.Abs(expected[i])));
            Assert.That(diff / scale, Is.LessThanOrEqualTo(tol), $"{label}[{i}]: expected {expected[i]}, got {actual[i]} (diff={diff}, scale={scale})");
        }
    }

    static byte[] EncodeQ8_0(float[] matrix, int outDim, int inDim)
    {
        // GGUF Q8_0: [outDim, inDim] row-major, linear = outRow*inDim + inCol.
        // Block = 32 elements: fp16 scale (2 bytes) + 32 int8 quants.
        if (inDim % 32 != 0) throw new ArgumentException("inDim must be multiple of 32 for test encoder.", nameof(inDim));
        int blocksPerRow = inDim / 32;
        int totalBlocks = outDim * blocksPerRow;
        var bytes = new byte[totalBlocks * 34];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int blockIndex = row * blocksPerRow + b;
                int byteOffset = blockIndex * 34;
                int elemBase = row * inDim + b * 32;
                float maxAbs = 0f;
                for (int j = 0; j < 32; j++) maxAbs = MathF.Max(maxAbs, MathF.Abs(matrix[elemBase + j]));
                float scale = maxAbs / 127f;
                if (scale == 0f) scale = 1f;
                ushort scaleHalf = BitConverter.HalfToUInt16Bits((Half)scale);
                bytes[byteOffset + 0] = (byte)(scaleHalf & 0xFF);
                bytes[byteOffset + 1] = (byte)((scaleHalf >> 8) & 0xFF);
                for (int j = 0; j < 32; j++)
                {
                    int q = (int)MathF.Round(matrix[elemBase + j] / scale);
                    q = Math.Clamp(q, -127, 127);
                    bytes[byteOffset + 2 + j] = (byte)(sbyte)q;
                }
            }
        }
        return bytes;
    }

    [Test]
    public void RmsNormGemvQ8_0Rope_MatchesSeparatePath()
    {
        const int numHeadsQ = 2;
        const int numHeadsK = 1;
        const int headDim = 8;
        const int hiddenDim = 32;
        const int qDim = numHeadsQ * headDim;
        const int kvDim = numHeadsK * headDim;
        const int halfDim = headDim / 2;
        const float eps = 1e-6f;
        const int pos = 5;

        using var silk = Device();

        float[] x = Randoms(hiddenDim, 0x18250001);
        float[] gamma = Randoms(hiddenDim, 0x18250002);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = MathF.Abs(gamma[i]) + 0.1f;

        // Weights are [outDim, inDim] in GGUF layout.
        float[] wqF = Randoms(qDim * hiddenDim, 0x18250003);
        float[] wkF = Randoms(kvDim * hiddenDim, 0x18250004);
        float[] wvF = Randoms(kvDim * hiddenDim, 0x18250005);
        float[] bq = Randoms(qDim, 0x18250006);
        float[] bk = Randoms(kvDim, 0x18250007);
        float[] bv = Randoms(kvDim, 0x18250008);

        byte[] wqQ8 = EncodeQ8_0(wqF, qDim, hiddenDim);
        byte[] wkQ8 = EncodeQ8_0(wkF, kvDim, hiddenDim);
        byte[] wvQ8 = EncodeQ8_0(wvF, kvDim, hiddenDim);

        RopeTables(pos + 1, halfDim, 10000f, out float[] cos, out float[] sin);
        int[] posIds = [pos];

        nint xBuf = silk.Allocate(hiddenDim);
        nint gammaBuf = silk.Allocate(hiddenDim);
        nint wqBuf = silk.AllocateBytes((ulong)wqQ8.Length);
        nint wkBuf = silk.AllocateBytes((ulong)wkQ8.Length);
        nint wvBuf = silk.AllocateBytes((ulong)wvQ8.Length);
        nint bqBuf = silk.Allocate(qDim);
        nint bkBuf = silk.Allocate(kvDim);
        nint bvBuf = silk.Allocate(kvDim);
        nint qBuf = silk.Allocate(qDim);
        nint kBuf = silk.Allocate(kvDim);
        nint vBuf = silk.Allocate(kvDim);
        nint qRefBuf = silk.Allocate(qDim);
        nint kRefBuf = silk.Allocate(kvDim);
        nint vRefBuf = silk.Allocate(kvDim);
        nint cosBuf = silk.Allocate(cos.Length);
        nint sinBuf = silk.Allocate(sin.Length);
        nint posBuf = silk.Allocate(posIds.Length);

        try
        {
            silk.Upload(xBuf, x);
            silk.Upload(gammaBuf, gamma);
            silk.Upload(wqBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wqQ8));
            silk.Upload(wkBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wkQ8));
            silk.Upload(wvBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wvQ8));
            silk.Upload(bqBuf, bq);
            silk.Upload(bkBuf, bk);
            silk.Upload(bvBuf, bv);
            silk.Upload(cosBuf, cos);
            silk.Upload(sinBuf, sin);
            silk.Upload(posBuf, posIds);

            // Fused path.
            SilkLauncher.RmsNormGemvQ8_0Rope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBuf, qDim, 0), new(wkBuf, bkBuf, kBuf, kvDim, 0), new(wvBuf, bvBuf, vBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);

            // Separate path: RMSNorm+GEMV then RotaryQk on Q/K.
            SilkLauncher.RmsNormGemvQ8_0(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qRefBuf, qDim, 0), new(wkBuf, bkBuf, kRefBuf, kvDim, 0), new(wvBuf, bvBuf, vRefBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
            SilkLauncher.RotaryQk(silk, qRefBuf, kRefBuf, posBuf, cosBuf, sinBuf, 1, numHeadsQ, numHeadsK, headDim, halfDim);

            silk.Finish();

            float[] qOut = silk.Download(qBuf, qDim);
            float[] kOut = silk.Download(kBuf, kvDim);
            float[] vOut = silk.Download(vBuf, kvDim);
            float[] qRef = silk.Download(qRefBuf, qDim);
            float[] kRef = silk.Download(kRefBuf, kvDim);
            float[] vRef = silk.Download(vRefBuf, kvDim);

            AssertClose(qOut, qRef, "Q8_0 fused-rope Q");
            AssertClose(kOut, kRef, "Q8_0 fused-rope K");
            AssertClose(vOut, vRef, "Q8_0 fused-rope V");
        }
        finally
        {
            silk.Release(xBuf);
            silk.Release(gammaBuf);
            silk.Release(wqBuf);
            silk.Release(wkBuf);
            silk.Release(wvBuf);
            silk.Release(bqBuf);
            silk.Release(bkBuf);
            silk.Release(bvBuf);
            silk.Release(qBuf);
            silk.Release(kBuf);
            silk.Release(vBuf);
            silk.Release(qRefBuf);
            silk.Release(kRefBuf);
            silk.Release(vRefBuf);
            silk.Release(cosBuf);
            silk.Release(sinBuf);
            silk.Release(posBuf);
        }
    }
    [Test]
    public void RmsNormGemvQ8_0SubgroupRope_MatchesBaseAndSeparatePath()
    {
        const int numHeadsQ = 2;
        const int numHeadsK = 1;
        const int headDim = 8;
        const int hiddenDim = 32;
        const int qDim = numHeadsQ * headDim;
        const int kvDim = numHeadsK * headDim;
        const int halfDim = headDim / 2;
        const float eps = 1e-6f;
        const int pos = 5;

        using var silk = Device();

        float[] x = Randoms(hiddenDim, 0x18790001);
        float[] gamma = Randoms(hiddenDim, 0x18790002);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = MathF.Abs(gamma[i]) + 0.1f;

        float[] wqF = Randoms(qDim * hiddenDim, 0x18790003);
        float[] wkF = Randoms(kvDim * hiddenDim, 0x18790004);
        float[] wvF = Randoms(kvDim * hiddenDim, 0x18790005);
        float[] bq = Randoms(qDim, 0x18790006);
        float[] bk = Randoms(kvDim, 0x18790007);
        float[] bv = Randoms(kvDim, 0x18790008);

        byte[] wqQ8 = EncodeQ8_0(wqF, qDim, hiddenDim);
        byte[] wkQ8 = EncodeQ8_0(wkF, kvDim, hiddenDim);
        byte[] wvQ8 = EncodeQ8_0(wvF, kvDim, hiddenDim);

        RopeTables(pos + 1, halfDim, 10000f, out float[] cos, out float[] sin);
        int[] posIds = [pos];

        nint xBuf = silk.Allocate(hiddenDim);
        nint gammaBuf = silk.Allocate(hiddenDim);
        nint wqBuf = silk.AllocateBytes((ulong)wqQ8.Length);
        nint wkBuf = silk.AllocateBytes((ulong)wkQ8.Length);
        nint wvBuf = silk.AllocateBytes((ulong)wvQ8.Length);
        nint bqBuf = silk.Allocate(qDim);
        nint bkBuf = silk.Allocate(kvDim);
        nint bvBuf = silk.Allocate(kvDim);
        nint qBuf = silk.Allocate(qDim);
        nint kBuf = silk.Allocate(kvDim);
        nint vBuf = silk.Allocate(kvDim);
        nint qBase = silk.Allocate(qDim);
        nint kBase = silk.Allocate(kvDim);
        nint vBase = silk.Allocate(kvDim);
        nint cosBuf = silk.Allocate(cos.Length);
        nint sinBuf = silk.Allocate(sin.Length);
        nint posBuf = silk.Allocate(posIds.Length);

        try
        {
            silk.Upload(xBuf, x);
            silk.Upload(gammaBuf, gamma);
            silk.Upload(wqBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wqQ8));
            silk.Upload(wkBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wkQ8));
            silk.Upload(wvBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wvQ8));
            silk.Upload(bqBuf, bq);
            silk.Upload(bkBuf, bk);
            silk.Upload(bvBuf, bv);
            silk.Upload(cosBuf, cos);
            silk.Upload(sinBuf, sin);
            silk.Upload(posBuf, posIds);

            SilkLauncher.RmsNormGemvQ8_0SubgroupRope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBuf, qDim, 0), new(wkBuf, bkBuf, kBuf, kvDim, 0), new(wvBuf, bvBuf, vBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);

            SilkLauncher.RmsNormGemvQ8_0Rope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBase, qDim, 0), new(wkBuf, bkBuf, kBase, kvDim, 0), new(wvBuf, bvBuf, vBase, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);

            float[] qOut = silk.Download(qBuf, qDim);
            float[] kOut = silk.Download(kBuf, kvDim);
            float[] vOut = silk.Download(vBuf, kvDim);
            float[] qRef = silk.Download(qBase, qDim);
            float[] kRef = silk.Download(kBase, kvDim);
            float[] vRef = silk.Download(vBase, kvDim);

            AssertClose(qOut, qRef, "Q8_0 subgroup-rope Q");
            AssertClose(kOut, kRef, "Q8_0 subgroup-rope K");
            AssertClose(vOut, vRef, "Q8_0 subgroup-rope V");
        }
        finally
        {
            foreach (nint b in new[] { xBuf, gammaBuf, wqBuf, wkBuf, wvBuf, bqBuf, bkBuf, bvBuf, qBuf, kBuf, vBuf, qBase, kBase, vBase, cosBuf, sinBuf, posBuf })
                silk.Release(b);
        }
    }

    static byte[] EncodeQ5_0(float[] matrix, int outDim, int inDim)
    {
        // GGUF Q5_0: [outDim, inDim] row-major. Block = 32 elements: fp16 scale (2) + qh (4) + qs (16) = 22 bytes.
        if (inDim % 32 != 0) throw new ArgumentException("inDim must be multiple of 32 for test encoder.", nameof(inDim));
        int blocksPerRow = inDim / 32;
        int totalBlocks = outDim * blocksPerRow;
        var bytes = new byte[totalBlocks * 22];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int blockIndex = row * blocksPerRow + b;
                int byteOffset = blockIndex * 22;
                int elemBase = row * inDim + b * 32;
                float maxAbs = 0f;
                for (int j = 0; j < 32; j++) maxAbs = MathF.Max(maxAbs, MathF.Abs(matrix[elemBase + j]));
                float scale = maxAbs / 16f;
                if (scale == 0f) scale = 1f;
                ushort scaleHalf = BitConverter.HalfToUInt16Bits((Half)scale);
                bytes[byteOffset + 0] = (byte)(scaleHalf & 0xFF);
                bytes[byteOffset + 1] = (byte)((scaleHalf >> 8) & 0xFF);
                uint qh = 0;
                for (int j = 0; j < 32; j++)
                {
                    int q = (int)MathF.Round(matrix[elemBase + j] / scale) + 16;
                    q = Math.Clamp(q, 0, 31);
                    uint nib = (uint)(q & 0x0F);
                    uint hi = (uint)((q >> 4) & 0x01);
                    if (j < 16) bytes[byteOffset + 6 + j] = (byte)((bytes[byteOffset + 6 + j] & 0xF0u) | nib);
                    else bytes[byteOffset + 6 + (j - 16)] = (byte)((bytes[byteOffset + 6 + (j - 16)] & 0x0Fu) | (nib << 4));
                    qh |= hi << j;
                }
                BitConverter.GetBytes(qh).CopyTo(bytes, byteOffset + 2);
            }
        }
        return bytes;
    }

    [Test]
    public void RmsNormGemvQ5_0SubgroupRope_MatchesBaseAndSeparatePath()
    {
        const int numHeadsQ = 2;
        const int numHeadsK = 1;
        const int headDim = 8;
        const int hiddenDim = 32;
        const int qDim = numHeadsQ * headDim;
        const int kvDim = numHeadsK * headDim;
        const int halfDim = headDim / 2;
        const float eps = 1e-6f;
        const int pos = 5;

        using var silk = Device();

        float[] x = Randoms(hiddenDim, 0x18790011);
        float[] gamma = Randoms(hiddenDim, 0x18790012);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = MathF.Abs(gamma[i]) + 0.1f;

        float[] wqF = Randoms(qDim * hiddenDim, 0x18790013);
        float[] wkF = Randoms(kvDim * hiddenDim, 0x18790014);
        float[] wvF = Randoms(kvDim * hiddenDim, 0x18790015);
        float[] bq = Randoms(qDim, 0x18790016);
        float[] bk = Randoms(kvDim, 0x18790017);
        float[] bv = Randoms(kvDim, 0x18790018);

        byte[] wqQ = EncodeQ5_0(wqF, qDim, hiddenDim);
        byte[] wkQ = EncodeQ5_0(wkF, kvDim, hiddenDim);
        byte[] wvQ = EncodeQ5_0(wvF, kvDim, hiddenDim);

        RopeTables(pos + 1, halfDim, 10000f, out float[] cos, out float[] sin);
        int[] posIds = [pos];

        nint xBuf = silk.Allocate(hiddenDim);
        nint gammaBuf = silk.Allocate(hiddenDim);
        nint wqBuf = silk.AllocateBytes((ulong)wqQ.Length);
        nint wkBuf = silk.AllocateBytes((ulong)wkQ.Length);
        nint wvBuf = silk.AllocateBytes((ulong)wvQ.Length);
        nint bqBuf = silk.Allocate(qDim);
        nint bkBuf = silk.Allocate(kvDim);
        nint bvBuf = silk.Allocate(kvDim);
        nint qBuf = silk.Allocate(qDim);
        nint kBuf = silk.Allocate(kvDim);
        nint vBuf = silk.Allocate(kvDim);
        nint qBase = silk.Allocate(qDim);
        nint kBase = silk.Allocate(kvDim);
        nint vBase = silk.Allocate(kvDim);
        nint cosBuf = silk.Allocate(cos.Length);
        nint sinBuf = silk.Allocate(sin.Length);
        nint posBuf = silk.Allocate(posIds.Length);

        try
        {
            silk.Upload(xBuf, x);
            silk.Upload(gammaBuf, gamma);
            silk.Upload(wqBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wqQ));
            silk.Upload(wkBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wkQ));
            silk.Upload(wvBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wvQ));
            silk.Upload(bqBuf, bq);
            silk.Upload(bkBuf, bk);
            silk.Upload(bvBuf, bv);
            silk.Upload(cosBuf, cos);
            silk.Upload(sinBuf, sin);
            silk.Upload(posBuf, posIds);

            SilkLauncher.RmsNormGemvQ5_0SubgroupRope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBuf, qDim, 0), new(wkBuf, bkBuf, kBuf, kvDim, 0), new(wvBuf, bvBuf, vBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);

            SilkLauncher.RmsNormGemvQ5_0Rope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBase, qDim, 0), new(wkBuf, bkBuf, kBase, kvDim, 0), new(wvBuf, bvBuf, vBase, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);

            float[] qOut = silk.Download(qBuf, qDim);
            float[] kOut = silk.Download(kBuf, kvDim);
            float[] vOut = silk.Download(vBuf, kvDim);
            float[] qRef = silk.Download(qBase, qDim);
            float[] kRef = silk.Download(kBase, kvDim);
            float[] vRef = silk.Download(vBase, kvDim);

            AssertClose(qOut, qRef, "Q5_0 subgroup-rope Q");
            AssertClose(kOut, kRef, "Q5_0 subgroup-rope K");
            AssertClose(vOut, vRef, "Q5_0 subgroup-rope V");
        }
        finally
        {
            foreach (nint b in new[] { xBuf, gammaBuf, wqBuf, wkBuf, wvBuf, bqBuf, bkBuf, bvBuf, qBuf, kBuf, vBuf, qBase, kBase, vBase, cosBuf, sinBuf, posBuf })
                silk.Release(b);
        }
    }

    [Test]
    public void RmsNormGemvMixedQ5Q5Q8Rope_MatchesSeparateQkvAndRotary()
    {
        const int numHeadsQ = 2;
        const int numHeadsK = 1;
        const int headDim = 8;
        const int hiddenDim = 32;
        const int qDim = numHeadsQ * headDim;
        const int kvDim = numHeadsK * headDim;
        const int halfDim = headDim / 2;
        const float eps = 1e-6f;
        const int pos = 5;

        using var silk = Device();

        float[] x = Randoms(hiddenDim, 0x18750001);
        float[] gamma = Randoms(hiddenDim, 0x18750002);
        for (int i = 0; i < gamma.Length; i++) gamma[i] = MathF.Abs(gamma[i]) + 0.1f;

        // Q/K are Q5_0, V is Q8_0 (the real Qwen2.5-0.5B Q4_K_M mixed projection case).
        float[] wqF = Randoms(qDim * hiddenDim, 0x18750003);
        float[] wkF = Randoms(kvDim * hiddenDim, 0x18750004);
        float[] wvF = Randoms(kvDim * hiddenDim, 0x18750005);
        float[] bq = Randoms(qDim, 0x18750006);
        float[] bk = Randoms(kvDim, 0x18750007);
        float[] bv = Randoms(kvDim, 0x18750008);

        byte[] wqQ = EncodeQ5_0(wqF, qDim, hiddenDim);
        byte[] wkQ = EncodeQ5_0(wkF, kvDim, hiddenDim);
        byte[] wvQ = EncodeQ8_0(wvF, kvDim, hiddenDim);

        RopeTables(pos + 1, halfDim, 10000f, out float[] cos, out float[] sin);
        int[] posIds = [pos];

        nint xBuf = silk.Allocate(hiddenDim);
        nint gammaBuf = silk.Allocate(hiddenDim);
        nint wqBuf = silk.AllocateBytes((ulong)wqQ.Length);
        nint wkBuf = silk.AllocateBytes((ulong)wkQ.Length);
        nint wvBuf = silk.AllocateBytes((ulong)wvQ.Length);
        nint bqBuf = silk.Allocate(qDim);
        nint bkBuf = silk.Allocate(kvDim);
        nint bvBuf = silk.Allocate(kvDim);
        nint qBuf = silk.Allocate(qDim);
        nint kBuf = silk.Allocate(kvDim);
        nint vBuf = silk.Allocate(kvDim);
        nint qRefBuf = silk.Allocate(qDim);
        nint kRefBuf = silk.Allocate(kvDim);
        nint vRefBuf = silk.Allocate(kvDim);
        nint cosBuf = silk.Allocate(cos.Length);
        nint sinBuf = silk.Allocate(sin.Length);
        nint posBuf = silk.Allocate(posIds.Length);

        try
        {
            silk.Upload(xBuf, x);
            silk.Upload(gammaBuf, gamma);
            silk.Upload(wqBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wqQ));
            silk.Upload(wkBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wkQ));
            silk.Upload(wvBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wvQ));
            silk.Upload(bqBuf, bq);
            silk.Upload(bkBuf, bk);
            silk.Upload(bvBuf, bv);
            silk.Upload(cosBuf, cos);
            silk.Upload(sinBuf, sin);
            silk.Upload(posBuf, posIds);

            // Fused mixed composition (mirrors SilkQwenGpuRunner.TryRmsNormGemvQkvRope):
            // fuse Q+K RoPE, then project V separately. No separate RotaryQk dispatch.
            silk.BeginKernelDispatchCountCapture();
            SilkLauncher.RmsNormGemvQ5_0SubgroupRope(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qBuf, qDim, 0), new(wkBuf, bkBuf, kBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps,
                posBuf, cosBuf, sinBuf, numHeadsQ, numHeadsK, headDim);
            SilkLauncher.RmsNormGemvQ8_0Subgroup(silk, xBuf, gammaBuf,
                [new(wvBuf, bvBuf, vBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
            silk.Finish();
            var fusedDispatches = silk.SnapshotKernelDispatchCounts();
            silk.EndKernelDispatchCountCapture();

            // Reference composition: separate RMSNorm+GEMV for Q/K/V, then RotaryQk on Q/K.
            SilkLauncher.RmsNormGemvQ5_0(silk, xBuf, gammaBuf,
                [new(wqBuf, bqBuf, qRefBuf, qDim, 0), new(wkBuf, bkBuf, kRefBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
            SilkLauncher.RmsNormGemvQ8_0(silk, xBuf, gammaBuf,
                [new(wvBuf, bvBuf, vRefBuf, kvDim, 0)],
                hasBias: true, aRows: 1, aCols: hiddenDim, eps: eps);
            SilkLauncher.RotaryQk(silk, qRefBuf, kRefBuf, posBuf, cosBuf, sinBuf, 1, numHeadsQ, numHeadsK, headDim, halfDim);
            silk.Finish();

            float[] qOut = silk.Download(qBuf, qDim);
            float[] kOut = silk.Download(kBuf, kvDim);
            float[] vOut = silk.Download(vBuf, kvDim);
            float[] qRef = silk.Download(qRefBuf, qDim);
            float[] kRef = silk.Download(kRefBuf, kvDim);
            float[] vRef = silk.Download(vRefBuf, kvDim);

            AssertClose(qOut, qRef, "Mixed Q5/Q5/Q8 fused-rope Q");
            AssertClose(kOut, kRef, "Mixed Q5/Q5/Q8 fused-rope K");
            AssertClose(vOut, vRef, "Mixed Q5/Q5/Q8 projected V");

            Assert.That(fusedDispatches.ContainsKey(SilkKernels.RotaryQk), Is.False,
                "Fused mixed QK+RoPE path must not dispatch separate rotary_qk.");
            int totalDispatches = 0;
            foreach (int count in fusedDispatches.Values) totalDispatches += count;
            Assert.That(totalDispatches, Is.EqualTo(2),
                "Fused mixed path should dispatch one QK rope kernel + one V GEMV kernel.");
        }
        finally
        {
            foreach (nint b in new[] { xBuf, gammaBuf, wqBuf, wkBuf, wvBuf, bqBuf, bkBuf, bvBuf, qBuf, kBuf, vBuf, qRefBuf, kRefBuf, vRefBuf, cosBuf, sinBuf, posBuf })
                silk.Release(b);
        }
    }
}

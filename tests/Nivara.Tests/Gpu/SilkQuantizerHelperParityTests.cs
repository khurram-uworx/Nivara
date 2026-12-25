using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

public sealed class SilkQuantizerHelperParityTests
{
    [Test]
    public void Int8_Dequantize_DelegatesToBlock32Quantizer()
    {
        var data = new float[]
        {
            1.0f, -2.0f,
            0.5f, -1.0f,
            -0.25f, 2.0f,
            0.0f, 1.0f,
        };

        var (weights, scales) = SilkInt8Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var viaSilk = SilkInt8Quantizer.Dequantize(weights, scales, inDim: 4, outDim: 2);
        var viaCore = Nivara.AutoDiff.Nn.Int8Block32Quantizer.Dequantize(weights, scales, inDim: 4, outDim: 2);

        Assert.That(viaSilk, Is.EqualTo(viaCore));
    }

    [Test]
    public void Int8_QuantizeFromBf16_OnAlreadyTransposedSpan_DiffersFromQuantizeOfWidenedTranspose()
    {
        int outDim = 2;
        int inDim = 4;
        var checkpoint = new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f };
        var transposed = new float[checkpoint.Length];
        for (int r = 0; r < outDim; r++)
            for (int c = 0; c < inDim; c++)
                transposed[c * outDim + r] = checkpoint[r * inDim + c];

        var bf16 = new System.Numerics.BFloat16[transposed.Length];
        for (int i = 0; i < bf16.Length; i++) bf16[i] = (System.Numerics.BFloat16)transposed[i];
        var bits = System.Runtime.InteropServices.MemoryMarshal.Cast<System.Numerics.BFloat16, ushort>(bf16.AsSpan());
        var widened = new float[bf16.Length];
        for (int i = 0; i < widened.Length; i++) widened[i] = (float)bf16[i];

        var wrong = SilkInt8Quantizer.QuantizeFromBf16(bits, outDim, inDim);
        var right = SilkInt8Quantizer.Quantize(widened, inDim, outDim);

        Assert.That(wrong.Weights, Is.Not.EqualTo(right.Weights));
    }

    [Test]
    [Category("Gpu")]
    public void Int8_Upload_And_UploadWidened_MatchCpuDequantized()
    {
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }

        using var runtime = new SilkRuntime();
        var data = new float[]
        {
            1.0f, -2.0f,
            0.5f, -1.0f,
            -0.25f, 2.0f,
            0.0f, 1.0f,
        };

        var (packed, scale, dequantized) = SilkInt8Quantizer.Upload(runtime, data, inDim: 4);
        var (qw, sc) = SilkInt8Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var expected = SilkInt8Quantizer.Dequantize(qw, sc, inDim: 4, outDim: 2);

        var actualPacked = runtime.DownloadSByte(packed, qw.Length);
        var actualScale = runtime.Download(scale, sc.Length);
        var actualDequantized = runtime.Download(dequantized, expected.Length);

        Assert.That(actualPacked, Is.EqualTo(qw));
        Assert.That(actualScale, Is.EqualTo(sc));
        Assert.That(actualDequantized, Is.EqualTo(expected));

        var halfData = new Half[data.Length];
        for (int i = 0; i < data.Length; i++) halfData[i] = (Half)data[i];
        var (packedW, scaleW, dequantW) = SilkInt8Quantizer.UploadWidened(runtime, halfData, inDim: 4, static v => (float)v);
        var actualPackedW = runtime.DownloadSByte(packedW, qw.Length);
        var actualScaleW = runtime.Download(scaleW, sc.Length);
        var actualDequantW = runtime.Download(dequantW, expected.Length);
        Assert.That(actualPackedW, Is.EqualTo(qw));
        Assert.That(actualScaleW, Is.EqualTo(sc));
        Assert.That(actualDequantW, Is.EqualTo(expected));

        runtime.Release(packed); runtime.Release(scale); runtime.Release(dequantized);
        runtime.Release(packedW); runtime.Release(scaleW); runtime.Release(dequantW);
    }

    [Test]
    [Category("Gpu")]
    public void Int4_Upload_And_UploadWidened_MatchCpuDequantized()
    {
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }

        using var runtime = new SilkRuntime();
        var data = new float[]
        {
            1.0f, -2.0f,
            0.5f, -1.0f,
            -0.25f, 2.0f,
            0.0f, 1.0f,
        };

        var (packed, scale, dequantized) = SilkInt4Quantizer.Upload(runtime, data, inDim: 4);
        var (qw, sc) = SilkInt4Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var expected = SilkInt4Quantizer.Dequantize(qw, sc, inDim: 4, outDim: 2);

        var actualPacked = runtime.DownloadByte(packed, qw.Length);
        var actualScale = runtime.Download(scale, sc.Length);
        var actualDequantized = runtime.Download(dequantized, expected.Length);

        Assert.That(actualPacked, Is.EqualTo(qw));
        Assert.That(actualScale, Is.EqualTo(sc));
        Assert.That(actualDequantized, Is.EqualTo(expected));

        var halfData = new Half[data.Length];
        for (int i = 0; i < data.Length; i++) halfData[i] = (Half)data[i];
        var (packedW, scaleW, dequantW) = SilkInt4Quantizer.UploadWidened(runtime, halfData, inDim: 4, static v => (float)v);
        var actualPackedW = runtime.DownloadByte(packedW, qw.Length);
        var actualScaleW = runtime.Download(scaleW, sc.Length);
        var actualDequantW = runtime.Download(dequantW, expected.Length);
        Assert.That(actualPackedW, Is.EqualTo(qw));
        Assert.That(actualScaleW, Is.EqualTo(sc));
        Assert.That(actualDequantW, Is.EqualTo(expected));

        runtime.Release(packed); runtime.Release(scale); runtime.Release(dequantized);
        runtime.Release(packedW); runtime.Release(scaleW); runtime.Release(dequantW);
    }
}

using Nivara.AutoDiff.Nn;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class Int4Block32QuantizerTests
{
    [Test]
    public void Quantize_InvalidLength_ThrowsArgumentException()
    {
        var data = new float[5];

        Assert.Throws<ArgumentException>(() => Int4Block32Quantizer.Quantize(data, inDim: 2, outDim: 2));
    }

    [Test]
    public void Quantize_OddInDim_ThrowsArgumentException()
    {
        var data = new float[3];

        Assert.Throws<ArgumentException>(() => Int4Block32Quantizer.Quantize(data, inDim: 3, outDim: 1));
    }

    [Test]
    public void Quantize_ZeroWeights_DequantizesToZeros()
    {
        var data = new float[4 * 2];

        var (packed, scales) = Int4Block32Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var dequant = Int4Block32Quantizer.Dequantize(packed, scales, inDim: 4, outDim: 2);

        Assert.That(packed.Length, Is.EqualTo(4));
        Assert.That(scales, Is.All.EqualTo(1f));
        Assert.That(dequant, Is.All.EqualTo(0f));
    }

    [Test]
    public void Quantize_RoundTrip_PreservesRepresentativeValues()
    {
        // inDim=4 (one block), outDim=2, transposed [inDim,outDim]
        var data = new float[]
        {
            1.0f, -2.0f,
            0.5f, -1.0f,
            -0.25f, 2.0f,
            0.0f, 1.0f,
        };

        var (packed, scales) = Int4Block32Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var dequant = Int4Block32Quantizer.Dequantize(packed, scales, inDim: 4, outDim: 2);

        Assert.That(scales.Length, Is.EqualTo(2)); // 2 cols * 1 block
        Assert.That(scales[0], Is.EqualTo(1.0f / 7f).Within(1e-6f)); // maxAbs col0 = 1.0
        Assert.That(scales[1], Is.EqualTo(2.0f / 7f).Within(1e-6f)); // maxAbs col1 = 2.0

        for (int i = 0; i < data.Length; i++)
            Assert.That(dequant[i], Is.EqualTo(data[i]).Within((scales[i % 2] / 2f) + 1e-6f));
    }

    [Test]
    public void Quantize_Packing_LowNibbleIsEvenIndexHighNibbleIsOddIndex()
    {
        // inDim=2, outDim=1 => 2 values, 1 packed byte
        // Use exact representable values with maxAbs=5 => scale=5/7
        var exact = new float[] { 3f, -5f };
        var (packed, scales) = Int4Block32Quantizer.Quantize(exact, inDim: 2, outDim: 1);

        Assert.That(scales[0], Is.EqualTo(5f / 7f).Within(1e-6f));
        Assert.That(packed.Length, Is.EqualTo(1));

        byte b = packed[0];
        int low = b & 0xF;
        int high = (b >> 4) & 0xF;
        int q0 = low >= 8 ? low - 16 : low;
        int q1 = high >= 8 ? high - 16 : high;

        Assert.That(q0, Is.EqualTo(4));  // round(3 / (5/7)) = round(4.2) = 4
        Assert.That(q1, Is.EqualTo(-7)); // round(-5 / (5/7)) = round(-7) = -7
    }

    [Test]
    public void Quantize_BlockBoundary_UsesSeparateScalesPerBlock()
    {
        // inDim=34 => 2 blocks (32 + 2), outDim=1 (even inDim required)
        var data = new float[34];
        for (int i = 0; i < 32; i++) data[i] = 1f;
        data[32] = 7f;
        data[33] = -7f;

        var (packed, scales) = Int4Block32Quantizer.Quantize(data, inDim: 34, outDim: 1);
        var dequant = Int4Block32Quantizer.Dequantize(packed, scales, inDim: 34, outDim: 1);

        Assert.That(scales.Length, Is.EqualTo(2));
        Assert.That(scales[0], Is.EqualTo(1f / 7f).Within(1e-6f));
        Assert.That(scales[1], Is.EqualTo(7f / 7f).Within(1e-6f));
        Assert.That(dequant[0], Is.EqualTo(1f).Within(0.1f));
        Assert.That(dequant[32], Is.EqualTo(7f).Within(0.6f));
        Assert.That(dequant[33], Is.EqualTo(-7f).Within(0.6f));
        Assert.That(packed.Length, Is.EqualTo((34 * 1) / 2));
    }

    [Test]
    public void QuantizeFromCheckpoint_TransposesAndRoundTrips()
    {
        // checkpoint [outDim,inDim] = [[1,2,3,4],[5,6,7,8]]
        var checkpoint = new float[] { 1, 2, 3, 4, 5, 6, 7, 8 };

        var (packed, scales) = Int4Block32Quantizer.QuantizeFromCheckpoint(checkpoint, outDim: 2, inDim: 4);
        var dequant = Int4Block32Quantizer.Dequantize(packed, scales, inDim: 4, outDim: 2);

        // transposed [inDim,outDim] should be [[1,5],[2,6],[3,7],[4,8]]
        Assert.That(dequant[0], Is.EqualTo(1f).Within(0.6f)); // [0,0]
        Assert.That(dequant[1], Is.EqualTo(5f).Within(0.6f)); // [0,1]
        Assert.That(dequant[6], Is.EqualTo(4f).Within(0.6f)); // [3,0]
        Assert.That(dequant[7], Is.EqualTo(8f).Within(0.6f)); // [3,1]
    }

    [Test]
    public void Quantize_ClampsToInt4Range()
    {
        // maxAbs=10 => scale=10/7, value 10 => q=7, value -10 => q=-7
        var data = new float[] { 10f, -10f, 0f, 0f };

        var (packed, scales) = Int4Block32Quantizer.Quantize(data, inDim: 4, outDim: 1);
        var dequant = Int4Block32Quantizer.Dequantize(packed, scales, inDim: 4, outDim: 1);

        Assert.That(scales[0], Is.EqualTo(10f / 7f).Within(1e-6f));
        Assert.That(dequant[0], Is.EqualTo(10f).Within(1e-5f));
        Assert.That(dequant[1], Is.EqualTo(-10f).Within(1e-5f));
    }
}

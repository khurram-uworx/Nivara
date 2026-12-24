using Nivara.AutoDiff.Nn;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class Int8Block32QuantizerTests
{
    [Test]
    public void Quantize_ZeroWeights_DequantizesToZeros()
    {
        var data = new float[4 * 2];

        var (weights, scales) = Int8Block32Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var dequant = Int8Block32Quantizer.Dequantize(weights, scales, inDim: 4, outDim: 2);

        Assert.That(weights.Length, Is.EqualTo(8));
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

        var (weights, scales) = Int8Block32Quantizer.Quantize(data, inDim: 4, outDim: 2);
        var dequant = Int8Block32Quantizer.Dequantize(weights, scales, inDim: 4, outDim: 2);

        Assert.That(scales.Length, Is.EqualTo(2));
        Assert.That(scales[0], Is.EqualTo(1.0f / 127f).Within(1e-6f));
        Assert.That(scales[1], Is.EqualTo(2.0f / 127f).Within(1e-6f));

        for (int i = 0; i < data.Length; i++)
            Assert.That(dequant[i], Is.EqualTo(data[i]).Within((scales[i % 2] / 2f) + 1e-6f));
    }

    [Test]
    public void QuantizeFromCheckpoint_TransposesAndRoundTrips()
    {
        // checkpoint [outDim,inDim] = [[1,2,3,4],[5,6,7,8]]
        var checkpoint = new float[] { 1, 2, 3, 4, 5, 6, 7, 8 };

        var (weights, scales) = Int8Block32Quantizer.QuantizeFromCheckpoint(checkpoint, outDim: 2, inDim: 4);
        var dequant = Int8Block32Quantizer.Dequantize(weights, scales, inDim: 4, outDim: 2);

        // transposed [inDim,outDim] should be [[1,5],[2,6],[3,7],[4,8]]
        Assert.That(dequant[0], Is.EqualTo(1f).Within(0.05f));
        Assert.That(dequant[1], Is.EqualTo(5f).Within(0.05f));
        Assert.That(dequant[6], Is.EqualTo(4f).Within(0.05f));
        Assert.That(dequant[7], Is.EqualTo(8f).Within(0.07f));
    }
}

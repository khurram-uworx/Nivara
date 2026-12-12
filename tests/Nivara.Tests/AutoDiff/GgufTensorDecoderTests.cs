
using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufTensorDecoderTests
{
    [Test]
    public void Decode_Q8_0_MatchesReferenceBlock()
    {
        // Source: gguf-py (gguf.quants.Q8_0.dequantize) on Qwen2.5-0.5B Q4_K_M
        // tensor blk.0.attn_v.weight, block 0 (34 bytes -> 32 values).
        var bytes = Convert.FromHexString("610832637f1bf5fda551e21b08e43419da0bee1d15c8321835f70703077fff30ef42");
        var info = new GgufTensorInfo("blk.0.attn_v.weight", [32UL, 1UL], GgmlType.Q8_0, 0);

        var (data, shape) = GgufTensorDecoder.Decode(info, bytes, "test.gguf");

        Assert.That(shape, Is.EqualTo(new[] { 1, 32 }));
        Assert.That(data.Length, Is.EqualTo(32));
        AssertFloatSequence(data.AsSpan(0, 16),
        [
            0.0066816807f, 0.013229728f, 0.016971469f, 0.0036081076f,
            -0.0014699697f, -0.00040090084f, -0.012160659f, 0.010824323f,
            -0.0040090084f, 0.0036081076f, 0.0010690689f, -0.0037417412f,
            0.006948948f, 0.0033408403f, -0.0050780773f, 0.0014699697f,
        ]);
        AssertFloatSequence(data.AsSpan(16, 8),
        [
            -0.002405405f, 0.0038753748f, 0.0028063059f, -0.0074834824f,
            0.0066816807f, 0.0032072067f, 0.0070825815f, -0.0012027025f,
        ]);
        AssertFloatSequence(data.AsSpan(24, 8),
        [
            0.0009354353f, 0.00040090084f, 0.0009354353f, 0.016971469f,
            -0.00013363361f, 0.0064144135f, -0.0022717714f, 0.008819819f,
        ]);
    }

    [Test]
    public void Decode_Q5_0_MatchesReferenceBlock()
    {
        // Source: gguf-py (gguf.quants.Q5_0.dequantize) on Qwen2.5-0.5B Q4_K_M
        // tensor blk.0.attn_k.weight, block 0 (22 bytes -> 32 values).
        var bytes = Convert.FromHexString("80a16e9bf219ed39a091be1a811f07b39f343c058ee9");
        var info = new GgufTensorInfo("blk.0.attn_k.weight", [32UL, 1UL], GgmlType.Q5_0, 0);

        var (data, shape) = GgufTensorDecoder.Decode(info, bytes, "test.gguf");

        Assert.That(shape, Is.EqualTo(new[] { 1, 32 }));
        Assert.That(data.Length, Is.EqualTo(32));
        AssertFloatSequence(data.AsSpan(0, 16),
        [
            0.032226562f, -0.09667969f, -0.0f, -0.0107421875f,
            0.021484375f, -0.107421875f, -0.0107421875f, 0.0107421875f,
            -0.07519531f, -0.032226562f, 0.0107421875f, -0.04296875f,
            -0.12890625f, 0.11816406f, 0.021484375f, -0.09667969f,
        ]);
        AssertFloatSequence(data.AsSpan(16, 8),
        [
            0.021484375f, -0.032226562f, 0.064453125f, 0.07519531f,
            -0.11816406f, -0.0107421875f, -0.0859375f, -0.0107421875f,
        ]);
        AssertFloatSequence(data.AsSpan(24, 8),
        [
            -0.0f, 0.053710938f, 0.07519531f, -0.032226562f,
            -0.032226562f, 0.171875f, 0.0859375f, 0.021484375f,
        ]);
    }

    [Test]
    public void Decode_Q4_K_MatchesReferenceBlock()
    {
        // Source: gguf-py (gguf.quants.Q4_K.dequantize) on Qwen2.5-0.5B Q4_K_M
        // tensor blk.2.ffn_down.weight, super-block 0 (144 bytes -> 256 values).
        // Reference layout: ggml block_q4_K (d,dmin fp16 + 12-byte scales/mins + 128-byte qs).
        var bytes = Convert.FromHexString("53050512b2f3ebab6fe6a4a0c0ff8247a989d844481daa592bf0ac285b69ba95790acfab7a7b8c798c2daa3ac8284d279aa9a7428a7626a385761a0590e976d419497743a9604f7baaa8a78a6f4ba9ca6e68bdcd7196fb78668a819bb4bb7978a3c84ad79097c48f0d8772a5b9b6b8b537b7f671a863b1d3b4b28ace00d46481f998d7187255c47667667d93bd7dd729");
        var info = new GgufTensorInfo("blk.2.ffn_down.weight", [256UL, 1UL], GgmlType.Q4_K, 0);

        var (data, shape) = GgufTensorDecoder.Decode(info, bytes, "test.gguf");

        Assert.That(shape, Is.EqualTo(new[] { 1, 256 }));
        Assert.That(data.Length, Is.EqualTo(256));
        AssertFloatSequence(data.AsSpan(0, 16),
        [
            0.002022624f, 0.002022624f, -0.0020394325f, -0.018287659f,
            -0.0020394325f, 0.01827085f, 0.0060846806f, 0.002022624f,
            0.010146737f, -0.034535885f, 0.014208794f, -0.0020394325f,
            0.010146737f, 0.002022624f, 0.0060846806f, -0.014225602f,
        ]);
        AssertFloatSequence(data.AsSpan(128, 8),
        [
            0.015821457f, 0.00022315979f, 0.013221741f, 0.013221741f,
            -0.017974854f, -0.0049762726f, 0.008022308f, 0.00022315979f,
        ]);
        AssertFloatSequence(data.AsSpan(248, 8),
        [
            -0.0074425936f, -0.0074425936f, -0.0042741895f, 0.0020626187f,
            0.008399427f, -0.0042741895f, 0.014736235f, -0.02011621f,
        ]);
    }

    [Test]
    public void Decode_Q6_K_MatchesReferenceBlock()
    {
        // Source: gguf-py (gguf.quants.Q6_K.dequantize) on Qwen2.5-0.5B Q4_K_M
        // tensor blk.0.ffn_down.weight, super-block 0 (210 bytes -> 256 values).
        // Reference layout: ggml block_q6_K (128 ql + 64 qh + 16 scales + fp16 d).
        var bytes = Convert.FromHexString("46da591b06a9354d1bccc99136ae1cc910f174bf68509d65a81ebc3f4846fc81a9e85147168ee0f0e803dee157f958b825bb948c9f5dc9124bd082d317b39be4fef1b100180a99efce172cb52d8ca931f68202320b46797d1d8042255eb1fabfd8eb11c5fd52cdecfbb739c9398f3a08c747be3c7f258017c20a4c06af0c8cdfaa61a8896a924f59711565505655a6ac865b67a469a544ad4921b94222a25c4049969204276592554aa96a56599296295e06ab56861691292975d5a666e815e1b73b57d85c4e80a58da5446b787753382401");
        var info = new GgufTensorInfo("blk.0.ffn_down.weight", [256UL, 1UL], GgmlType.Q6_K, 0);

        var (data, shape) = GgufTensorDecoder.Decode(info, bytes, "test.gguf");

        Assert.That(shape, Is.EqualTo(new[] { 1, 256 }));
        Assert.That(data.Length, Is.EqualTo(256));
        AssertFloatSequence(data.AsSpan(0, 16),
        [
            -0.0076231956f, 0.0076231956f, 0.02922225f, 0.006352663f,
            -0.0076231956f, -0.0114347935f, -0.026681185f, 0.0038115978f,
            0.006352663f, 0.0050821304f, 0.008893728f, 0.03938651f,
            -0.0076231956f, 0.0025410652f, -0.015246391f, 0.02922225f,
        ]);
        AssertFloatSequence(data.AsSpan(128, 8),
        [
            0.004003048f, -0.002001524f, -0.002001524f, 0.06404877f,
            -0.048036575f, 0.012009144f, -0.018013716f, 0.002001524f,
        ]);
        AssertFloatSequence(data.AsSpan(248, 8),
        [
            -0.019493103f, -0.015594482f, 0.019493103f, 0f,
            -0.005847931f, 0.015594482f, -0.023391724f, 0.028265f,
        ]);
    }

    [Test]
    public void Decode_F32_1D_ReturnsExpectedShapeAndValues()
    {
        var bytes = new byte[16];
        BitConverter.GetBytes(-0.046875f).CopyTo(bytes, 0);
        BitConverter.GetBytes(0.044433594f).CopyTo(bytes, 4);
        BitConverter.GetBytes(-0.025390625f).CopyTo(bytes, 8);
        BitConverter.GetBytes(0.084472656f).CopyTo(bytes, 12);
        var info = new GgufTensorInfo("blk.0.attn_norm.weight", [4UL], GgmlType.F32, 0);

        var (data, shape) = GgufTensorDecoder.Decode(info, bytes, "test.gguf");

        Assert.That(shape, Is.EqualTo(new[] { 4 }));
        Assert.That(data, Is.EqualTo(new[] { -0.046875f, 0.044433594f, -0.025390625f, 0.084472656f }));
    }

    [Test]
    public void Decode_UnsupportedType_ThrowsWithTensorNameAndType()
    {
        var info = new GgufTensorInfo("blk.0.attn_q.weight", [32UL, 1UL], (GgmlType)99, 0);
        var bytes = new byte[64];

        var ex = Assert.Throws<NotSupportedException>(() => GgufTensorDecoder.Decode(info, bytes, "model.gguf"));

        Assert.That(ex!.Message, Does.Contain("blk.0.attn_q.weight"));
        Assert.That(ex.Message, Does.Contain("model.gguf"));
        Assert.That(ex.Message, Does.Contain("99"));
    }

    static void AssertFloatSequence(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(1e-5f), $"index {i}");
    }
}

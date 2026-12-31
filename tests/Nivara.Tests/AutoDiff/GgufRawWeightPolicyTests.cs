using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class GgufRawWeightPolicyTests
{
    [Test]
    public void Resolve_DecoderSupportedTypes_PartitionNativeQuantDequantF32AndPlainF32()
    {
        foreach (GgmlType type in Enum.GetValues<GgmlType>())
        {
            bool native = GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(type);
            bool dequant = GgufRawWeightPolicy.ExecutesAsDequantizedF32(type);
            bool plainF32 = type == GgmlType.F32;
            int classes = (native ? 1 : 0) + (dequant ? 1 : 0) + (plainF32 ? 1 : 0);

            if (type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16 or GgmlType.Q4_0 or GgmlType.Q4_K or GgmlType.Q5_0 or GgmlType.Q6_K or GgmlType.Q8_0)
                Assert.That(classes, Is.EqualTo(1), type.ToString());
            else
                Assert.That(classes, Is.EqualTo(0), type.ToString());
        }

        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.Q4_K), Is.True);
        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.Q5_0), Is.True);
        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.Q6_K), Is.True);
        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.Q8_0), Is.True);
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.F16), Is.True);
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.BF16), Is.True);
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.Q4_0), Is.True);
        Assert.That(GgufRawWeightPolicy.ExecutesThroughF32Buffer(GgmlType.F32), Is.True);
        Assert.That(GgufRawWeightPolicy.ExecutesThroughF32Buffer(GgmlType.F16), Is.True);
        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.F16), Is.False);
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.Q8_0), Is.False);
    }

    [Test]
    public void RequireF32BufferExecution_UnclassifiedType_NamesTheTypeAndDoesNotDequantize()
    {
        var ex = Assert.Throws<NotSupportedException>(() => GgufRawWeightPolicy.RequireF32BufferExecution(GgmlType.Q4_1, "blk.0.attn_q.weight"));

        Assert.That(ex!.Message, Does.Contain("Q4_1"));
        Assert.That(ex.Message, Does.Contain("no Silk raw F32 execution policy"));
        Assert.That(ex.Message, Does.Contain("F16"));
        Assert.That(ex.Message, Does.Contain("Q4_0"));
    }

    [Test]
    public void RequireF32BufferExecution_NativeQuantType_IsNotAnF32Buffer()
    {
        var ex = Assert.Throws<NotSupportedException>(() => GgufRawWeightPolicy.RequireF32BufferExecution(GgmlType.Q8_0, "output.weight"));

        Assert.That(ex!.Message, Does.Contain("Q8_0"));
        Assert.That(ex.Message, Does.Contain("Native quantized buffers"));
    }

    [Test]
    public void RealF16Witness_ProjectionsAreDequantizedF32_WhenArtifactPresent()
    {
        string? path = SilkQwenGgufRealSmokeTests.ResolveWitnessPath("qwen2.5-0.5b-instruct-fp16.gguf");
        if (path is null)
            Assert.Ignore(SilkQwenGgufRealSmokeTests.WitnessMissingMessage("qwen2.5-0.5b-instruct-fp16.gguf"));

        var counts = CountTypes(path!);
        Assert.That(counts[GgmlType.F16], Is.EqualTo(170));
        Assert.That(counts[GgmlType.F32], Is.EqualTo(121));
        Assert.That(counts.Count, Is.EqualTo(2));
        AssertEveryTensorClassified(path!);
        Assert.That(TensorType(path!, "token_embd.weight"), Is.EqualTo(GgmlType.F16));
        Assert.That(TensorType(path!, "output.weight"), Is.EqualTo(GgmlType.F16));
        Assert.That(TensorType(path!, "blk.0.attn_q.weight"), Is.EqualTo(GgmlType.F16));
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.F16), Is.True);
    }

    [Test]
    public void RealQ4_0Witness_ProjectionsAreDequantizedF32_LmHeadStaysNativeQ8_0_WhenArtifactPresent()
    {
        string? path = SilkQwenGgufRealSmokeTests.ResolveWitnessPath("qwen2.5-0.5b-instruct-q4_0.gguf");
        if (path is null)
            Assert.Ignore(SilkQwenGgufRealSmokeTests.WitnessMissingMessage("qwen2.5-0.5b-instruct-q4_0.gguf"));

        var counts = CountTypes(path!);
        Assert.That(counts[GgmlType.Q4_0], Is.EqualTo(169));
        Assert.That(counts[GgmlType.Q8_0], Is.EqualTo(1));
        Assert.That(counts[GgmlType.F32], Is.EqualTo(121));
        Assert.That(counts.Count, Is.EqualTo(3));
        AssertEveryTensorClassified(path!);
        Assert.That(TensorType(path!, "token_embd.weight"), Is.EqualTo(GgmlType.Q4_0));
        Assert.That(TensorType(path!, "blk.0.ffn_down.weight"), Is.EqualTo(GgmlType.Q4_0));
        Assert.That(TensorType(path!, "output.weight"), Is.EqualTo(GgmlType.Q8_0));
        Assert.That(GgufRawWeightPolicy.ExecutesAsDequantizedF32(GgmlType.Q4_0), Is.True);
        Assert.That(GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(GgmlType.Q8_0), Is.True);
    }

    static void AssertEveryTensorClassified(string path)
    {
        foreach (GgufTensorInfo info in ReadInfos(path))
        {
            bool native = GgufRawWeightPolicy.KeepsNativeQuantizedBuffer(info.Type);
            bool f32Buffer = GgufRawWeightPolicy.ExecutesThroughF32Buffer(info.Type);
            Assert.That(native ^ f32Buffer, Is.True, $"{info.Name} {info.Type}");
        }
    }

    static Dictionary<GgmlType, int> CountTypes(string path)
    {
        var counts = new Dictionary<GgmlType, int>();
        foreach (GgufTensorInfo info in ReadInfos(path))
            counts[info.Type] = counts.GetValueOrDefault(info.Type) + 1;
        return counts;
    }

    static GgmlType TensorType(string path, string name)
    {
        foreach (GgufTensorInfo info in ReadInfos(path))
        {
            if (info.Name == name)
                return info.Type;
        }

        Assert.Fail($"Tensor '{name}' not found in '{path}'.");
        return default;
    }

    static IReadOnlyList<GgufTensorInfo> ReadInfos(string path)
    {
        using var stream = File.OpenRead(path);
        using var reader = new BinaryReader(stream);
        return GgufReader.ReadContainer(reader, path).TensorInfos;
    }
}

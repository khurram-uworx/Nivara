using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class GgufRawNativeExecutionTests
{
    [Test]
    [Category("Gpu")]
    public void Q4_0_Gemm_MatchesCpuDequant_WhenOpenClAvailable()
    {
        using SilkRuntime runtime = OpenRuntime();
        const int inDim = 64;
        const int outDim = 4;
        const int rows = 2;
        byte[] raw = new byte[outDim * (inDim / 32) * 18];
        for (int block = 0; block < raw.Length / 18; block++)
            FillQ4_0Block(raw.AsSpan(block * 18, 18), 0.125f * (block + 1));

        var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q4_0, 0);
        float[] weight = GgufTensorDecoder.Decode(info, raw, "test").Data;
        float[] a = new float[rows * inDim];
        for (int i = 0; i < a.Length; i++) a[i] = (i % 9 - 4) / 8f;

        float[] expected = MatMul(a, weight, rows, inDim, outDim);
        float[] actual = RunQuantGemm(runtime, SilkLauncher.GemmQ4_0, a, raw, rows, inDim, outDim);
        AssertVecClose(actual, expected, 1e-3f);
    }

    [Test]
    [Category("Gpu")]
    public void F16_Gemm_MatchesWidenedReference_WhenOpenClAvailable()
    {
        using SilkRuntime runtime = OpenRuntime();
        const int inDim = 8;
        const int outDim = 4;
        const int rows = 2;
        float[] weight = new float[outDim * inDim];
        for (int i = 0; i < weight.Length; i++) weight[i] = (i - 10) / 16f;
        ushort[] narrow = ToHalfBits(weight);
        ushort[] transposed = Transpose(narrow, outDim, inDim);
        float[] a = new float[rows * inDim];
        for (int i = 0; i < a.Length; i++) a[i] = (i % 5 - 2) / 4f;

        float[] expected = MatMul(a, WidenHalf(narrow), rows, inDim, outDim);
        float[] actual = RunNarrowGemm(runtime, SilkLauncher.GemmF16, a, transposed, rows, inDim, outDim);
        AssertVecClose(actual, expected, 1e-3f);
    }

    [Test]
    [Category("Gpu")]
    public void Bf16_Gemm_MatchesWidenedReference_WhenOpenClAvailable()
    {
        using SilkRuntime runtime = OpenRuntime();
        const int inDim = 8;
        const int outDim = 4;
        const int rows = 2;
        float[] weight = new float[outDim * inDim];
        for (int i = 0; i < weight.Length; i++) weight[i] = (i - 6) / 8f;
        ushort[] narrow = ToBf16Bits(weight);
        ushort[] transposed = Transpose(narrow, outDim, inDim);
        float[] a = new float[rows * inDim];
        for (int i = 0; i < a.Length; i++) a[i] = (i % 7 - 3) / 5f;

        float[] expected = MatMul(a, WidenBf16(narrow), rows, inDim, outDim);
        float[] actual = RunNarrowGemm(runtime, SilkLauncher.GemmBf16, a, transposed, rows, inDim, outDim);
        AssertVecClose(actual, expected, 1e-2f);
    }

    [Test]
    [Category("Gpu")]
    public void TinyF16Model_PrefillAndDecode_ProduceInRangeTokens_WhenOpenClAvailable()
        => AssertTinyModelRuns(GgmlType.F16);

    [Test]
    [Category("Gpu")]
    public void TinyBf16Model_PrefillAndDecode_ProduceInRangeTokens_WhenOpenClAvailable()
        => AssertTinyModelRuns(GgmlType.BF16);

    [Test]
    [Category("Gpu")]
    public void TinyQ4_0Model_PrefillAndDecode_ProduceInRangeTokens_WhenOpenClAvailable()
        => AssertTinyModelRuns(GgmlType.Q4_0);

    [Test]
    [Category("Gpu")]
    public void TinyBf16Model_PrefillAndDecode_FixedPrompt_MatchesExpectedTokens_WhenOpenClAvailable()
    {
        using SilkRuntime runtime = OpenRuntime();
        const int hidden = 32;
        const int inter = 64;
        const int heads = 4;
        const int kvHeads = 2;
        const int vocab = 16;
        var tensors = BuildTinyModel(hidden, inter, heads, kvHeads, vocab, GgmlType.BF16);
        var config = new QwenSilkConfig
        {
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            NumHiddenLayers = 1,
            MaxPositionEmbeddings = 32,
            RmsNormEps = 1e-6f,
            RopeTheta = 10000f
        };

        using var runner = new SilkQwenGpuRunner(runtime, config, tensors, "synthetic-native", SilkWeightQuantization.GgufRawQuantized);
        int first = runner.ForwardPrefillArgmax([1, 2, 3, 4]);
        int second = runner.ForwardCachedArgmax(first, 4);
        Assert.That((first, second), Is.EqualTo((12, 14)));
    }

    static void AssertTinyModelRuns(GgmlType projectionType)
    {
        using SilkRuntime runtime = OpenRuntime();
        const int hidden = 32;
        const int inter = 64;
        const int heads = 4;
        const int kvHeads = 2;
        const int vocab = 16;
        var tensors = BuildTinyModel(hidden, inter, heads, kvHeads, vocab, projectionType);
        var config = new QwenSilkConfig
        {
            VocabSize = vocab,
            HiddenSize = hidden,
            IntermediateSize = inter,
            NumAttentionHeads = heads,
            NumKeyValueHeads = kvHeads,
            NumHiddenLayers = 1,
            MaxPositionEmbeddings = 32,
            RmsNormEps = 1e-6f,
            RopeTheta = 10000f
        };

        using var runner = new SilkQwenGpuRunner(runtime, config, tensors, "synthetic-native", SilkWeightQuantization.GgufRawQuantized);
        int first = runner.ForwardPrefillArgmax([1, 2, 3, 4]);
        Assert.That(first, Is.InRange(0, vocab - 1));
        int second = runner.ForwardCachedArgmax(first, 4);
        Assert.That(second, Is.InRange(0, vocab - 1));
    }

    static Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> BuildTinyModel(int hidden, int inter, int heads, int kvHeads, int vocab, GgmlType projectionType)
    {
        int kvDim = (hidden / heads) * kvHeads;
        var map = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
        AddF32(map, "model.embed_tokens.weight", [vocab, hidden]);
        AddF32(map, "model.norm.weight", [hidden]);
        AddF32(map, "model.layers.0.input_layernorm.weight", [hidden]);
        AddF32(map, "model.layers.0.post_attention_layernorm.weight", [hidden]);
        AddF32(map, "model.layers.0.self_attn.q_proj.bias", [hidden]);
        AddF32(map, "model.layers.0.self_attn.k_proj.bias", [kvDim]);
        AddF32(map, "model.layers.0.self_attn.v_proj.bias", [kvDim]);
        AddProjection(map, "model.layers.0.self_attn.q_proj.weight", hidden, hidden, projectionType);
        AddProjection(map, "model.layers.0.self_attn.k_proj.weight", kvDim, hidden, projectionType);
        AddProjection(map, "model.layers.0.self_attn.v_proj.weight", kvDim, hidden, projectionType);
        AddProjection(map, "model.layers.0.self_attn.o_proj.weight", hidden, hidden, projectionType);
        AddProjection(map, "model.layers.0.mlp.gate_proj.weight", inter, hidden, projectionType);
        AddProjection(map, "model.layers.0.mlp.up_proj.weight", inter, hidden, projectionType);
        AddProjection(map, "model.layers.0.mlp.down_proj.weight", hidden, inter, projectionType);
        return map;
    }

    static void AddF32(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape)
    {
        int n = shape.Aggregate(1, (a, b) => a * b);
        var bytes = new byte[n * sizeof(float)];
        for (int i = 0; i < n; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), ((i % 11) - 5) * 0.02f);
        map[name] = (new GgufTensorInfo(name, shape.Select(d => (ulong)d).Reverse().ToArray(), GgmlType.F32, 0), bytes, shape);
    }

    static void AddProjection(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int outDim, int inDim, GgmlType type)
    {
        int[] shape = [outDim, inDim];
        ulong[] dims = [(ulong)inDim, (ulong)outDim];
        byte[] raw = type switch
        {
            GgmlType.F16 => NarrowRowMajor(outDim, inDim, static v => BitConverter.HalfToUInt16Bits((Half)v)),
            GgmlType.BF16 => NarrowRowMajor(outDim, inDim, static v => (ushort)(BitConverter.SingleToUInt32Bits(v) >> 16)),
            GgmlType.Q4_0 => Q4_0Raw(outDim, inDim),
            _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Unsupported synthetic projection type.")
        };
        map[name] = (new GgufTensorInfo(name, dims, type, 0), raw, shape);
    }

    static byte[] NarrowRowMajor(int rows, int cols, Func<float, ushort> narrow)
    {
        var raw = new byte[rows * cols * sizeof(ushort)];
        for (int i = 0; i < rows * cols; i++)
            BinaryPrimitives.WriteUInt16LittleEndian(raw.AsSpan(i * sizeof(ushort)), narrow(((i % 13) - 6) * 0.05f));
        return raw;
    }

    static byte[] Q4_0Raw(int outDim, int inDim)
    {
        int blocks = inDim / 32;
        var raw = new byte[outDim * blocks * 18];
        for (int block = 0; block < outDim * blocks; block++)
        {
            var span = raw.AsSpan(block * 18, 18);
            BinaryPrimitives.WriteUInt16LittleEndian(span, BitConverter.HalfToUInt16Bits((Half)0.05f));
            for (int j = 0; j < 16; j++)
                span[2 + j] = (byte)((j & 0xF) | (((j + 1) & 0xF) << 4));
        }
        return raw;
    }

    static SilkRuntime OpenRuntime()
    {
        try
        {
            return new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}");
            return null!;
        }
    }

    static void FillQ4_0Block(Span<byte> block, float d)
    {
        BinaryPrimitives.WriteUInt16LittleEndian(block, BitConverter.HalfToUInt16Bits((Half)d));
        for (int j = 0; j < 16; j++)
            block[2 + j] = (byte)((j & 0xF) | (((j + 3) & 0xF) << 4));
    }

    static ushort[] ToHalfBits(float[] values)
    {
        var bits = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++)
            bits[i] = BitConverter.HalfToUInt16Bits((Half)values[i]);
        return bits;
    }

    static ushort[] ToBf16Bits(float[] values)
    {
        var bits = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++)
            bits[i] = (ushort)(BitConverter.SingleToUInt32Bits(values[i]) >> 16);
        return bits;
    }

    static float[] WidenHalf(ushort[] bits)
    {
        var values = new float[bits.Length];
        for (int i = 0; i < bits.Length; i++)
            values[i] = (float)BitConverter.UInt16BitsToHalf(bits[i]);
        return values;
    }

    static float[] WidenBf16(ushort[] bits)
    {
        var values = new float[bits.Length];
        for (int i = 0; i < bits.Length; i++)
            values[i] = BitConverter.UInt32BitsToSingle((uint)bits[i] << 16);
        return values;
    }

    static ushort[] Transpose(ushort[] data, int rows, int cols)
    {
        var transposed = new ushort[data.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                transposed[c * rows + r] = data[r * cols + c];
        return transposed;
    }

    static float[] MatMul(float[] a, float[] b, int aRows, int aCols, int bCols)
    {
        var c = new float[aRows * bCols];
        for (int r = 0; r < aRows; r++)
        {
            for (int o = 0; o < bCols; o++)
            {
                float sum = 0;
                for (int k = 0; k < aCols; k++)
                    sum += a[r * aCols + k] * b[o * aCols + k];
                c[r * bCols + o] = sum;
            }
        }
        return c;
    }

    static float[] RunQuantGemm(SilkRuntime runtime, Action<SilkRuntime, nint, nint, nint, int, int, int> gemm, float[] a, byte[] raw, int rows, int inDim, int outDim)
    {
        nint aBuf = runtime.Allocate(a.Length);
        nint wBuf = runtime.AllocateBytes((ulong)raw.Length);
        nint cBuf = runtime.Allocate(rows * outDim);
        try
        {
            runtime.Upload(aBuf, a);
            runtime.Upload(wBuf, MemoryMarshal.Cast<byte, sbyte>(raw.AsSpan()));
            gemm(runtime, aBuf, wBuf, cBuf, rows, inDim, outDim);
            return runtime.Download(cBuf, rows * outDim);
        }
        finally
        {
            runtime.Release(aBuf);
            runtime.Release(wBuf);
            runtime.Release(cBuf);
        }
    }

    static float[] RunNarrowGemm(SilkRuntime runtime, Action<SilkRuntime, nint, nint, nint, int, int, int> gemm, float[] a, ushort[] weight, int rows, int inDim, int outDim)
    {
        nint aBuf = runtime.Allocate(a.Length);
        nint wBuf = runtime.AllocateBytes((ulong)weight.Length * sizeof(ushort));
        nint cBuf = runtime.Allocate(rows * outDim);
        try
        {
            runtime.Upload(aBuf, a);
            runtime.Upload(wBuf, weight);
            gemm(runtime, aBuf, wBuf, cBuf, rows, inDim, outDim);
            return runtime.Download(cBuf, rows * outDim);
        }
        finally
        {
            runtime.Release(aBuf);
            runtime.Release(wBuf);
            runtime.Release(cBuf);
        }
    }

    static void AssertVecClose(float[] actual, float[] expected, float tol)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(tol), $"index {i}: actual {actual[i]} expected {expected[i]}");
    }
}

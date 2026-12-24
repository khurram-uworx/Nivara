using System.Numerics;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// The public session widens BF16 to float before constructing the runner, so it never
/// hits the narrow constructors. These tests construct the runners directly. Before the
/// INT4 upload fix, SmolLM's BF16/F16 constructors left <c>int4Weights</c> false and Qwen
/// set the flag without quantizing.
/// </summary>
[Category("Gpu")]
public sealed class SilkInt4ConstructionParityTests
{
    const float ScaledResidual = 1e-3f;

    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk INT4 construction parity tests."); throw; }
    }

    [Test]
    public void SmolLmBf16Constructor_Int4_MatchesFloatConstructor()
    {
        var config = TinySmol();
        var floats = SmolWeights(config, 0x20345001u);
        var narrow = ToBf16(floats);
        var widened = FromBf16(narrow);
        CompareSmol(config, widened, (runtime) => new SilkSmolLMGpuRunner(runtime, config, narrow, SilkWeightQuantization.Int4Block32));
    }

    [Test]
    public void SmolLmF16Constructor_Int4_MatchesFloatConstructor()
    {
        var config = TinySmol();
        var floats = SmolWeights(config, 0x20345002u);
        var narrow = ToHalf(floats);
        var widened = FromHalf(narrow);
        CompareSmol(config, widened, (runtime) => new SilkSmolLMGpuRunner(runtime, config, narrow, SilkWeightQuantization.Int4Block32));
    }

    [Test]
    public void QwenBf16Constructor_Int4_MatchesFloatConstructor()
    {
        var config = TinyQwen();
        var floats = QwenWeights(config, 0x20345003u);
        var narrow = ToBf16(floats);
        var widened = FromBf16(narrow);
        int[] prompt = [1, 3];
        using var f32Runtime = Device();
        using var narrowRuntime = Device();
        using var f32 = new SilkQwenGpuRunner(f32Runtime, config, widened, SilkWeightQuantization.Int4Block32);
        using var other = new SilkQwenGpuRunner(narrowRuntime, config, narrow, SilkWeightQuantization.Int4Block32);
        AssertScaled(other.ForwardPrefill(prompt), f32.ForwardPrefill(prompt), "Qwen BF16 INT4 prefill");
    }

    static void CompareSmol(SmolLMConfig config, Dictionary<string, (float[] Data, int[] Shape)> widened, Func<SilkRuntime, SilkSmolLMGpuRunner> openNarrow)
    {
        int[] prompt = [1, 3];
        using var f32Runtime = Device();
        using var narrowRuntime = Device();
        using var f32 = new SilkSmolLMGpuRunner(f32Runtime, config, widened, SilkWeightQuantization.Int4Block32);
        using var other = openNarrow(narrowRuntime);
        AssertScaled(other.ForwardPrefill(prompt), f32.ForwardPrefill(prompt), "SmolLM narrow INT4 prefill");
    }

    static SmolLMConfig TinySmol() => new()
    {
        HiddenSize = 64,
        NumHiddenLayers = 1,
        NumAttentionHeads = 4,
        NumKeyValueHeads = 2,
        IntermediateSize = 128,
        VocabSize = 32,
        MaxPositionEmbeddings = 8,
        AttentionBias = false,
    };

    static QwenSilkConfig TinyQwen() => new()
    {
        HiddenSize = 64,
        NumHiddenLayers = 1,
        NumAttentionHeads = 4,
        NumKeyValueHeads = 2,
        IntermediateSize = 128,
        VocabSize = 32,
        MaxPositionEmbeddings = 8,
    };

    static Dictionary<string, (float[] Data, int[] Shape)> SmolWeights(SmolLMConfig config, uint seed)
    {
        int h = config.HiddenSize;
        int i = config.IntermediateSize;
        int v = config.VocabSize;
        int q = config.NumAttentionHeads * (h / config.NumAttentionHeads);
        int kv = config.NumKeyValueHeads * (h / config.NumAttentionHeads);
        var dict = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
        Add(dict, "model.embed_tokens.weight", Values(v * h, seed), [v, h]);
        Add(dict, "model.norm.weight", Ones(h), [h]);
        string p = "model.layers.0";
        Add(dict, $"{p}.input_layernorm.weight", Ones(h), [h]);
        Add(dict, $"{p}.post_attention_layernorm.weight", Ones(h), [h]);
        Add(dict, $"{p}.self_attn.q_proj.weight", Values(q * h, seed + 1), [q, h]);
        Add(dict, $"{p}.self_attn.k_proj.weight", Values(kv * h, seed + 2), [kv, h]);
        Add(dict, $"{p}.self_attn.v_proj.weight", Values(kv * h, seed + 3), [kv, h]);
        Add(dict, $"{p}.self_attn.o_proj.weight", Values(h * q, seed + 4), [h, q]);
        Add(dict, $"{p}.mlp.gate_proj.weight", Values(i * h, seed + 5), [i, h]);
        Add(dict, $"{p}.mlp.up_proj.weight", Values(i * h, seed + 6), [i, h]);
        Add(dict, $"{p}.mlp.down_proj.weight", Values(h * i, seed + 7), [h, i]);
        return dict;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> QwenWeights(QwenSilkConfig config, uint seed)
    {
        var smol = new SmolLMConfig
        {
            HiddenSize = config.HiddenSize,
            NumHiddenLayers = config.NumHiddenLayers,
            NumAttentionHeads = config.NumAttentionHeads,
            NumKeyValueHeads = config.NumKeyValueHeads,
            IntermediateSize = config.IntermediateSize,
            VocabSize = config.VocabSize,
        };
        var dict = SmolWeights(smol, seed);
        int q = config.NumAttentionHeads * (config.HiddenSize / config.NumAttentionHeads);
        int kv = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        string p = "model.layers.0";
        Add(dict, $"{p}.self_attn.q_proj.bias", Values(q, seed + 8), [q]);
        Add(dict, $"{p}.self_attn.k_proj.bias", Values(kv, seed + 9), [kv]);
        Add(dict, $"{p}.self_attn.v_proj.bias", Values(kv, seed + 10), [kv]);
        return dict;
    }

    static void Add(Dictionary<string, (float[] Data, int[] Shape)> dict, string name, float[] data, int[] shape)
        => dict[name] = (data, shape);

    static float[] Values(int count, uint seed)
    {
        var rng = new Random((int)seed);
        var data = new float[count];
        for (int i = 0; i < count; i++) data[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        return data;
    }

    static float[] Ones(int count)
    {
        var data = new float[count];
        Array.Fill(data, 1f);
        return data;
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> ToBf16(Dictionary<string, (float[] Data, int[] Shape)> source)
    {
        var dict = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(source.Count, StringComparer.Ordinal);
        foreach (var (key, value) in source)
        {
            var data = new BFloat16[value.Data.Length];
            for (int i = 0; i < data.Length; i++) data[i] = (BFloat16)value.Data[i];
            dict[key] = (data, value.Shape);
        }
        return dict;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> FromBf16(Dictionary<string, (BFloat16[] Data, int[] Shape)> source)
    {
        var dict = new Dictionary<string, (float[] Data, int[] Shape)>(source.Count, StringComparer.Ordinal);
        foreach (var (key, value) in source)
        {
            var data = new float[value.Data.Length];
            for (int i = 0; i < data.Length; i++) data[i] = (float)value.Data[i];
            dict[key] = (data, value.Shape);
        }
        return dict;
    }

    static Dictionary<string, (Half[] Data, int[] Shape)> ToHalf(Dictionary<string, (float[] Data, int[] Shape)> source)
    {
        var dict = new Dictionary<string, (Half[] Data, int[] Shape)>(source.Count, StringComparer.Ordinal);
        foreach (var (key, value) in source)
        {
            var data = new Half[value.Data.Length];
            for (int i = 0; i < data.Length; i++) data[i] = (Half)value.Data[i];
            dict[key] = (data, value.Shape);
        }
        return dict;
    }

    static Dictionary<string, (float[] Data, int[] Shape)> FromHalf(Dictionary<string, (Half[] Data, int[] Shape)> source)
    {
        var dict = new Dictionary<string, (float[] Data, int[] Shape)>(source.Count, StringComparer.Ordinal);
        foreach (var (key, value) in source)
        {
            var data = new float[value.Data.Length];
            for (int i = 0; i < data.Length; i++) data[i] = (float)value.Data[i];
            dict[key] = (data, value.Shape);
        }
        return dict;
    }

    static void AssertScaled(float[] actual, float[] expected, string label)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), label);
        float maxScaled = 0f;
        int worst = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            float scaled = MathF.Abs(actual[i] - expected[i]) / (1f + MathF.Abs(expected[i]));
            if (scaled > maxScaled) { maxScaled = scaled; worst = i; }
        }
        Assert.That(maxScaled, Is.LessThanOrEqualTo(ScaledResidual),
            $"{label}: max scaled residual {maxScaled:E3} at [{worst}] actual={actual[worst]} expected={expected[worst]}");
    }
}

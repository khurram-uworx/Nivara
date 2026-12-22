using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

[TestFixture]
[Category("Gpu")]
public class SilkEmbeddingGemma2ParityTests
{
    [Test]
    public void ForwardPooled_MatchesCpuReference()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping EmbeddingGemma2 Silk parity verification."); }

        var config = TinyConfig();
        var tensors = BuildTensors(config);
        int[] ids = [1, 5, 9, 2];
        float[] mask = [1f, 1f, 1f, 1f];

        var cpu = new EmbeddingGemma2CpuTextEncoder(config, tensors, maxSeqLen: 8);
        var cpuOut = cpu.ForwardPooled(ids, mask, 1, ids.Length);

        using var runtime = new SilkRuntime();
        using var runner = new SilkEmbeddingGemma2TextRunner(runtime, config, tensors, maxSeqLen: 8);
        var silkOut = runner.ForwardPooled(ids, mask, 1, ids.Length);

        Assert.That(silkOut.Length, Is.EqualTo(cpuOut.Length));
        for (int i = 0; i < cpuOut.Length; i++)
            Assert.That(silkOut[i], Is.EqualTo(cpuOut[i]).Within(1e-3f), $"dim {i}");
    }

    [Test]
    public void ForwardPooled_HostResident_MatchesCpuReference()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping EmbeddingGemma2 Silk parity verification."); }

        var config = TinyConfig();
        var tensors = BuildTensors(config);
        int[] ids = [1, 5, 9, 2];
        float[] mask = [1f, 1f, 1f, 1f];

        var cpu = new EmbeddingGemma2CpuTextEncoder(config, tensors, maxSeqLen: 8);
        var cpuOut = cpu.ForwardPooled(ids, mask, 1, ids.Length);

        using var runtime = new SilkRuntime();
        using var runner = new SilkEmbeddingGemma2TextRunner(
            runtime,
            config,
            tensors,
            maxSeqLen: 8,
            EmbeddingGemma2EmbeddingTableResidency.HostResident);
        var silkOut = runner.ForwardPooled(ids, mask, 1, ids.Length);

        Assert.That(silkOut.Length, Is.EqualTo(cpuOut.Length));
        for (int i = 0; i < cpuOut.Length; i++)
            Assert.That(silkOut[i], Is.EqualTo(cpuOut[i]).Within(1e-3f), $"dim {i}");
    }

    static EmbeddingGemma2TextConfig TinyConfig() => new()
    {
        HiddenSize = 32,
        IntermediateSize = 64,
        NumHiddenLayers = 2,
        NumAttentionHeads = 4,
        NumKeyValueHeads = 2,
        HeadDim = 8,
        VocabSize = 64,
        MaxPositionEmbeddings = 128,
        SlidingWindow = 4,
        SlidingRopeTheta = 10000f,
        FullRopeTheta = 100000f,
        RmsNormEps = 1e-6f,
        EmbeddingDim = 24,
        HiddenSizePerLayerInput = 16,
        // layer 0 sliding, layer 1 full
        LayerTypes = ["sliding_attention", "full_attention"],
    };

    static Dictionary<string, (float[] Data, int[] Shape)> BuildTensors(EmbeddingGemma2TextConfig config)
    {
        var t = new Dictionary<string, (float[], int[])>();
        int h = config.HiddenSize;
        int iSize = config.IntermediateSize;
        int ple = config.HiddenSizePerLayerInput;
        int emb = config.EmbeddingDim;
        int layers = config.NumHiddenLayers;

        t["language_model.embed_tokens.weight"] = (Filled(config.VocabSize, h, 0.01f), [config.VocabSize, h]);
        t["language_model.embedding_projection.weight"] = (Filled(emb, h, 0.02f), [emb, h]);
        t["language_model.norm.weight"] = (Ones(h), [h]);
        t["language_model.ple.per_layer_model_projection.weight"] = (Filled(layers * ple, h, 0.01f), [layers * ple, h]);
        t["language_model.ple.per_layer_projection_norm.weight"] = (Ones(ple), [ple]);

        for (int layer = 0; layer < layers; layer++)
        {
            string p = $"language_model.layers.{layer}.";
            int qDim = config.QueryDim(layer);
            int kvDim = config.KvDim(layer);
            int headDim = config.HeadDimForLayer(layer);
            t[p + "input_layernorm.weight"] = (Ones(h), [h]);
            t[p + "post_attention_layernorm.weight"] = (Ones(h), [h]);
            t[p + "pre_feedforward_layernorm.weight"] = (Ones(h), [h]);
            t[p + "post_feedforward_layernorm.weight"] = (Ones(h), [h]);
            t[p + "self_attn.q_norm.weight"] = (Ones(headDim), [headDim]);
            t[p + "self_attn.k_norm.weight"] = (Ones(headDim), [headDim]);
            t[p + "self_attn.q_proj.weight"] = (Filled(qDim, h, 0.01f + layer * 0.001f), [qDim, h]);
            t[p + "self_attn.k_proj.weight"] = (Filled(kvDim, h, 0.02f + layer * 0.001f), [kvDim, h]);
            t[p + "self_attn.v_proj.weight"] = (Filled(kvDim, h, 0.03f + layer * 0.001f), [kvDim, h]);
            t[p + "self_attn.o_proj.weight"] = (Filled(h, qDim, 0.04f + layer * 0.001f), [h, qDim]);
            t[p + "mlp.gate_proj.weight"] = (Filled(iSize, h, 0.01f), [iSize, h]);
            t[p + "mlp.up_proj.weight"] = (Filled(iSize, h, 0.02f), [iSize, h]);
            t[p + "mlp.down_proj.weight"] = (Filled(h, iSize, 0.015f), [h, iSize]);
            t[p + "ple_block.per_layer_input_gate.weight"] = (Filled(ple, h, 0.01f), [ple, h]);
            t[p + "ple_block.per_layer_projection.weight"] = (Filled(h, ple, 0.01f), [h, ple]);
            t[p + "ple_block.post_per_layer_input_norm.weight"] = (Ones(h), [h]);
            t[p + "layer_scalar"] = ([1f], [1]);
        }

        return t.ToDictionary(kv => kv.Key, kv => (kv.Value.Item1, kv.Value.Item2));
    }

    static float[] Filled(int rows, int cols, float start)
    {
        var data = new float[rows * cols];
        for (int i = 0; i < data.Length; i++) data[i] = start + ((i % 17) - 8) * 0.001f;
        return data;
    }

    static float[] Ones(int n)
    {
        var d = new float[n];
        Array.Fill(d, 1f);
        return d;
    }
}

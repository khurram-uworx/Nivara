using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;
using System.Diagnostics;

namespace Nivara.Tests.AutoDiff;

public sealed class SilkQwenGgufSyntheticDiagTests
{
    [Test]
    [Category("Gpu")]
    [Category("Performance")]
    public void Q4K_SyntheticDecode_ProducesTokens_ForPerfBaseline()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int hidden = 256;
            const int inter = 256;
            const int heads = 4;
            const int kvHeads = 2;
            const int vocab = 32;
            const int layers = 1;

            var ggufTensors = BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab, layers);
            var config = new QwenSilkConfig
            {
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                NumHiddenLayers = layers,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000f
            };

            using var runner = new SilkQwenGpuRunner(runtime, config, ggufTensors, "synthetic", SilkWeightQuantization.GgufRawQuantized);
            int[] prompt = [1, 3, 5, 7, 9, 11, 13, 15];
            int tok = runner.ForwardPrefillArgmax(prompt);
            Assert.That(tok, Is.InRange(0, vocab - 1));

            var sw = Stopwatch.StartNew();
            const int decodeTokens = 16;
            for (int i = 0; i < decodeTokens; i++)
            {
                tok = runner.ForwardCachedArgmax(tok, prompt.Length + i);
                Assert.That(tok, Is.InRange(0, vocab - 1));
            }
            sw.Stop();
            TestContext.Progress.WriteLine($"GGUF synthetic decode baseline: {decodeTokens} tokens in {sw.ElapsedMilliseconds} ms ({sw.Elapsed.TotalMilliseconds / decodeTokens:F2} ms/token, {decodeTokens / sw.Elapsed.TotalSeconds:F2} tok/s) [hidden={hidden} inter={inter} layers={layers} vocab={vocab}]");
        }
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_SyntheticDecode_DeviceArgmax_MatchesFullLogitsArgmax()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int hidden = 256;
            const int inter = 256;
            const int heads = 4;
            const int kvHeads = 2;
            const int vocab = 32;
            const int layers = 1;

            var config = new QwenSilkConfig
            {
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                NumHiddenLayers = layers,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000f
            };

            int[] prompt = [1, 3, 5, 7, 9, 11, 13, 15];
            using var logitsRunner = new SilkQwenGpuRunner(runtime, config, BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab, layers), "synthetic", SilkWeightQuantization.GgufRawQuantized);
            using var argmaxRunner = new SilkQwenGpuRunner(runtime, config, BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab, layers), "synthetic", SilkWeightQuantization.GgufRawQuantized);

            int seedLogits = logitsRunner.ForwardPrefillArgmax(prompt);
            int seedArgmax = argmaxRunner.ForwardPrefillArgmax(prompt);
            Assert.That(seedArgmax, Is.EqualTo(seedLogits), "prefill argmax must match on identical state");

            var logits = logitsRunner.ForwardCached(seedLogits, prompt.Length);
            int expected = 0;
            for (int i = 1; i < logits.Length; i++)
                if (logits[i] > logits[expected]) expected = i;

            int actual = argmaxRunner.ForwardCachedArgmax(seedArgmax, prompt.Length);
            Assert.That(actual, Is.EqualTo(expected), "device argmax must equal the argmax of the full logits vector");
        }
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_SyntheticDecode_Profiling_AttributesEveryPhase()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int hidden = 256;
            const int inter = 256;
            const int heads = 4;
            const int kvHeads = 2;
            const int vocab = 32;
            const int layers = 1;

            var config = new QwenSilkConfig
            {
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                NumHiddenLayers = layers,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000f
            };

            using var runner = new SilkQwenGpuRunner(runtime, config, BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab, layers), "synthetic", SilkWeightQuantization.GgufRawQuantized);
            int[] prompt = [1, 3, 5, 7, 9, 11, 13, 15];
            int tok = runner.ForwardPrefillArgmax(prompt);

            runner.ProfilingEnabled = true;
            runner.ResetDecodeProfile();
            const int decodeTokens = 4;
            for (int i = 0; i < decodeTokens; i++)
                tok = runner.ForwardCachedArgmax(tok, prompt.Length + i);
            var profile = runner.GetDecodeProfile();
            runner.ProfilingEnabled = false;

            Assert.That(profile.TokenCount, Is.EqualTo(decodeTokens));
            Assert.That(profile.KernelDispatches, Is.GreaterThan(0));
            Assert.That(profile.QueueCopies, Is.GreaterThan(0));
            Assert.That(profile.DispatchesPerToken, Is.GreaterThan(0));
            Assert.That(profile.MsPerToken, Is.GreaterThan(0));
            Assert.That(profile.EmbedMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.QkvMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.RotaryMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.CacheCopyMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.AttentionMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.OProjMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.AttentionOProjMs, Is.EqualTo(profile.AttentionMs + profile.OProjMs).Within(1e-9));
            Assert.That(profile.MlpMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.FinalNormLmHeadMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.ArgmaxMs, Is.GreaterThanOrEqualTo(0));
            Assert.That(profile.TotalMs, Is.EqualTo(
                profile.EmbedMs + profile.QkvMs + profile.RotaryMs + profile.CacheCopyMs +
                profile.AttentionOProjMs + profile.MlpMs + profile.FinalNormLmHeadMs + profile.ArgmaxMs));
        }
    }

    static string GgufToHfName(string ggufName)
    {
        if (ggufName == "token_embd.weight") return "model.embed_tokens.weight";
        if (ggufName == "output_norm.weight") return "model.norm.weight";
        var rest = ggufName.Substring(4);
        int dot = rest.IndexOf('.');
        string layer = rest.Substring(0, dot);
        string suffix = rest.Substring(dot + 1);
        string hfSuffix = suffix switch
        {
            "attn_norm.weight" => "input_layernorm.weight",
            "attn_q.weight" => "self_attn.q_proj.weight",
            "attn_q.bias" => "self_attn.q_proj.bias",
            "attn_k.weight" => "self_attn.k_proj.weight",
            "attn_k.bias" => "self_attn.k_proj.bias",
            "attn_v.weight" => "self_attn.v_proj.weight",
            "attn_v.bias" => "self_attn.v_proj.bias",
            "attn_output.weight" => "self_attn.o_proj.weight",
            "ffn_norm.weight" => "post_attention_layernorm.weight",
            "ffn_gate.weight" => "mlp.gate_proj.weight",
            "ffn_up.weight" => "mlp.up_proj.weight",
            "ffn_down.weight" => "mlp.down_proj.weight",
            _ => throw new ArgumentException($"Unsupported GGUF tensor name '{ggufName}'.", nameof(ggufName))
        };
        return $"model.layers.{layer}.{hfSuffix}";
    }

    static Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> BuildTinyGgufTensorMap(int hidden, int inter, int heads, int kvHeads, int vocab, int layers)
    {
        int qDim = hidden;
        int kvDim = (hidden / heads) * kvHeads;
        var map = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
        AddF32(map, "token_embd.weight", [vocab, hidden], seed: 1);
        AddF32(map, "output_norm.weight", [hidden], seed: 2);
        for (int layer = 0; layer < layers; layer++)
        {
            int s = 100 + layer * 20;
            string p = $"blk.{layer}";
            AddF32(map, $"{p}.attn_norm.weight", [hidden], seed: s + 0);
            AddQ4K(map, $"{p}.attn_q.weight", [qDim, hidden], seed: s + 1);
            AddF32(map, $"{p}.attn_q.bias", [qDim], seed: s + 2);
            AddQ8_0(map, $"{p}.attn_k.weight", [kvDim, hidden], seed: s + 3);
            AddF32(map, $"{p}.attn_k.bias", [kvDim], seed: s + 4);
            AddQ8_0(map, $"{p}.attn_v.weight", [kvDim, hidden], seed: s + 5);
            AddF32(map, $"{p}.attn_v.bias", [kvDim], seed: s + 6);
            AddQ4K(map, $"{p}.attn_output.weight", [hidden, qDim], seed: s + 7);
            AddF32(map, $"{p}.ffn_norm.weight", [hidden], seed: s + 8);
            AddQ4K(map, $"{p}.ffn_gate.weight", [inter, hidden], seed: s + 9);
            AddQ4K(map, $"{p}.ffn_up.weight", [inter, hidden], seed: s + 10);
            AddQ4K(map, $"{p}.ffn_down.weight", [hidden, inter], seed: s + 11);
        }

        var remapped = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
        foreach (var kv in map)
            remapped[GgufToHfName(kv.Key)] = kv.Value;
        return remapped;
    }

    static void AddF32(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int n = shape.Aggregate(1, (a, b) => a * b);
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = ((i + seed) % 17 - 8) * 0.01f;
        var bytes = new byte[n * sizeof(float)];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.F32, 0), bytes, shape);
    }

    static void AddQ4K(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 256;
        if (inDim % 256 != 0) throw new ArgumentException("Q4_K synthetic requires inDim multiple of 256", nameof(shape));
        var bytes = new byte[outDim * blocksPerRow * 144];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 144;
                float d = 0.01f + ((row + b + seed) % 7) * 0.001f;
                float dmin = 0.002f;
                FillQ4KBlock(bytes.AsSpan(off, 144), d, dmin);
            }
        }
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.Q4_K, 0), bytes, shape);
    }

    static void AddQ8_0(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 32;
        if (inDim % 32 != 0) throw new ArgumentException("Q8_0 synthetic requires inDim multiple of 32", nameof(shape));
        var bytes = new byte[outDim * blocksPerRow * 34];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 34;
                float d = 0.01f + ((row + b + seed) % 7) * 0.001f;
                BitConverter.GetBytes((Half)d).CopyTo(bytes.AsSpan(off, 2));
                for (int j = 0; j < 32; j++)
                {
                    sbyte q = (sbyte)(((row + b + j + seed) % 15) - 7);
                    bytes[off + 2 + j] = (byte)q;
                }
            }
        }
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.Q8_0, 0), bytes, shape);
    }

    static void FillQ4KBlock(Span<byte> block, float d, float dmin)
    {
        BitConverter.GetBytes((Half)d).CopyTo(block);
        BitConverter.GetBytes((Half)dmin).CopyTo(block.Slice(2));
        for (int i = 0; i < 4; i++) { block[4 + i] = 1; block[8 + i] = 2; block[12 + i] = 0; }
        for (int i = 0; i < 128; i++) block[16 + i] = 0x21;
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_SyntheticDecode_FlashDecodeOn_MatchesOff()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int hidden = 256;
            const int inter = 256;
            const int heads = 4;
            const int kvHeads = 2;
            const int vocab = 32;
            const int layers = 1;

            var config = new QwenSilkConfig
            {
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                NumHiddenLayers = layers,
                MaxPositionEmbeddings = 128,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000f
            };

            var tensors = BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab, layers);
            int[] prompt = [1, 3, 5, 7, 9, 11, 13, 15];

            using var off = new SilkQwenGpuRunner(runtime, config, tensors, "synthetic", SilkWeightQuantization.GgufRawQuantized, SilkFlashDecodeMode.Off, 256);
            using var on = new SilkQwenGpuRunner(runtime, config, tensors, "synthetic", SilkWeightQuantization.GgufRawQuantized, SilkFlashDecodeMode.On, 4);

            int tokOff = off.ForwardPrefillArgmax(prompt);
            int tokOn = on.ForwardPrefillArgmax(prompt);
            Assert.That(tokOn, Is.EqualTo(tokOff), "prefill argmax");

            for (int i = 0; i < 8; i++)
            {
                tokOff = off.ForwardCachedArgmax(tokOff, prompt.Length + i);
                tokOn = on.ForwardCachedArgmax(tokOn, prompt.Length + i);
                Assert.That(tokOn, Is.EqualTo(tokOff), $"decode token {i}");
            }
        }
    }
}

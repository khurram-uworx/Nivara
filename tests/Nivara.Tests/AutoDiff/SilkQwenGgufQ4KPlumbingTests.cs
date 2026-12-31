using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class SilkQwenGgufQ4KPlumbingTests
{
    [Test]
    public void SilkWeightQuantization_GgufRawQuantized_IsExplicitValue()
    {
        Assert.That((int)SilkWeightQuantization.GgufRawQuantized, Is.EqualTo(3));
        Assert.That(SilkWeightQuantization.GgufRawQuantized.ToString(), Is.EqualTo("GgufRawQuantized"));
    }

    [Test]
    public void LoadRawMapped_TinyQwen2Gguf_PreservesRawBytesAndTypes()
    {
        string path = Path.Combine(Path.GetTempPath(), $"nivara-qwen-q4k-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteTinyQwen2Gguf(path);
            var (config, tensors) = GgufQwenModelReader.LoadRawMapped(path);

            Assert.That(config.VocabSize, Is.EqualTo(16));
            Assert.That(tensors.ContainsKey("model.embed_tokens.weight"), Is.True);
            var emb = tensors["model.embed_tokens.weight"];
            Assert.That(emb.Info.Type, Is.EqualTo(GgmlType.F32));
            Assert.That(emb.Shape, Is.EqualTo(new[] { 16, 8 }));
            Assert.That(emb.RawBytes.Length, Is.EqualTo(16 * 8 * sizeof(float)));

            var q = tensors["model.layers.0.self_attn.q_proj.weight"];
            Assert.That(q.Info.Type, Is.EqualTo(GgmlType.Q4_K));
            Assert.That(q.Shape, Is.EqualTo(new[] { 1, 256 }));
            Assert.That(q.RawBytes.Length, Is.EqualTo(GgufTensorDecoder.GetTensorByteLength(q.Info, path)));
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    [Test]
    public void SilkQwenSession_GgufConstructor_RejectsNonGgufRawQuantizedMode()
    {
        var config = new QwenSilkConfig { VocabSize = 16, HiddenSize = 8, IntermediateSize = 16, NumAttentionHeads = 2, NumKeyValueHeads = 2, NumHiddenLayers = 1, MaxPositionEmbeddings = 8, RmsNormEps = 1e-6f, RopeTheta = 10000f };
        var ex = Assert.Throws<NotSupportedException>(() => new SilkQwenSession(config, "missing.gguf", SilkWeightQuantization.Int8Block32));
        Assert.That(ex!.Message, Does.Contain(nameof(SilkWeightQuantization.GgufRawQuantized)));
    }

    static void WriteTinyQwen2Gguf(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream);

        writer.Write(new byte[] { 0x47, 0x47, 0x55, 0x46 }); // GGUF
        writer.Write((uint)3);
        writer.Write((ulong)7); // tensors
        writer.Write((ulong)11); // kv

        WriteStringKv(writer, "general.architecture", "qwen2");
        WriteStringKv(writer, "qwen2.tokenizer.ggml.model", "gpt2");
        WriteUInt32Kv(writer, "qwen2.context_length", 8);
        WriteUInt32Kv(writer, "qwen2.embedding_length", 8);
        WriteUInt32Kv(writer, "qwen2.block_count", 1);
        WriteUInt32Kv(writer, "qwen2.feed_forward_length", 16);
        WriteUInt32Kv(writer, "qwen2.attention.head_count", 2);
        WriteUInt32Kv(writer, "qwen2.attention.head_count_kv", 2);
        WriteFloat32Kv(writer, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        WriteFloat32Kv(writer, "qwen2.rope.freq_base", 10000f);
        WriteUInt32Kv(writer, "qwen2.vocab_size", 16);

        var infos = new (string Name, uint Type, ulong[] Dims)[]
        {
            ("token_embd.weight", 0u, [8ul, 16ul]),
            ("blk.0.attn_norm.weight", 0u, [8ul]),
            ("blk.0.attn_q.weight", 12u, [256ul, 1ul]), // Q4_K (one 256-element block)
            ("blk.0.attn_k.weight", 0u, [8ul, 8ul]),
            ("blk.0.attn_v.weight", 0u, [8ul, 8ul]),
            ("blk.0.attn_output.weight", 0u, [8ul, 8ul]),
            ("output_norm.weight", 0u, [8ul]),
        };

        ulong offset = 0;
        var payloads = new List<byte[]>();
        foreach (var (name, type, dims) in infos)
        {
            WriteGgufString(writer, name);
            writer.Write((uint)dims.Length);
            foreach (var dim in dims) writer.Write(dim);
            writer.Write(type);
            writer.Write(offset);
            var bytes = BuildPayload(type, dims);
            payloads.Add(bytes);
            offset += (ulong)bytes.Length;
        }

        long dataStart = stream.Position;
        long alignment = 32;
        long pad = (alignment - (dataStart % alignment)) % alignment;
        for (int i = 0; i < pad; i++) writer.Write((byte)0);
        foreach (var payload in payloads) writer.Write(payload);
    }

    static byte[] BuildPayload(uint type, ulong[] dims)
    {
        int elementCount = checked((int)dims.Aggregate(1ul, (a, b) => a * b));
        if (type == 0)
        {
            var bytes = new byte[elementCount * sizeof(float)];
            for (int i = 0; i < elementCount; i++)
            {
                float value = (i + 1) * 0.01f;
                Buffer.BlockCopy(BitConverter.GetBytes(value), 0, bytes, i * sizeof(float), sizeof(float));
            }
            return bytes;
        }

        if (type == 12)
        {
            const int blockElements = 256;
            const int blockBytes = 144;
            int blocks = (elementCount + blockElements - 1) / blockElements;
            var bytes = new byte[blocks * blockBytes];
            for (int b = 0; b < blocks; b++)
            {
                int o = b * blockBytes;
                BitConverter.GetBytes((Half)1.0f).CopyTo(bytes, o);
                BitConverter.GetBytes((Half)0.0f).CopyTo(bytes, o + 2);
                for (int i = 0; i < 12; i++) bytes[o + 4 + i] = 0x11;
                for (int i = 0; i < 128; i++) bytes[o + 16 + i] = (byte)(i & 0xFF);
            }
            return bytes;
        }

        throw new NotSupportedException($"Unsupported test tensor type {type}.");
    }

    static void WriteStringKv(BinaryWriter writer, string key, string value)
    {
        WriteGgufString(writer, key);
        writer.Write((uint)8);
        WriteGgufString(writer, value);
    }

    static void WriteUInt32Kv(BinaryWriter writer, string key, uint value)
    {
        WriteGgufString(writer, key);
        writer.Write((uint)4);
        writer.Write(value);
    }

    static void WriteFloat32Kv(BinaryWriter writer, string key, float value)
    {
        WriteGgufString(writer, key);
        writer.Write((uint)6);
        writer.Write(value);
    }

    static void WriteGgufString(BinaryWriter writer, string value)
    {
        var bytes = System.Text.Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_GemmGemv_MatchesCpuReference_WhenOpenClAvailable()
    {
        SilkRuntime? runtime;
        try
        {
            runtime = new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}");
            return;
        }

        using (runtime)
        {
            const int inDim = 256;
            const int outDim = 2;
            // Build two Q4_K super-blocks (one per output row), GGUF native [outDim,inDim].
            byte[] raw = new byte[outDim * 144];
            FillQ4KBlock(raw.AsSpan(0, 144), d: 0.5f, dmin: 0.1f);
            FillQ4KBlock(raw.AsSpan(144, 144), d: 0.25f, dmin: 0.05f);

            var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q4_K, 0);
            float[] dequant = GgufTensorDecoder.Decode(info, raw, "test").Data; // [outDim,inDim]
            float[] x = new float[inDim];
            for (int i = 0; i < inDim; i++) x[i] = (i - 128) / 128.0f;

            float[] expected = new float[outDim];
            for (int o = 0; o < outDim; o++)
                for (int i = 0; i < inDim; i++)
                    expected[o] += x[i] * dequant[o * inDim + i];

            nint xBuf = runtime.Allocate(inDim);
            nint wBuf = runtime.AllocateBytes((ulong)raw.Length);
            nint outBuf = runtime.Allocate(outDim);
            try
            {
                runtime.Upload(xBuf, x);
                runtime.Upload(wBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(raw.AsSpan()));
                SilkLauncher.GemmGemvQ4K(runtime, xBuf, wBuf, outBuf, inDim, outDim);
                float[] actual = runtime.Download(outBuf, outDim);

                for (int o = 0; o < outDim; o++)
                    Assert.That(actual[o], Is.EqualTo(expected[o]).Within(1e-2f), $"out[{o}]");
            }
            finally
            {
                runtime.Release(xBuf);
                runtime.Release(wBuf);
                runtime.Release(outBuf);
            }
        }
    }

    static void FillQ4KBlock(Span<byte> block, float d, float dmin)
    {
        // block_q4_K: [d(fp16), dmin(fp16), scales(12), qs(128)]
        BitConverter.GetBytes((Half)d).CopyTo(block);
        BitConverter.GetBytes((Half)dmin).CopyTo(block.Slice(2));
        // scales/mins for 8 subblocks: sc=1, m=2 encoded
        // for i<4: sc[i]=d&0x3F=1, m[i]=mm&0x3F=2 => d=1,mm=2,md=0
        for (int i = 0; i < 4; i++) { block[4 + i] = 1; block[8 + i] = 2; block[12 + i] = 0; }
        // qs: 128 bytes, set to 0x21 so low nibble=1, high nibble=2
        for (int i = 0; i < 128; i++) block[16 + i] = 0x21;
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_SyntheticEndToEnd_PrefillAndDecode_MatchesF32Reference_WhenOpenClAvailable()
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

            var ggufTensorsGgufNamed = BuildTinyGgufTensorMap(hidden, inter, heads, kvHeads, vocab);
            var ggufTensors = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
            foreach (var kv in ggufTensorsGgufNamed)
                ggufTensors[GgufToHfName(kv.Key)] = kv.Value;

            var config = new QwenSilkConfig
            {
                VocabSize = vocab,
                HiddenSize = hidden,
                IntermediateSize = inter,
                NumAttentionHeads = heads,
                NumKeyValueHeads = kvHeads,
                NumHiddenLayers = layers,
                MaxPositionEmbeddings = 16,
                RmsNormEps = 1e-6f,
                RopeTheta = 10000f
            };

            // F32 reference: dequantize the same GGUF tensors and run through the F32 Silk path.
            var f32Tensors = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
            foreach (var kv in ggufTensorsGgufNamed)
            {
                var decoded = GgufTensorDecoder.Decode(kv.Value.Info, kv.Value.RawBytes, "test");
                f32Tensors[GgufToHfName(kv.Key)] = (decoded.Data, decoded.Shape);
            }

            int[] prompt = [1, 3, 5, 7];
            using var f32Runner = new SilkQwenGpuRunner(runtime, config, f32Tensors, SilkWeightQuantization.None);
            int f32Tok1 = f32Runner.ForwardPrefillArgmax(prompt);
            int f32Tok2 = f32Runner.ForwardCachedArgmax(f32Tok1, prompt.Length);
            int f32Tok3 = f32Runner.ForwardCachedArgmax(f32Tok2, prompt.Length + 1);

            using var q4kRunner = new SilkQwenGpuRunner(runtime, config, ggufTensors, "test", SilkWeightQuantization.GgufRawQuantized);
            int q4kTok1 = q4kRunner.ForwardPrefillArgmax(prompt);
            int q4kTok2 = q4kRunner.ForwardCachedArgmax(q4kTok1, prompt.Length);
            int q4kTok3 = q4kRunner.ForwardCachedArgmax(q4kTok2, prompt.Length + 1);

            Assert.That(q4kTok1, Is.EqualTo(f32Tok1), "prefill argmax");
            Assert.That(q4kTok2, Is.EqualTo(f32Tok2), "cached decode argmax (token 1)");
            Assert.That(q4kTok3, Is.EqualTo(f32Tok3), "cached decode argmax (token 2)");
        }
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_SessionConstructor_PreservesSubgroupCapability()
    {
        // Regression for #1843: the GGUF session constructor called `new SilkRuntime(enableQueueProfiling)`
        // positionally, which bound the queue-profiling flag to the `enableSubgroups` parameter. Every GGUF
        // session therefore ran with subgroup kernels force-disabled, so the subgroup GEMV variants silently
        // fell back to the scalar kernels and the decode stayed ~10x slower. The fix forwards the flag by name.
        string ggufPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".ollama", "models", "blobs", "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515");
        if (!File.Exists(ggufPath))
            Assert.Ignore($"Locked GGUF artifact not present at '{ggufPath}'.");

        SilkRuntime probe;
        try { probe = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        bool deviceSupportsSubgroups;
        using (probe) deviceSupportsSubgroups = probe.SupportsSubgroups;
        if (!deviceSupportsSubgroups)
            Assert.Ignore("Device reports no subgroup support; the constructor path cannot be distinguished.");

        var (ggufConfig, _) = GgufQwenModelReader.Load(ggufPath);
        var config = new QwenSilkConfig
        {
            VocabSize = ggufConfig.VocabSize,
            HiddenSize = ggufConfig.HiddenSize,
            IntermediateSize = ggufConfig.IntermediateSize,
            NumAttentionHeads = ggufConfig.NumAttentionHeads,
            NumKeyValueHeads = ggufConfig.NumKeyValueHeads,
            NumHiddenLayers = ggufConfig.NumHiddenLayers,
            MaxPositionEmbeddings = Math.Min(ggufConfig.MaxPositionEmbeddings, 512),
            RmsNormEps = ggufConfig.RmsNormEps,
            RopeTheta = ggufConfig.RopeTheta
        };

        using var session = SilkQwenSession.OpenGgufQ4K(config, ggufPath, enableQueueProfiling: false);
        Assert.That(session.SupportsSubgroups, Is.True,
            "GGUF session must not disable subgroup kernels when queue profiling is off (#1843).");
        Assert.That(session.QueueProfilingEnabled, Is.False,
            "Queue profiling must stay off unless requested.");
    }

    [Test]
    [Category("Gpu")]
    public void Q4K_RealCheckpoint_Smoke_PrefillAndDecode_WhenArtifactPresent()
    {
        string ggufPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".ollama", "models", "blobs", "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515");
        if (!File.Exists(ggufPath))
            Assert.Ignore($"Locked GGUF artifact not present at '{ggufPath}'.");

        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            var (ggufConfig, tensors) = GgufQwenModelReader.LoadRawMapped(ggufPath);
            var config = new QwenSilkConfig
            {
                VocabSize = ggufConfig.VocabSize,
                HiddenSize = ggufConfig.HiddenSize,
                IntermediateSize = ggufConfig.IntermediateSize,
                NumAttentionHeads = ggufConfig.NumAttentionHeads,
                NumKeyValueHeads = ggufConfig.NumKeyValueHeads,
                NumHiddenLayers = ggufConfig.NumHiddenLayers,
                MaxPositionEmbeddings = Math.Min(ggufConfig.MaxPositionEmbeddings, 512),
                RmsNormEps = ggufConfig.RmsNormEps,
                RopeTheta = ggufConfig.RopeTheta
            };

            using var runner = new SilkQwenGpuRunner(runtime, config, tensors, ggufPath, SilkWeightQuantization.GgufRawQuantized);
            int[] prompt = [151643, 151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198];
            int first = runner.ForwardPrefillArgmax(prompt);
            Assert.That(first, Is.GreaterThanOrEqualTo(0).And.LessThan(config.VocabSize));
            int second = runner.ForwardCachedArgmax(first, prompt.Length);
            Assert.That(second, Is.GreaterThanOrEqualTo(0).And.LessThan(config.VocabSize));
        }
    }


    static string GgufToHfName(string ggufName)
    {
        if (ggufName == "token_embd.weight") return "model.embed_tokens.weight";
        if (ggufName == "output_norm.weight") return "model.norm.weight";
        if (ggufName.StartsWith("blk.", StringComparison.Ordinal))
        {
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
        throw new ArgumentException($"Unsupported GGUF tensor name '{ggufName}'.", nameof(ggufName));
    }
    static Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> BuildTinyGgufTensorMap(int hidden, int inter, int heads, int kvHeads, int vocab)
    {
        int qDim = hidden;
        int kvDim = (hidden / heads) * kvHeads;
        var map = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
        AddF32(map, "token_embd.weight", [vocab, hidden], seed: 1);
        AddF32(map, "output_norm.weight", [hidden], seed: 2);
        AddF32(map, "blk.0.attn_norm.weight", [hidden], seed: 3);
        AddQ4K(map, "blk.0.attn_q.weight", [qDim, hidden], seed: 4);
        AddF32(map, "blk.0.attn_q.bias", [qDim], seed: 5);
        AddQ5_0(map, "blk.0.attn_k.weight", [kvDim, hidden], seed: 6);
        AddF32(map, "blk.0.attn_k.bias", [kvDim], seed: 7);
        AddQ8_0Tensor(map, "blk.0.attn_v.weight", [kvDim, hidden], seed: 8);
        AddF32(map, "blk.0.attn_v.bias", [kvDim], seed: 9);
        AddQ6K(map, "blk.0.attn_output.weight", [hidden, qDim], seed: 10);
        AddF32(map, "blk.0.ffn_norm.weight", [hidden], seed: 11);
        AddQ4K(map, "blk.0.ffn_gate.weight", [inter, hidden], seed: 12);
        AddQ4K(map, "blk.0.ffn_up.weight", [inter, hidden], seed: 13);
        AddQ6K(map, "blk.0.ffn_down.weight", [hidden, inter], seed: 14);
        return map;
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
        // shape is [outDim,inDim] for projections.
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 256;
        if (inDim % 256 != 0) throw new ArgumentException("Q4_K test helper requires inDim multiple of 256", nameof(shape));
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

    static void AddQ8_0Tensor(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 32;
        if (inDim % 32 != 0) throw new ArgumentException("Q8_0 test helper requires inDim multiple of 32", nameof(shape));
        var bytes = new byte[outDim * blocksPerRow * 34];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 34;
                float d = 0.01f + ((row + b + seed) % 7) * 0.001f;
                FillQ8_0Block(bytes.AsSpan(off, 34), d, start: (row + b + seed) % 5 - 2);
            }
        }
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.Q8_0, 0), bytes, shape);
    }

    static void AddQ5_0(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 32;
        if (inDim % 32 != 0) throw new ArgumentException("Q5_0 test helper requires inDim multiple of 32", nameof(shape));
        var bytes = new byte[outDim * blocksPerRow * 22];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 22;
                float d = 0.01f + ((row + b + seed) % 7) * 0.001f;
                FillQ5_0Block(bytes.AsSpan(off, 22), d);
            }
        }
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.Q5_0, 0), bytes, shape);
    }

    static void AddQ6K(Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> map, string name, int[] shape, int seed)
    {
        int outDim = shape[0];
        int inDim = shape[1];
        int blocksPerRow = inDim / 256;
        if (inDim % 256 != 0) throw new ArgumentException("Q6_K test helper requires inDim multiple of 256", nameof(shape));
        var bytes = new byte[outDim * blocksPerRow * 210];
        for (int row = 0; row < outDim; row++)
        {
            for (int b = 0; b < blocksPerRow; b++)
            {
                int off = (row * blocksPerRow + b) * 210;
                float d = 0.01f + ((row + b + seed) % 7) * 0.001f;
                FillQ6KBlock(bytes.AsSpan(off, 210), d);
            }
        }
        var dims = shape.Select(d => (ulong)d).ToArray();
        map[name] = (new GgufTensorInfo(name, dims, GgmlType.Q6_K, 0), bytes, shape);
    }

    static int ArgMax(float[] data, int vocab)
    {
        int best = 0;
        float bestV = data[0];
        for (int i = 1; i < vocab; i++)
            if (data[i] > bestV) { bestV = data[i]; best = i; }
        return best;
    }


    [Test]
    [Category("Gpu")]
    public void Q8_0_GemmGemv_MatchesCpuReference_WhenOpenClAvailable()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int inDim = 64; // 2 blocks
            const int outDim = 2;
            byte[] raw = new byte[outDim * (inDim / 32) * 34];
            // row 0
            FillQ8_0Block(raw.AsSpan(0, 34), 0.25f, start: -10);
            FillQ8_0Block(raw.AsSpan(34, 34), 0.5f, start: 5);
            // row 1
            FillQ8_0Block(raw.AsSpan(68, 34), -0.125f, start: 3);
            FillQ8_0Block(raw.AsSpan(102, 34), 0.75f, start: -7);

            var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q8_0, 0);
            float[] dequant = GgufTensorDecoder.Decode(info, raw, "test").Data;
            float[] x = new float[inDim];
            for (int i = 0; i < inDim; i++) x[i] = (i - 32) / 32.0f;

            float[] expected = MatVec(dequant, x, outDim, inDim);
            float[] actual = RunGemv(runtime, SilkLauncher.GemmGemvQ8_0, raw, x, inDim, outDim);
            AssertVecClose(actual, expected, 1e-3f);
        }
    }

    [Test]
    [Category("Gpu")]
    public void Q5_0_GemmGemv_MatchesCpuReference_WhenOpenClAvailable()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int inDim = 64; // 2 blocks
            const int outDim = 2;
            byte[] raw = new byte[outDim * (inDim / 32) * 22];
            FillQ5_0Block(raw.AsSpan(0, 22), 0.5f);
            FillQ5_0Block(raw.AsSpan(22, 22), -0.25f);
            FillQ5_0Block(raw.AsSpan(44, 22), 0.125f);
            FillQ5_0Block(raw.AsSpan(66, 22), 0.75f);

            var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q5_0, 0);
            float[] dequant = GgufTensorDecoder.Decode(info, raw, "test").Data;
            float[] x = new float[inDim];
            for (int i = 0; i < inDim; i++) x[i] = (i - 32) / 32.0f;

            float[] expected = MatVec(dequant, x, outDim, inDim);
            float[] actual = RunGemv(runtime, SilkLauncher.GemmGemvQ5_0, raw, x, inDim, outDim);
            AssertVecClose(actual, expected, 1e-2f);
        }
    }

    [Test]
    [Category("Gpu")]
    public void Q6_K_GemmGemv_MatchesCpuReference_WhenOpenClAvailable()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int inDim = 256; // 1 super-block
            const int outDim = 2;
            byte[] raw = new byte[outDim * 210];
            FillQ6KBlock(raw.AsSpan(0, 210), 0.5f);
            FillQ6KBlock(raw.AsSpan(210, 210), -0.25f);

            var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q6_K, 0);
            float[] dequant = GgufTensorDecoder.Decode(info, raw, "test").Data;
            float[] x = new float[inDim];
            for (int i = 0; i < inDim; i++) x[i] = (i - 128) / 128.0f;

            float[] expected = MatVec(dequant, x, outDim, inDim);
            float[] actual = RunGemv(runtime, SilkLauncher.GemmGemvQ6K, raw, x, inDim, outDim);
            AssertVecClose(actual, expected, 1e-2f);
        }
    }

    static float[] MatVec(float[] matrix, float[] x, int outDim, int inDim)
    {
        var y = new float[outDim];
        for (int o = 0; o < outDim; o++)
            for (int i = 0; i < inDim; i++)
                y[o] += x[i] * matrix[o * inDim + i];
        return y;
    }

    static float[] RunGemv(SilkRuntime runtime, Action<SilkRuntime, nint, nint, nint, int, int> gemv, byte[] raw, float[] x, int inDim, int outDim)
    {
        nint xBuf = runtime.Allocate(inDim);
        nint wBuf = runtime.AllocateBytes((ulong)raw.Length);
        nint outBuf = runtime.Allocate(outDim);
        try
        {
            runtime.Upload(xBuf, x);
            runtime.Upload(wBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(raw.AsSpan()));
            gemv(runtime, xBuf, wBuf, outBuf, inDim, outDim);
            return runtime.Download(outBuf, outDim);
        }
        finally
        {
            runtime.Release(xBuf);
            runtime.Release(wBuf);
            runtime.Release(outBuf);
        }
    }

    static void AssertVecClose(float[] actual, float[] expected, float tol)
    {
        for (int i = 0; i < expected.Length; i++)
            Assert.That(actual[i], Is.EqualTo(expected[i]).Within(tol), $"index {i}");
    }

    static void FillQ8_0Block(Span<byte> block, float d, int start)
    {
        BitConverter.GetBytes((Half)d).CopyTo(block);
        for (int i = 0; i < 32; i++)
            block[2 + i] = unchecked((byte)(sbyte)(start + i));
    }

    static void FillQ5_0Block(Span<byte> block, float d)
    {
        BitConverter.GetBytes((Half)d).CopyTo(block);
        // qh: set some high bits to exercise sign/extra-bit path
        uint qh = 0b1010_1010_1010_1010_0101_0101_0101_0101u;
        BitConverter.GetBytes(qh).CopyTo(block.Slice(2));
        // 16 bytes, two nibbles each => 32 values. low nibble is j, high is j+16
        for (int j = 0; j < 16; j++)
            block[6 + j] = (byte)((j & 0xF) | (((j + 1) & 0xF) << 4));
    }

    static void FillQ6KBlock(Span<byte> block, float d)
    {
        block.Clear();
        // ql: 128 bytes, qh: 64 bytes, scales: 16 bytes, d: fp16
        for (int i = 0; i < 128; i++) block[i] = (byte)(i & 0xFF);
        for (int i = 0; i < 64; i++) block[128 + i] = (byte)((i * 3) & 0xFF);
        for (int i = 0; i < 16; i++) block[192 + i] = unchecked((byte)(sbyte)(i - 8)); // signed scales
        BitConverter.GetBytes((Half)d).CopyTo(block.Slice(208));
    }

    [Test]
    [Category("Gpu")]
    public void Q5_0_RmsNormGemv_MatchesCpuReference_WhenOpenClAvailable()
    {
        SilkRuntime? runtime;
        try { runtime = new SilkRuntime(enableQueueProfiling: false); }
        catch (Exception ex) { Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}"); return; }

        using (runtime)
        {
            const int inDim = 64;
            const int outDim = 2;
            byte[] raw = new byte[outDim * (inDim / 32) * 22];
            FillQ5_0Block(raw.AsSpan(0, 22), 0.5f);
            FillQ5_0Block(raw.AsSpan(22, 22), -0.25f);
            FillQ5_0Block(raw.AsSpan(44, 22), 0.125f);
            FillQ5_0Block(raw.AsSpan(66, 22), 0.75f);
            var info = new GgufTensorInfo("w", [(ulong)inDim, (ulong)outDim], GgmlType.Q5_0, 0);
            float[] dequant = GgufTensorDecoder.Decode(info, raw, "test").Data;

            float[] x = new float[inDim];
            float[] gamma = new float[inDim];
            for (int i = 0; i < inDim; i++) { x[i] = (i - 32) / 32.0f; gamma[i] = 1.0f + i * 0.001f; }

            // CPU reference: rmsnorm then matvec
            float ssq = 0; for (int i = 0; i < inDim; i++) ssq += x[i] * x[i];
            float scale = 1.0f / MathF.Sqrt(ssq / inDim + 1e-6f);
            float[] normed = new float[inDim];
            for (int i = 0; i < inDim; i++) normed[i] = x[i] * scale * gamma[i];
            float[] expected = MatVec(dequant, normed, outDim, inDim);

            nint xBuf = runtime.Allocate(inDim);
            nint gBuf = runtime.Allocate(inDim);
            nint wBuf = runtime.AllocateBytes((ulong)raw.Length);
            nint outBuf = runtime.Allocate(outDim);
            try
            {
                runtime.Upload(xBuf, x);
                runtime.Upload(gBuf, gamma);
                runtime.Upload(wBuf, System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(raw.AsSpan()));
                SilkLauncher.RmsNormGemvQ5_0(runtime, xBuf, gBuf, [new SilkLauncher.GemvSlot(wBuf, 0, outBuf, outDim)], hasBias: false, aRows: 1, aCols: inDim, eps: 1e-6f);
                float[] actual = runtime.Download(outBuf, outDim);
                AssertVecClose(actual, expected, 1e-2f);
            }
            finally { runtime.Release(xBuf); runtime.Release(gBuf); runtime.Release(wBuf); runtime.Release(outBuf); }
        }
    }
}

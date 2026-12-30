
using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufQwenModelReaderTests
{
    [Test]
    public void MapTensorName_Qwen2Tensors_MapsToHfLlamaLoaderNames()
    {
        Assert.That(GgufQwenModelReader.MapTensorName("token_embd.weight", "m.gguf"), Is.EqualTo("model.embed_tokens.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("output_norm.weight", "m.gguf"), Is.EqualTo("model.norm.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("output.weight", "m.gguf"), Is.EqualTo("lm_head.weight"));

        Assert.That(GgufQwenModelReader.MapTensorName("blk.0.attn_norm.weight", "m.gguf"), Is.EqualTo("model.layers.0.input_layernorm.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.23.ffn_norm.weight", "m.gguf"), Is.EqualTo("model.layers.23.post_attention_layernorm.weight"));

        Assert.That(GgufQwenModelReader.MapTensorName("blk.3.attn_q.weight", "m.gguf"), Is.EqualTo("model.layers.3.self_attn.q_proj.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.3.attn_k.weight", "m.gguf"), Is.EqualTo("model.layers.3.self_attn.k_proj.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.3.attn_v.weight", "m.gguf"), Is.EqualTo("model.layers.3.self_attn.v_proj.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.3.attn_output.weight", "m.gguf"), Is.EqualTo("model.layers.3.self_attn.o_proj.weight"));

        Assert.That(GgufQwenModelReader.MapTensorName("blk.1.attn_q.bias", "m.gguf"), Is.EqualTo("model.layers.1.self_attn.q_proj.bias"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.1.attn_k.bias", "m.gguf"), Is.EqualTo("model.layers.1.self_attn.k_proj.bias"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.1.attn_v.bias", "m.gguf"), Is.EqualTo("model.layers.1.self_attn.v_proj.bias"));

        Assert.That(GgufQwenModelReader.MapTensorName("blk.5.ffn_gate.weight", "m.gguf"), Is.EqualTo("model.layers.5.mlp.gate_proj.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.5.ffn_up.weight", "m.gguf"), Is.EqualTo("model.layers.5.mlp.up_proj.weight"));
        Assert.That(GgufQwenModelReader.MapTensorName("blk.5.ffn_down.weight", "m.gguf"), Is.EqualTo("model.layers.5.mlp.down_proj.weight"));
    }

    [Test]
    public void MapTensorName_UnknownTensor_ThrowsWithName()
    {
        var ex = Assert.Throws<NotSupportedException>(() => GgufQwenModelReader.MapTensorName("blk.0.attn_rot_embd.weight", "m.gguf"));

        Assert.That(ex!.Message, Does.Contain("blk.0.attn_rot_embd.weight"));
        Assert.That(ex.Message, Does.Contain("m.gguf"));
    }

    [Test]
    public void BuildConfig_Qwen2Metadata_MapsExpectedFields()
    {
        var metadata = new Dictionary<string, object?>
        {
            ["general.architecture"] = "qwen2",
            ["qwen2.embedding_length"] = 896u,
            ["qwen2.block_count"] = 24u,
            ["qwen2.attention.head_count"] = 14u,
            ["qwen2.attention.head_count_kv"] = 2u,
            ["qwen2.feed_forward_length"] = 4864u,
            ["qwen2.context_length"] = 32768u,
            ["qwen2.attention.layer_norm_rms_epsilon"] = 1e-6f,
            ["qwen2.rope.freq_base"] = 1000000f,
            ["tokenizer.ggml.bos_token_id"] = 151643u,
            ["tokenizer.ggml.eos_token_id"] = 151645u,
            ["tokenizer.ggml.padding_token_id"] = 151643u,
        };
        var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
        {
            ["model.embed_tokens.weight"] = (new float[8], [151936, 896]),
            ["model.layers.0.self_attn.q_proj.bias"] = (new float[4], [4]),
        };
        var container = new GgufContainer(3, metadata, Array.Empty<GgufTensorInfo>(), 0, 32);

        var config = GgufQwenModelReader.BuildConfig(container, tensors, "qwen.gguf");

        Assert.That(config.HiddenSize, Is.EqualTo(896));
        Assert.That(config.NumHiddenLayers, Is.EqualTo(24));
        Assert.That(config.NumAttentionHeads, Is.EqualTo(14));
        Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
        Assert.That(config.IntermediateSize, Is.EqualTo(4864));
        Assert.That(config.VocabSize, Is.EqualTo(151936));
        Assert.That(config.MaxPositionEmbeddings, Is.EqualTo(32768));
        Assert.That(config.RmsNormEps, Is.EqualTo(1e-6f).Within(1e-9f));
        Assert.That(config.RopeTheta, Is.EqualTo(1000000f).Within(1f));
        Assert.That(config.TieWordEmbeddings, Is.True);
        Assert.That(config.AttentionBias, Is.True);
        Assert.That(config.BosTokenId, Is.EqualTo(151643));
        Assert.That(config.EosTokenId, Is.EqualTo(151645));
        Assert.That(config.PadTokenId, Is.EqualTo(151643));
    }

    [Test]
    public void ReadAndMapTensors_SyntheticGguf_MapsNamesDecodesAndShapes()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"nivara-gguf-map-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "tiny.gguf");
            WriteTinyQwen2Gguf(path);

            using var stream = File.OpenRead(path);
            using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
            var container = GgufReader.ReadContainer(reader, path);

            var tensors = GgufQwenModelReader.ReadAndMapTensors(reader, container, path);

            Assert.That(tensors.ContainsKey("model.embed_tokens.weight"), Is.True);
            Assert.That(tensors["model.embed_tokens.weight"].Shape, Is.EqualTo(new[] { 2, 4 })); // ne=[4,2] => logical [2,4]
            Assert.That(tensors["model.layers.0.input_layernorm.weight"].Shape, Is.EqualTo(new[] { 4 }));
            Assert.That(tensors["model.layers.0.self_attn.q_proj.weight"].Shape, Is.EqualTo(new[] { 4, 4 }));
            Assert.That(tensors["model.norm.weight"].Shape, Is.EqualTo(new[] { 4 }));
            Assert.That(tensors["model.layers.0.input_layernorm.weight"].Data, Is.EqualTo(new[] { 1f, 2f, 3f, 4f }));
        }
        finally
        {
            try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    static void WriteTinyQwen2Gguf(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(3u);
        writer.Write((ulong)4); // tensorCount
        writer.Write((ulong)9); // kvCount

        void WString(string s) { var b = System.Text.Encoding.UTF8.GetBytes(s); writer.Write((ulong)b.Length); writer.Write(b); }
        void WkvString(string k, string v) { WString(k); writer.Write((uint)GgufValueType.String); WString(v); }
        void WkvU32(string k, uint v) { WString(k); writer.Write((uint)GgufValueType.Uint32); writer.Write(v); }
        void WkvF32(string k, float v) { WString(k); writer.Write((uint)GgufValueType.Float32); writer.Write(v); }

        WkvString("general.architecture", "qwen2");
        WkvU32("qwen2.embedding_length", 4);
        WkvU32("qwen2.block_count", 1);
        WkvU32("qwen2.attention.head_count", 2);
        WkvU32("qwen2.attention.head_count_kv", 2);
        WkvU32("qwen2.feed_forward_length", 8);
        WkvU32("qwen2.context_length", 16);
        WkvF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        WkvF32("qwen2.rope.freq_base", 10000f);

        void WTensorInfo(string name, ulong[] dims, GgmlType type, ulong offset)
        {
            WString(name);
            writer.Write((uint)dims.Length);
            foreach (var d in dims) writer.Write(d);
            writer.Write((uint)type);
            writer.Write(offset);
        }

        var t0 = BytesF32(1, 2, 3, 4, 5, 6, 7, 8);
        var t1 = BytesF32(1, 2, 3, 4);
        var t2 = BytesF32(Enumerable.Range(1, 16).Select(i => (float)i).ToArray());
        var t3 = BytesF32(9, 8, 7, 6);

        ulong o0 = 0;
        ulong o1 = o0 + (ulong)t0.Length;
        ulong o2 = o1 + (ulong)t1.Length;
        ulong o3 = o2 + (ulong)t2.Length;

        WTensorInfo("token_embd.weight", [4ul, 2ul], GgmlType.F32, o0);
        WTensorInfo("blk.0.attn_norm.weight", [4ul], GgmlType.F32, o1);
        WTensorInfo("blk.0.attn_q.weight", [4ul, 4ul], GgmlType.F32, o2);
        WTensorInfo("output_norm.weight", [4ul], GgmlType.F32, o3);

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, 32);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        writer.Write(t0);
        writer.Write(t1);
        writer.Write(t2);
        writer.Write(t3);
    }

    static byte[] BytesF32(params float[] values)
    {
        var bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++) BitConverter.GetBytes(values[i]).CopyTo(bytes, i * 4);
        return bytes;
    }

    [Test]
    public void Load_TinyQwen2Gguf_ConstructsCpuModelAndRunsForward()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"nivara-gguf-smoke-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        try
        {
            var path = Path.Combine(dir, "tiny-qwen.gguf");
            WriteTinyQwen2ModelGguf(path);

            var (config, tensors) = GgufQwenModelReader.Load(path);

            Assert.That(config.HiddenSize, Is.EqualTo(8));
            Assert.That(config.NumHiddenLayers, Is.EqualTo(1));
            Assert.That(config.NumAttentionHeads, Is.EqualTo(2));
            Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
            Assert.That(config.IntermediateSize, Is.EqualTo(16));
            Assert.That(config.VocabSize, Is.EqualTo(16));
            Assert.That(config.TieWordEmbeddings, Is.True);
            Assert.That(config.AttentionBias, Is.True);
            Assert.That(tensors.ContainsKey("model.layers.0.self_attn.q_proj.weight"), Is.True);

            var llamaConfig = new Nivara.Samples.LlamaConfig
            {
                HiddenSize = config.HiddenSize,
                NumHiddenLayers = config.NumHiddenLayers,
                NumAttentionHeads = config.NumAttentionHeads,
                NumKeyValueHeads = config.NumKeyValueHeads,
                IntermediateSize = config.IntermediateSize,
                VocabSize = config.VocabSize,
                MaxPositionEmbeddings = config.MaxPositionEmbeddings,
                RmsNormEps = config.RmsNormEps,
                RopeTheta = config.RopeTheta,
                TieWordEmbeddings = config.TieWordEmbeddings,
                AttentionBias = config.AttentionBias,
                BosTokenId = config.BosTokenId,
                EosTokenId = config.EosTokenId,
                PadTokenId = config.PadTokenId,
            };

            var model = Nivara.Samples.LlamaLoader.Load<float, float>(llamaConfig, tensors, requiresGrad: false);
            var logits = model.Forward([1, 2, 3]);
            Assert.That(logits.Shape[0], Is.EqualTo(3));
            Assert.That(logits.Shape[1], Is.EqualTo(llamaConfig.VocabSize));
        }
        finally
        {
            try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
        }
    }

    [Test]
    public void Load_RealLockedQwen25Gguf_WhenPresent_LoadsMetadataAndMappedTensors()
    {
        var path = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            ".ollama", "models", "blobs",
            "sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515");
        if (!File.Exists(path))
            Assert.Ignore($"Locked GGUF artifact not present at '{path}'.");

        var (config, tensors) = GgufQwenModelReader.Load(path);

        Assert.That(config.HiddenSize, Is.EqualTo(896));
        Assert.That(config.NumHiddenLayers, Is.EqualTo(24));
        Assert.That(config.NumAttentionHeads, Is.EqualTo(14));
        Assert.That(config.NumKeyValueHeads, Is.EqualTo(2));
        Assert.That(config.IntermediateSize, Is.EqualTo(4864));
        Assert.That(config.VocabSize, Is.EqualTo(151936));
        Assert.That(config.AttentionBias, Is.True);
        Assert.That(config.TieWordEmbeddings, Is.True);
        Assert.That(tensors.Count, Is.EqualTo(290));
        Assert.That(tensors.ContainsKey("model.embed_tokens.weight"), Is.True);
        Assert.That(tensors.ContainsKey("model.norm.weight"), Is.True);
        Assert.That(tensors.ContainsKey("model.layers.0.self_attn.q_proj.bias"), Is.True);
    }

    static void WriteTinyQwen2ModelGguf(string path)
    {
        // Tiny qwen2 model: hidden=8, heads=2, kv=2, layers=1, intermediate=16, vocab=16, ctx=32
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(3u);
        // tensors: embed + norm + 9 layer tensors (q,k,v,o,gate,up,down,attn_norm,ffn_norm) + 3 biases = 14
        writer.Write((ulong)14);
        writer.Write((ulong)9); // kv

        void WString(string s) { var b = System.Text.Encoding.UTF8.GetBytes(s); writer.Write((ulong)b.Length); writer.Write(b); }
        void WkvString(string k, string v) { WString(k); writer.Write((uint)GgufValueType.String); WString(v); }
        void WkvU32(string k, uint v) { WString(k); writer.Write((uint)GgufValueType.Uint32); writer.Write(v); }
        void WkvF32(string k, float v) { WString(k); writer.Write((uint)GgufValueType.Float32); writer.Write(v); }

        WkvString("general.architecture", "qwen2");
        WkvU32("qwen2.embedding_length", 8);
        WkvU32("qwen2.block_count", 1);
        WkvU32("qwen2.attention.head_count", 2);
        WkvU32("qwen2.attention.head_count_kv", 2);
        WkvU32("qwen2.feed_forward_length", 16);
        WkvU32("qwen2.context_length", 32);
        WkvF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        WkvF32("qwen2.rope.freq_base", 10000f);

        var tensors = new List<(string Name, ulong[] Dims, float[] Values)>();
        void Add(string name, ulong[] dims, int count)
        {
            var v = new float[count];
            for (int i = 0; i < count; i++) v[i] = (i % 7 - 3) * 0.01f;
            tensors.Add((name, dims, v));
        }

        Add("token_embd.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.attn_norm.weight", [8ul], 8);
        Add("blk.0.attn_q.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_k.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_v.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_output.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_q.bias", [8ul], 8);
        Add("blk.0.attn_k.bias", [8ul], 8);
        Add("blk.0.attn_v.bias", [8ul], 8);
        Add("blk.0.ffn_norm.weight", [8ul], 8);
        Add("blk.0.ffn_gate.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.ffn_up.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.ffn_down.weight", [16ul, 8ul], 8 * 16);
        Add("output_norm.weight", [8ul], 8);

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WString(t.Name);
            writer.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) writer.Write(d);
            writer.Write((uint)GgmlType.F32);
            writer.Write(offset);
            offset += (ulong)(t.Values.Length * 4);
        }

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, 32);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        foreach (var t in tensors)
            foreach (var v in t.Values)
                writer.Write(v);
    }

    [Test]
    public void Load_F16Gguf_DecodesAndMapsSupportedNonQ4KType()
    {
        string path = Path.Combine(Path.GetTempPath(), $"nivara-qwen2-f16-{Guid.NewGuid():N}.gguf");
        try
        {
            WriteTinyQwen2F16Gguf(path);
            var (config, tensors) = GgufQwenModelReader.Load(path);

            Assert.That(config.HiddenSize, Is.EqualTo(8));
            Assert.That(config.NumHiddenLayers, Is.EqualTo(1));
            Assert.That(tensors.ContainsKey("model.embed_tokens.weight"), Is.True);
            Assert.That(tensors["model.layers.0.self_attn.q_proj.weight"].Shape, Is.EqualTo(new[] { 8, 8 }));
            Assert.That(tensors["model.layers.0.mlp.gate_proj.weight"].Data.Length, Is.EqualTo(16 * 8));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    static void WriteTinyQwen2F16Gguf(string path)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(3u);

        const int tensorCount = 14;
        const int kvCount = 9;
        writer.Write((ulong)tensorCount);
        writer.Write((ulong)kvCount);

        void WString(string s) { var b = System.Text.Encoding.UTF8.GetBytes(s); writer.Write((ulong)b.Length); writer.Write(b); }
        void KVString(string k, string v) { WString(k); writer.Write((uint)GgufValueType.String); WString(v); }
        void KVU32(string k, uint v) { WString(k); writer.Write((uint)GgufValueType.Uint32); writer.Write(v); }
        void KVF32(string k, float v) { WString(k); writer.Write((uint)GgufValueType.Float32); writer.Write(v); }

        KVString("general.architecture", "qwen2");
        KVU32("qwen2.block_count", 1);
        KVU32("qwen2.embedding_length", 8);
        KVU32("qwen2.attention.head_count", 2);
        KVU32("qwen2.attention.head_count_kv", 2);
        KVU32("qwen2.feed_forward_length", 16);
        KVU32("qwen2.context_length", 16);
        KVF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
        KVF32("qwen2.rope.freq_base", 10000f);

        var tensors = new List<(string Name, ulong[] Dims, int Count)>();
        void Add(string name, ulong[] dims, int n) => tensors.Add((name, dims, n));

        Add("token_embd.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.attn_norm.weight", [8ul], 8);
        Add("blk.0.attn_q.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_k.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_v.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_output.weight", [8ul, 8ul], 8 * 8);
        Add("blk.0.attn_q.bias", [8ul], 8);
        Add("blk.0.attn_k.bias", [8ul], 8);
        Add("blk.0.attn_v.bias", [8ul], 8);
        Add("blk.0.ffn_norm.weight", [8ul], 8);
        Add("blk.0.ffn_gate.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.ffn_up.weight", [8ul, 16ul], 16 * 8);
        Add("blk.0.ffn_down.weight", [16ul, 8ul], 8 * 16);
        Add("output_norm.weight", [8ul], 8);

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WString(t.Name);
            writer.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) writer.Write(d);
            writer.Write((uint)GgmlType.F16);
            writer.Write(offset);
            offset += (ulong)(t.Count * 2);
        }

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, 32);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        foreach (var t in tensors)
        {
            for (int i = 0; i < t.Count; i++)
                writer.Write(BitConverter.GetBytes((Half)0.01f));
        }
    }
}

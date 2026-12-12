using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class SilkQwenGgufQ4KPlumbingTests
{
    [Test]
    public void SilkWeightQuantization_Q4K_IsExplicitValue()
    {
        Assert.That((int)SilkWeightQuantization.Q4K, Is.EqualTo(3));
        Assert.That(SilkWeightQuantization.Q4K.ToString(), Is.EqualTo("Q4K"));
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
    public void SilkQwenSession_GgufConstructor_RejectsNonQ4KQuantization()
    {
        var config = new QwenSilkConfig { VocabSize = 16, HiddenSize = 8, IntermediateSize = 16, NumAttentionHeads = 2, NumKeyValueHeads = 2, NumHiddenLayers = 1, MaxPositionEmbeddings = 8, RmsNormEps = 1e-6f, RopeTheta = 10000f };
        var ex = Assert.Throws<NotSupportedException>(() => new SilkQwenSession(config, "missing.gguf", SilkWeightQuantization.Int8Block32));
        Assert.That(ex!.Message, Does.Contain("Q4K"));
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
}

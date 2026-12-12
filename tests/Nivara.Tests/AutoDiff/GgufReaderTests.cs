using Nivara.AI;
using NUnit.Framework;
using System.Text;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufReaderTests
{
    [Test]
    public void ReadContainer_V3_ParsesMetadataTensorDirectoryAndDataStart()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "model.gguf");
            WriteGguf(path, version: 3, alignment: 32,
                metadata: new (string Key, object Value)[]
                {
                    ("general.architecture", "qwen2"),
                    ("general.alignment", 32u),
                    ("qwen2.block_count", 24u),
                    ("qwen2.attention.head_count", 14u),
                    ("qwen2.rope.freq_base", 1000000f),
                    ("tokenizer.ggml.add_bos_token", false),
                },
                tensors:
                [
                    TensorSpec("token_embd.weight", [4ul, 2ul], GgmlType.F32, BytesForFloats(8)),
                    TensorSpec("blk.0.attn_norm.weight", [4ul], GgmlType.F32, BytesForFloats(4)),
                ]);

            using var stream = File.OpenRead(path);
            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: false);
            var container = GgufReader.ReadContainer(reader, path);

            Assert.That(container.Version, Is.EqualTo(3u));
            Assert.That(container.Alignment, Is.EqualTo(32ul));
            Assert.That(container.Metadata["general.architecture"], Is.EqualTo("qwen2"));
            Assert.That(container.Metadata["qwen2.block_count"], Is.EqualTo(24u));
            Assert.That(container.Metadata["qwen2.attention.head_count"], Is.EqualTo(14u));
            Assert.That((float)container.Metadata["qwen2.rope.freq_base"]!, Is.EqualTo(1000000f));
            Assert.That(container.Metadata["tokenizer.ggml.add_bos_token"], Is.EqualTo(false));

            Assert.That(container.TensorInfos.Count, Is.EqualTo(2));
            Assert.That(container.TensorInfos[0].Name, Is.EqualTo("token_embd.weight"));
            Assert.That(container.TensorInfos[0].Dims, Is.EqualTo(new ulong[] { 4, 2 }));
            Assert.That(container.TensorInfos[0].Type, Is.EqualTo(GgmlType.F32));
            Assert.That(container.TensorInfos[1].Name, Is.EqualTo("blk.0.attn_norm.weight"));
            Assert.That(container.TensorInfos[1].Dims, Is.EqualTo(new ulong[] { 4 }));
            Assert.That(container.TensorInfos[1].Type, Is.EqualTo(GgmlType.F32));

            // data start is aligned and within file
            Assert.That(container.DataStart % 32ul, Is.EqualTo(0ul));
            Assert.That(container.DataStart, Is.LessThanOrEqualTo((ulong)stream.Length));

            var bytes0 = GgufReader.ReadTensorBytes(reader, container.TensorInfos[0], container.DataStart, path, 8 * sizeof(float));
            var bytes1 = GgufReader.ReadTensorBytes(reader, container.TensorInfos[1], container.DataStart, path, 4 * sizeof(float));
            Assert.That(bytes0.Length, Is.EqualTo(32));
            Assert.That(bytes1.Length, Is.EqualTo(16));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void ReadContainer_BadMagic_ThrowsWithContext()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "bad.gguf");
            File.WriteAllBytes(path, [0x00, 0x00, 0x00, 0x00, 3, 0, 0, 0]);
            using var stream = File.OpenRead(path);
            using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: false);
            var ex = Assert.Throws<InvalidOperationException>(() => GgufReader.ReadContainer(reader, path));
            Assert.That(ex!.Message, Does.Contain("Not a GGUF file"));
            Assert.That(ex.Message, Does.Contain(path));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void ReadContainer_UnsupportedVersion_ThrowsWithContext()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "v1.gguf");
            using (var stream = File.Create(path))
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(0x46554747u);
                writer.Write(1u); // v1 unsupported
                writer.Write((ulong)0);
                writer.Write((ulong)0);
            }
            using var read = File.OpenRead(path);
            using var reader = new BinaryReader(read, Encoding.UTF8, leaveOpen: false);
            var ex = Assert.Throws<NotSupportedException>(() => GgufReader.ReadContainer(reader, path));
            Assert.That(ex!.Message, Does.Contain("Unsupported GGUF version 1"));
            Assert.That(ex.Message, Does.Contain("v2/v3"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void ReadContainer_TruncatedBeforeData_ThrowsWithContext()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "trunc.gguf");
            // header + 1 metadata + 0 tensors, but file truncated before aligned data start
            using (var stream = File.Create(path))
            using (var writer = new BinaryWriter(stream))
            {
                writer.Write(0x46554747u);
                writer.Write(3u);
                writer.Write((ulong)0); // tensorCount
                writer.Write((ulong)1); // kvCount
                WriteString(writer, "general.alignment");
                writer.Write((uint)GgufValueType.Uint32);
                writer.Write(32u);
                // no padding/data - truncated
            }
            using var read = File.OpenRead(path);
            using var reader = new BinaryReader(read, Encoding.UTF8, leaveOpen: false);
            var ex = Assert.Throws<InvalidOperationException>(() => GgufReader.ReadContainer(reader, path));
            Assert.That(ex!.Message, Does.Contain("truncated before tensor data"));
        }
        finally { TryDelete(dir); }
    }

    static (string Name, ulong[] Dims, GgmlType Type, byte[] Bytes) TensorSpec(string name, ulong[] dims, GgmlType type, byte[] bytes)
        => (name, dims, type, bytes);

    static byte[] BytesForFloats(int count)
    {
        var bytes = new byte[count * sizeof(float)];
        for (int i = 0; i < count; i++)
            BitConverter.GetBytes((float)(i + 1)).CopyTo(bytes, i * sizeof(float));
        return bytes;
    }

    static void WriteGguf(string path, uint version, uint alignment, (string Key, object Value)[] metadata, (string Name, ulong[] Dims, GgmlType Type, byte[] Bytes)[] tensors)
    {
        using var stream = File.Create(path);
        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: false);
        writer.Write(0x46554747u);
        writer.Write(version);
        writer.Write((ulong)tensors.Length);
        writer.Write((ulong)metadata.Length);

        foreach (var (key, value) in metadata)
        {
            WriteString(writer, key);
            WriteValue(writer, value);
        }

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WriteString(writer, t.Name);
            writer.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) writer.Write(d);
            writer.Write((uint)t.Type);
            writer.Write(offset);
            offset += (ulong)t.Bytes.Length;
        }

        var dataStart = GgufReader.AlignUp((ulong)stream.Position, alignment);
        while ((ulong)stream.Position < dataStart) writer.Write((byte)0);
        foreach (var t in tensors)
            writer.Write(t.Bytes);
    }

    static void WriteValue(BinaryWriter writer, object value)
    {
        switch (value)
        {
            case string s:
                writer.Write((uint)GgufValueType.String);
                WriteString(writer, s);
                break;
            case uint u:
                writer.Write((uint)GgufValueType.Uint32);
                writer.Write(u);
                break;
            case float f:
                writer.Write((uint)GgufValueType.Float32);
                writer.Write(f);
                break;
            case bool b:
                writer.Write((uint)GgufValueType.Bool);
                writer.Write((byte)(b ? 1 : 0));
                break;
            default:
                throw new NotSupportedException(value.GetType().Name);
        }
    }

    static void WriteString(BinaryWriter writer, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"nivara-gguf-reader-{Guid.NewGuid():N}");
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }
}

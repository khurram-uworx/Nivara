using Nivara.AI;
using Nivara.IO;
using NUnit.Framework;
using System.Buffers.Binary;
using System.Text;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufLoraAdapterIOTests
{
    [Test]
    public void SaveLoad_RoundTrip_PreservesSlotsAndMetadata()
    {
        var dir = MakeTempDir();
        try
        {
            var artifact = MakeArtifact();
            var path = Path.Combine(dir, "adapter.gguf");

            GgufLoraAdapterIO.Save(artifact, path, architecture: "qwen2");

            Assert.That(File.Exists(path), Is.True);

            var loaded = GgufLoraAdapterIO.Load(path);

            Assert.That(loaded.Manifest.BaseModelId, Is.EqualTo("Qwen/Qwen2.5-0.5B"));
            Assert.That(loaded.Manifest.Rank, Is.EqualTo(2));
            Assert.That(loaded.Manifest.Alpha, Is.EqualTo(4f));
            Assert.That(loaded.Manifest.Targets, Is.EqualTo(new[] { "q", "v" }));
            Assert.That(loaded.Manifest.Metadata, Is.Not.Null);
            var arch = loaded.Manifest.Metadata!["gguf.architecture"];
            var archText = arch is System.Text.Json.JsonElement e ? e.GetString() : arch?.ToString();
            Assert.That(archText, Is.EqualTo("qwen2"));
            Assert.That(loaded.Slots.Count, Is.EqualTo(2));

            var q = loaded.Slots[0];
            Assert.That(q.Layer, Is.EqualTo(0));
            Assert.That(q.Target, Is.EqualTo("q"));
            Assert.That(q.InFeatures, Is.EqualTo(4));
            Assert.That(q.OutFeatures, Is.EqualTo(3));
            Assert.That(q.A, Is.EqualTo(new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }));
            Assert.That(q.B, Is.EqualTo(new float[] { 1, 3, 5, 2, 4, 6 }));

            var v = loaded.Slots[1];
            Assert.That(v.Layer, Is.EqualTo(0));
            Assert.That(v.Target, Is.EqualTo("v"));
            Assert.That(v.InFeatures, Is.EqualTo(4));
            Assert.That(v.OutFeatures, Is.EqualTo(3));
            Assert.That(v.A, Is.EqualTo(new float[] { 10, 50, 20, 60, 30, 70, 40, 80 }));
            Assert.That(v.B, Is.EqualTo(new float[] { 7, 9, 11, 8, 10, 12 }));

            LoraAdapterIO.Validate(loaded);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void SaveLoad_Float16_RoundTrip_PreservesShapeAndApproximateValues()
    {
        var dir = MakeTempDir();
        try
        {
            var artifact = MakeArtifact();
            var path = Path.Combine(dir, "adapter-f16.gguf");

            GgufLoraAdapterIO.Save(artifact, path, GgufLoraWeightDType.Float16, architecture: "llama");
            var loaded = GgufLoraAdapterIO.Load(path);

            Assert.That(loaded.Slots.Count, Is.EqualTo(2));
            Assert.That(loaded.Slots[0].A, Has.Length.EqualTo(8));
            Assert.That(loaded.Slots[0].A[0], Is.EqualTo(1f).Within(0.01f));
            Assert.That(loaded.Slots[0].A[1], Is.EqualTo(5f).Within(0.01f));
            Assert.That(loaded.Slots[0].B[2], Is.EqualTo(5f).Within(0.01f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void LoadAuto_GgufFile_LoadsAdapter()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "adapter.gguf");
            GgufLoraAdapterIO.Save(MakeArtifact(), path);

            var loaded = LoraAdapterIO.LoadAuto(path);

            Assert.That(loaded.Manifest.Targets, Is.EqualTo(new[] { "q", "v" }));
            Assert.That(loaded.Slots.Count, Is.EqualTo(2));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_TransposePreservesLoRADelta_NumericEquivalence()
    {
        const int inF = 3;
        const int outF = 2;
        const int rank = 2;
        const float alpha = 4f;
        float scale = alpha / rank;

        // GGUF logical A [rank,in], B [out,rank] (same as PEFT)
        float[] ggufA = [1, 2, 3, 4, 5, 6]; // [r,in]
        float[] ggufB = [1, 2, 3, 4];       // [out,r]

        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "delta.gguf");
            WriteMinimalGguf(
                path,
                architecture: "llama",
                alpha: alpha,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", ggufA, new ulong[] { (ulong)inF, (ulong)rank }, GgmlTypeF32),
                    ("blk.0.attn_q.weight.lora_b", ggufB, new ulong[] { (ulong)rank, (ulong)outF }, GgmlTypeF32),
                ]);

            var artifact = GgufLoraAdapterIO.Load(path);
            var slot = artifact.Slots.Single();

            float[] x = [0.5f, -1.0f, 2.0f];
            float[] reference = RowVecMatMul(x, MatMulAT_B(ggufA, ggufB, rank, inF, outF), outF);
            for (int i = 0; i < reference.Length; i++) reference[i] *= scale;

            float[] actual = RowVecMatMul(x, MatMul(slot.A, slot.B, inF, rank, outF), outF);
            for (int i = 0; i < actual.Length; i++) actual[i] *= scale;

            Assert.That(actual[0], Is.EqualTo(reference[0]).Within(1e-5f));
            Assert.That(actual[1], Is.EqualTo(reference[1]).Within(1e-5f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsMissingAdapterMetadata()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "bad.gguf");
            WriteMinimalGguf(path, architecture: "llama", alpha: 4f, generalType: "model", adapterType: "lora",
                tensors: [("blk.0.attn_q.weight.lora_a", new float[] { 1, 2 }, new ulong[] { 1, 2 }, GgmlTypeF32), ("blk.0.attn_q.weight.lora_b", new float[] { 1, 2 }, new ulong[] { 2, 1 }, GgmlTypeF32)]);

            var ex = Assert.Throws<InvalidOperationException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("not a LoRA adapter"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsUnsupportedTensorName()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "token.gguf");
            WriteMinimalGguf(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("token_embd.weight.lora_a", new float[] { 1, 2 }, new ulong[] { 1, 2 }, GgmlTypeF32),
                    ("token_embd.weight.lora_b", new float[] { 1, 2 }, new ulong[] { 2, 1 }, GgmlTypeF32),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("unsupported tensor"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsQuantizedTensorType()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "quant.gguf");
            // Q4_0 type id = 2
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new byte[] { 0, 1, 2, 3 }, new ulong[] { 1, 2 }, 2u),
                    ("blk.0.attn_q.weight.lora_b", new byte[] { 0, 1, 2, 3 }, new ulong[] { 2, 1 }, 2u),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("unsupported type"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsMissingPair()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "missing.gguf");
            WriteMinimalGguf(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new float[] { 1, 2, 3, 4 }, new ulong[] { 2, 2 }, GgmlTypeF32),
                ]);

            var ex = Assert.Throws<InvalidOperationException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("missing one side"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsBadMagic()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "bad.gguf");
            File.WriteAllBytes(path, [0, 1, 2, 3, 4, 5, 6, 7]);
            var ex = Assert.Throws<InvalidOperationException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("bad magic"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_RejectsUnsupportedTarget()
    {
        var artifact = new LoraAdapterArtifact(
            new LoraAdapterBundle
            {
                Format = LoraAdapterIO.FormatName,
                Kind = LoraAdapterIO.Kind,
                Version = LoraAdapterIO.Version,
                BaseModelId = "m",
                Rank = 1,
                Alpha = 1f,
                Targets = ["bad_target"],
                Slots =
                [
                    new LoraAdapterSlot
                    {
                        Index = 0,
                        Layer = 0,
                        Target = "bad_target",
                        InFeatures = 2,
                        OutFeatures = 2,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 1] },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [1, 2] }
                    }
                ]
            },
            [new LoraAdapterSlotData(0, 0, "bad_target", 2, 2, [1, 2], [3, 4])]);

        var dir = MakeTempDir();
        try
        {
            var ex = Assert.Throws<InvalidOperationException>(() => GgufLoraAdapterIO.Save(artifact, Path.Combine(dir, "x.gguf")));
            Assert.That(ex!.Message, Does.Contain("Unknown LoRA target").Or.Contain("Unsupported"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    static LoraAdapterArtifact MakeArtifact()
    {
        var manifest = new LoraAdapterBundle
        {
            Format = LoraAdapterIO.FormatName,
            Kind = LoraAdapterIO.Kind,
            Version = LoraAdapterIO.Version,
            BaseModelId = "Qwen/Qwen2.5-0.5B",
            Rank = 2,
            Alpha = 4f,
            Targets = ["q", "v"],
            Slots =
            [
                new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                new LoraAdapterSlot { Index = 1, Layer = 0, Target = "v", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
            ]
        };

        var slots = new List<LoraAdapterSlotData>
        {
            new(0, 0, "q", 4, 3, new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }, new float[] { 1, 3, 5, 2, 4, 6 }),
            new(1, 0, "v", 4, 3, new float[] { 10, 50, 20, 60, 30, 70, 40, 80 }, new float[] { 7, 9, 11, 8, 10, 12 }),
        };

        // Build canonical artifact through real save/load to ensure valid block refs.
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "a.nva");
            LoraAdapterIO.Save(path, manifest.BaseModelId!, manifest.Rank, manifest.Alpha, manifest.Targets, slots);
            return LoraAdapterIO.Load(path);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    const uint GgmlTypeF32 = 0;

    static void WriteMinimalGguf(string path, string architecture, float alpha, (string Name, float[] Data, ulong[] Dims, uint Type)[] tensors,
        string generalType = "adapter", string adapterType = "lora")
    {
        var raw = tensors.Select(t =>
        {
            var bytes = new byte[t.Data.Length * 4];
            Buffer.BlockCopy(t.Data, 0, bytes, 0, bytes.Length);
            return (t.Name, Bytes: bytes, t.Dims, t.Type);
        }).ToArray();
        WriteMinimalGgufRaw(path, architecture, alpha, raw, generalType, adapterType);
    }

    static void WriteMinimalGgufRaw(string path, string architecture, float alpha, (string Name, byte[] Bytes, ulong[] Dims, uint Type)[] tensors,
        string generalType = "adapter", string adapterType = "lora")
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write(0x46554747u); // GGUF
        bw.Write(3u); // version
        bw.Write((ulong)tensors.Length);
        bw.Write((ulong)4); // kv count

        WriteKvString(bw, "general.type", generalType);
        WriteKvString(bw, "adapter.type", adapterType);
        WriteKvString(bw, "general.architecture", architecture);
        WriteKvF32(bw, "adapter.lora.alpha", alpha);

        ulong offset = 0;
        foreach (var t in tensors)
        {
            WriteString(bw, t.Name);
            bw.Write((uint)t.Dims.Length);
            foreach (var d in t.Dims) bw.Write(d);
            bw.Write(t.Type);
            bw.Write(offset);
            offset += (ulong)t.Bytes.Length;
            offset = AlignUp(offset, 32);
        }

        var dataStart = AlignUp((ulong)ms.Position, 32);
        while ((ulong)ms.Position < dataStart) bw.Write((byte)0);

        ulong written = 0;
        for (int i = 0; i < tensors.Length; i++)
        {
            bw.Write(tensors[i].Bytes);
            written += (ulong)tensors[i].Bytes.Length;
            if (i < tensors.Length - 1)
            {
                var aligned = AlignUp(written, 32);
                while (written < aligned) { bw.Write((byte)0); written++; }
            }
        }

        File.WriteAllBytes(path, ms.ToArray());
    }

    static void WriteKvString(BinaryWriter bw, string key, string value)
    {
        WriteString(bw, key);
        bw.Write((uint)8); // string
        WriteString(bw, value);
    }

    static void WriteKvF32(BinaryWriter bw, string key, float value)
    {
        WriteString(bw, key);
        bw.Write((uint)6); // float32
        bw.Write(value);
    }

    static void WriteString(BinaryWriter bw, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        bw.Write((ulong)bytes.Length);
        bw.Write(bytes);
    }

    static ulong AlignUp(ulong offset, ulong alignment)
    {
        var rem = offset % alignment;
        return rem == 0 ? offset : offset + (alignment - rem);
    }

    static float[] MatMul(float[] a, float[] b, int aRows, int aCols, int bCols)
    {
        var result = new float[aRows * bCols];
        for (int r = 0; r < aRows; r++)
            for (int c = 0; c < bCols; c++)
            {
                float sum = 0f;
                for (int k = 0; k < aCols; k++)
                    sum += a[r * aCols + k] * b[k * bCols + c];
                result[r * bCols + c] = sum;
            }
        return result;
    }

    static float[] MatMulAT_B(float[] aT, float[] bT, int rank, int inF, int outF)
    {
        var aNiv = Transpose(aT, rank, inF);
        var bNiv = Transpose(bT, outF, rank);
        return MatMul(aNiv, bNiv, inF, rank, outF);
    }

    static float[] Transpose(float[] source, int rows, int cols)
    {
        var t = new float[source.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                t[c * rows + r] = source[r * cols + c];
        return t;
    }

    static float[] RowVecMatMul(float[] row, float[] matrix, int cols)
    {
        var result = new float[cols];
        for (int c = 0; c < cols; c++)
        {
            float sum = 0f;
            for (int k = 0; k < row.Length; k++)
                sum += row[k] * matrix[k * cols + c];
            result[c] = sum;
        }
        return result;
    }

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-gguf-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string path)
    {
        try { if (Directory.Exists(path)) Directory.Delete(path, recursive: true); } catch { }
    }
}

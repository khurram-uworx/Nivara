using Nivara.AI;
using NUnit.Framework;
using System.Buffers.Binary;
using System.Text;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class GgufLoraAdapterIOTests
{
    [Test]
    public void SaveLoad_MultiLayer_TargetsAreDistinct()
    {
        var dir = MakeTempDir();
        try
        {
            var nvaPath = Path.Combine(dir, "multi-layer.nva");
            var slots = new List<LoraAdapterSlotData>
            {
                new(0, 0, "q", 4, 3, new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new float[] { 1, 2, 3, 4, 5, 6 }),
                new(1, 0, "v", 4, 3, new float[] { 2, 3, 4, 5, 6, 7, 8, 9 }, new float[] { 2, 3, 4, 5, 6, 7 }),
                new(2, 1, "q", 4, 3, new float[] { 3, 4, 5, 6, 7, 8, 9, 10 }, new float[] { 3, 4, 5, 6, 7, 8 }),
                new(3, 1, "v", 4, 3, new float[] { 4, 5, 6, 7, 8, 9, 10, 11 }, new float[] { 4, 5, 6, 7, 8, 9 }),
            };
            LoraAdapterIO.Save(nvaPath, "multi/model", 2, 4f, ["q", "v"], slots);
            var artifact = LoraAdapterIO.Load(nvaPath);

            var ggufPath = Path.Combine(dir, "multi-layer.gguf");
            GgufLoraAdapterIO.Save(artifact, ggufPath);
            var loaded = GgufLoraAdapterIO.Load(ggufPath);

            Assert.That(loaded.Manifest.Targets, Is.EqualTo(new[] { "q", "v" }));
            Assert.That(loaded.Slots.Count, Is.EqualTo(4));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_NonCanonicalTensorOrder_ProducesCanonicalManifestTargets()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "out-of-order.gguf");
            WriteMinimalGguf(
                path,
                architecture: "llama",
                alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_v.weight.lora_a", new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new ulong[] { 4, 2 }, GgmlTypeF32),
                    ("blk.0.attn_v.weight.lora_b", new float[] { 1, 2, 3, 4, 5, 6 }, new ulong[] { 2, 3 }, GgmlTypeF32),
                    ("blk.0.attn_q.weight.lora_a", new float[] { 10, 20, 30, 40, 50, 60, 70, 80 }, new ulong[] { 4, 2 }, GgmlTypeF32),
                    ("blk.0.attn_q.weight.lora_b", new float[] { 10, 20, 30, 40, 50, 60 }, new ulong[] { 2, 3 }, GgmlTypeF32),
                ]);

            var artifact = GgufLoraAdapterIO.Load(path);

            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "q", "v" }));
            Assert.That(artifact.Slots.Select(s => s.Target), Is.EqualTo(new[] { "q", "v" }));
            Assert.That(artifact.Slots.Select(s => s.Layer), Is.EqualTo(new[] { 0, 0 }));
        }
        finally
        {
            TryDelete(dir);
        }
    }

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
    public void Load_Q4_0_DequantizesNibblesWithBlockScale()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "q4_0.gguf");
            var a = BuildQ4_0Payload(blockCount: 32, scale: 1.0f, lowNibble: 0, highNibble: 15);
            var b = BuildQ4_0Payload(blockCount: 32, scale: 0.5f, lowNibble: 10, highNibble: 2);
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", a, new ulong[] { 32, 32 }, GgmlTypeQ4_0),
                    ("blk.0.attn_q.weight.lora_b", b, new ulong[] { 32, 32 }, GgmlTypeQ4_0),
                ]);

            var slot = GgufLoraAdapterIO.Load(path).Slots.Single();

            Assert.That(slot.InFeatures, Is.EqualTo(32));
            Assert.That(slot.OutFeatures, Is.EqualTo(32));
            Assert.That(slot.A[CanonicalIndex(0, 32, 32)], Is.EqualTo(-8f));
            Assert.That(slot.A[CanonicalIndex(16, 32, 32)], Is.EqualTo(7f));
            Assert.That(slot.B[CanonicalIndex(0, 32, 32)], Is.EqualTo(1f));
            Assert.That(slot.B[CanonicalIndex(16, 32, 32)], Is.EqualTo(-3f));

            // Scale 0 in every subsequent block decodes to zero.
            Assert.That(slot.A[CanonicalIndex(32, 32, 32)], Is.EqualTo(0f));
            Assert.That(slot.B[CanonicalIndex(32, 32, 32)], Is.EqualTo(0f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_Q8_0_DequantizesInt8WithBlockScale()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "q8_0.gguf");
            var a = BuildQ8_0Payload(blockCount: 32, scale: 0.5f, firstValue: -16);
            var b = BuildQ8_0Payload(blockCount: 32, scale: 0.25f, firstValue: 64);
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", a, new ulong[] { 32, 32 }, GgmlTypeQ8_0),
                    ("blk.0.attn_q.weight.lora_b", b, new ulong[] { 32, 32 }, GgmlTypeQ8_0),
                ]);

            var slot = GgufLoraAdapterIO.Load(path).Slots.Single();

            Assert.That(slot.A[CanonicalIndex(0, 32, 32)], Is.EqualTo(-8f));
            Assert.That(slot.A[CanonicalIndex(31, 32, 32)], Is.EqualTo(7.5f));
            Assert.That(slot.B[CanonicalIndex(0, 32, 32)], Is.EqualTo(16f));
            Assert.That(slot.B[CanonicalIndex(31, 32, 32)], Is.EqualTo(23.75f));
            Assert.That(slot.A[CanonicalIndex(32, 32, 32)], Is.EqualTo(0f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_Q8_0_RejectsDimensionNotMultipleOfBlock()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "q8-bad.gguf");
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new byte[64], new ulong[] { 16, 32 }, GgmlTypeQ8_0),
                    ("blk.0.attn_q.weight.lora_b", new byte[64], new ulong[] { 32, 16 }, GgmlTypeQ8_0),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("ne0=16").And.Contain("Q8_0 block size 32"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void SaveLoad_Q4_0_RoundTrip_IsExactForRepresentableBlocks()
    {
        AssertQuantizedRoundTrip(GgufLoraWeightDType.Q4_0, "q4-roundtrip.gguf");
    }

    [Test]
    public void SaveLoad_Q8_0_RoundTrip_IsExactForRepresentableBlocks()
    {
        AssertQuantizedRoundTrip(GgufLoraWeightDType.Q8_0, "q8-roundtrip.gguf");
    }

    [Test]
    public void Save_Q4_0_RejectsInFeaturesNotMultipleOfBlock()
    {
        // MakeArtifact has inFeatures 4 and rank 2; lora_a ne0 fails the block check first.
        var artifact = MakeArtifact();
        var dir = MakeTempDir();
        try
        {
            var ex = Assert.Throws<NotSupportedException>(() =>
                GgufLoraAdapterIO.Save(artifact, Path.Combine(dir, "small.gguf"), GgufLoraWeightDType.Q4_0));
            Assert.That(ex!.Message, Does.Contain("lora_a ne0").And.Contain("32-element block"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_Q8_0_RejectsRankNotMultipleOfBlock()
    {
        // inFeatures is block-aligned, rank 16 is not, so lora_b ne0 fails.
        var artifact = MakeSingleSlotArtifact(inFeatures: 64, rank: 16, outFeatures: 64);
        var dir = MakeTempDir();
        try
        {
            var ex = Assert.Throws<NotSupportedException>(() =>
                GgufLoraAdapterIO.Save(artifact, Path.Combine(dir, "rank16.gguf"), GgufLoraWeightDType.Q8_0));
            Assert.That(ex!.Message, Does.Contain("lora_b ne0 (rank=16)").And.Contain("32-element block"));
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
            // Q4_1 type id = 3 (legacy quantized type; unsupported for LoRA adapters)
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new byte[] { 0, 1, 2, 3 }, new ulong[] { 1, 2 }, GgmlTypeQ4_1),
                    ("blk.0.attn_q.weight.lora_b", new byte[] { 0, 1, 2, 3 }, new ulong[] { 2, 1 }, GgmlTypeQ4_1),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("unsupported type"));
            Assert.That(ex.Message, Does.Contain("q8_0").Or.Contain("F16"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsKQuantTensorType_WithActionableMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "kquant.gguf");
            // Q4_K type id = 12 (K-quant; not supported and not planned for LoRA adapters)
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new byte[] { 0, 1, 2, 3 }, new ulong[] { 1, 2 }, GgmlTypeQ4_K),
                    ("blk.0.attn_q.weight.lora_b", new byte[] { 0, 1, 2, 3 }, new ulong[] { 2, 1 }, GgmlTypeQ4_K),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("Q4_K"));
            Assert.That(ex.Message, Does.Contain("not planned"));
            Assert.That(ex.Message, Does.Contain("q8_0").Or.Contain("q4_0"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsRepackedLayoutTensorType_WithActionableMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "repacked.gguf");
            // Q4_0_8_8 type id = 33 (CPU-packed runtime layout, not a storage type)
            WriteMinimalGgufRaw(path, architecture: "llama", alpha: 4f,
                tensors:
                [
                    ("blk.0.attn_q.weight.lora_a", new byte[] { 0, 1, 2, 3 }, new ulong[] { 1, 2 }, GgmlTypeQ4_0_8_8),
                    ("blk.0.attn_q.weight.lora_b", new byte[] { 0, 1, 2, 3 }, new ulong[] { 2, 1 }, GgmlTypeQ4_0_8_8),
                ]);

            var ex = Assert.Throws<NotSupportedException>(() => GgufLoraAdapterIO.Load(path));
            Assert.That(ex!.Message, Does.Contain("Q4_0_8_8"));
            Assert.That(ex.Message, Does.Contain("runtime layout").Or.Contain("not a storage type"));
            Assert.That(ex.Message, Does.Contain("Q4_0"));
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

    [Test]
    public void Save_TargetDeclaredButMissingSlot_Throws()
    {
        var artifact = new LoraAdapterArtifact(
            new LoraAdapterBundle
            {
                Format = LoraAdapterIO.FormatName,
                Kind = LoraAdapterIO.Kind,
                Version = LoraAdapterIO.Version,
                BaseModelId = "m",
                Rank = 2,
                Alpha = 4f,
                Targets = ["q", "v"],
                Slots =
                [
                    new LoraAdapterSlot
                    {
                        Index = 0,
                        Layer = 0,
                        Target = "q",
                        InFeatures = 4,
                        OutFeatures = 3,
                        A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2], Block = new LoraAdapterBlockRef { Offset = 0, Length = 32, Encoding = "raw", Compression = "none", Checksum = "00000000" } },
                        B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3], Block = new LoraAdapterBlockRef { Offset = 32, Length = 24, Encoding = "raw", Compression = "none", Checksum = "00000000" } }
                    }
                ]
            },
            [new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])]);

        var dir = MakeTempDir();
        try
        {
            var ex = Assert.Throws<InvalidOperationException>(() => GgufLoraAdapterIO.Save(artifact, Path.Combine(dir, "x.gguf")));

            Assert.That(ex!.Message, Does.Contain("Missing slot").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("layer 0"));
            Assert.That(ex.Message, Does.Contain("v"));
            Assert.That(File.Exists(Path.Combine(dir, "x.gguf")), Is.False);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_Q8_0_Fp16BlockScaleUnderflow_WarnsAndZeroesAffectedBlocks()
    {
        var dir = MakeTempDir();
        try
        {
            const int dim = 32;
            // A is representable (no warning). B is entirely tiny non-zero values whose per-block max
            // underflows fp16 scale for Q8_0 (amax 1e-6 => d=amax/127 rounds to fp16 zero).
            var a = MakeQuantValues(dim * dim, GgufLoraWeightDType.Q8_0);
            var b = Enumerable.Repeat(1e-6f, dim * dim).ToArray();

            var artifact = MakeSingleSlotArtifact(dim, dim, dim, a, b, alpha: 8f, baseModelId: "quant/model");
            var path = Path.Combine(dir, "underflow-q8.gguf");
            var warnings = new List<string>();

            GgufLoraAdapterIO.Save(artifact, path, GgufLoraWeightDType.Q8_0, architecture: "llama", onWarning: warnings.Add);

            Assert.That(warnings, Has.Count.EqualTo(1));
            Assert.That(warnings[0], Does.Contain("blk.0.attn_q.weight.lora_b"));
            Assert.That(warnings[0], Does.Contain("Q8_0"));
            Assert.That(warnings[0], Does.Contain("32/32"));
            Assert.That(warnings[0], Does.Contain("fp16 block scale underflowed to zero"));
            Assert.That(warnings[0], Does.Contain("ggml-compatible"));

            var loaded = GgufLoraAdapterIO.Load(path).Slots.Single();
            // Underflowed blocks decode as zeros (ggml-compatible stored scale is fp16 zero).
            Assert.That(loaded.B, Is.All.EqualTo(0f));

            // Sanity: unaffected tensor had no underflow and preserved fixture values.
            Assert.That(loaded.A, Is.EqualTo(artifact.Slots.Single().A));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_Q4_0_Fp16BlockScaleUnderflow_WarnsAndZeroesAffectedBlocks()
    {
        var dir = MakeTempDir();
        try
        {
            const int dim = 32;
            // Q4_0 scale is max/-8: max magnitude 1e-7 underflows fp16.
            var a = MakeQuantValues(dim * dim, GgufLoraWeightDType.Q4_0);
            var b = Enumerable.Repeat(1e-7f, dim * dim).ToArray();

            var artifact = MakeSingleSlotArtifact(dim, dim, dim, a, b, alpha: 8f, baseModelId: "quant/model");
            var path = Path.Combine(dir, "underflow-q4.gguf");
            var warnings = new List<string>();

            GgufLoraAdapterIO.Save(artifact, path, GgufLoraWeightDType.Q4_0, architecture: "llama", onWarning: warnings.Add);

            Assert.That(warnings, Has.Count.EqualTo(1));
            Assert.That(warnings[0], Does.Contain("blk.0.attn_q.weight.lora_b"));
            Assert.That(warnings[0], Does.Contain("Q4_0"));
            Assert.That(warnings[0], Does.Contain("32/32"));
            Assert.That(warnings[0], Does.Contain("fp16 block scale underflowed to zero"));

            var loaded = GgufLoraAdapterIO.Load(path).Slots.Single();
            Assert.That(loaded.B, Is.All.EqualTo(0f));
            Assert.That(loaded.A, Is.EqualTo(artifact.Slots.Single().A));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_Quantized_RepresentableValues_DoNotWarn()
    {
        var dir = MakeTempDir();
        try
        {
            var artifact = MakeQuantizableArtifact(GgufLoraWeightDType.Q8_0);
            var path = Path.Combine(dir, "no-warn.gguf");
            var warnings = new List<string>();

            GgufLoraAdapterIO.Save(artifact, path, GgufLoraWeightDType.Q8_0, architecture: "llama", onWarning: warnings.Add);

            Assert.That(warnings, Is.Empty);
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

    static void AssertQuantizedRoundTrip(GgufLoraWeightDType dtype, string fileName)
    {
        var dir = MakeTempDir();
        try
        {
            var artifact = MakeQuantizableArtifact(dtype);
            var path = Path.Combine(dir, fileName);
            GgufLoraAdapterIO.Save(artifact, path, dtype, architecture: "llama");

            var loaded = GgufLoraAdapterIO.Load(path);
            Assert.That(loaded.Manifest.BaseModelId, Is.EqualTo("quant/model"));
            Assert.That(loaded.Manifest.Rank, Is.EqualTo(32));
            Assert.That(loaded.Manifest.Alpha, Is.EqualTo(8f));
            Assert.That(loaded.Manifest.Targets, Is.EqualTo(new[] { "q" }));

            var expected = artifact.Slots.Single();
            var actual = loaded.Slots.Single();
            Assert.That(actual.InFeatures, Is.EqualTo(32));
            Assert.That(actual.OutFeatures, Is.EqualTo(32));
            Assert.That(actual.A, Is.EqualTo(expected.A));
            Assert.That(actual.B, Is.EqualTo(expected.B));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    static LoraAdapterArtifact MakeQuantizableArtifact(GgufLoraWeightDType dtype)
    {
        const int dim = 32;
        var a = MakeQuantValues(dim * dim, dtype);
        var b = MakeQuantValues(dim * dim, dtype);
        return MakeSingleSlotArtifact(dim, dim, dim, a, b, alpha: 8f, baseModelId: "quant/model");
    }

    static float[] MakeQuantValues(int length, GgufLoraWeightDType dtype)
    {
        var values = new float[length];
        for (int i = 0; i < length; i++)
        {
            int row = i / 32;
            int column = i % 32;
            if (row == 0)
            {
                // Each GGUF block is a canonical column, so row 0 seeds every block's scale.
                values[i] = dtype == GgufLoraWeightDType.Q4_0 ? 4f : 127f;
                continue;
            }

            values[i] = dtype == GgufLoraWeightDType.Q4_0
                ? (((row * 31) + column) % 15 - 7) * 0.5f
                : ((row * 31) + column) % 255 - 127;
        }
        return values;
    }

    static LoraAdapterArtifact MakeSingleSlotArtifact(int inFeatures, int rank, int outFeatures)
    {
        var a = new float[inFeatures * rank];
        var b = new float[rank * outFeatures];
        for (int i = 0; i < a.Length; i++)
            a[i] = (i % 7) * 0.25f;
        for (int i = 0; i < b.Length; i++)
            b[i] = (i % 5) * 0.5f;
        return MakeSingleSlotArtifact(inFeatures, rank, outFeatures, a, b, alpha: 1f, baseModelId: "shape/model");
    }

    static LoraAdapterArtifact MakeSingleSlotArtifact(int inFeatures, int rank, int outFeatures, float[] a, float[] b, float alpha, string baseModelId)
    {
        var manifest = new LoraAdapterBundle
        {
            Format = LoraAdapterIO.FormatName,
            Kind = LoraAdapterIO.Kind,
            Version = LoraAdapterIO.Version,
            BaseModelId = baseModelId,
            Rank = rank,
            Alpha = alpha,
            Targets = ["q"],
            Slots =
            [
                new LoraAdapterSlot
                {
                    Index = 0,
                    Layer = 0,
                    Target = "q",
                    InFeatures = inFeatures,
                    OutFeatures = outFeatures,
                    A = new LoraAdapterTensorEntry { DType = "float32", Shape = [inFeatures, rank] },
                    B = new LoraAdapterTensorEntry { DType = "float32", Shape = [rank, outFeatures] }
                }
            ]
        };

        var slots = new List<LoraAdapterSlotData> { new(0, 0, "q", inFeatures, outFeatures, a, b) };
        var dir = MakeTempDir();
        try
        {
            var path = Path.Combine(dir, "shape.nva");
            LoraAdapterIO.Save(path, manifest.BaseModelId!, manifest.Rank, manifest.Alpha, manifest.Targets, slots);
            return LoraAdapterIO.Load(path);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    static byte[] BuildQ4_0Payload(int blockCount, float scale, int lowNibble, int highNibble)
    {
        var bytes = new byte[blockCount * 18];
        BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(0, 2), (Half)scale);
        for (int j = 0; j < 16; j++)
            bytes[2 + j] = (byte)(lowNibble | (highNibble << 4));
        return bytes;
    }

    static byte[] BuildQ8_0Payload(int blockCount, float scale, int firstValue)
    {
        var bytes = new byte[blockCount * 34];
        BinaryPrimitives.WriteHalfLittleEndian(bytes.AsSpan(0, 2), (Half)scale);
        for (int j = 0; j < 32; j++)
            bytes[2 + j] = unchecked((byte)(sbyte)(firstValue + j));
        return bytes;
    }

    static int CanonicalIndex(int ggufIndex, int ne0, int ne1)
        => (ggufIndex % ne0) * ne1 + (ggufIndex / ne0);

    const uint GgmlTypeF32 = 0;
    const uint GgmlTypeQ4_0 = 2;
    const uint GgmlTypeQ4_1 = 3;
    const uint GgmlTypeQ8_0 = 8;
    const uint GgmlTypeQ4_K = 12;
    const uint GgmlTypeQ4_0_8_8 = 33;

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


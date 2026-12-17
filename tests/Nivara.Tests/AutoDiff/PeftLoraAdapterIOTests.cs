using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.IO;
using NUnit.Framework;
using System.Numerics;
using System.Text.Json;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class PeftLoraAdapterIOTests
{
    IDisposable? gradScope;

    [SetUp]
    public void SetUp() => gradScope = Nivara.AutoDiff.Utilities.GradientUtils.Grad();

    [TearDown]
    public void TearDown() => gradScope?.Dispose();

    [Test]
    public void Load_ValidLlamaPeftAdapter_ImportsTransposedSlotsInDeterministicOrder()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new
            {
                peft_type = "LORA",
                r = 2,
                lora_alpha = 4,
                bias = "none",
                base_model_name_or_path = "meta-llama/Llama-3.2-1B",
                target_modules = new[] { "q_proj", "v_proj" }
            });

            // Layer 0 q_proj: in=4,out=3,r=2
            // PEFT A [r,in] = [[1,2,3,4],[5,6,7,8]]
            // PEFT B [out,r] = [[1,2],[3,4],[5,6]]
            var tensors = new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = (new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 2, 4 }),
                ["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] = (new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 3, 2 }),
                ["base_model.model.model.layers.0.self_attn.v_proj.lora_A.weight"] = (new float[] { 10, 20, 30, 40, 50, 60, 70, 80 }, new[] { 2, 4 }),
                ["base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight"] = (new float[] { 7, 8, 9, 10, 11, 12 }, new[] { 3, 2 }),
            };
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), tensors);

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("meta-llama/Llama-3.2-1B"));
            Assert.That(artifact.Manifest.Rank, Is.EqualTo(2));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(4f));
            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "q", "v" }));
            Assert.That(artifact.Slots.Count, Is.EqualTo(2));

            var q = artifact.Slots[0];
            Assert.That(q.Index, Is.EqualTo(0));
            Assert.That(q.Layer, Is.EqualTo(0));
            Assert.That(q.Target, Is.EqualTo("q"));
            Assert.That(q.InFeatures, Is.EqualTo(4));
            Assert.That(q.OutFeatures, Is.EqualTo(3));
            // Nivara A [in,r] = transpose of PEFT [r,in]
            Assert.That(q.A, Is.EqualTo(new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }));
            // Nivara B [r,out] = transpose of PEFT [out,r]
            Assert.That(q.B, Is.EqualTo(new float[] { 1, 3, 5, 2, 4, 6 }));

            var v = artifact.Slots[1];
            Assert.That(v.Target, Is.EqualTo("v"));
            Assert.That(v.A, Is.EqualTo(new float[] { 10, 50, 20, 60, 30, 70, 40, 80 }));
            Assert.That(v.B, Is.EqualTo(new float[] { 7, 9, 11, 8, 10, 12 }));

            // Canonical validation passes (also exercised by Load, but explicit).
            LoraAdapterIO.Validate(artifact);
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_TransposePreservesLoRADelta_NumericEquivalence()
    {
        // Proves PEFT A[r,in],B[out,r] (delta = scale * (B_peft @ A_peft) @? in PEFT linear form)
        // maps to Nivara A[in,r],B[r,out] with delta = scale * x @ A_niv @ B_niv.
        const int inF = 3;
        const int outF = 2;
        const int rank = 2;
        const float alpha = 4f;
        float scale = alpha / rank;

        // PEFT matrices
        float[] peftA = [1, 2, 3, 4, 5, 6]; // [r,in]
        float[] peftB = [1, 2, 3, 4];       // [out,r] = [[1,2],[3,4]]

        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = rank, lora_alpha = alpha, target_modules = new[] { "q_proj" } });
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["model.layers.0.self_attn.q_proj.lora_A.weight"] = (peftA, new[] { rank, inF }),
                ["model.layers.0.self_attn.q_proj.lora_B.weight"] = (peftB, new[] { outF, rank }),
            });

            var artifact = PeftLoraAdapterIO.Load(dir);
            var slot = artifact.Slots.Single();

            float[] x = [0.5f, -1.0f, 2.0f]; // [1,in]

            // Reference using PEFT convention: delta = scale * B_peft(out,r) * A_peft(r,in) * x? No.
            // For a linear y = W x + scale * B_peft @ A_peft @ x (column-vector convention).
            // With row-vector x (1,in): y = x @ W^T + scale * x @ A_peft^T @ B_peft^T.
            // Nivara stores A_niv = A_peft^T [in,r], B_niv = B_peft^T [r,out], so delta = scale * x @ A_niv @ B_niv. Same.
            float[] reference = RowVecMatMul(x, MatMulAT_B(peftA, peftB, rank, inF, outF), outF); // x @ (A_peft^T @ B_peft^T)
            for (int i = 0; i < reference.Length; i++) reference[i] *= scale;

            float[] actual = RowVecMatMul(RowVecMatMul(x, slot.A, rank), slot.B, outF);
            for (int i = 0; i < actual.Length; i++) actual[i] *= scale;

            Assert.That(actual, Is.EqualTo(reference).Within(1e-5f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_ThenApplyOnCpu_MatchesManualLoraDelta()
    {
        const int inF = 4;
        const int outF = 3;
        const int rank = 2;
        const float alpha = 2f;

        var dir = MakeTempDir();
        try
        {
            // Identity-ish PEFT factors for easy reasoning.
            float[] peftA = [1, 0, 0, 0, 0, 1, 0, 0]; // [r,in]
            float[] peftB = [1, 0, 0, 1, 0, 0];       // [out,r] = [[1,0],[0,1],[0,0]]
            WriteConfig(dir, new { peft_type = "LORA", r = rank, lora_alpha = alpha, base_model_name_or_path = "llama", target_modules = new[] { "q_proj" } });
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = (peftA, new[] { rank, inF }),
                ["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] = (peftB, new[] { outF, rank }),
            });

            var artifact = PeftLoraAdapterIO.Load(dir);

            using var lora = new LoRALinear<float, float>(inF, outF, r: rank, alpha: alpha);
            var x = MakeInput(1, inF);
            var baseOut = lora.Forward(x);

            LoraCpuApplier.Apply<float, float>(new[] { lora }, artifact);
            var adaptedOut = lora.Forward(x);

            // Manual delta: scale*(x @ A_niv @ B_niv), scale=1
            var slot = artifact.Slots.Single();
            var delta = RowVecMatMul(RowVecMatMul(new float[] { 0.1f, 0.2f, 0.3f, 0.4f }, slot.A, rank), slot.B, outF);
            for (int i = 0; i < delta.Length; i++)
                Assert.That(adaptedOut[i], Is.EqualTo(baseOut[i] + delta[i]).Within(1e-5f));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void SaveThenLoad_RoundTripsArtifact()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "meta-llama/Llama-3.2-1B",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["q", "v"],
                    Slots =
                    [
                        new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                        new LoraAdapterSlot { Index = 1, Layer = 0, Target = "v", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                    ]
                },
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [10, 50, 20, 60, 30, 70, 40, 80], [7, 9, 11, 8, 10, 12]),
                ]);

            PeftLoraAdapterIO.Save(artifact, outDir);
            var loaded = PeftLoraAdapterIO.Load(outDir);

            Assert.That(loaded.Manifest.BaseModelId, Is.EqualTo(artifact.Manifest.BaseModelId));
            Assert.That(loaded.Manifest.Rank, Is.EqualTo(artifact.Manifest.Rank));
            Assert.That(loaded.Manifest.Alpha, Is.EqualTo(artifact.Manifest.Alpha));
            Assert.That(loaded.Manifest.Targets, Is.EqualTo(artifact.Manifest.Targets));
            Assert.That(loaded.Slots.Count, Is.EqualTo(artifact.Slots.Count));
            for (int i = 0; i < artifact.Slots.Count; i++)
            {
                Assert.That(loaded.Slots[i].Layer, Is.EqualTo(artifact.Slots[i].Layer));
                Assert.That(loaded.Slots[i].Target, Is.EqualTo(artifact.Slots[i].Target));
                Assert.That(loaded.Slots[i].InFeatures, Is.EqualTo(artifact.Slots[i].InFeatures));
                Assert.That(loaded.Slots[i].OutFeatures, Is.EqualTo(artifact.Slots[i].OutFeatures));
                Assert.That(loaded.Slots[i].A, Is.EqualTo(artifact.Slots[i].A));
                Assert.That(loaded.Slots[i].B, Is.EqualTo(artifact.Slots[i].B));
            }
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsUnsupportedBias()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, bias = "lora_only", target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("bias").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsUnsupportedPeftType()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "PREFIX_TUNING", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("PREFIX_TUNING"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsMissingTensor()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj", "v_proj" } });
            WriteMinimalWeights(dir, "q"); // missing v

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("missing").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("v_proj"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsShapeMismatch()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" } });
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["model.layers.0.self_attn.q_proj.lora_A.weight"] = (new float[8], new[] { 2, 4 }),
                ["model.layers.0.self_attn.q_proj.lora_B.weight"] = (new float[9], new[] { 3, 3 }), // rank dim mismatch (expects 2)
            });

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("rank").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsUnknownTarget()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj", "foo_proj" } });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("foo_proj"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_AcceptsPartialFfnTargetSelection()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "gate_proj" } });
            WriteMinimalWeights(dir, "gate");

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "gate" }));
            Assert.That(artifact.Slots.Select(s => s.Target), Is.EqualTo(new[] { "gate" }));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_AcceptsCompleteFfnTargetSelection()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "gate_proj", "up_proj", "down_proj" } });
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["model.layers.0.mlp.gate_proj.lora_A.weight"] = (new float[8], new[] { 2, 4 }),
                ["model.layers.0.mlp.gate_proj.lora_B.weight"] = (new float[6], new[] { 3, 2 }),
                ["model.layers.0.mlp.up_proj.lora_A.weight"] = (new float[8], new[] { 2, 4 }),
                ["model.layers.0.mlp.up_proj.lora_B.weight"] = (new float[6], new[] { 3, 2 }),
                ["model.layers.0.mlp.down_proj.lora_A.weight"] = (new float[6], new[] { 2, 3 }),
                ["model.layers.0.mlp.down_proj.lora_B.weight"] = (new float[8], new[] { 4, 2 }),
            });

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "gate", "up", "down" }));
            Assert.That(artifact.Slots.Select(s => s.Target), Is.EqualTo(new[] { "gate", "up", "down" }));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsNonContiguousLayers()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" } });
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
            {
                ["model.layers.1.self_attn.q_proj.lora_A.weight"] = (new float[8], new[] { 2, 4 }),
                ["model.layers.1.self_attn.q_proj.lora_B.weight"] = (new float[6], new[] { 3, 2 }),
            });

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("non-contiguous").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_F16Weights_ImportsAndRoundTripsWithinDtypePrecision()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, bias = "none", base_model_name_or_path = "llama", target_modules = new[] { "q_proj" } });
            var a = new Half[] { (Half)1f, (Half)2f, (Half)3f, (Half)4f, (Half)5f, (Half)6f, (Half)7f, (Half)8f };
            var b = new Half[] { (Half)1f, (Half)2f, (Half)3f, (Half)4f, (Half)5f, (Half)6f };
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (Half[] Data, int[] Shape)>
            {
                ["model.layers.0.self_attn.q_proj.lora_A.weight"] = (a, new[] { 2, 4 }),
                ["model.layers.0.self_attn.q_proj.lora_B.weight"] = (b, new[] { 3, 2 }),
            });

            var artifact = PeftLoraAdapterIO.Load(dir);
            Assert.That(artifact.Slots.Single().A, Is.EqualTo(new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }));
            Assert.That(artifact.Slots.Single().B, Is.EqualTo(new float[] { 1, 3, 5, 2, 4, 6 }));

            PeftLoraAdapterIO.Save(artifact, outDir, PeftLoraWeightDType.Float16);
            Assert.That(SafeTensorsReader.ReadDtypes(Path.Combine(outDir, "adapter_model.safetensors")).Values.Distinct().Single(), Is.EqualTo("F16"));

            var roundTripped = PeftLoraAdapterIO.Load(outDir);
            Assert.That(roundTripped.Slots.Single().A, Is.EqualTo(artifact.Slots.Single().A));
            Assert.That(roundTripped.Slots.Single().B, Is.EqualTo(artifact.Slots.Single().B));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_BF16Weights_ImportsAndRoundTripsWithinDtypePrecision()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, bias = "none", base_model_name_or_path = "llama", target_modules = new[] { "q_proj" } });
            var a = new BFloat16[] { (BFloat16)1f, (BFloat16)2f, (BFloat16)3f, (BFloat16)4f, (BFloat16)5f, (BFloat16)6f, (BFloat16)7f, (BFloat16)8f };
            var b = new BFloat16[] { (BFloat16)1f, (BFloat16)2f, (BFloat16)3f, (BFloat16)4f, (BFloat16)5f, (BFloat16)6f };
            SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (BFloat16[] Data, int[] Shape)>
            {
                ["model.layers.0.self_attn.q_proj.lora_A.weight"] = (a, new[] { 2, 4 }),
                ["model.layers.0.self_attn.q_proj.lora_B.weight"] = (b, new[] { 3, 2 }),
            });

            var artifact = PeftLoraAdapterIO.Load(dir);
            Assert.That(artifact.Slots.Single().A, Is.EqualTo(new float[] { 1, 5, 2, 6, 3, 7, 4, 8 }));
            Assert.That(artifact.Slots.Single().B, Is.EqualTo(new float[] { 1, 3, 5, 2, 4, 6 }));

            PeftLoraAdapterIO.Save(artifact, outDir, PeftLoraWeightDType.BFloat16);
            Assert.That(SafeTensorsReader.ReadDtypes(Path.Combine(outDir, "adapter_model.safetensors")).Values.Distinct().Single(), Is.EqualTo("BF16"));

            var roundTripped = PeftLoraAdapterIO.Load(outDir);
            Assert.That(roundTripped.Slots.Single().A, Is.EqualTo(artifact.Slots.Single().A));
            Assert.That(roundTripped.Slots.Single().B, Is.EqualTo(artifact.Slots.Single().B));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Load_RejectsFanInFanOutTrue()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" }, fan_in_fan_out = true });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("fan_in_fan_out").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_RejectsUseRsLoraTrue()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" }, use_rslora = true });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir));
            Assert.That(ex!.Message, Does.Contain("use_rslora").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_IgnoresNonZeroLoraDropout_ForInference()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" }, lora_dropout = 0.1 });
            WriteMinimalWeights(dir, "q");

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.Rank, Is.EqualTo(2));
            Assert.That(artifact.Manifest.Alpha, Is.EqualTo(4f));
            Assert.That(artifact.Manifest.Targets, Is.EqualTo(new[] { "q" }));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_MissingBaseModelName_DefaultsToUnknown()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("unknown"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_MissingBaseModelName_StrictOption_Rejects()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir, requireBaseModelNameOrPath: true));

            Assert.That(ex!.Message, Does.Contain("base_model_name_or_path").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("requireBaseModelNameOrPath").IgnoreCase);
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_WithBaseModelName_StrictOption_Accepts()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, base_model_name_or_path = "Qwen/Qwen2.5-0.5B-Instruct", target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var artifact = PeftLoraAdapterIO.Load(dir, requireBaseModelNameOrPath: true);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("Qwen/Qwen2.5-0.5B-Instruct"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_UnknownBaseModelSentinel_StrictOption_Rejects()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, base_model_name_or_path = "unknown", target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");
            var configPath = Path.Combine(dir, "adapter_config.json");
            var weightsPath = Path.Combine(dir, "adapter_model.safetensors");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(configPath, weightsPath, requireBaseModelNameOrPath: true));

            Assert.That(ex!.Message, Does.Contain("base_model_name_or_path"));
            Assert.That(ex.Message, Does.Contain("unknown").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("requireBaseModelNameOrPath"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_UnknownBaseModelSentinelVariant_StrictOption_Rejects()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, base_model_name_or_path = " UNKNOWN ", target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Load(dir, requireBaseModelNameOrPath: true));

            Assert.That(ex!.Message, Does.Contain("base_model_name_or_path"));
            Assert.That(ex.Message, Does.Contain("unknown").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("requireBaseModelNameOrPath"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Load_UnknownBaseModelSentinel_DefaultOption_Accepts()
    {
        var dir = MakeTempDir();
        try
        {
            WriteConfig(dir, new { peft_type = "LORA", r = 2, lora_alpha = 4, base_model_name_or_path = "unknown", target_modules = new[] { "q_proj" } });
            WriteMinimalWeights(dir, "q");

            var artifact = PeftLoraAdapterIO.Load(dir);

            Assert.That(artifact.Manifest.BaseModelId, Is.EqualTo("unknown"));
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Save_WritesExpectedConfigFields_AndDtypeOptionRoundTrips()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "meta-llama/Llama-3.2-1B",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["q", "v"],
                    Slots =
                    [
                        new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                        new LoraAdapterSlot { Index = 1, Layer = 0, Target = "v", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                    ]
                },
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [10, 50, 20, 60, 30, 70, 40, 80], [7, 9, 11, 8, 10, 12]),
                ]);

            PeftLoraAdapterIO.Save(artifact, outDir, PeftLoraWeightDType.Float16);

            using var configDoc = JsonDocument.Parse(File.ReadAllText(Path.Combine(outDir, "adapter_config.json")));
            var root = configDoc.RootElement;
            Assert.That(root.GetProperty("peft_type").GetString(), Is.EqualTo("LORA"));
            Assert.That(root.GetProperty("inference_mode").GetBoolean(), Is.True);
            Assert.That(root.GetProperty("use_rslora").GetBoolean(), Is.False);
            Assert.That(root.GetProperty("fan_in_fan_out").GetBoolean(), Is.False);
            Assert.That(root.GetProperty("lora_dropout").GetDouble(), Is.EqualTo(0.0));
            Assert.That(root.GetProperty("revision").ValueKind, Is.EqualTo(JsonValueKind.Null));

            Assert.That(SafeTensorsReader.ReadDtypes(Path.Combine(outDir, "adapter_model.safetensors")).Values.Distinct().Single(), Is.EqualTo("F16"));

            var roundTripped = PeftLoraAdapterIO.Load(outDir);
            Assert.That(roundTripped.Manifest.Targets, Is.EqualTo(artifact.Manifest.Targets));
            for (int i = 0; i < artifact.Slots.Count; i++)
            {
                Assert.That(roundTripped.Slots[i].A, Is.EqualTo(artifact.Slots[i].A));
                Assert.That(roundTripped.Slots[i].B, Is.EqualTo(artifact.Slots[i].B));
            }
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_DefaultOverload_WritesFloat32Weights()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "llama",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["q"],
                    Slots = [new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } }]
                },
                [new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])]);

            PeftLoraAdapterIO.Save(artifact, outDir);

            Assert.That(SafeTensorsReader.ReadDtypes(Path.Combine(outDir, "adapter_model.safetensors")).Values.Distinct().Single(), Is.EqualTo("F32"));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_Load_PartialFfn_RoundTrips()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "meta-llama/Llama-3.2-1B",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["gate"],
                    Slots = [new LoraAdapterSlot { Index = 0, Layer = 0, Target = "gate", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } }]
                },
                [new LoraAdapterSlotData(0, 0, "gate", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])]);

            PeftLoraAdapterIO.Save(artifact, outDir);

            var roundTripped = PeftLoraAdapterIO.Load(outDir);
            Assert.That(roundTripped.Manifest.Targets, Is.EqualTo(new[] { "gate" }));
            Assert.That(roundTripped.Slots.Single().Target, Is.EqualTo("gate"));
            Assert.That(roundTripped.Slots.Single().A, Is.EqualTo(artifact.Slots.Single().A));
            Assert.That(roundTripped.Slots.Single().B, Is.EqualTo(artifact.Slots.Single().B));
        }
        finally
        {
            TryDelete(dir);
        }
    }

    [Test]
    public void Save_TargetDeclaredButMissingSlot_ThrowsWithActionableMessage()
    {
        var dir = MakeTempDir();
        var outDir = Path.Combine(dir, "exported");
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "meta-llama/Llama-3.2-1B",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["q", "v"],
                    Slots =
                    [
                        new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } }
                    ]
                },
                [new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])]);

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Save(artifact, outDir));

            Assert.That(ex!.Message, Does.Contain("Missing slot").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("layer 0"));
            Assert.That(ex.Message, Does.Contain("v"));
            Assert.That(Directory.Exists(outDir), Is.False, "Validation should fail before creating the adapter directory.");
        }
        finally { TryDelete(dir); }
    }

    [Test]
    public void Save_TargetMissingSlotOnOneLayer_ThrowsWithActionableMessage()
    {
        var dir = MakeTempDir();
        try
        {
            var artifact = new LoraAdapterArtifact(
                new LoraAdapterBundle
                {
                    Format = LoraAdapterIO.FormatName,
                    Kind = LoraAdapterIO.Kind,
                    Version = LoraAdapterIO.Version,
                    BaseModelId = "meta-llama/Llama-3.2-1B",
                    Rank = 2,
                    Alpha = 4f,
                    Targets = ["q", "v"],
                    Slots =
                    [
                        new LoraAdapterSlot { Index = 0, Layer = 0, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                        new LoraAdapterSlot { Index = 1, Layer = 0, Target = "v", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } },
                        new LoraAdapterSlot { Index = 2, Layer = 1, Target = "q", InFeatures = 4, OutFeatures = 3, A = new LoraAdapterTensorEntry { DType = "float32", Shape = [4, 2] }, B = new LoraAdapterTensorEntry { DType = "float32", Shape = [2, 3] } }
                    ]
                },
                [
                    new LoraAdapterSlotData(0, 0, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(1, 0, "v", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6]),
                    new LoraAdapterSlotData(2, 1, "q", 4, 3, [1, 5, 2, 6, 3, 7, 4, 8], [1, 3, 5, 2, 4, 6])
                ]);

            var ex = Assert.Throws<InvalidOperationException>(() => PeftLoraAdapterIO.Save(artifact, dir));

            Assert.That(ex!.Message, Does.Contain("Missing slot").IgnoreCase);
            Assert.That(ex.Message, Does.Contain("layer 1"));
            Assert.That(ex.Message, Does.Contain("v"));
        }
        finally { TryDelete(dir); }
    }

    static ReverseGradTensor<float> MakeInput(int batch, int inFeatures)
    {
        var data = new float[batch * inFeatures];
        for (int i = 0; i < data.Length; i++) data[i] = (i + 1) * 0.1f;
        var t = new ReverseGradTensor<float>(NivaraColumn.Create(data), requiresGrad: false);
        t.Reshape(batch, inFeatures);
        return t;
    }

    static void WriteConfig(string dir, object config)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "adapter_config.json"),
            JsonSerializer.Serialize(config, new JsonSerializerOptions { WriteIndented = true }));
    }

    static void WriteMinimalWeights(string dir, string target)
    {
        var (module, proj) = target switch
        {
            "q" => ("self_attn", "q_proj"),
            "k" => ("self_attn", "k_proj"),
            "v" => ("self_attn", "v_proj"),
            "o" => ("self_attn", "o_proj"),
            "gate" => ("mlp", "gate_proj"),
            "up" => ("mlp", "up_proj"),
            "down" => ("mlp", "down_proj"),
            _ => throw new ArgumentOutOfRangeException(nameof(target))
        };
        SafeTensorsWriter.Write(Path.Combine(dir, "adapter_model.safetensors"), new Dictionary<string, (float[] Data, int[] Shape)>
        {
            [$"model.layers.0.{module}.{proj}.lora_A.weight"] = (new float[8], new[] { 2, 4 }),
            [$"model.layers.0.{module}.{proj}.lora_B.weight"] = (new float[6], new[] { 3, 2 }),
        });
    }

    static string MakeTempDir()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-peft-tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static void TryDelete(string dir)
    {
        try { if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true); } catch { }
    }

    // x[1,in] * m[in,out] => [1,out]
    static float[] RowVecMatMul(float[] x, float[] m, int cols)
    {
        int rows = x.Length;
        var result = new float[cols];
        for (int c = 0; c < cols; c++)
        {
            float sum = 0f;
            for (int r = 0; r < rows; r++)
                sum += x[r] * m[r * cols + c];
            result[c] = sum;
        }
        return result;
    }

    // Computes A_peft^T([in,r]) * B_peft^T([r,out]) = (A_peft[r,in])^T * (B_peft[out,r])^T => [in,out]
    static float[] MatMulAT_B(float[] peftA, float[] peftB, int rank, int inF, int outF)
    {
        // A_niv[in,r] = transpose(peftA[r,in])
        var aNiv = new float[inF * rank];
        for (int r = 0; r < rank; r++)
            for (int c = 0; c < inF; c++)
                aNiv[c * rank + r] = peftA[r * inF + c];

        // B_niv[r,out] = transpose(peftB[out,r])
        var bNiv = new float[rank * outF];
        for (int r = 0; r < outF; r++)
            for (int c = 0; c < rank; c++)
                bNiv[c * outF + r] = peftB[r * rank + c];

        // multiply [in,r] * [r,out]
        var result = new float[inF * outF];
        for (int i = 0; i < inF; i++)
            for (int o = 0; o < outF; o++)
            {
                float sum = 0f;
                for (int k = 0; k < rank; k++)
                    sum += aNiv[i * rank + k] * bNiv[k * outF + o];
                result[i * outF + o] = sum;
            }
        return result;
    }
}

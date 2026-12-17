using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using NUnit.Framework;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public class LlamaCausalLMTests
{
    // No global Grad() scope: inference-by-default is the model contract.

    static LlamaForCausalLM<float> TinyModel()
        => new(vocabSize: 128, hiddenSize: 32, numHiddenLayers: 2, numHeads: 4, numKeyValueHeads: 2,
            intermediateSize: 64, rmsNormEps: 1e-5f, maxPositionEmbeddings: 32, ropeTheta: 10000f);

    [Test]
    public void Inference_OutsideGrad_ProducesLogitsAndBuildsNoGraph()
    {
        using var model = TinyModel();
        int[] tokens = [1, 12, 45, 78, 99];

        // Token IDs are exact integers, but the Forward(int[]) overload takes the int array.
        var logits = model.Forward(tokens);

        Assert.That(logits.Rank, Is.EqualTo(2));
        Assert.That(logits.Shape[0], Is.EqualTo(tokens.Length));
        Assert.That(logits.Shape[1], Is.EqualTo(128)); // vocab size
        Assert.That(logits.IsLeaf, Is.True, "Causal LM inference outside Grad() must not build graph nodes.");
        for (int i = 0; i < logits.Length; i++)
            Assert.That(float.IsFinite(logits[i]), Is.True, $"Logit[{i}] must be finite.");
    }

    [Test]
    public void Forward_InsideGrad_AccumulatesGradientsOnEmbedding()
    {
        using var gradScope = GradientUtils.Grad();
        using var model = TinyModel();
        int[] tokens = [1, 12, 45, 78, 99];

        var logits = model.Forward(tokens);
        var loss = ReverseGradOperations.Sum(logits);
        loss.Backward();

        Assert.That(model.Embed.Weight!.Tensor.Grad, Is.Not.Null);
        Assert.That(model.Embed.Weight!.Tensor.Grad!.Length, Is.EqualTo(128 * 32));
        foreach (var g in model.Embed.Weight!.Tensor.Grad!)
            Assert.That(float.IsNaN(g) || float.IsInfinity(g), Is.False, "Embedding gradient must be finite.");
    }

    [Test]
    public void Forward_TiedHeadHasNoSeparateLmHead()
    {
        // The tied LM head must not add a second copy of the vocab weight. The only
        // vocabulary-sized ([vocab, hidden]) parameter is the embedding, which is reused for
        // the output projection. Verify no parameter name references a distinct lm_head and
        // that exactly one embedding-shaped parameter exists.
        using var model = TinyModel();
        var state = model.StateDict();

        Assert.That(state.Any(kv => kv.Key.Contains("lm_head", StringComparison.OrdinalIgnoreCase)), Is.False,
            "A tied LM head must not introduce a separate lm_head parameter.");

        int embeddingSized = state.Values.Count(t => t.Shape.Length == 2 && t.Shape[0] == 128 && t.Shape[1] == 32);
        Assert.That(embeddingSized, Is.EqualTo(1),
            "Exactly one [vocab, hidden]-shaped parameter (the embedding, shared as the LM head) must exist.");
    }

    [Test]
    public void AttachLora_DefaultTargets_QAndV_AttachesPerLayerAdapters()
    {
        using var model = TinyModel();
        var adapters = model.AttachLora();

        Assert.That(adapters.Count, Is.EqualTo(4));
        Assert.That(model.layers[0].Attention.QAdapter, Is.Not.Null);
        Assert.That(model.layers[0].Attention.VAdapter, Is.Not.Null);
        Assert.That(model.layers[0].Attention.KAdapter, Is.Null);
        Assert.That(model.layers[0].Attention.OAdapter, Is.Null);
        Assert.That(model.layers[0].GateAdapter, Is.Null);
        Assert.That(model.layers[0].HasAdapter, Is.True);
    }

    [Test]
    public void AttachLora_FFN_AddsGateUpDownAdapters()
    {
        using var model = TinyModel();
        var adapters = model.AttachLora(targets: LlamaLoRATarget.FFN);

        Assert.That(adapters.Count, Is.EqualTo(6));
        Assert.That(model.layers[0].GateAdapter, Is.Not.Null);
        Assert.That(model.layers[0].UpAdapter, Is.Not.Null);
        Assert.That(model.layers[0].DownAdapter, Is.Not.Null);
    }

    [Test]
    public void AttachLora_StringTargets_Qv_MatchesEnum()
    {
        using var model = TinyModel();
        var adapters = model.AttachLora(["q", "v"], rank: 8, alpha: 16f);

        var expected = TinyModel();
        var expectedAdapters = expected.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank: 8, alpha: 16f);

        Assert.That(adapters.Count, Is.EqualTo(expectedAdapters.Count));
        Assert.That(model.layers[0].Attention.QAdapter, Is.Not.Null);
        Assert.That(model.layers[0].Attention.VAdapter, Is.Not.Null);
        Assert.That(model.layers[0].Attention.KAdapter, Is.Null);
        Assert.That(model.layers[0].Attention.OAdapter, Is.Null);
        Assert.That(model.layers[0].GateAdapter, Is.Null);
        for (int i = 0; i < adapters.Count; i++)
        {
            Assert.That(adapters[i].Rank, Is.EqualTo(expectedAdapters[i].Rank));
            Assert.That(adapters[i].A.Tensor.Shape, Is.EqualTo(expectedAdapters[i].A.Tensor.Shape));
            Assert.That(adapters[i].B.Tensor.Shape, Is.EqualTo(expectedAdapters[i].B.Tensor.Shape));
        }

        expected.Dispose();
    }

    [Test]
    public void AttachLora_StringTargets_Ffn_AllThree_AttachesGateUpDown()
    {
        using var model = TinyModel();
        var adapters = model.AttachLora(["gate", "up", "down"], rank: 4, alpha: 8f);

        Assert.That(adapters.Count, Is.EqualTo(6));
        Assert.That(model.layers[0].GateAdapter, Is.Not.Null);
        Assert.That(model.layers[0].UpAdapter, Is.Not.Null);
        Assert.That(model.layers[0].DownAdapter, Is.Not.Null);
        Assert.That(model.layers[0].Attention.QAdapter, Is.Null);
    }

    [Test]
    public void AttachLora_Artifact_AttachesAndApplies()
    {
        using var model = TinyModel();
        var attached = model.AttachLora(["q", "v"], rank: 4, alpha: 8f);

        var slots = new List<LoraAdapterSlotData>(attached.Count);
        for (int i = 0; i < attached.Count; i++)
        {
            var adapter = attached[i];
            var a = new float[adapter.A.Tensor.Length];
            var b = new float[adapter.B.Tensor.Length];
            // deterministic non-zero payload so apply actually changes weights
            for (int j = 0; j < a.Length; j++) a[j] = (j + 1) * 0.001f;
            for (int j = 0; j < b.Length; j++) b[j] = (j + 1) * 0.002f;
            var layer = i / 2;
            var target = i % 2 == 0 ? "q" : "v";
            slots.Add(new LoraAdapterSlotData(i, layer, target, adapter.Base.InFeatures, adapter.Base.OutFeatures, a, b));
        }

        var temp = Path.Combine(Path.GetTempPath(), $"nivara-lora-test-{Guid.NewGuid():N}.nva");
        try
        {
            LoraAdapterIO.Save(temp, "test-base", rank: 4, alpha: 8f, targets: ["q", "v"], slots: slots);
            var artifact = LoraAdapterIO.Load(temp);

            using var targetModel = TinyModel();
            var targetAdapters = targetModel.AttachLora(artifact);

            Assert.That(targetAdapters.Count, Is.EqualTo(attached.Count));

            LoraCpuApplier.Apply(targetAdapters, artifact);

            // Applied weights should match the artifact payload.
            for (int i = 0; i < targetAdapters.Count; i++)
            {
                for (int j = 0; j < slots[i].A.Length; j++)
                    Assert.That(targetAdapters[i].A.Tensor[j], Is.EqualTo(slots[i].A[j]).Within(1e-6f));
                for (int j = 0; j < slots[i].B.Length; j++)
                    Assert.That(targetAdapters[i].B.Tensor[j], Is.EqualTo(slots[i].B[j]).Within(1e-6f));
            }
        }
        finally
        {
            if (File.Exists(temp)) File.Delete(temp);
        }
    }

    [Test]
    public void AttachLora_PartialFfnTarget_ThrowsArgumentException()
    {
        using var model = TinyModel();

        var ex = Assert.Throws<ArgumentException>(() => model.AttachLora(["gate", "up"], rank: 4, alpha: 8f));

        Assert.That(ex!.Message, Does.Contain("gate,up,down"));
    }

    [Test]
    public void AttachLora_PartialFfnArtifact_ThrowsArgumentException()
    {
        using var model = TinyModel();
        var temp = Path.Combine(Path.GetTempPath(), $"nivara-lora-test-{Guid.NewGuid():N}.nva");
        try
        {
            LoraAdapterIO.Save(temp, "test-base", rank: 2, alpha: 4f, targets: ["gate"],
                slots: [new LoraAdapterSlotData(0, 0, "gate", 4, 3, new float[8], new float[6])]);
            var artifact = LoraAdapterIO.Load(temp);

            var ex = Assert.Throws<ArgumentException>(() => model.AttachLora(artifact));

            Assert.That(ex!.Message, Does.Contain("Partial FFN"));
            Assert.That(ex!.Message, Does.Contain("gate,up,down"));
        }
        finally
        {
            if (File.Exists(temp)) File.Delete(temp);
        }
    }

    [Test]
    public void AttachLora_UnknownTarget_ThrowsArgumentException()
    {
        using var model = TinyModel();

        var ex = Assert.Throws<ArgumentException>(() => model.AttachLora(["q", "banana"], rank: 4, alpha: 8f));

        Assert.That(ex!.Message, Does.Contain("Unknown LoRA target").Or.Contain("banana"));
    }

    [Test]
    public void AttachLora_CalledTwice_ThrowsAndKeepsExistingAdapters()
    {
        using var model = TinyModel();
        var first = model.AttachLora();
        var qAdapter = model.layers[0].Attention.QAdapter;

        var ex = Assert.Throws<InvalidOperationException>(() => model.AttachLora());

        Assert.That(ex!.Message, Does.Contain("already has LoRA adapters").Or.Contain("single-shot"));
        Assert.That(model.layers[0].Attention.QAdapter, Is.SameAs(qAdapter));
        Assert.That(first.Count, Is.EqualTo(4));
    }

    [Test]
    public void ExportToTensorDict_TemplateMissingModelKey_Throws()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template.Remove("model.layers.0.self_attn.q_proj.weight");

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("model.layers.0.self_attn.q_proj.weight"));
        Assert.That(ex.Message, Does.Contain("missing"));
    }

    [Test]
    public void ExportToTensorDict_TemplateShapeMismatch_Throws()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template["model.layers.0.self_attn.q_proj.weight"] = (new float[32 * 32], [64, 16]);

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("model.layers.0.self_attn.q_proj.weight"));
        Assert.That(ex.Message, Does.Contain("shape mismatch"));
    }

    [Test]
    public void ExportToTensorDict_TemplateOnlyKey_Throws()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template["model.extra.weight"] = (new float[32], [32]);

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("template-only"));
        Assert.That(ex.Message, Does.Contain("model.extra.weight"));
    }

    [Test]
    public void ExportToTensorDict_TemplateNullPayload_Throws()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template["model.norm.weight"] = ((float[])null!, [32]);

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("model.norm.weight"));
        Assert.That(ex.Message, Does.Contain("no template payload"));
    }

    [Test]
    public void ExportToTensorDict_TemplatePayloadLengthMismatch_Throws()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template["model.norm.weight"] = (new float[16], [32]);

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("model.norm.weight"));
        Assert.That(ex.Message, Does.Contain("payload length"));
    }

    [Test]
    public void ExportToTensorDict_TiedLmHead_DerivesFromEmbedding()
    {
        using var model = TinyModel();
        var template = TinyTemplate();
        template["lm_head.weight"] = (new float[128 * 32], [128, 32]);

        var exported = model.ExportToTensorDict(template);

        Assert.That(exported["lm_head.weight"].Shape, Is.EqualTo(new[] { 128, 32 }));
        Assert.That(exported["lm_head.weight"].Data, Is.EqualTo(exported["model.embed_tokens.weight"].Data));
        Assert.That(exported["lm_head.weight"].Data.Any(v => v != 0f), Is.True);
    }

    [Test]
    public void ExportToTensorDict_UntiedLmHeadTemplateOnlyKey_Throws()
    {
        using var model = new LlamaForCausalLM<float>(vocabSize: 32, hiddenSize: 16, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2,
            intermediateSize: 24, maxPositionEmbeddings: 16, tieWordEmbeddings: false);
        var template = TinyTemplate(vocab: 32, hidden: 16, intermediate: 24, layers: 1, numHeads: 2, numKeyValueHeads: 2);
        template["lm_head.weight"] = (new float[32 * 16], [32, 16]);

        var ex = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));

        Assert.That(ex!.Message, Does.Contain("lm_head.weight"));
        Assert.That(ex.Message, Does.Contain("not tied"));
    }

    [Test]
    public void ExportToTensorDict_QkvBiasModel_RequiresBiasKeys()
    {
        using var model = new LlamaForCausalLM<float>(vocabSize: 16, hiddenSize: 8, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2,
            intermediateSize: 12, maxPositionEmbeddings: 8, qkvBias: true);
        var template = TinyTemplate(vocab: 16, hidden: 8, intermediate: 12, layers: 1, numHeads: 2, numKeyValueHeads: 2);

        var missing = Assert.Throws<InvalidOperationException>(() => model.ExportToTensorDict(template));
        Assert.That(missing!.Message, Does.Contain("self_attn.q_proj.bias"));
        Assert.That(missing.Message, Does.Contain("self_attn.k_proj.bias"));
        Assert.That(missing.Message, Does.Contain("self_attn.v_proj.bias"));

        template["model.layers.0.self_attn.q_proj.bias"] = (new float[8], [8]);
        template["model.layers.0.self_attn.k_proj.bias"] = (new float[8], [8]);
        template["model.layers.0.self_attn.v_proj.bias"] = (new float[8], [8]);

        var exported = model.ExportToTensorDict(template);

        Assert.That(exported["model.layers.0.self_attn.q_proj.bias"].Shape, Is.EqualTo(new[] { 8 }));
        Assert.That(exported.Keys, Does.Not.Contain("model.layers.0.self_attn.o_proj.bias"));
    }

    [Test]
    public void AdapterParameterCount_DefaultQAndV_MatchesTinyModelShape()
    {
        using var model = TinyModel();

        Assert.That(model.AdapterParameterCount(), Is.EqualTo(1792));
    }

    [Test]
    public void MergeAllAdapters_Qv_MatchesUnmergedLogitsAndMergesEverySlot()
    {
        var temp = Path.Combine(Path.GetTempPath(), $"nivara-lora-merge-{Guid.NewGuid():N}.nva");
        try
        {
            var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
            var artifact = LoraMergeTestKit.CreateArtifact(temp, ["q", "v"]);
            using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
            var adapters = model.AttachLora(["q", "v"], LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
            LoraCpuApplier.Apply(adapters, artifact);

            var before = model.Forward(LoraMergeTestKit.Prompt);
            Assert.That(adapters.Any(a => a.IsMerged), Is.False, "Attached adapters must start unmerged.");

            model.MergeAllAdapters();

            Assert.That(adapters.All(a => a.IsMerged), Is.True, "Every q/v adapter must be merged.");
            foreach (var layer in model.layers)
            {
                Assert.That(layer.Attention.QAdapter is LoRALinear<float, float> { IsMerged: true }, Is.True);
                Assert.That(layer.Attention.VAdapter is LoRALinear<float, float> { IsMerged: true }, Is.True);
                Assert.That(layer.Attention.KAdapter, Is.Null);
                Assert.That(layer.Attention.OAdapter, Is.Null);
                Assert.That(layer.GateAdapter, Is.Null);
                Assert.That(layer.UpAdapter, Is.Null);
                Assert.That(layer.DownAdapter, Is.Null);
            }

            var after = model.Forward(LoraMergeTestKit.Prompt);
            LoraMergeTestKit.AssertLogitsClose(before, after, absTolerance: 1e-6f, relTolerance: 1e-6f,
                "MergeAllAdapters must preserve q/v logits");

            var exported = model.ExportToTensorDict(baseTensors);
            var mergedKeys = new HashSet<string>(StringComparer.Ordinal);
            foreach (var slot in artifact.Slots)
            {
                string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
                mergedKeys.Add(key);
                var expected = LoraMergeTestKit.ExpectedMergedWeight(
                    baseTensors[key].Data, slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
                LoraMergeTestKit.AssertWeightsClose(exported[key].Data, expected, 0f,
                    $"{key} must equal W_base + (alpha/rank) * A @ B");
            }

            foreach (var (key, value) in baseTensors)
            {
                if (mergedKeys.Contains(key)) continue;
                Assert.That(exported[key].Data, Is.EqualTo(value.Data), $"{key} must be unchanged.");
            }

            model.MergeAllAdapters();
            var afterSecond = model.Forward(LoraMergeTestKit.Prompt);
            LoraMergeTestKit.AssertLogitsClose(before, afterSecond, absTolerance: 1e-6f, relTolerance: 1e-6f,
                "a repeated MergeAllAdapters must be idempotent");
        }
        finally
        {
            if (File.Exists(temp)) File.Delete(temp);
        }
    }

    [Test]
    public void MergeAllAdapters_Ffn_MatchesUnmergedLogitsAndMergesEverySlot()
    {
        var temp = Path.Combine(Path.GetTempPath(), $"nivara-lora-merge-{Guid.NewGuid():N}.nva");
        try
        {
            var targets = new[] { "gate", "up", "down" };
            var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
            var artifact = LoraMergeTestKit.CreateArtifact(temp, targets);
            using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
            var adapters = model.AttachLora(targets, LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
            LoraCpuApplier.Apply(adapters, artifact);

            var before = model.Forward(LoraMergeTestKit.Prompt);
            Assert.That(adapters.Any(a => a.IsMerged), Is.False, "Attached adapters must start unmerged.");

            model.MergeAllAdapters();

            Assert.That(adapters.All(a => a.IsMerged), Is.True, "Every FFN adapter must be merged.");
            foreach (var layer in model.layers)
            {
                Assert.That(layer.GateAdapter is LoRALinear<float, float> { IsMerged: true }, Is.True);
                Assert.That(layer.UpAdapter is LoRALinear<float, float> { IsMerged: true }, Is.True);
                Assert.That(layer.DownAdapter is LoRALinear<float, float> { IsMerged: true }, Is.True);
                Assert.That(layer.Attention.QAdapter, Is.Null);
                Assert.That(layer.Attention.KAdapter, Is.Null);
                Assert.That(layer.Attention.VAdapter, Is.Null);
                Assert.That(layer.Attention.OAdapter, Is.Null);
            }

            var after = model.Forward(LoraMergeTestKit.Prompt);
            LoraMergeTestKit.AssertLogitsClose(before, after, absTolerance: 1e-6f, relTolerance: 1e-6f,
                "MergeAllAdapters must preserve FFN logits");

            var exported = model.ExportToTensorDict(baseTensors);
            var mergedKeys = new HashSet<string>(StringComparer.Ordinal);
            foreach (var slot in artifact.Slots)
            {
                string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
                mergedKeys.Add(key);
                var expected = LoraMergeTestKit.ExpectedMergedWeight(
                    baseTensors[key].Data, slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
                LoraMergeTestKit.AssertWeightsClose(exported[key].Data, expected, 0f,
                    $"{key} must equal W_base + (alpha/rank) * A @ B");
            }

            foreach (var (key, value) in baseTensors)
            {
                if (mergedKeys.Contains(key)) continue;
                Assert.That(exported[key].Data, Is.EqualTo(value.Data), $"{key} must be unchanged.");
            }
        }
        finally
        {
            if (File.Exists(temp)) File.Delete(temp);
        }
    }

    static Dictionary<string, (float[] Data, int[] Shape)> TinyTemplate(
        int vocab = 128,
        int hidden = 32,
        int intermediate = 64,
        int layers = 2,
        int numHeads = 4,
        int numKeyValueHeads = 2)
    {
        int kvOut = hidden / numHeads * numKeyValueHeads;
        var t = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = (new float[vocab * hidden], [vocab, hidden]),
            ["model.norm.weight"] = (new float[hidden], [hidden]),
        };

        for (int i = 0; i < layers; i++)
        {
            string p = $"model.layers.{i}";
            t[$"{p}.self_attn.q_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.k_proj.weight"] = (new float[kvOut * hidden], [kvOut, hidden]);
            t[$"{p}.self_attn.v_proj.weight"] = (new float[kvOut * hidden], [kvOut, hidden]);
            t[$"{p}.self_attn.o_proj.weight"] = (new float[hidden * hidden], [hidden, hidden]);
            t[$"{p}.mlp.gate_proj.weight"] = (new float[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.up_proj.weight"] = (new float[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.down_proj.weight"] = (new float[hidden * intermediate], [hidden, intermediate]);
            t[$"{p}.input_layernorm.weight"] = (new float[hidden], [hidden]);
            t[$"{p}.post_attention_layernorm.weight"] = (new float[hidden], [hidden]);
        }

        return t;
    }
}

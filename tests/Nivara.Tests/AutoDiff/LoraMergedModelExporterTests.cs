using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.IO;
using NUnit.Framework;
using System.Buffers.Binary;
using System.Numerics;

namespace Nivara.Tests.AutoDiff;

[TestFixture]
public sealed class LoraMergedModelExporterTests
{
    [Test]
    public void SaveMergedSafeTensors_Qv_ExportsExactMergedWeights()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);
        using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");

        LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        var loaded = SafeTensorsReader.Read<float>(outPath);
        Assert.That(loaded.Keys, Is.EquivalentTo(baseTensors.Keys));

        var mergedKeys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var slot in artifact.Slots)
        {
            string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
            mergedKeys.Add(key);
            var expected = LoraMergeTestKit.ExpectedMergedWeight(
                baseTensors[key].Data, slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
            LoraMergeTestKit.AssertWeightsClose(loaded[key].Data, expected, 0f,
                $"{key} must equal W_base + (alpha/rank) * A @ B");
            Assert.That(loaded[key].Data, Is.Not.EqualTo(baseTensors[key].Data), $"{key} must change.");
        }

        foreach (var (key, value) in baseTensors)
        {
            if (mergedKeys.Contains(key)) continue;
            Assert.That(loaded[key].Data, Is.EqualTo(value.Data), $"{key} must be unchanged.");
        }
    }

    [Test]
    public void SaveMergedSafeTensors_Qv_ExportedModelLogitsMatchAdaptedModel()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);

        using var adapted = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var adapters = adapted.AttachLora(["q", "v"], LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
        LoraCpuApplier.Apply(adapters, artifact);
        var expected = adapted.Forward(LoraMergeTestKit.Prompt);

        using var exportModel = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");
        LoraMergedModelExporter.SaveMergedSafeTensors(exportModel, artifact, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        var loadedTensors = SafeTensorsLoader.Read<float>(outPath);
        using var loaded = LoraMergeTestKit.LoadModel<float, float>(loadedTensors);
        var actual = loaded.Forward(LoraMergeTestKit.Prompt);

        LoraMergeTestKit.AssertLogitsClose(expected, actual, absTolerance: 1e-6f, relTolerance: 1e-6f,
            "exported merged model logits must match the adapted-unmerged model");
    }

    [Test]
    public void SaveMergedSafeTensors_Ffn_ExportsExactMergedWeightsAndLogitParity()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var targets = new[] { "gate", "up", "down" };
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), targets);

        using var adapted = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var adapters = adapted.AttachLora(targets, LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
        LoraCpuApplier.Apply(adapters, artifact);
        var expected = adapted.Forward(LoraMergeTestKit.Prompt);

        using var exportModel = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");
        LoraMergedModelExporter.SaveMergedSafeTensors(exportModel, artifact, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: targets);

        var loaded = SafeTensorsReader.Read<float>(outPath);
        var mergedKeys = new HashSet<string>(StringComparer.Ordinal);
        foreach (var slot in artifact.Slots)
        {
            string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
            mergedKeys.Add(key);
            var expectedWeight = LoraMergeTestKit.ExpectedMergedWeight(
                baseTensors[key].Data, slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
            LoraMergeTestKit.AssertWeightsClose(loaded[key].Data, expectedWeight, 0f,
                $"{key} must equal W_base + (alpha/rank) * A @ B");
        }

        foreach (var (key, value) in baseTensors)
        {
            if (mergedKeys.Contains(key)) continue;
            Assert.That(loaded[key].Data, Is.EqualTo(value.Data), $"{key} must be unchanged.");
        }

        using var reloaded = LoraMergeTestKit.LoadModel<float, float>(loaded);
        var actual = reloaded.Forward(LoraMergeTestKit.Prompt);
        LoraMergeTestKit.AssertLogitsClose(expected, actual, absTolerance: 1e-6f, relTolerance: 1e-6f,
            "exported FFN-merged model logits must match the adapted-unmerged model");
    }

    [Test]
    public void SaveMergedSafeTensors_PathOverload_NivaraArtifact_RoutesThroughLoadAuto()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var adapterPath = ws.PathOf("adapter.nva");
        var artifact = LoraMergeTestKit.CreateArtifact(adapterPath, ["q", "v"]);
        using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");

        LoraMergedModelExporter.SaveMergedSafeTensors(model, adapterPath, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        var loaded = SafeTensorsReader.Read<float>(outPath);
        foreach (var slot in artifact.Slots)
        {
            string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
            var expected = LoraMergeTestKit.ExpectedMergedWeight(
                baseTensors[key].Data, slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
            LoraMergeTestKit.AssertWeightsClose(loaded[key].Data, expected, 0f,
                $"{key} must match the artifact-overload merge");
        }
    }

    [Test]
    public void SaveMergedSafeTensors_PathOverload_PeftDirectory_RoutesThroughLoadAuto()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);
        var peftDirectory = ws.PathOf("peft-adapter");
        PeftLoraAdapterIO.Save(artifact, peftDirectory, PeftLoraWeightDType.Float32);

        using var adapted = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var adapters = adapted.AttachLora(["q", "v"], LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
        LoraCpuApplier.Apply(adapters, artifact);
        var expected = adapted.Forward(LoraMergeTestKit.Prompt);

        using var exportModel = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");
        LoraMergedModelExporter.SaveMergedSafeTensors(exportModel, peftDirectory, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        var loadedTensors = SafeTensorsLoader.Read<float>(outPath);
        using var reloaded = LoraMergeTestKit.LoadModel<float, float>(loadedTensors);
        var actual = reloaded.Forward(LoraMergeTestKit.Prompt);

        LoraMergeTestKit.AssertLogitsClose(expected, actual, absTolerance: 1e-6f, relTolerance: 1e-6f,
            "a PEFT-directory adapter must merge to the same model as the canonical artifact");
    }

    [Test]
    public void SaveMergedSafeTensors_HalfWeights_MergedLogitsMatchAdaptedModel()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<Half>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);

        using var adapted = LoraMergeTestKit.LoadModel<float, Half>(baseTensors);
        var adapters = adapted.AttachLora(["q", "v"], LoraMergeTestKit.Rank, LoraMergeTestKit.Alpha);
        LoraCpuApplier.Apply(adapters, artifact);
        var expected = adapted.Forward(LoraMergeTestKit.Prompt);

        using var exportModel = LoraMergeTestKit.LoadModel<float, Half>(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");
        LoraMergedModelExporter.SaveMergedSafeTensors(exportModel, artifact, baseTensors, outPath,
            expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);

        Assert.That(SafeTensorsLoader.ReadDtypes(outPath).Values, Has.All.EqualTo("F16"));
        var metadata = SafeTensorsReader.ReadMetadata(outPath);
        Assert.That(metadata["nivara.provenance.kind"], Is.EqualTo("lora_merged"));
        Assert.That(metadata["nivara.adapter.rank"], Is.EqualTo("2"));
        Assert.That(metadata["nivara.adapter.alpha"], Is.EqualTo("5"));

        var loadedTensors = SafeTensorsLoader.Read<Half>(outPath);
        using var reloaded = LoraMergeTestKit.LoadModel<float, Half>(loadedTensors);
        var actual = reloaded.Forward(LoraMergeTestKit.Prompt);

        // Half stores the merged weight, so the delta and the sum are each rounded to F16.
        // The bound is well above that storage noise and still catches a wrong scale or transpose.
        LoraMergeTestKit.AssertLogitsClose(expected, actual, absTolerance: 2e-4f, relTolerance: 1e-5f,
            "Half-storage merged model logits must match the adapted-unmerged model");

        foreach (var slot in artifact.Slots)
        {
            string key = LoraMergeTestKit.WeightKey(slot.Layer, slot.Target);
            var expectedWeight = LoraMergeTestKit.ExpectedMergedWeight(
                LoraMergeTestKit.ToFloat(baseTensors[key].Data), slot.OutFeatures, slot.InFeatures, slot.A, slot.B);
            LoraMergeTestKit.AssertWeightsClose(loadedTensors[key].Data, expectedWeight, 1e-4f,
                $"{key} must match W_base + (alpha/rank) * A @ B within Half storage rounding");
        }
    }

    [Test]
    public void SaveMergedSafeTensors_UnsupportedWeightDtype_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<double>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<double>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(template);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<NotSupportedException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("Double"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(template)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_MissingModelOwnedKey_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var validTemplate = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(validTemplate);
        var template = CloneTemplate(validTemplate);
        template.Remove("model.layers.0.self_attn.q_proj.weight");
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("model.layers.0.self_attn.q_proj.weight"));
        Assert.That(ex.Message, Does.Contain("missing"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(validTemplate)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_TemplateShapeMismatch_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var validTemplate = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(validTemplate);
        var template = CloneTemplate(validTemplate);
        template["model.layers.0.self_attn.q_proj.weight"] = (new float[16], [8, 2]);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("model.layers.0.self_attn.q_proj.weight"));
        Assert.That(ex.Message, Does.Contain("shape mismatch"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(validTemplate)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_TemplateOnlyKey_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var validTemplate = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(validTemplate);
        var template = CloneTemplate(validTemplate);
        template["model.extra.weight"] = (new float[4], [4]);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("template-only"));
        Assert.That(ex.Message, Does.Contain("model.extra.weight"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(validTemplate)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_TiedLmHead_DerivedFromEmbedding()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        template["lm_head.weight"] = (new float[8 * 4], [8, 4]);
        var before = model.ExportToTensorDict(CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1));
        var outPath = ws.PathOf("merged.safetensors");

        LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath);

        var loaded = SafeTensorsReader.Read<float>(outPath);
        Assert.That(loaded["lm_head.weight"].Shape, Is.EqualTo(new[] { 8, 4 }));
        Assert.That(loaded["lm_head.weight"].Data, Is.EqualTo(loaded["model.embed_tokens.weight"].Data));
        Assert.That(loaded["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.Not.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
    }

    [Test]
    public void SaveMergedSafeTensors_PathOverload_ExpectedBaseModelIdMismatch_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var adapterPath = ws.PathOf("adapter.nva");
        CreateAdapter(adapterPath, baseModelId: "other/base");
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(template);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(
            model, adapterPath, template, outPath, expectedBaseModelId: "test/base"));

        Assert.That(ex!.Message, Does.Contain("test/base"));
        Assert.That(ex.Message, Does.Contain("other/base"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(template)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_ExpectedTargetsMismatch_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(template);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(
            model, artifact, template, outPath, expectedTargets: ["q", "k"]));

        Assert.That(ex!.Message, Does.Contain("targets"));
        Assert.That(ex.Message, Does.Contain("q, k"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(template)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_AdapterModelMismatch_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var adapterPath = ws.PathOf("adapter.nva");
        LoraAdapterIO.Save(adapterPath, "test/base", rank: 2, alpha: 2f, targets: ["q", "v"],
        [
            new LoraAdapterSlotData(0, 0, "q", 4, 8, new float[4 * 2], new float[2 * 8]),
            new LoraAdapterSlotData(1, 0, "v", 4, 8, new float[4 * 2], new float[2 * 8])
        ]);
        var artifact = LoraAdapterIO.Load(adapterPath);
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var before = model.ExportToTensorDict(template);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("feature mismatch"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(template)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_RepeatedExport_ThrowsWithoutDoubleMerge()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        var firstPath = ws.PathOf("merged.safetensors");

        LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, firstPath);
        var afterFirst = model.ExportToTensorDict(CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1));
        var secondPath = ws.PathOf("merged-second.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, secondPath));

        Assert.That(ex!.Message, Does.Contain("already has LoRA adapters").Or.Contain("single-shot"));
        Assert.That(File.Exists(secondPath), Is.False);
        var afterSecond = model.ExportToTensorDict(CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1));
        Assert.That(afterSecond["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(afterFirst["model.layers.0.self_attn.q_proj.weight"].Data));
        Assert.That(afterSecond["model.layers.0.self_attn.v_proj.weight"].Data,
            Is.EqualTo(afterFirst["model.layers.0.self_attn.v_proj.weight"].Data));
    }

    [Test]
    public void SaveMergedSafeTensors_PreexistingAdapters_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var artifact = CreateAdapter(ws.PathOf("adapter.nva"));
        using var model = new LlamaForCausalLM<float>(vocabSize: 8, hiddenSize: 4, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 6, maxPositionEmbeddings: 8);
        var template = CreateTemplate<float>(vocab: 8, hidden: 4, intermediate: 6, layers: 1);
        model.AttachLora(["q", "v"], rank: 2, alpha: 2f);
        var before = model.ExportToTensorDict(template);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<InvalidOperationException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, template, outPath));

        Assert.That(ex!.Message, Does.Contain("already has LoRA adapters").Or.Contain("single-shot"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(template)["model.layers.0.self_attn.q_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.self_attn.q_proj.weight"].Data));
    }

    [Test]
    public void SaveMergedSafeTensors_PartialFfnArtifact_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["gate"]);
        using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var before = model.ExportToTensorDict(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<ArgumentException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(
            model, artifact, baseTensors, outPath, expectedBaseModelId: "test/base"));

        Assert.That(ex!.Message, Does.Contain("gate,up,down"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(baseTensors)["model.layers.0.mlp.gate_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.mlp.gate_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_PartialFfnArtifactPathOverload_ThrowsBeforeMutation()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var adapterPath = ws.PathOf("adapter.nva");
        LoraMergeTestKit.CreateArtifact(adapterPath, ["gate"]);
        using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
        var before = model.ExportToTensorDict(baseTensors);
        var outPath = ws.PathOf("merged.safetensors");

        var ex = Assert.Throws<ArgumentException>(() => LoraMergedModelExporter.SaveMergedSafeTensors(
            model, adapterPath, baseTensors, outPath, expectedBaseModelId: "test/base"));

        Assert.That(ex!.Message, Does.Contain("gate,up,down"));
        Assert.That(File.Exists(outPath), Is.False);
        Assert.That(model.ExportToTensorDict(baseTensors)["model.layers.0.mlp.gate_proj.weight"].Data,
            Is.EqualTo(before["model.layers.0.mlp.gate_proj.weight"].Data));
        Assert.DoesNotThrow(() => model.AttachLora());
    }

    [Test]
    public void SaveMergedSafeTensors_PathAndArtifactOverloads_WriteProvenanceMetadata()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var adapterPath = ws.PathOf("adapter.nva");
        var artifact = LoraMergeTestKit.CreateArtifact(adapterPath, ["q", "v"]);
        var pathOut = ws.PathOf("merged-path.safetensors");
        var artifactOut = ws.PathOf("merged-artifact.safetensors");

        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, adapterPath, baseTensors, pathOut,
                expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);
        }

        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, artifactOut,
                expectedBaseModelId: "test/base", expectedTargets: ["q", "v"]);
        }

        var pathMetadata = SafeTensorsReader.ReadMetadata(pathOut);
        Assert.That(pathMetadata.Keys, Is.EquivalentTo(new[]
        {
            "nivara.provenance.kind",
            "nivara.provenance.version",
            "nivara.base_model_id",
            "nivara.adapter.format",
            "nivara.adapter.kind",
            "nivara.adapter.version",
            "nivara.adapter.rank",
            "nivara.adapter.alpha",
            "nivara.adapter.targets",
            "nivara.adapter.content_sha256",
            "nivara.adapter.source",
        }));
        Assert.That(pathMetadata["nivara.provenance.kind"], Is.EqualTo("lora_merged"));
        Assert.That(pathMetadata["nivara.provenance.version"], Is.EqualTo("1"));
        Assert.That(pathMetadata["nivara.base_model_id"], Is.EqualTo("test/base"));
        Assert.That(pathMetadata["nivara.adapter.format"], Is.EqualTo("nivara"));
        Assert.That(pathMetadata["nivara.adapter.kind"], Is.EqualTo("lora_adapter"));
        Assert.That(pathMetadata["nivara.adapter.version"], Is.EqualTo("1"));
        Assert.That(pathMetadata["nivara.adapter.rank"], Is.EqualTo("2"));
        Assert.That(pathMetadata["nivara.adapter.alpha"], Is.EqualTo("5"));
        Assert.That(pathMetadata["nivara.adapter.targets"], Is.EqualTo("[\"q\",\"v\"]"));
        Assert.That(pathMetadata["nivara.adapter.content_sha256"], Does.Match("^[0-9a-f]{64}$"));
        Assert.That(pathMetadata["nivara.adapter.source"], Is.EqualTo("adapter.nva"));

        var artifactMetadata = SafeTensorsReader.ReadMetadata(artifactOut);
        Assert.That(artifactMetadata.ContainsKey("nivara.adapter.source"), Is.False);
        Assert.That(artifactMetadata.Keys, Is.EquivalentTo(pathMetadata.Keys.Where(k => k != "nivara.adapter.source")));
        foreach (string key in artifactMetadata.Keys)
            Assert.That(artifactMetadata[key], Is.EqualTo(pathMetadata[key]), key);

        var loaded = SafeTensorsReader.Read(pathOut);
        Assert.That(loaded.Keys, Is.EquivalentTo(baseTensors.Keys));
        var payloadOnlyPath = ws.PathOf("payload-only.safetensors");
        SafeTensorsWriter.Write(payloadOnlyPath, loaded);
        Assert.That(ReadPayload(pathOut), Is.EqualTo(ReadPayload(payloadOnlyPath)));
    }

    [Test]
    public void SaveMergedSafeTensors_PeftDirectory_WritesBasenameAndCanonicalHash()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);
        var artifactOut = ws.PathOf("merged-artifact.safetensors");
        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, artifactOut);
        }

        var peftDirectory = ws.PathOf("peft-adapter");
        PeftLoraAdapterIO.Save(artifact, peftDirectory, PeftLoraWeightDType.Float32);
        var peftOut = ws.PathOf("merged-peft.safetensors");
        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, peftDirectory, baseTensors, peftOut);
        }

        var artifactMetadata = SafeTensorsReader.ReadMetadata(artifactOut);
        var peftMetadata = SafeTensorsReader.ReadMetadata(peftOut);
        Assert.That(peftMetadata["nivara.adapter.source"], Is.EqualTo("peft-adapter"));
        Assert.That(peftMetadata["nivara.adapter.source"], Does.Not.Contain(ws.Root));
        Assert.That(peftMetadata["nivara.adapter.content_sha256"],
            Is.EqualTo(artifactMetadata["nivara.adapter.content_sha256"]));

        var ggufPath = ws.PathOf("gguf-adapter.gguf");
        GgufLoraAdapterIO.Save(artifact, ggufPath);
        var ggufOut = ws.PathOf("merged-gguf.safetensors");
        using (var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors))
        {
            LoraMergedModelExporter.SaveMergedSafeTensors(model, ggufPath, baseTensors, ggufOut);
        }

        var ggufMetadata = SafeTensorsReader.ReadMetadata(ggufOut);
        Assert.That(ggufMetadata["nivara.adapter.source"], Is.EqualTo("gguf-adapter.gguf"));
        Assert.That(ggufMetadata["nivara.adapter.content_sha256"],
            Is.EqualTo(artifactMetadata["nivara.adapter.content_sha256"]));
    }

    [Test]
    public void SaveMergedSafeTensors_ProvenanceHash_ChangesWithAdapterContentAndIdentity()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<float>();

        LoraAdapterArtifact SaveVariant(string name, float alpha, int rank, string[] targets, bool tweakWeights = false)
        {
            var path = ws.PathOf($"{name}.nva");
            var slots = CreateSlots(targets, rank, scale: 0.01f);
            if (tweakWeights)
                slots[0].A[0] += 0.5f;
            LoraAdapterIO.Save(path, "test/base", rank, alpha, targets, slots);
            return LoraAdapterIO.Load(path);
        }

        static string HashOf(TempWorkspace ws, string name, Dictionary<string, (float[] Data, int[] Shape)> baseTensors,
            LoraAdapterArtifact artifact)
        {
            var outputPath = ws.PathOf($"{name}.safetensors");
            using var model = LoraMergeTestKit.LoadModel<float, float>(baseTensors);
            LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, outputPath);
            var metadata = SafeTensorsReader.ReadMetadata(outputPath);
            Assert.That(metadata.TryGetValue("nivara.adapter.content_sha256", out var hash), Is.True);
            return hash!;
        }

        var baseline = SaveVariant("baseline", 5f, 2, ["q", "v"]);
        var baselineHash = HashOf(ws, "baseline", baseTensors, baseline);
        Assert.That(HashOf(ws, "baseline-repeat", baseTensors, baseline), Is.EqualTo(baselineHash));
        Assert.That(HashOf(ws, "baseline-logical-repeat", baseTensors,
                SaveVariant("baseline-logical-repeat", 5f, 2, ["q", "v"])),
            Is.EqualTo(baselineHash));

        var hashes = new[]
        {
            baselineHash,
            HashOf(ws, "weights", baseTensors, SaveVariant("weights", 5f, 2, ["q", "v"], tweakWeights: true)),
            HashOf(ws, "alpha", baseTensors, SaveVariant("alpha", 4f, 2, ["q", "v"])),
            HashOf(ws, "targets", baseTensors, SaveVariant("targets", 5f, 2, ["q", "k"])),
            HashOf(ws, "rank", baseTensors, SaveVariant("rank", 5f, 3, ["q", "v"])),
        };

        Assert.That(hashes, Has.All.Matches<string>(h => h is not null && System.Text.RegularExpressions.Regex.IsMatch(h, "^[0-9a-f]{64}$")));
        Assert.That(hashes.Distinct().Count(), Is.EqualTo(hashes.Length));
    }

    [Test]
    public void SaveMergedSafeTensors_BF16Weights_WritesMetadataAndPreservesDtypes()
    {
        using var ws = new TempWorkspace();
        var baseTensors = LoraMergeTestKit.CreateBaseTensors<BFloat16>();
        var artifact = LoraMergeTestKit.CreateArtifact(ws.PathOf("adapter.nva"), ["q", "v"]);
        var outPath = ws.PathOf("merged.safetensors");
        using var model = LoraMergeTestKit.LoadModel<float, BFloat16>(baseTensors);

        LoraMergedModelExporter.SaveMergedSafeTensors(model, artifact, baseTensors, outPath);

        var metadata = SafeTensorsReader.ReadMetadata(outPath);
        Assert.That(metadata["nivara.provenance.kind"], Is.EqualTo("lora_merged"));
        Assert.That(metadata["nivara.adapter.targets"], Is.EqualTo("[\"q\",\"v\"]"));
        Assert.That(SafeTensorsReader.ReadDtypes(outPath).Values, Has.All.EqualTo("BF16"));
        Assert.That(SafeTensorsReader.Read<BFloat16>(outPath).Keys, Is.EquivalentTo(baseTensors.Keys));
    }

    static LoraAdapterSlotData[] CreateSlots(IReadOnlyList<string> targets, int rank, float scale)
    {
        var slots = new List<LoraAdapterSlotData>();
        int index = 0;
        for (int layer = 0; layer < LoraMergeTestKit.Layers; layer++)
        {
            foreach (string target in targets)
            {
                var (inFeatures, outFeatures) = LoraMergeTestKit.ShapeOf(target);
                var a = new float[inFeatures * rank];
                for (int i = 0; i < a.Length; i++)
                    a[i] = scale * (((i + layer + index) % 5) - 2);
                var b = new float[rank * outFeatures];
                for (int i = 0; i < b.Length; i++)
                    b[i] = scale * (((i + layer + index + 3) % 5) - 2);
                slots.Add(new LoraAdapterSlotData(index++, layer, target, inFeatures, outFeatures, a, b));
            }
        }

        return [.. slots];
    }

    static byte[] ReadPayload(string path)
    {
        var bytes = File.ReadAllBytes(path);
        int headerLength = (int)BinaryPrimitives.ReadUInt64LittleEndian(bytes.AsSpan(0, 8));
        return bytes[(8 + headerLength)..];
    }

    static LoraAdapterArtifact CreateAdapter(string path, string baseModelId = "test/base")
    {
        LoraAdapterIO.Save(path, baseModelId, rank: 2, alpha: 2f, targets: ["q", "v"],
        [
            new LoraAdapterSlotData(0, 0, "q", 4, 4, MakeA(), MakeB()),
            new LoraAdapterSlotData(1, 0, "v", 4, 4, MakeA(), MakeB())
        ]);
        return LoraAdapterIO.Load(path);
    }

    static Dictionary<string, (T[] Data, int[] Shape)> CreateTemplate<T>(int vocab, int hidden, int intermediate, int layers)
        where T : struct
    {
        var t = new Dictionary<string, (T[] Data, int[] Shape)>(StringComparer.Ordinal)
        {
            ["model.embed_tokens.weight"] = (new T[vocab * hidden], [vocab, hidden]),
            ["model.norm.weight"] = (new T[hidden], [hidden]),
        };

        for (int i = 0; i < layers; i++)
        {
            string p = $"model.layers.{i}";
            t[$"{p}.self_attn.q_proj.weight"] = (new T[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.k_proj.weight"] = (new T[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.v_proj.weight"] = (new T[hidden * hidden], [hidden, hidden]);
            t[$"{p}.self_attn.o_proj.weight"] = (new T[hidden * hidden], [hidden, hidden]);
            t[$"{p}.mlp.gate_proj.weight"] = (new T[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.up_proj.weight"] = (new T[intermediate * hidden], [intermediate, hidden]);
            t[$"{p}.mlp.down_proj.weight"] = (new T[hidden * intermediate], [hidden, intermediate]);
            t[$"{p}.input_layernorm.weight"] = (new T[hidden], [hidden]);
            t[$"{p}.post_attention_layernorm.weight"] = (new T[hidden], [hidden]);
        }

        return t;
    }

    static Dictionary<string, (T[] Data, int[] Shape)> CloneTemplate<T>(Dictionary<string, (T[] Data, int[] Shape)> src)
        where T : struct
    {
        var dst = new Dictionary<string, (T[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (k, v) in src)
            dst[k] = ((T[])v.Data.Clone(), (int[])v.Shape.Clone());
        return dst;
    }

    static float[] MakeA()
    {
        var a = new float[8];
        for (int i = 0; i < a.Length; i++) a[i] = 0.01f * (i + 1);
        return a;
    }

    static float[] MakeB()
    {
        var b = new float[8];
        for (int i = 0; i < b.Length; i++) b[i] = 0.02f * (i + 1);
        return b;
    }

    sealed class TempWorkspace : IDisposable
    {
        public TempWorkspace()
        {
            Root = Path.Combine(Path.GetTempPath(), "nivara-lora-merge-tests", Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Root);
        }

        public string Root { get; }

        public string PathOf(string name) => Path.Combine(Root, name);

        public void Dispose()
        {
            try { if (Directory.Exists(Root)) Directory.Delete(Root, recursive: true); } catch { }
        }
    }
}

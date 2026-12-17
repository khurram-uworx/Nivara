using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.IO;
using NUnit.Framework;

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

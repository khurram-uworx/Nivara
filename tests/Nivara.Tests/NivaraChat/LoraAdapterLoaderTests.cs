using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Operations;
using Nivara.Samples;
using NUnit.Framework;
using Nivara.AutoDiff.Nn;

namespace Nivara.Tests.NivaraChat;

[TestFixture]
public class LoraAdapterLoaderTests
{
    static LlamaForCausalLM<float, float> TinyModel() =>
        new(vocabSize: 16, hiddenSize: 8, numHiddenLayers: 1, numHeads: 2, numKeyValueHeads: 2, intermediateSize: 16, maxPositionEmbeddings: 32);

    static string SaveTinyBundle(string path, int rank = 2, float alpha = 4f, LlamaLoRATarget targets = LlamaLoRATarget.Q | LlamaLoRATarget.V)
    {
        using var model = TinyModel();
        var adapters = model.AttachLora(targets, rank, alpha);

        var slots = adapters.Select((a, i) =>
        {
            var aData = new float[a.A.Tensor.Length];
            var bData = new float[a.B.Tensor.Length];
            for (int j = 0; j < aData.Length; j++) aData[j] = 0.1f * (i + 1) * (j + 1);
            for (int j = 0; j < bData.Length; j++) bData[j] = 0.2f * (i + 1) * (j + 1);
            a.A.Tensor = ReverseGradTensor<float>.FromMatrix(aData, a.A.Tensor.Shape[0], a.A.Tensor.Shape[1], requiresGrad: true);
            a.B.Tensor = ReverseGradTensor<float>.FromMatrix(bData, a.B.Tensor.Shape[0], a.B.Tensor.Shape[1], requiresGrad: true);
            return new LoraAdapterSlotData(i, 0, TargetName(targets, i), a.A.Tensor.Shape[0], a.B.Tensor.Shape[1], aData, bData);
        }).ToList();

        LoraAdapterIO.Save(
            path,
            baseModelId: "test-model",
            rank: rank,
            alpha: alpha,
            targets: TargetNames(targets),
            slots: slots,
            template: "qwen",
            trainableParams: adapters.Sum(a => a.A.Tensor.Length + a.B.Tensor.Length));

        return path;
    }

    static string[] TargetNames(LlamaLoRATarget targets)
    {
        var names = new List<string>();
        if (targets.HasFlag(LlamaLoRATarget.Q)) names.Add("q");
        if (targets.HasFlag(LlamaLoRATarget.V)) names.Add("v");
        if (targets.HasFlag(LlamaLoRATarget.K)) names.Add("k");
        if (targets.HasFlag(LlamaLoRATarget.O)) names.Add("o");
        if (targets.HasFlag(LlamaLoRATarget.FFN)) { names.Add("gate"); names.Add("up"); names.Add("down"); }
        return names.ToArray();
    }

    static string TargetName(LlamaLoRATarget targets, int slotIndex)
    {
        var names = TargetNames(targets);
        return names[slotIndex % names.Length];
    }

    static void Apply(LlamaForCausalLM<float, float> model, string path)
    {
        var artifact = LoraAdapterIO.Load(path);
        var targets = ParseCpuTargets(artifact.Manifest.Targets);
        var adapters = model.AttachLora(targets, artifact.Manifest.Rank, artifact.Manifest.Alpha);
        LoraCpuApplier.Apply(adapters, artifact);
    }

    static LlamaLoRATarget ParseCpuTargets(IReadOnlyList<string> targets)
    {
        var result = LlamaLoRATarget.None;
        foreach (var name in LoraAdapterIO.NormalizeTargets(targets))
        {
            result |= name switch
            {
                "q" => LlamaLoRATarget.Q,
                "k" => LlamaLoRATarget.K,
                "v" => LlamaLoRATarget.V,
                "o" => LlamaLoRATarget.O,
                "ffn" or "gate" or "up" or "down" => LlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{name}'.")
            };
        }
        if (result == LlamaLoRATarget.None) result = LlamaLoRATarget.Q | LlamaLoRATarget.V;
        return result;
    }

    [Test]
    public void Apply_ValidBundle_LoadsAdapter_IntoFreshModel()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path);

            using var model = TinyModel();
            Apply(model, path);

            Assert.That(model.layers[0].Attention.QAdapter, Is.Not.Null);
            Assert.That(model.layers[0].Attention.VAdapter, Is.Not.Null);
            Assert.That(model.layers[0].HasAdapter, Is.True);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void Apply_ValidBundle_ForwardProducesFiniteLogits()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path);

            using var model = TinyModel();
            Apply(model, path);

            int[] tokens = [1, 2, 3, 4, 5];
            var logits = model.Forward(tokens);
            Assert.That(logits.Length, Is.EqualTo(tokens.Length * 16));
            for (int i = 0; i < logits.Length; i++)
                Assert.That(float.IsFinite(logits[i]), Is.True);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void Apply_RankMismatch_Throws()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path, rank: 2);
            var artifact = LoraAdapterIO.Load(path);
            var bad = artifact with { Manifest = new LoraAdapterBundle { Format = artifact.Manifest.Format, Kind = artifact.Manifest.Kind, Version = artifact.Manifest.Version, BaseModelId = artifact.Manifest.BaseModelId, Rank = 99, Alpha = artifact.Manifest.Alpha, Targets = artifact.Manifest.Targets, Template = artifact.Manifest.Template, TrainableParams = artifact.Manifest.TrainableParams, Slots = artifact.Manifest.Slots } };

            using var model = TinyModel();
            var adapters = model.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, 2, 4f);
            Assert.Throws<InvalidOperationException>(() => LoraCpuApplier.Apply(adapters, bad));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void Apply_CountMismatch_Throws()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path);
            var artifact = LoraAdapterIO.Load(path);
            var truncated = artifact with { Slots = artifact.Slots.Take(artifact.Slots.Count - 1).ToList() };

            using var model = TinyModel();
            var adapters = model.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, 2, 4f);
            Assert.Throws<InvalidOperationException>(() => LoraCpuApplier.Apply(adapters, truncated));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void Apply_ShapeMismatch_Throws()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path);
            var artifact = LoraAdapterIO.Load(path);
            var badSlot = artifact.Slots[0] with { A = new float[4] };
            var slots = artifact.Slots.ToList();
            slots[0] = badSlot;
            var bad = artifact with { Slots = slots };

            using var model = TinyModel();
            var adapters = model.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, 2, 4f);
            Assert.Throws<InvalidOperationException>(() => LoraCpuApplier.Apply(adapters, bad));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void Apply_MissingFile_Throws()
    {
        using var model = TinyModel();
        Assert.Throws<FileNotFoundException>(() => Apply(model, Path.Combine(Path.GetTempPath(), "nonexistent-lora.nva")));
    }

    [Test]
    public void Apply_ChangesOutput_ComparedToBase()
    {
        var path = Path.Combine(Path.GetTempPath(), $"lora-test-{Guid.NewGuid()}.nva");
        try
        {
            SaveTinyBundle(path);

            using var baseModel = TinyModel();
            using var adaptedModel = TinyModel();
            // keep same initial weights by copying state dict
            var state = baseModel.StateDict();
            adaptedModel.LoadStateDict(state);

            int[] tokens = [1, 2, 3, 4, 5];
            var beforeLogits = baseModel.Forward(tokens);
            var before = new float[beforeLogits.Length];
            for (int i = 0; i < before.Length; i++) before[i] = beforeLogits[i];

            Apply(adaptedModel, path);
            var afterLogits = adaptedModel.Forward(tokens);
            var after = new float[afterLogits.Length];
            for (int i = 0; i < after.Length; i++) after[i] = afterLogits[i];

            Assert.That(after.Length, Is.EqualTo(before.Length));
            Assert.That(after, Is.Not.EqualTo(before));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}

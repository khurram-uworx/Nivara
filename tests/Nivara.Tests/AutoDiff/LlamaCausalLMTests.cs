using Nivara.AI;
using Nivara.AutoDiff.Operations;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using NUnit.Framework;
using Nivara.AutoDiff.Nn;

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
    public void AttachLora_UnknownTarget_ThrowsArgumentException()
    {
        using var model = TinyModel();

        var ex = Assert.Throws<ArgumentException>(() => model.AttachLora(["q", "banana"], rank: 4, alpha: 8f));

        Assert.That(ex!.Message, Does.Contain("Unknown LoRA target").Or.Contain("banana"));
    }

    [Test]
    public void AdapterParameterCount_DefaultQAndV_MatchesTinyModelShape()
    {
        using var model = TinyModel();

        Assert.That(model.AdapterParameterCount(), Is.EqualTo(1792));
    }
}

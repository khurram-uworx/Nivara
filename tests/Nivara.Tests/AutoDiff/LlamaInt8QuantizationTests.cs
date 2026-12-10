using Nivara.Samples;
using NUnit.Framework;
using System.Numerics;
using System.Reflection;
using Nivara.AutoDiff.Nn;

namespace Nivara.Tests.AutoDiff;

public class LlamaInt8QuantizationTests
{
    [Test]
    public void QuantizeWeightsToInt8_SetsEmbeddingWeightAndKeepsPrefillDecodeClose()
    {
        var model = CreateTinyModel();
        int[] prompt = [1, 3, 5, 7];

        var f32Prefill = LastRowLogits(model.ForwardPrefill(prompt, CreateCache()));
        var f32Decode = LastRowLogits(model.ForwardCached(9, prompt.Length, CreateCache(prompt, model)));

        model.QuantizeWeightsToInt8();

        Assert.That(model.EmbedInt8, Is.Not.Null);
        AssertProjectionInt8WeightsAttached(model);

        var q8Prefill = LastRowLogits(model.ForwardPrefill(prompt, CreateCache()));
        var q8Decode = LastRowLogits(model.ForwardCached(9, prompt.Length, CreateCache(prompt, model)));

        AssertMaxAbsDiff(f32Prefill, q8Prefill, tolerance: 0.35f, label: "prefill");
        AssertMaxAbsDiff(f32Decode, q8Decode, tolerance: 0.35f, label: "decode");
    }

    [Test]
    public void QuantizeWeightsToInt8_Bf16Weights_PrefillAndDecodeStayClose()
    {
        var model = new LlamaForCausalLM<float, BFloat16>(
            vocabSize: 32,
            hiddenSize: 16,
            numHiddenLayers: 2,
            numHeads: 4,
            numKeyValueHeads: 2,
            intermediateSize: 32,
            rmsNormEps: 1e-5f,
            maxPositionEmbeddings: 16,
            ropeTheta: 10000f,
            tieWordEmbeddings: true,
            qkvBias: false);
        int[] prompt = [1, 3, 5, 7];

        var f32Prefill = LastRowLogits(model.ForwardPrefill(prompt, CreateCache()));
        var f32Decode = LastRowLogits(model.ForwardCached(9, prompt.Length, CreateCache(prompt, model)));

        model.QuantizeWeightsToInt8();

        Assert.That(model.EmbedInt8, Is.Not.Null);
        AssertProjectionInt8WeightsAttached(model);

        var q8Prefill = LastRowLogits(model.ForwardPrefill(prompt, CreateCache()));
        var q8Decode = LastRowLogits(model.ForwardCached(9, prompt.Length, CreateCache(prompt, model)));

        AssertMaxAbsDiff(f32Prefill, q8Prefill, tolerance: 0.35f, label: "prefill");
        AssertMaxAbsDiff(f32Decode, q8Decode, tolerance: 0.35f, label: "decode");
    }

    static LlamaForCausalLM<float, float> CreateTinyModel()
    {
        return new LlamaForCausalLM<float, float>(
            vocabSize: 32,
            hiddenSize: 16,
            numHiddenLayers: 2,
            numHeads: 4,
            numKeyValueHeads: 2,
            intermediateSize: 32,
            rmsNormEps: 1e-5f,
            maxPositionEmbeddings: 16,
            ropeTheta: 10000f,
            tieWordEmbeddings: true,
            qkvBias: false);
    }

    static LlamaKVCache<float> CreateCache() => new(2, 8, initialCapacity: 16);

    static LlamaKVCache<float> CreateCache(int[] prefill, LlamaForCausalLM<float, float> model)
    {
        var cache = CreateCache();
        model.ForwardPrefill(prefill, cache);
        return cache;
    }

    static LlamaKVCache<float> CreateCache(int[] prefill, LlamaForCausalLM<float, BFloat16> model)
    {
        var cache = CreateCache();
        model.ForwardPrefill(prefill, cache);
        return cache;
    }

    static float[] LastRowLogits(Nivara.AutoDiff.ReverseGradTensor<float> logits)
    {
        Assert.That(logits.Data.TryGetSpan(out var span), Is.True, "logits should be span-backed");
        var copy = new float[span.Length];
        span.CopyTo(copy);
        return copy;
    }

    static void AssertMaxAbsDiff(float[] expected, float[] actual, float tolerance, string label)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), $"{label} length");
        float maxAbs = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(expected[i] - actual[i]);
            if (diff > maxAbs) maxAbs = diff;
        }
        Assert.That(maxAbs, Is.LessThanOrEqualTo(tolerance),
            $"{label} max abs diff {maxAbs} exceeded tolerance {tolerance}");
    }

    static void AssertProjectionInt8WeightsAttached<TWeight>(LlamaForCausalLM<float, TWeight> model)
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var layersField = typeof(LlamaForCausalLM<float, TWeight>).GetField("layers", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.That(layersField, Is.Not.Null, "layers field");
        var layers = (Array)layersField!.GetValue(model)!;
        Assert.That(layers.Length, Is.GreaterThan(0));

        for (int i = 0; i < layers.Length; i++)
        {
            var layer = layers.GetValue(i)!;
            var attention = layer.GetType().GetProperty("Attention")!.GetValue(layer)!;
            Assert.That(attention.GetType().GetProperty("QProjInt8")!.GetValue(attention), Is.Not.Null, $"layer {i} qProj");
            Assert.That(attention.GetType().GetProperty("KProjInt8")!.GetValue(attention), Is.Not.Null, $"layer {i} kProj");
            Assert.That(attention.GetType().GetProperty("VProjInt8")!.GetValue(attention), Is.Not.Null, $"layer {i} vProj");
            Assert.That(attention.GetType().GetProperty("OProjInt8")!.GetValue(attention), Is.Not.Null, $"layer {i} oProj");
            Assert.That(layer.GetType().GetProperty("GateProjInt8")!.GetValue(layer), Is.Not.Null, $"layer {i} gateProj");
            Assert.That(layer.GetType().GetProperty("UpProjInt8")!.GetValue(layer), Is.Not.Null, $"layer {i} upProj");
            Assert.That(layer.GetType().GetProperty("DownProjInt8")!.GetValue(layer), Is.Not.Null, $"layer {i} downProj");
        }
    }
}



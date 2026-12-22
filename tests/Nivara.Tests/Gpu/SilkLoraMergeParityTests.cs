using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

[Category("Gpu")]
public sealed class SilkLoraMergeParityTests
{
    static void RequireOpenCL()
    {
        try { using var _ = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk LoRA merge parity test."); }
    }

    static string WriteQvAdapter(string baseModelId, int numLayers, int hiddenDim, int qDim, int kvDim, int rank, float alpha, uint seed)
    {
        var targets = new[] { "q", "v" };
        var slots = new List<LoraAdapterSlotData>(numLayers * 2);
        var rng = new Random((int)seed);
        int slotIndex = 0;
        for (int layer = 0; layer < numLayers; layer++)
        {
            foreach (var (target, inF, outF) in new[] { ("q", hiddenDim, qDim), ("v", hiddenDim, kvDim) })
            {
                var a = new float[inF * rank];
                var b = new float[rank * outF];
                for (int i = 0; i < a.Length; i++) a[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.01);
                for (int i = 0; i < b.Length; i++) b[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.01);
                slots.Add(new LoraAdapterSlotData(slotIndex++, layer, target, inF, outF, a, b));
            }
        }

        var path = Path.Combine(Path.GetTempPath(), $"nivara-lora-merge-{Guid.NewGuid():N}.nva");
        LoraAdapterIO.Save(path, baseModelId, rank, alpha, targets, slots);
        return path;
    }

    static void AssertLogitsClose(float[] expected, float[] actual, float tol, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), context);
        float max = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(expected[i] - actual[i]);
            if (diff > max) max = diff;
        }
        Assert.That(max, Is.LessThanOrEqualTo(tol), $"{context} max abs diff={max:g6} tol={tol:g6}");
    }

    [Test]
    public void MergeLoadedAdapter_SmolLMSynthetic_MatchesRuntimeAdapterLogits()
    {
        RequireOpenCL();

        var (tensors, config) = Nivara.Tests.SmolLM.SmolLMTestWeights.Synthesize(seed: 1234);
        int headDim = config.HiddenSize / config.NumAttentionHeads;
        int qDim = config.NumAttentionHeads * headDim;
        int kvDim = config.NumKeyValueHeads * headDim;
        var adapterPath = WriteQvAdapter("HuggingFaceTB/SmolLM-135M-Instruct", config.NumHiddenLayers, config.HiddenSize, qDim, kvDim, rank: 2, alpha: 4f, seed: 77);
        try
        {
            int[] prompt = [1, 42, 7, 9];

            using var runtimeSession = new SilkSmolLMSession(config, tensors);
            float[] baseLogits;
            {
                var logits = runtimeSession.Forward(prompt);
                baseLogits = (float[])logits.Clone();
            }

            runtimeSession.LoadAdapterBundle(adapterPath);
            var adaptedLogits = runtimeSession.Forward(prompt);

            using var mergedSession = new SilkSmolLMSession(config, tensors);
            mergedSession.LoadAdapterBundle(adapterPath);
            mergedSession.MergeLoadedAdapter();
            var mergedLogits = mergedSession.Forward(prompt);

            bool anyDiff = false;
            for (int i = 0; i < baseLogits.Length; i++) if (MathF.Abs(baseLogits[i] - adaptedLogits[i]) > 1e-6f) { anyDiff = true; break; }
            Assert.That(anyDiff, Is.True, "LoRA adapter did not change logits; test would be vacuous.");

            AssertLogitsClose(adaptedLogits, mergedLogits, tol: 2e-3f, "SmolLM merge-vs-runtime-adapter");
            Assert.Throws<InvalidOperationException>(() => mergedSession.MergeLoadedAdapter());
        }
        finally
        {
            try { File.Delete(adapterPath); } catch { }
        }
    }

    [Test]
    public void MergeLoadedAdapter_QwenSynthetic_MatchesRuntimeAdapterLogits()
    {
        RequireOpenCL();

        var (tensors, llamaConfig) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        var config = new QwenSilkConfig
        {
            VocabSize = llamaConfig.VocabSize,
            HiddenSize = llamaConfig.HiddenSize,
            NumHiddenLayers = llamaConfig.NumHiddenLayers,
            NumAttentionHeads = llamaConfig.NumAttentionHeads,
            NumKeyValueHeads = llamaConfig.NumKeyValueHeads,
            IntermediateSize = llamaConfig.IntermediateSize,
            RopeTheta = llamaConfig.RopeTheta,
            RmsNormEps = llamaConfig.RmsNormEps,
        };

        int headDim = config.HiddenSize / config.NumAttentionHeads;
        int qDim = config.NumAttentionHeads * headDim;
        int kvDim = config.NumKeyValueHeads * headDim;
        var adapterPath = WriteQvAdapter("Qwen/Qwen2.5-0.5B-Instruct", config.NumHiddenLayers, config.HiddenSize, qDim, kvDim, rank: 2, alpha: 4f, seed: 77);
        try
        {
            int[] prompt = [1, 42, 7, 9];

            using var runtimeSession = new SilkQwenSession(config, tensors);
            var baseLogits = (float[])runtimeSession.Forward(prompt).Clone();
            runtimeSession.LoadAdapterBundle(adapterPath);
            var adaptedLogits = runtimeSession.Forward(prompt);

            using var mergedSession = new SilkQwenSession(config, tensors);
            mergedSession.LoadAdapterBundle(adapterPath);
            mergedSession.MergeLoadedAdapter();
            var mergedLogits = mergedSession.Forward(prompt);

            bool anyDiff = false;
            for (int i = 0; i < baseLogits.Length; i++) if (MathF.Abs(baseLogits[i] - adaptedLogits[i]) > 1e-6f) { anyDiff = true; break; }
            Assert.That(anyDiff, Is.True, "LoRA adapter did not change logits; test would be vacuous.");

            AssertLogitsClose(adaptedLogits, mergedLogits, tol: 2e-3f, "Qwen merge-vs-runtime-adapter");
            Assert.Throws<InvalidOperationException>(() => mergedSession.MergeLoadedAdapter());
        }
        finally
        {
            try { File.Delete(adapterPath); } catch { }
        }
    }
}

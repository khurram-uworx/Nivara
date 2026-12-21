using Nivara.Samples.Chat.Transformer;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// GPU-gated end-to-end smoke for the Silk TinyShakespeare bridge path used by GPT samples
/// (#1865 / PR #1994). Exercises the real bridge flow (BatchedTransformer -> SilkTinyShakespeareTrainer
/// -> SilkTinyShakespeareSession prefill/generation slice) with a tiny config.
/// MicroGpt is intentionally CPU-only; this smoke covers the shared bridge infrastructure.
/// </summary>
[TestFixture]
[Category("Gpu")]
public class SilkGptSampleParitySmokeTests
{
    [Test]
    public void NivaraGptStyleSilkPath_TrainThenGenerate_ProducesFiniteInRangeTokens()
    {
        const int vocab = 32;
        const int nEmbd = 16;
        const int nLayer = 1;
        const int nHead = 2;
        const int blockSize = 8;
        const int batchSize = 4;
        const int seed = 42;

        var config = new TinyShakespeareConfig
        {
            HiddenSize = nEmbd,
            NumHiddenLayers = nLayer,
            NumAttentionHeads = nHead,
            VocabSize = vocab,
            MaxSeqLen = blockSize,
        };

        using var bridge = new BatchedTransformer<float>(vocab, nEmbd, nLayer, nHead, blockSize);
        var weights = bridge.ToSilkWeights();

        using var runtime = new SilkRuntime();
        using var trainer = new SilkTinyShakespeareTrainer(runtime, config, weights, maxBatch: batchSize, maxSeqLen: blockSize);

        var tokens = Enumerable.Range(0, 256).Select(i => i % vocab).ToArray();
        float loss = trainer.Train(tokens, epochs: 1, batchSize: batchSize, blockSize: blockSize, learningRate: 0.003f, beta1: 0.9f, beta2: 0.95f, seed: seed);

        Assert.That(float.IsFinite(loss), Is.True, "Training loss must be finite.");

        var exported = trainer.ExportCheckpoint();
        bridge.LoadFromSilkWeights(exported);

        using var session = SilkTinyShakespeareSession.Open(config, bridge.ToSilkWeights());
        var context = new List<int> { 0 }; // BOS-like token
        var rng = new Random(seed);

        for (int pos = 0; pos < blockSize; pos++)
        {
            int start = Math.Max(0, context.Count - blockSize);
            int count = Math.Min(context.Count, blockSize);
            var window = context.GetRange(start, count);
            session.ResetCache();
            var logits = session.ForwardPrefill(window.ToArray());

            // Regression: take last vocab slice (runner returns flattened logits for the window).
            int offset = Math.Max(0, logits.Length - vocab);
            Assert.That(logits.Length, Is.GreaterThanOrEqualTo(vocab));
            Assert.That(offset + vocab, Is.LessThanOrEqualTo(logits.Length));

            int next = ArgMax(logits, offset, vocab);
            Assert.That(next, Is.InRange(0, vocab - 1));
            Assert.That(float.IsFinite(logits[offset + next]), Is.True);
            context.Add(next);
        }

        Assert.That(context.Count, Is.EqualTo(blockSize + 1));
    }

    [Test]
    public void TinyShakespeareBridge_AlternateConfig_TrainThenGenerate_ProducesFiniteInRangeTokens()
    {
        const int vocab = 28;
        const int nEmbd = 16;
        const int nLayer = 1;
        const int nHead = 4;
        const int blockSize = 8;
        const int batchSize = 8;
        const int seed = 42;

        var config = new TinyShakespeareConfig
        {
            HiddenSize = nEmbd,
            NumHiddenLayers = nLayer,
            NumAttentionHeads = nHead,
            VocabSize = vocab,
            MaxSeqLen = blockSize,
        };

        using var bridge = new BatchedTransformer<float>(vocab, nEmbd, nLayer, nHead, blockSize);
        var weights = bridge.ToSilkWeights();

        using var runtime = new SilkRuntime();
        using var trainer = new SilkTinyShakespeareTrainer(runtime, config, weights, maxBatch: batchSize, maxSeqLen: blockSize);

        var tokens = Enumerable.Range(0, 512).Select(i => (i * 7 + 3) % vocab).ToArray();
        float loss = trainer.Train(tokens, epochs: 1, batchSize: batchSize, blockSize: blockSize, learningRate: 0.01f, beta1: 0.9f, beta2: 0.95f, seed: seed);

        Assert.That(float.IsFinite(loss), Is.True, "Training loss must be finite.");

        bridge.LoadFromSilkWeights(trainer.ExportCheckpoint());
        using var session = SilkTinyShakespeareSession.Open(config, bridge.ToSilkWeights());

        var context = new List<int> { 0 };
        for (int pos = 0; pos < blockSize; pos++)
        {
            int start = Math.Max(0, context.Count - blockSize);
            var window = context.GetRange(start, Math.Min(context.Count, blockSize));
            session.ResetCache();
            var logits = session.ForwardPrefill(window.ToArray());

            int offset = Math.Max(0, logits.Length - vocab);
            int next = ArgMax(logits, offset, vocab);
            Assert.That(next, Is.InRange(0, vocab - 1));
            context.Add(next);
        }

        Assert.That(context.Count, Is.EqualTo(blockSize + 1));
    }

    static int ArgMax(float[] values, int offset, int count)
    {
        int best = 0;
        float bestValue = values[offset];
        for (int i = 1; i < count; i++)
        {
            float value = values[offset + i];
            if (value > bestValue)
            {
                bestValue = value;
                best = i;
            }
        }
        return best;
    }
}


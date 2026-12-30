using Nivara.AI;
using Nivara.Samples.Chat.Shared;
using NUnit.Framework;

namespace Nivara.Tests.Chat;

[TestFixture]
public class CausalLmGeneratorTests
{
    [Test]
    public void Generate_GreedyCached_UsesArgmaxDelegatesWithoutLogitsSelection()
    {
        int prefillCalls = 0;
        int prefillArgmaxCalls = 0;
        int cachedCalls = 0;
        int cachedArgmaxCalls = 0;
        int lastLogitsCalls = 0;

        var ops = new CausalLmOps(
            Prefill: _ => { prefillCalls++; return new float[] { 0f, 1f, 0f }; },
            Cached: (_, _) => { cachedCalls++; return new float[] { 1f, 0f, 0f }; },
            LastLogits: _ => { lastLogitsCalls++; return new float[] { 1f, 0f, 0f }; },
            ResetCache: () => { },
            IsStopToken: id => id == 2,
            VocabSize: 3,
            EosTokenId: 2,
            MaxSequenceLength: 16,
            PrefillArgmax: _ => { prefillArgmaxCalls++; return 1; },
            CachedArgmax: (_, _) => { cachedArgmaxCalls++; return 2; });

        var generated = CausalLmGenerator.Generate(
            ops,
            promptIds: new[] { 7, 8 },
            maxNewTokens: 3,
            temperature: 0f,
            topP: 1f,
            rng: new Random(0),
            useKvCache: true,
            cancellationToken: CancellationToken.None).ToList();

        Assert.That(generated, Is.EqualTo(new[] { 1 }));
        Assert.That(prefillArgmaxCalls, Is.EqualTo(1));
        Assert.That(cachedArgmaxCalls, Is.EqualTo(1));
        Assert.That(prefillCalls, Is.EqualTo(0));
        Assert.That(cachedCalls, Is.EqualTo(0));
        Assert.That(lastLogitsCalls, Is.EqualTo(0));
    }

    [Test]
    public void Generate_NonGreedyCached_UsesLogitsSamplingPath()
    {
        int prefillArgmaxCalls = 0;
        int cachedArgmaxCalls = 0;
        int prefillCalls = 0;
        int cachedCalls = 0;

        var ops = new CausalLmOps(
            Prefill: _ => { prefillCalls++; return new float[] { 0f, 10f, -10f }; },
            Cached: (_, _) => { cachedCalls++; return new float[] { -10f, -10f, 10f }; },
            LastLogits: _ => throw new InvalidOperationException("not used"),
            ResetCache: () => { },
            IsStopToken: id => id == 2,
            VocabSize: 3,
            EosTokenId: 2,
            MaxSequenceLength: 16,
            PrefillArgmax: _ => { prefillArgmaxCalls++; return 0; },
            CachedArgmax: (_, _) => { cachedArgmaxCalls++; return 0; });

        var generated = CausalLmGenerator.Generate(
            ops,
            promptIds: new[] { 7 },
            maxNewTokens: 2,
            temperature: 0.7f,
            topP: 1f,
            rng: new Random(0),
            useKvCache: true,
            cancellationToken: CancellationToken.None).ToList();

        Assert.That(generated, Is.EqualTo(new[] { 1 }));
        Assert.That(prefillCalls, Is.EqualTo(1));
        Assert.That(cachedCalls, Is.GreaterThanOrEqualTo(1));
        Assert.That(prefillArgmaxCalls, Is.EqualTo(0));
        Assert.That(cachedArgmaxCalls, Is.EqualTo(0));
    }

    [Test]
    public void Generate_GreedyNonCached_UsesLastLogitsArgmaxWhenAvailable()
    {
        int lastLogitsCalls = 0;
        int lastLogitsArgmaxCalls = 0;

        var ops = new CausalLmOps(
            Prefill: _ => throw new InvalidOperationException("not used"),
            Cached: (_, _) => throw new InvalidOperationException("not used"),
            LastLogits: _ => { lastLogitsCalls++; return new float[] { 0f, 1f, 0f }; },
            ResetCache: () => { },
            IsStopToken: id => id == 2,
            VocabSize: 3,
            EosTokenId: 2,
            MaxSequenceLength: 16,
            LastLogitsArgmax: _ => { lastLogitsArgmaxCalls++; return 2; });

        var generated = CausalLmGenerator.Generate(
            ops,
            promptIds: new[] { 5 },
            maxNewTokens: 2,
            temperature: 0f,
            topP: 1f,
            rng: new Random(0),
            useKvCache: false,
            cancellationToken: CancellationToken.None).ToList();

        Assert.That(generated, Is.Empty);
        Assert.That(lastLogitsArgmaxCalls, Is.EqualTo(1));
        Assert.That(lastLogitsCalls, Is.EqualTo(0));
    }
}

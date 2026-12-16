using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class OutcomeStoreTests
{
    [Test]
    public async Task DecideNearestOutcomeAsync_PerOptionSearch_NotStarvedByOtherOptions()
    {
        var store = await CreateStoreAsync(dimensions: 3, representation: "features");
        var query = new float[] { 1, 0, 0 };

        await store.UpsertAsync(new OutcomeRecord { Key = "o1", Option = "other", Outcome = 0.0, EvidenceId = "o1", Text = "o1", Vector = new float[] { 0.99f, 0.01f, 0f } });
        await store.UpsertAsync(new OutcomeRecord { Key = "o2", Option = "other", Outcome = 0.0, EvidenceId = "o2", Text = "o2", Vector = new float[] { 0.98f, 0.02f, 0f } });
        await store.UpsertAsync(new OutcomeRecord { Key = "t1", Option = "target", Outcome = 1.0, EvidenceId = "t1", Text = "t1", Vector = new float[] { 0.80f, 0.20f, 0f } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["target", "other"], k: 1, minSupport: 1);

        Assert.That(decision.Options["target"].Count, Is.EqualTo(1));
        Assert.That(decision.Options["target"].EvidenceIds, Is.EqualTo(new[] { "t1" }));
        Assert.That(decision.Options["target"].MeanDistance, Is.EqualTo(SquaredL2(query, [0.80f, 0.20f, 0f])).Within(1e-9));
        Assert.That(decision.Answer, Is.EqualTo("target"));
        Assert.That(decision.DistanceMetric, Is.EqualTo("squared_l2"));
        Assert.That(decision.ReadAfterWrite, Is.EqualTo("immediate in-process"));
    }

    [Test]
    public async Task SearchAsync_FiltersAppliedBeforeKnn()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };

        await store.UpsertAsync(new OutcomeRecord { Key = "near-wrong", Option = "a", Outcome = 0.0, EvidenceId = "near-wrong", Text = "x", Vector = new float[] { 0.99f, 0.01f }, Metadata = new Dictionary<string, object?> { ["tenant"] = "other" } });
        await store.UpsertAsync(new OutcomeRecord { Key = "far-right", Option = "a", Outcome = 1.0, EvidenceId = "far-right", Text = "x", Vector = new float[] { 0.70f, 0.30f }, Metadata = new Dictionary<string, object?> { ["tenant"] = "acme" } });

        var evidence = await store.SearchAsync(query, "a", k: 1, new OutcomeSearchOptions
        {
            Filters = new Dictionary<string, object?> { ["tenant"] = "acme" }
        });

        Assert.That(evidence.Select(e => e.EvidenceId), Is.EqualTo(new[] { "far-right" }));
        Assert.That(evidence[0].Distance, Is.EqualTo(SquaredL2(query, [0.70f, 0.30f])).Within(1e-9));
    }

    [Test]
    public async Task SearchAsync_ExactMatch_ReturnsDistanceZeroSingleEvidence()
    {
        var store = await CreateStoreAsync(dimensions: 3, representation: "features");
        var query = new float[] { 0.1f, 0.2f, 0.3f };

        await store.UpsertAsync(new OutcomeRecord { Key = "exact", Option = "a", Outcome = 0.7, EvidenceId = "exact", Text = "x", Vector = new float[] { 0.1f, 0.2f, 0.3f } });
        await store.UpsertAsync(new OutcomeRecord { Key = "near", Option = "a", Outcome = 0.9, EvidenceId = "near", Text = "x", Vector = new float[] { 0.1001f, 0.2f, 0.3f } });

        var evidence = await store.SearchAsync(query, "a", k: 3, new OutcomeSearchOptions { ExactMatch = true });

        Assert.That(evidence.Count, Is.EqualTo(1));
        Assert.That(evidence[0].EvidenceId, Is.EqualTo("exact"));
        Assert.That(evidence[0].Distance, Is.EqualTo(0.0));
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_UnsupportedValueUsedForActionUtility_AnswerRemainsNone()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };

        await store.UpsertAsync(new OutcomeRecord { Key = "u1", Option = "unsupported", Outcome = 0.9, EvidenceId = "u1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["unsupported", "missing"], k: 2, minSupport: 2, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                UnsupportedValue = -1.0,
                Epsilon = 0.0,
                Random = new Random(42)
            });

        Assert.That(decision.Answer, Is.EqualTo("none"));
        Assert.That(decision.Options["unsupported"].Supported, Is.False);
        Assert.That(decision.Action, Is.EqualTo("unsupported"));
        Assert.That(decision.ActionProbability, Is.EqualTo(0.5).Within(1e-9));
        Assert.That(decision.Exploratory, Is.True);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_ReportsActionProbability()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new Random(123)
            });

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.EqualTo("a"));
        // only "a" is greedy; epsilon 0.2, 2 options => greedy action prob 0.2/2 + 0.8 = 0.9
        Assert.That(decision.ActionProbability, Is.EqualTo(0.9).Within(1e-9));
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_TieKeepsOptionOrder()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 0.5, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.5, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize");

        Assert.That(decision.Answer, Is.EqualTo("a"));
    }

    [Test]
    public async Task SearchAsync_KZeroOrNoEvidence_ReturnsEmpty()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };

        var emptyK = await store.SearchAsync(query, "missing", k: 0);
        var noEvidence = await store.SearchAsync(query, "missing", k: 3);

        Assert.That(emptyK, Is.Empty);
        Assert.That(noEvidence, Is.Empty);
    }

    [Test]
    public void UpsertAsync_RejectsInvalidRecord()
    {
        var store = CreateStoreAsync(dimensions: 2, representation: "text").GetAwaiter().GetResult();

        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "", Option = "a", Outcome = 1, EvidenceId = "e", Vector = new float[] { 1, 0 } }), Throws.ArgumentException);
        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "k", Option = "none", Outcome = 1, EvidenceId = "e", Vector = new float[] { 1, 0 } }), Throws.ArgumentException);
        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "k", Option = "a", Outcome = double.NaN, EvidenceId = "e", Vector = new float[] { 1, 0 } }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "k", Option = "a", Outcome = 1, EvidenceId = "e", Vector = new float[] { 1, 0, 0 } }), Throws.ArgumentException);
        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "k", Option = "a", Outcome = 1, EvidenceId = "e", Vector = new float[] { float.NaN, 0 } }), Throws.ArgumentException);
        Assert.That(async () => await store.UpsertAsync(new OutcomeRecord { Key = "k", Option = "a", Outcome = 1, EvidenceId = "e", Vector = new float[] { 0, 0 } }), Throws.ArgumentException);
    }

    [Test]
    public void DecideNearestOutcomeAsync_RejectsInvalidInputs()
    {
        var store = CreateStoreAsync(dimensions: 2, representation: "features").GetAwaiter().GetResult();
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });

        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: -1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: 1, minSupport: 0), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: 1, minSupport: 2), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a", "a"], k: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["none"], k: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: 1, goal: "sideways"), Throws.ArgumentException);
    }

    static async Task<OutcomeStore> CreateStoreAsync(int dimensions, string representation)
    {
        using var embedder = new HashEmbeddingGenerator(dimensions);
        var profile = new EmbeddingProfile("test", "v1", dimensions, representation);
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
        await collection.EnsureCollectionExistsAsync();
        return new OutcomeStore(collection, embedder, profile);
    }

    static double SquaredL2(float[] a, float[] b)
    {
        double sum = 0;
        for (int i = 0; i < a.Length; i++)
        {
            double d = a[i] - b[i];
            sum += d * d;
        }
        return sum;
    }
}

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
    public async Task DecideNearestOutcomeAsync_DefaultDecision_LeavesActionMetadataAbsent()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize");

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.Null);
        Assert.That(decision.ActionProbability, Is.Null);
        Assert.That(decision.Exploratory, Is.False);
        Assert.That(decision.Options["a"].EvidenceIds, Is.EqualTo(new[] { "a1" }));
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonZero_SelectsGreedyActionWithPropensityOne()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.0,
                Random = new ScriptedRandom(doubles: [0.99], ints: [0])
            });

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.EqualTo("a"));
        Assert.That(decision.ActionProbability, Is.EqualTo(1.0).Within(1e-12));
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_ExploitBranch_UsesGreedyPropensity()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.5], ints: [0])
            });

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.EqualTo("a"));
        Assert.That(decision.ActionProbability, Is.EqualTo(0.9).Within(1e-12));
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_ExploreBranch_ReportsExplorePropensity()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var exploredNonGreedy = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.05], ints: [1])
            });
        Assert.That(exploredNonGreedy.Answer, Is.EqualTo("a"));
        Assert.That(exploredNonGreedy.Action, Is.EqualTo("b"));
        Assert.That(exploredNonGreedy.ActionProbability, Is.EqualTo(0.1).Within(1e-12));
        Assert.That(exploredNonGreedy.Exploratory, Is.True);

        var exploredGreedy = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.05], ints: [0])
            });
        Assert.That(exploredGreedy.Action, Is.EqualTo("a"));
        Assert.That(exploredGreedy.ActionProbability, Is.EqualTo(0.9).Within(1e-12));
        Assert.That(exploredGreedy.Exploratory, Is.True);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_GreedyTieSplitsPropensityAcrossTiedOptions()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 0.5, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.5, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.5], ints: [1])
            });

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.EqualTo("b"));
        Assert.That(decision.ActionProbability, Is.EqualTo(0.5).Within(1e-12));
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_UnsupportedPriorDrivesGreedyAction()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "u1", Option = "unsupported", Outcome = 0.9, EvidenceId = "u1", Text = "x", Vector = new float[] { 1, 0 } });

        var decision = await store.DecideNearestOutcomeAsync(query, ["unsupported", "missing"], k: 2, minSupport: 2, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                UnsupportedValue = -1.0,
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.9], ints: [1])
            });

        Assert.That(decision.Answer, Is.EqualTo("none"));
        Assert.That(decision.Action, Is.EqualTo("missing"));
        Assert.That(decision.ActionProbability, Is.EqualTo(0.5).Within(1e-12));
        Assert.That(decision.Exploratory, Is.True);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_EpsilonGreedy_NoCandidates_ReturnsNoneWithoutPropensity()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };

        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.5,
                Random = new ScriptedRandom(doubles: [], ints: [])
            });

        Assert.That(decision.Answer, Is.EqualTo("none"));
        Assert.That(decision.Action, Is.EqualTo("none"));
        Assert.That(decision.ActionProbability, Is.Null);
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_InvalidDecisionOptions_Throws()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });

        foreach (double epsilon in new[] { -0.1, 1.1, double.NaN, double.PositiveInfinity })
        {
            Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: 1, minSupport: 1, goal: "maximize",
                decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = epsilon }),
                Throws.TypeOf<ArgumentOutOfRangeException>(), $"epsilon={epsilon}");
        }
        Assert.That(async () => await store.DecideNearestOutcomeAsync(query, ["a"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions { UnsupportedValue = double.NaN }),
            Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_ReturnsPerItemDecisionsInInputOrder()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var queryA = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        var queryB = new ReadOnlyMemory<float>(new float[] { 0, 1 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "a2", Option = "a", Outcome = 0.0, EvidenceId = "a2", Text = "x", Vector = new float[] { 0, 1 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b2", Option = "b", Outcome = 1.0, EvidenceId = "b2", Text = "x", Vector = new float[] { 0, 1 } });

        var forward = await store.DecideNearestOutcomeBatchAsync([queryA, queryB], ["a", "b"], k: 1, minSupport: 1, goal: "maximize");
        Assert.That(forward.Select(d => d.Answer), Is.EqualTo(new[] { "a", "b" }));
        Assert.That(forward[0].Options["a"].EvidenceIds, Is.EqualTo(new[] { "a1" }));
        Assert.That(forward[0].Options["b"].EvidenceIds, Is.EqualTo(new[] { "b1" }));
        Assert.That(forward[1].Options["a"].EvidenceIds, Is.EqualTo(new[] { "a2" }));
        Assert.That(forward[1].Options["b"].EvidenceIds, Is.EqualTo(new[] { "b2" }));
        Assert.That(forward.All(d => d.K == 1 && d.MinSupport == 1 && d.Goal == "maximize"), Is.True);

        var reversed = await store.DecideNearestOutcomeBatchAsync([queryB, queryA], ["a", "b"], k: 1, minSupport: 1, goal: "maximize");
        Assert.That(reversed.Select(d => d.Answer), Is.EqualTo(new[] { "b", "a" }));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_SharedEpsilonGreedyOptions_ConsumesRngInInputOrder()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "c1", Option = "c", Outcome = 0.0, EvidenceId = "c1", Text = "x", Vector = new float[] { 1, 0 } });

        var decisions = await store.DecideNearestOutcomeBatchAsync([query, query], ["a", "b", "c"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.9, 0.05], ints: [0, 2])
            });

        Assert.That(decisions, Has.Count.EqualTo(2));
        Assert.That(decisions[0].Action, Is.EqualTo("a"));
        Assert.That(decisions[0].ActionProbability, Is.EqualTo(0.2 / 3 + 0.8).Within(1e-12));
        Assert.That(decisions[0].Exploratory, Is.False);
        Assert.That(decisions[1].Action, Is.EqualTo("c"));
        Assert.That(decisions[1].ActionProbability, Is.EqualTo(0.2 / 3).Within(1e-12));
        Assert.That(decisions[1].Exploratory, Is.True);

        var replayed = await store.DecideNearestOutcomeBatchAsync([query, query], ["a", "b", "c"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.9, 0.05], ints: [0, 2])
            });
        Assert.That(replayed.Select(d => d.Action), Is.EqualTo(decisions.Select(d => d.Action)));
        Assert.That(replayed.Select(d => d.ActionProbability), Is.EqualTo(decisions.Select(d => d.ActionProbability)));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_StateTexts_EmbedsAndReturnsInputOrder()
    {
        var store = await CreateStoreAsync(dimensions: 384, representation: "text");
        var alpha = await store.EmbedAsync("alpha");
        var beta = await store.EmbedAsync("beta");
        await store.UpsertAsync(new OutcomeRecord { Key = "a-alpha", Option = "a", Outcome = 1.0, EvidenceId = "a-alpha", Text = "alpha", Vector = alpha });
        await store.UpsertAsync(new OutcomeRecord { Key = "b-alpha", Option = "b", Outcome = 0.0, EvidenceId = "b-alpha", Text = "alpha", Vector = alpha });
        await store.UpsertAsync(new OutcomeRecord { Key = "a-beta", Option = "a", Outcome = 0.0, EvidenceId = "a-beta", Text = "beta", Vector = beta });
        await store.UpsertAsync(new OutcomeRecord { Key = "b-beta", Option = "b", Outcome = 1.0, EvidenceId = "b-beta", Text = "beta", Vector = beta });

        var decisions = await store.DecideNearestOutcomeBatchAsync(["alpha", "beta"], ["a", "b"], k: 1, minSupport: 1);

        Assert.That(decisions.Select(d => d.Answer), Is.EqualTo(new[] { "a", "b" }));
        Assert.That(decisions[0].Options["a"].EvidenceIds, Is.EqualTo(new[] { "a-alpha" }));
        Assert.That(decisions[1].Options["b"].EvidenceIds, Is.EqualTo(new[] { "b-beta" }));
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_StateTextWithDecisionOptions_AppliesEpsilonGreedy()
    {
        var store = await CreateStoreAsync(dimensions: 384, representation: "text");
        var alpha = await store.EmbedAsync("alpha");
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "alpha", Vector = alpha });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "alpha", Vector = alpha });

        var decision = await store.DecideNearestOutcomeAsync("alpha", ["a", "b"], 1, 1, "maximize",
            new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.9], ints: [0])
            });

        Assert.That(decision.Answer, Is.EqualTo("a"));
        Assert.That(decision.Action, Is.EqualTo("a"));
        Assert.That(decision.ActionProbability, Is.EqualTo(0.9).Within(1e-12));
        Assert.That(decision.Exploratory, Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_EmptyInput_ReturnsEmptyWithoutWork()
    {
        var embedder = new CountingEmbedder(dimensions: 2);
        var textStore = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var vectorStore = await CreateStoreAsync(dimensions: 2, representation: "features");
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        var vectors = await vectorStore.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)[], ["a"], k: 1, minSupport: 1, ct: canceled.Token);
        var texts = await textStore.DecideNearestOutcomeBatchAsync((IReadOnlyList<string>)[], ["a"], k: 1, minSupport: 1, ct: canceled.Token);

        Assert.That(vectors, Is.Empty);
        Assert.That(texts, Is.Empty);
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
        Assert.That(async () => await vectorStore.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)[], ["a"], k: 1, minSupport: 1, goal: "sideways", ct: canceled.Token),
            Throws.ArgumentException);
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_AboveFormerCap_ReturnsOneDecisionPerItem()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        var queries = Enumerable.Repeat(query, 129).ToArray();

        var decisions = await store.DecideNearestOutcomeBatchAsync(queries, ["a"], k: 1, minSupport: 1);

        Assert.That(decisions, Has.Count.EqualTo(129));
        Assert.That(decisions.All(d => d.Answer == "none"), Is.True);

        var embedder = new CountingEmbedder(dimensions: 2);
        var textStore = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var bad = Enumerable.Repeat("alpha", 128).Append(" ").ToArray();
        Assert.That(async () => await textStore.DecideNearestOutcomeBatchAsync(bad, ["a"], k: 1, minSupport: 1),
            Throws.ArgumentException);
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_PerItemPolicy_KeepsOrderAndSharedRandom()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var queryA = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        var queryB = new ReadOnlyMemory<float>(new float[] { 0, 1 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "c1", Option = "c", Outcome = 0.0, EvidenceId = "c1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b2", Option = "b", Outcome = 1.0, EvidenceId = "b2", Text = "x", Vector = new float[] { 0, 1 } });
        var random = new ScriptedRandom(doubles: [0.9, 0.05], ints: [0, 0]);

        var decisions = await store.DecideNearestOutcomeBatchAsync(
        [
            new NearestOutcomeVectorBatchItem(queryA, ["a", "b", "c"], K: 1, MinSupport: 1, Goal: "maximize",
                DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.2, Random = random }),
            new NearestOutcomeVectorBatchItem(queryA, ["a"], K: 1, MinSupport: 1),
            new NearestOutcomeVectorBatchItem(queryB, ["b"], K: 1, MinSupport: 1, Goal: "maximize",
                DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = random }),
        ]);

        Assert.That(decisions.Select(d => d.Answer), Is.EqualTo(new[] { "a", "a", "b" }));
        Assert.That(decisions[0].Action, Is.EqualTo("a"));
        Assert.That(decisions[0].Exploratory, Is.False);
        Assert.That(decisions[1].Action, Is.Null);
        Assert.That(decisions[2].Action, Is.EqualTo("b"));
        Assert.That(decisions[2].Exploratory, Is.True);
        Assert.That(decisions[1].Options.ContainsKey("c"), Is.False);
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_PerItemRandom_SkipsItemsThatDoNotDraw()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        var singleRandom = new CountingRandom(17);
        var batchRandom = new CountingRandom(17);
        var first = await store.DecideNearestOutcomeAsync(query, ["a", "b"], 1, 1, "maximize",
            new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = singleRandom });
        var batch = await store.DecideNearestOutcomeBatchAsync(
        [
            new NearestOutcomeVectorBatchItem(query, ["missing"], K: 1, DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = batchRandom }),
            new NearestOutcomeVectorBatchItem(query, ["a", "b"], K: 1, DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = batchRandom }),
        ]);

        Assert.That(batch[0].Action, Is.EqualTo("none"));
        Assert.That(batch[0].ActionProbability, Is.Null);
        Assert.That(batch[1].Action, Is.EqualTo(first.Action));
        Assert.That(batchRandom.NextDoubleCalls, Is.EqualTo(singleRandom.NextDoubleCalls));
        Assert.That(batchRandom.NextCalls, Is.EqualTo(singleRandom.NextCalls));
        Assert.That(batchRandom.NextDoubleCalls, Is.EqualTo(1));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_TextItems_InvalidLaterItemDoesNotEmbed()
    {
        var embedder = new CountingEmbedder(dimensions: 2);
        var store = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var random = new CountingRandom(3);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(
        [
            new NearestOutcomeTextBatchItem("alpha", ["a"], DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.2, Random = random }),
            new NearestOutcomeTextBatchItem("beta", ["a", "a"]),
        ], canceled.Token), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<NearestOutcomeTextBatchItem>)null!, canceled.Token),
            Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<NearestOutcomeTextBatchItem>)[null!], canceled.Token),
            Throws.ArgumentNullException);
        var empty = await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<NearestOutcomeTextBatchItem>)[], canceled.Token);
        Assert.That(empty, Is.Empty);
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
        Assert.That(random.NextDoubleCalls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_RepeatedStateText_EmbedsOnceAndStillDecidesEachItem()
    {
        var embedder = new CountingEmbedder(dimensions: 2);
        var store = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var alpha = embedder.Embed("alpha");
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "alpha", Vector = alpha });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "alpha", Vector = alpha });
        var random = new CountingRandom(11);

        var shared = await store.DecideNearestOutcomeBatchAsync(["alpha", "alpha"], ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = random });
        await store.DecideNearestOutcomeBatchAsync(["Alpha"], ["a", "b"], k: 1, minSupport: 1);
        var items = await store.DecideNearestOutcomeBatchAsync(
        [
            new NearestOutcomeTextBatchItem("alpha", ["a", "b"], K: 1, DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1d, Random = random }),
            new NearestOutcomeTextBatchItem("alpha", ["b"], K: 1),
        ]);

        Assert.That(shared.Select(d => d.Answer), Is.EqualTo(new[] { "a", "a" }));
        Assert.That(items.Select(d => d.Answer), Is.EqualTo(new[] { "a", "b" }));
        Assert.That(embedder.GenerateCalls, Is.EqualTo(3));
        Assert.That(random.NextCalls, Is.EqualTo(3));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_TextItems_CancellationStopsBeforeNextEmbed()
    {
        var embedder = new CountingEmbedder(dimensions: 2);
        var store = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var alpha = embedder.Embed("alpha");
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "alpha", Vector = alpha });
        using var cancel = new CancellationTokenSource();
        var random = new CancelOnNextRandom(cancel);

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(
        [
            new NearestOutcomeTextBatchItem("alpha", ["a", "b"], K: 1, DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.35, Random = random }),
            new NearestOutcomeTextBatchItem("beta", ["a", "b"], K: 1, DecisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.35, Random = random }),
        ], cancel.Token), Throws.InstanceOf<OperationCanceledException>());
        Assert.That(embedder.GenerateCalls, Is.EqualTo(1));
        Assert.That(random.NextCalls, Is.EqualTo(1));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_RejectsInvalidInputs()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)null!, ["a"], k: 1, minSupport: 1), Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query, new float[] { 1, 0, 0 }], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<string>)null!, ["a"], k: 1, minSupport: 1), Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha", " "], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1,
            decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1.5 }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1,
            decisionOptions: new NearestOutcomeDecisionOptions { UnsupportedValue = double.NaN }), Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_RejectsNullEntriesAndInvalidBounds()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], new string[] { null! }, k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(new string[] { null! }, ["a"], k: 1, minSupport: 1), Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1, goal: "sideways"), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha"], ["a"], k: 1, minSupport: 1, goal: "sideways"), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: -1, minSupport: 1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha"], ["a"], k: -1, minSupport: 1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 0), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 2), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha"], new string[] { null! }, k: 1, minSupport: 1), Throws.ArgumentException);
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_SeededRandom_RepeatsAndAdvancesAcrossItems()
    {
        const int seed = 17;
        // Epsilon 1 makes each action the explored index, so two Random(seed) batches can be compared
        // without hard-coding draws. Advancement is the wrapper's call count, not a later draw differing.
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.4, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "c1", Option = "c", Outcome = 0.1, EvidenceId = "c1", Text = "x", Vector = new float[] { 1, 0 } });

        var first = await store.DecideNearestOutcomeBatchAsync([query, query, query], ["a", "b", "c"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: Policy(new Random(seed)));
        var second = await store.DecideNearestOutcomeBatchAsync([query, query, query], ["a", "b", "c"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: Policy(new Random(seed)));

        Assert.That(second.Select(d => d.Action), Is.EqualTo(first.Select(d => d.Action)));
        Assert.That(second.Select(d => d.ActionProbability), Is.EqualTo(first.Select(d => d.ActionProbability)));

        var counted = new CountingRandom(seed);
        var countedBatch = await store.DecideNearestOutcomeBatchAsync([query, query, query], ["a", "b", "c"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: Policy(counted));
        Assert.That(countedBatch.Select(d => d.Action), Is.EqualTo(first.Select(d => d.Action)));
        Assert.That(countedBatch.Select(d => d.ActionProbability), Is.EqualTo(first.Select(d => d.ActionProbability)));
        Assert.That(counted.NextDoubleCalls, Is.EqualTo(3));
        Assert.That(counted.NextCalls, Is.EqualTo(3));

        var one = new CountingRandom(seed);
        var single = await store.DecideNearestOutcomeAsync(query, ["a", "b", "c"], 1, 1, "maximize", Policy(one));
        Assert.That(single.Action, Is.EqualTo(first[0].Action));
        Assert.That(one.NextDoubleCalls, Is.EqualTo(1));
        Assert.That(one.NextCalls, Is.EqualTo(1));

        static NearestOutcomeDecisionOptions Policy(Random random) => new()
        {
            Epsilon = 1d,
            Random = random,
        };
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_PreCanceledToken_ThrowsBeforeWork()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1, ct: canceled.Token),
            Throws.InstanceOf<OperationCanceledException>());

        var embedder = new CountingEmbedder(dimensions: 2);
        var textStore = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        Assert.That(async () => await textStore.DecideNearestOutcomeBatchAsync(["alpha"], ["a"], k: 1, minSupport: 1, ct: canceled.Token),
            Throws.InstanceOf<OperationCanceledException>());
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_CancellationBetweenItems_StopsBeforeNextItem()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        using var vectorCancel = new CancellationTokenSource();
        var vectorRandom = new CancelOnNextRandom(vectorCancel);

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query, query], ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.35, Random = vectorRandom }, ct: vectorCancel.Token),
            Throws.InstanceOf<OperationCanceledException>());
        Assert.That(vectorRandom.NextCalls, Is.EqualTo(1));

        var embedder = new CountingEmbedder(dimensions: 2);
        var textStore = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        var alpha = embedder.Embed("alpha");
        await textStore.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "alpha", Vector = alpha });
        using var textCancel = new CancellationTokenSource();
        var textRandom = new CancelOnNextRandom(textCancel);

        Assert.That(async () => await textStore.DecideNearestOutcomeBatchAsync(["alpha", "beta"], ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 0.35, Random = textRandom }, ct: textCancel.Token),
            Throws.InstanceOf<OperationCanceledException>());
        Assert.That(embedder.GenerateCalls, Is.EqualTo(1));
        Assert.That(textRandom.NextCalls, Is.EqualTo(1));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_CanceledToken_InvalidInputsStillFailValidation()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)null!, ["a"], k: 1, minSupport: 1, ct: canceled.Token),
            Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], new string[] { null! }, k: 1, minSupport: 1, ct: canceled.Token),
            Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1, goal: "sideways", ct: canceled.Token),
            Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(new string[] { null! }, ["a"], k: 1, minSupport: 1, ct: canceled.Token),
            Throws.ArgumentNullException);
    }

    [Test]
    public async Task DecideNearestOutcomeAsync_StateText_InvalidInputs_DoesNotEmbed()
    {
        var embedder = new CountingEmbedder(dimensions: 2);
        var store = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(async () => await store.DecideNearestOutcomeAsync("alpha", new string[] { null! }, k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeAsync("alpha", ["a"], k: 1, minSupport: 1, goal: "sideways"), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeAsync("alpha", ["a"], k: -1, minSupport: 1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeAsync("alpha", ["a"], k: 1, minSupport: 2), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeAsync("alpha", ["a"], k: 1, minSupport: 1, goal: "sideways", ct: canceled.Token),
            Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeAsync(" ", ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(embedder.GenerateCalls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_TextEmbedding_ObservesCallerToken()
    {
        using var cts = new CancellationTokenSource();
        var embedder = new CountingEmbedder(dimensions: 2) { CancelOnGenerate = true, CancelSource = cts };
        var store = await CreateStoreAsync(embedder, dimensions: 2, representation: "text");
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "alpha", Vector = embedder.Embed("alpha") });

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha", "beta"], ["a"], k: 1, minSupport: 1, ct: cts.Token),
            Throws.InstanceOf<OperationCanceledException>());
        Assert.That(embedder.GenerateCalls, Is.EqualTo(1));
        Assert.That(embedder.LastToken.CanBeCanceled, Is.True);
        Assert.That(embedder.LastToken.IsCancellationRequested, Is.True);
    }

    [Test]
    public async Task OutcomeDecisionLog_FromDecision_CopiesMetadataAndEvidenceIds()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "b", Outcome = 0.0, EvidenceId = "b1", Text = "x", Vector = new float[] { 1, 0 } });
        var decision = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize",
            decisionOptions: new NearestOutcomeDecisionOptions
            {
                Epsilon = 0.2,
                Random = new ScriptedRandom(doubles: [0.9], ints: [0])
            });

        var log = OutcomeDecisionLog.FromDecision("state-42", decision);

        Assert.That(log.StateId, Is.EqualTo("state-42"));
        Assert.That(log.Answer, Is.EqualTo("a"));
        Assert.That(log.Action, Is.EqualTo("a"));
        Assert.That(log.ActionProbability, Is.EqualTo(0.9).Within(1e-12));
        Assert.That(log.Exploratory, Is.False);
        Assert.That(log.Goal, Is.EqualTo("maximize"));
        Assert.That(log.K, Is.EqualTo(1));
        Assert.That(log.MinSupport, Is.EqualTo(1));
        Assert.That(log.DistanceMetric, Is.EqualTo(OutcomeStore.DefaultDistanceMetric));
        Assert.That(log.ReadAfterWrite, Is.EqualTo(OutcomeStore.DefaultReadAfterWrite));
        Assert.That(log.UnsupportedValue, Is.Null);
        Assert.That(log.Metadata, Is.Null);
        Assert.That(log.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "a1" }));
        Assert.That(log.EvidenceIdsByOption["b"], Is.EqualTo(new[] { "b1" }));
    }

    [Test]
    public void OutcomeDecisionLog_FromDecision_DefaultDecisionHasNoPropensityAndRejectsBlankStateId()
    {
        var summary = new OutcomeOptionSummary("a", 1.0, 1, 0.0, 0.0, new[] { "e1" }, true);
        var decision = new NearestOutcomeDecision("a", new Dictionary<string, OutcomeOptionSummary> { ["a"] = summary }, "maximize", 1, 1);

        var log = OutcomeDecisionLog.FromDecision("q-1", decision);

        Assert.That(log.Action, Is.Null);
        Assert.That(log.ActionProbability, Is.Null);
        Assert.That(log.Exploratory, Is.False);
        Assert.That(log.K, Is.EqualTo(1));
        Assert.That(log.MinSupport, Is.EqualTo(1));
        Assert.That(log.DistanceMetric, Is.EqualTo(OutcomeStore.DefaultDistanceMetric));
        Assert.That(log.ReadAfterWrite, Is.EqualTo(OutcomeStore.DefaultReadAfterWrite));
        Assert.That(log.UnsupportedValue, Is.Null);
        Assert.That(log.Metadata, Is.Null);
        Assert.That(log.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "e1" }));
        Assert.That(() => OutcomeDecisionLog.FromDecision(" ", decision), Throws.ArgumentException);
        Assert.That(() => OutcomeDecisionLog.FromDecision("", decision), Throws.ArgumentException);
    }

    [Test]
    public async Task OutcomeDecisionLog_FromDecision_RejectsNullDecisionAndIsolatesEvidence()
    {
        var evidenceIds = new List<string> { "e1" };
        var options = new Dictionary<string, OutcomeOptionSummary>
        {
            ["a"] = new("a", 1.0, 1, 0.0, 0.0, evidenceIds, true),
            ["b"] = new("b", null, 0, null, null, [], false),
            ["c"] = new("c", null, 0, null, null, null!, false),
        };
        var decision = new NearestOutcomeDecision("a", options, "maximize", 1, 1);

        Assert.That(() => OutcomeDecisionLog.FromDecision("state", null!), Throws.ArgumentNullException);
        Assert.That(() => OutcomeDecisionLog.FromDecision(null!, decision), Throws.ArgumentNullException);

        var log = OutcomeDecisionLog.FromDecision("state", decision);
        evidenceIds[0] = "changed";
        evidenceIds.Add("mutated");
        options.Remove("a");
        options["d"] = new("d", 0.0, 1, 0.0, 0.0, ["late"], true);

        Assert.Multiple(() =>
        {
            Assert.That(log.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "e1" }));
            Assert.That(log.EvidenceIdsByOption["a"], Is.Not.SameAs(evidenceIds));
            Assert.That(log.EvidenceIdsByOption.ContainsKey("d"), Is.False);
            Assert.That(log.EvidenceIdsByOption.ContainsKey("a"), Is.True);
            Assert.That(log.EvidenceIdsByOption["b"], Is.Empty);
            Assert.That(log.EvidenceIdsByOption["c"], Is.Empty);
            Assert.That(log.EvidenceIdsByOption["c"], Is.Not.Null);
        });

        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new float[] { 1, 0 };
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });
        var live = await store.DecideNearestOutcomeAsync(query, ["a", "b"], k: 1, minSupport: 1, goal: "maximize");
        var liveLog = OutcomeDecisionLog.FromDecision("live", live);

        Assert.That(live.Options["b"].Supported, Is.False);
        Assert.That(liveLog.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "a1" }));
        Assert.That(liveLog.EvidenceIdsByOption["b"], Is.Empty);
    }

    [Test]
    public void OutcomeDecisionLog_FromDecision_CopiesKnobsAndIsolatesMetadata()
    {
        var summary = new OutcomeOptionSummary("a", 1.0, 1, 0.0, 0.0, ["e1"], true);
        var decision = new NearestOutcomeDecision(
            "a",
            new Dictionary<string, OutcomeOptionSummary> { ["a"] = summary },
            "minimize",
            4,
            2,
            "cosine",
            "deferred",
            UnsupportedValue: 0.25);
        var supplied = new Dictionary<string, string>(StringComparer.Ordinal) { ["scorer"] = "v3", ["z"] = "later" };

        var log = OutcomeDecisionLog.FromDecision("state", decision, supplied);
        supplied["scorer"] = "changed";
        supplied["extra"] = "no";

        Assert.Multiple(() =>
        {
            Assert.That(log.Action, Is.Null);
            Assert.That(log.ActionProbability, Is.Null);
            Assert.That(log.K, Is.EqualTo(4));
            Assert.That(log.MinSupport, Is.EqualTo(2));
            Assert.That(log.DistanceMetric, Is.EqualTo("cosine"));
            Assert.That(log.ReadAfterWrite, Is.EqualTo("deferred"));
            Assert.That(log.UnsupportedValue, Is.EqualTo(0.25));
            Assert.That(log.Metadata, Is.Not.SameAs(supplied));
            Assert.That(log.Metadata!["scorer"], Is.EqualTo("v3"));
            Assert.That(log.Metadata.ContainsKey("extra"), Is.False);
        });

        var blankKey = new Dictionary<string, string> { [" "] = "x" };
        var nullValue = new Dictionary<string, string> { ["scorer"] = null! };
        Assert.That(() => OutcomeDecisionLog.FromDecision("state", decision, blankKey), Throws.ArgumentException.With.Message.Contains("key"));
        Assert.That(() => OutcomeDecisionLog.FromDecision("state", decision, nullValue), Throws.ArgumentException.With.Message.Contains("value"));
        Assert.That(() => log with { K = -1 }, Throws.InstanceOf<ArgumentOutOfRangeException>().With.Message.Contains("non-negative"));
        Assert.That(() => log with { MinSupport = 0 }, Throws.InstanceOf<ArgumentOutOfRangeException>().With.Message.Contains("MinSupport"));
        Assert.That(() => log with { DistanceMetric = " " }, Throws.ArgumentException.With.Message.Contains("DistanceMetric"));
        Assert.That(() => log with { UnsupportedValue = double.NaN }, Throws.InstanceOf<ArgumentOutOfRangeException>().With.Message.Contains("finite"));

        var empty = OutcomeDecisionLog.FromDecision("state", decision, new Dictionary<string, string>());
        Assert.That(empty.Metadata, Is.Not.Null);
        Assert.That(empty.Metadata, Is.Empty);
        Assert.That(OutcomeDecisionLog.FromDecision("state", decision, null).Metadata, Is.Null);
    }

    [Test]
    public void OutcomeDecisionLog_ToLog_CopiesCapturedKnobsAndLeavesHandBuiltKnobsNull()
    {
        var summary = new OutcomeOptionSummary("a", 1.0, 1, 0.0, 0.0, ["e1"], true);
        var decision = new NearestOutcomeDecision(
            "a",
            new Dictionary<string, OutcomeOptionSummary> { ["a"] = summary },
            "maximize",
            3,
            1,
            "cosine",
            "deferred",
            Action: "a",
            ActionProbability: 1d,
            UnsupportedValue: -0.5);
        var captured = VdmActionMetadata.FromDecision(decision).ToLog("captured");
        var handBuilt = new VdmActionMetadata("a", null, null, false, 0.5, "maximize", new Dictionary<string, IReadOnlyList<string>>())
            .ToLog("hand");

        Assert.Multiple(() =>
        {
            Assert.That(captured.K, Is.EqualTo(3));
            Assert.That(captured.MinSupport, Is.EqualTo(1));
            Assert.That(captured.DistanceMetric, Is.EqualTo("cosine"));
            Assert.That(captured.ReadAfterWrite, Is.EqualTo("deferred"));
            Assert.That(captured.UnsupportedValue, Is.EqualTo(-0.5));
            Assert.That(captured.Action, Is.EqualTo("a"));
            Assert.That(captured.ActionProbability, Is.EqualTo(1d));
            Assert.That(captured.Metadata, Is.Null);
            Assert.That(handBuilt.Action, Is.Null);
            Assert.That(handBuilt.ActionProbability, Is.Null);
            Assert.That(handBuilt.K, Is.Null);
            Assert.That(handBuilt.MinSupport, Is.Null);
            Assert.That(handBuilt.DistanceMetric, Is.Null);
            Assert.That(handBuilt.ReadAfterWrite, Is.Null);
            Assert.That(handBuilt.UnsupportedValue, Is.EqualTo(0.5));
            Assert.That(handBuilt.Metadata, Is.Null);
        });
    }

    [Test]
    public void OutcomeDecisionLog_Export_IsDeterministicForEmptyPartialAndNullAction()
    {
        var empty = new OutcomeDecisionLog("s", "none", null, null, false, "maximize", new Dictionary<string, IReadOnlyList<string>>());
        const string emptyJson = """{"StateId":"s","Answer":"none","Action":null,"ActionProbability":null,"Exploratory":false,"Goal":"maximize","K":null,"MinSupport":null,"DistanceMetric":null,"ReadAfterWrite":null,"UnsupportedValue":null,"EvidenceIdsByOption":{},"Metadata":null}""";
        Assert.That(empty.ToJson(), Is.EqualTo(emptyJson));
        Assert.That(OutcomeDecisionLog.ToJsonLines([]), Is.EqualTo(string.Empty));
        Assert.That(OutcomeDecisionLog.ToJsonLines([empty]), Is.EqualTo(emptyJson + "\n"));

        var reversed = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["b"] = ["late", "early"],
            ["a"] = [],
        };
        var reversedMeta = new Dictionary<string, string>(StringComparer.Ordinal) { ["z"] = "2", ["a"] = "1" };
        var forward = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["a"] = [],
            ["b"] = ["late", "early"],
        };
        var forwardMeta = new Dictionary<string, string>(StringComparer.Ordinal) { ["a"] = "1", ["z"] = "2" };
        var partial = new OutcomeDecisionLog("s", "a", null, null, true, "minimize", reversed)
        {
            K = 3,
            MinSupport = 1,
            DistanceMetric = "cosine",
            ReadAfterWrite = "deferred",
            UnsupportedValue = 0.25,
            Metadata = reversedMeta,
        };
        var sameContent = new OutcomeDecisionLog("s", "a", null, null, true, "minimize", forward)
        {
            K = 3,
            MinSupport = 1,
            DistanceMetric = "cosine",
            ReadAfterWrite = "deferred",
            UnsupportedValue = 0.25,
            Metadata = forwardMeta,
        };
        const string partialJson = """{"StateId":"s","Answer":"a","Action":null,"ActionProbability":null,"Exploratory":true,"Goal":"minimize","K":3,"MinSupport":1,"DistanceMetric":"cosine","ReadAfterWrite":"deferred","UnsupportedValue":0.25,"EvidenceIdsByOption":{"a":[],"b":["late","early"]},"Metadata":{"a":"1","z":"2"}}""";
        Assert.That(partial.ToJson(), Is.EqualTo(partialJson));
        Assert.That(sameContent.ToJson(), Is.EqualTo(partial.ToJson()));

        var sampled = partial with { Action = "b", ActionProbability = 0.1, Exploratory = true };
        string sampledJson = sampled.ToJson();
        Assert.That(sampledJson, Does.Contain("\"Action\":\"b\""));
        Assert.That(sampledJson, Does.Contain("\"ActionProbability\":0.1"));
        Assert.That(sampled.ToJson(), Is.EqualTo(sampledJson));

        var frame = OutcomeDecisionLog.ToFrame([empty, partial]);
        Assert.That(frame.RowCount, Is.EqualTo(2));
        Assert.That(frame.ColumnNames, Is.EqualTo(new[]
        {
            "state_id", "answer", "action", "action_probability", "exploratory", "goal",
            "k", "min_support", "distance_metric", "read_after_write", "unsupported_value",
            "evidence_ids", "metadata",
        }));
        Assert.That(frame.GetColumn<string>("action").IsNull(0), Is.True);
        Assert.That(frame.GetColumn<double>("action_probability").IsNull(0), Is.True);
        Assert.That(frame.GetColumn<string>("evidence_ids")[0], Is.EqualTo("{}"));
        Assert.That(frame.GetColumn<string>("metadata").IsNull(0), Is.True);
        Assert.That(frame.GetColumn<string>("evidence_ids")[1], Is.EqualTo("""{"a":[],"b":["late","early"]}"""));
        Assert.That(frame.GetColumn<string>("metadata")[1], Is.EqualTo("""{"a":"1","z":"2"}"""));
        Assert.That(frame.GetColumn<int>("k").IsNull(0), Is.True);
        Assert.That(frame.GetColumn<int>("k")[1], Is.EqualTo(3));
        Assert.That(frame.GetColumn<double>("unsupported_value").IsNull(0), Is.True);
        Assert.That(frame.GetColumn<double>("unsupported_value")[1], Is.EqualTo(0.25));

        var none = OutcomeDecisionLog.ToFrame(Array.Empty<OutcomeDecisionLog>());
        Assert.That(none.RowCount, Is.EqualTo(0));
        Assert.That(none.ColumnNames, Is.EqualTo(frame.ColumnNames));

        Assert.That(() => OutcomeDecisionLog.ToJsonLines(null!), Throws.ArgumentNullException);
        Assert.That(() => OutcomeDecisionLog.ToFrame(null!), Throws.ArgumentNullException);
        Assert.That(() => OutcomeDecisionLog.ToJsonLines([empty, null!]), Throws.ArgumentException.With.Message.Contains("null"));
        Assert.That(() => (empty with { ActionProbability = double.NaN }).ToJson(), Throws.ArgumentException.With.Message.Contains("finite"));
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
    public void IsFinite_AndIsZeroVector_PreserveEmptyAndNumericPredicates()
    {
        Assert.Multiple(() =>
        {
            Assert.That(OutcomeStore.IsFinite([]), Is.True);
            Assert.That(OutcomeStore.IsZeroVector([]), Is.True);
            Assert.That(OutcomeStore.IsFinite([float.NaN]), Is.False);
            Assert.That(OutcomeStore.IsFinite([float.PositiveInfinity]), Is.False);
            Assert.That(OutcomeStore.IsFinite([float.NegativeInfinity]), Is.False);
            Assert.That(OutcomeStore.IsFinite([1f, -0f]), Is.True);
            Assert.That(OutcomeStore.IsZeroVector([0f, -0f]), Is.True);
            Assert.That(OutcomeStore.IsZeroVector([1f, 0f]), Is.False);
        });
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

    static async Task<OutcomeStore> CreateStoreAsync(IEmbeddingGenerator<string, Embedding<float>> embedder, int dimensions, string representation)
    {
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

    sealed class ScriptedRandom : Random
    {
        readonly Queue<double> doubles;
        readonly Queue<int> ints;

        public ScriptedRandom(IEnumerable<double> doubles, IEnumerable<int>? ints = null)
        {
            this.doubles = new Queue<double>(doubles);
            this.ints = new Queue<int>(ints ?? Array.Empty<int>());
        }

        public override double NextDouble()
            => doubles.Count > 0 ? doubles.Dequeue() : throw new InvalidOperationException("No scripted NextDouble value.");

        public override int Next(int maxValue)
            => ints.Count > 0 ? ints.Dequeue() : throw new InvalidOperationException("No scripted Next value.");
    }

    sealed class CountingRandom : Random
    {
        readonly Random inner;

        public CountingRandom(int seed) => inner = new Random(seed);

        public int NextDoubleCalls { get; private set; }

        public int NextCalls { get; private set; }

        public override double NextDouble()
        {
            NextDoubleCalls++;
            return inner.NextDouble();
        }

        public override int Next(int maxValue)
        {
            NextCalls++;
            return inner.Next(maxValue);
        }
    }

    sealed class CancelOnNextRandom : Random
    {
        readonly CancellationTokenSource source;

        public CancelOnNextRandom(CancellationTokenSource source) => this.source = source;

        public int NextCalls { get; private set; }

        public override double NextDouble() => 0d;

        public override int Next(int maxValue)
        {
            NextCalls++;
            source.Cancel();
            return 0;
        }
    }

    sealed class CountingEmbedder(int dimensions) : IEmbeddingGenerator<string, Embedding<float>>
    {
        readonly HashEmbeddingGenerator inner = new(dimensions);

        public EmbeddingGeneratorMetadata Metadata => inner.Metadata;

        public int GenerateCalls { get; private set; }

        public bool CancelOnGenerate { get; init; }

        public CancellationTokenSource? CancelSource { get; init; }

        public CancellationToken LastToken { get; private set; }

        public ReadOnlyMemory<float> Embed(string text) => inner.Embed(text);

        public object? GetService(Type serviceType, object? serviceKey = null)
            => inner.GetService(serviceType, serviceKey);

        public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            GenerateCalls++;
            LastToken = cancellationToken;
            if (CancelOnGenerate)
            {
                CancelSource?.Cancel();
                cancellationToken.ThrowIfCancellationRequested();
            }

            return await inner.GenerateAsync(values, options, cancellationToken);
        }

        public void Dispose() => inner.Dispose();
    }
}

using CommunityToolkit.VectorData.InMemory;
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
    public async Task DecideNearestOutcomeBatchAsync_RejectsInvalidInputs()
    {
        var store = await CreateStoreAsync(dimensions: 2, representation: "features");
        var query = new ReadOnlyMemory<float>(new float[] { 1, 0 });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "a", Outcome = 1.0, EvidenceId = "a1", Text = "x", Vector = new float[] { 1, 0 } });

        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)null!, ["a"], k: 1, minSupport: 1), Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<ReadOnlyMemory<float>>)[], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(Enumerable.Repeat(query, 129).ToArray(), ["a"], k: 1, minSupport: 1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query, new float[] { 1, 0, 0 }], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<string>)null!, ["a"], k: 1, minSupport: 1), Throws.ArgumentNullException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync((IReadOnlyList<string>)[], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(["alpha", " "], ["a"], k: 1, minSupport: 1), Throws.ArgumentException);
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync(Enumerable.Repeat("alpha", 129).ToArray(), ["a"], k: 1, minSupport: 1), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1,
            decisionOptions: new NearestOutcomeDecisionOptions { Epsilon = 1.5 }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await store.DecideNearestOutcomeBatchAsync([query], ["a"], k: 1, minSupport: 1,
            decisionOptions: new NearestOutcomeDecisionOptions { UnsupportedValue = double.NaN }), Throws.TypeOf<ArgumentOutOfRangeException>());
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
        Assert.That(log.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "e1" }));
        Assert.That(() => OutcomeDecisionLog.FromDecision(" ", decision), Throws.ArgumentException);
        Assert.That(() => OutcomeDecisionLog.FromDecision("", decision), Throws.ArgumentException);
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
}

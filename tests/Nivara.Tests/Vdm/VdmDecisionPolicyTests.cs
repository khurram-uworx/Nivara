using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmDecisionPolicyTests
{
    const string StateText = "refund duplicate charge billing";

    [Test]
    public void Clone_ThroughBaseReference_KeepsVdmFieldsAndSharesRandom()
    {
        var random = new Random(1);
        var filters = new Dictionary<string, object?> { ["tenant"] = "acme" };
        var original = new VdmDecisionOptions
        {
            ModelId = "nivara-vdm",
            NearestK = 3,
            MinSupport = 2,
            Goal = "minimize",
            Epsilon = 0.2,
            RandomSeed = 9,
            Random = random,
            UnsupportedValue = -1,
            Filters = filters,
            ExactMatch = true,
            IncludeDecisionTrace = true,
            AdditionalProperties = new AdditionalPropertiesDictionary { ["marker"] = 1 },
        };

        DecisionOptions clonedBase = original.Clone();
        var cloned = clonedBase as VdmDecisionOptions;

        Assert.That(cloned, Is.Not.Null);
        Assert.That(cloned, Is.Not.SameAs(original));
        Assert.That(cloned!.ModelId, Is.EqualTo("nivara-vdm"));
        Assert.That(cloned.NearestK, Is.EqualTo(3));
        Assert.That(cloned.MinSupport, Is.EqualTo(2));
        Assert.That(cloned.Goal, Is.EqualTo("minimize"));
        Assert.That(cloned.Epsilon, Is.EqualTo(0.2));
        Assert.That(cloned.RandomSeed, Is.EqualTo(9));
        Assert.That(cloned.Random, Is.SameAs(random));
        Assert.That(cloned.UnsupportedValue, Is.EqualTo(-1));
        Assert.That(cloned.ExactMatch, Is.True);
        Assert.That(cloned.IncludeDecisionTrace, Is.True);
        Assert.That(cloned.Filters, Is.Not.SameAs(filters));
        Assert.That(cloned.Filters!["tenant"], Is.EqualTo("acme"));
        Assert.That(cloned.AdditionalProperties, Is.Not.SameAs(original.AdditionalProperties));
        Assert.That(cloned.AdditionalProperties!["marker"], Is.EqualTo(1));
    }

    [Test]
    public async Task GetDecisionAsync_DefaultCall_DoesNotAttachActionMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);

        var response = await client.GetDecisionAsync(ChoiceRequest("a", "b"));
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out _), Is.True);
        Assert.That(VdmActionMetadata.TryGet(answer, out _), Is.False);
        Assert.That(answer.AdditionalProperties!.ContainsKey(VdmDecisionMetadata.AdditionalPropertiesKey), Is.True);
        Assert.That(answer.AdditionalProperties.ContainsKey(VdmActionMetadata.AdditionalPropertiesKey), Is.False);
    }

    [Test]
    public async Task GetDecisionAsync_EpsilonExplore_KeepsEvidenceAnswerAndReportsAction()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);
        var request = ChoiceRequest("a", "b");

        var baseline = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request)).Answers[0];
        var explored = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request, new VdmDecisionOptions
        {
            Epsilon = 0.2,
            Random = new ScriptedRandom(doubles: [0.05], ints: [1]),
        })).Answers[0];

        Assert.That(explored.SelectedCandidateId, Is.EqualTo(baseline.SelectedCandidateId));
        Assert.That(explored.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(explored, out var metadata), Is.True);
        Assert.That(metadata!.Answer, Is.EqualTo("a"));
        Assert.That(metadata.Action, Is.EqualTo("b"));
        Assert.That(metadata.Action, Is.Not.EqualTo(explored.SelectedCandidateId));
        Assert.That(metadata.ActionProbability, Is.EqualTo(0.1).Within(1e-12));
        Assert.That(metadata.Exploratory, Is.True);

        var log = metadata.ToLog("state-1");
        Assert.That(log.StateId, Is.EqualTo("state-1"));
        Assert.That(log.Answer, Is.EqualTo("a"));
        Assert.That(log.Action, Is.EqualTo("b"));
        Assert.That(log.K, Is.EqualTo(5));
        Assert.That(log.MinSupport, Is.EqualTo(1));
        Assert.That(log.DistanceMetric, Is.EqualTo(OutcomeStore.DefaultDistanceMetric));
        Assert.That(log.ReadAfterWrite, Is.EqualTo(OutcomeStore.DefaultReadAfterWrite));
        Assert.That(log.Metadata, Is.Null);
        Assert.That(log.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "ea" }));
        Assert.That(log.EvidenceIdsByOption["b"], Is.EqualTo(new[] { "eb" }));
    }

    [Test]
    public async Task GetDecisionAsync_EpsilonZero_AttachesGreedyActionWithoutChangingAnswer()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            Epsilon = 0,
            RandomSeed = 7,
        })).Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.EqualTo("a"));
        Assert.That(metadata.ActionProbability, Is.EqualTo(1.0).Within(1e-12));
        Assert.That(metadata.Exploratory, Is.False);
    }

    [Test]
    public async Task GetDecisionAsync_UnsupportedPrior_RefusesAndStillReportsSampledAction()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var vector = embedder.Embed(StateText);
        await store.UpsertAsync(new OutcomeRecord
        {
            Key = "u1",
            Option = "unsupported",
            Outcome = 0.9,
            EvidenceId = "u1",
            Text = StateText,
            Vector = vector,
        });
        using var client = new VdmDecisionClient(store) { NearestK = 2, MinSupport = 2 };

        var response = await client.GetDecisionAsync(ChoiceRequest("unsupported", "missing"), new VdmDecisionOptions
        {
            UnsupportedValue = -1,
            Epsilon = 0.2,
            Random = new ScriptedRandom(doubles: [0.9], ints: [1]),
        });

        Assert.That(response.Answers[0], Is.InstanceOf<UnansweredDecisionAnswer>());
        var refused = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(refused.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmActionMetadata.TryGet(refused, out var metadata), Is.True);
        Assert.That(metadata!.Answer, Is.EqualTo("none"));
        Assert.That(metadata.Action, Is.EqualTo("missing"));
        Assert.That(metadata.Exploratory, Is.True);
        Assert.That(metadata.ActionProbability, Is.EqualTo(0.5).Within(1e-12));
    }

    [Test]
    public async Task GetDecisionAsync_AdditionalPropertiesPolicy_MatchesSeededStoreCall()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);
        var options = new DecisionOptions
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [VdmDecisionOptions.EpsilonKey] = 0.2,
                [VdmDecisionOptions.RandomSeedKey] = 123,
            },
        };

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), options)).Answers[0];
        var direct = await store.DecideNearestOutcomeAsync(StateText, ["a", "b"], k: 5, minSupport: 1, goal: "maximize",
            new NearestOutcomeDecisionOptions { Epsilon = 0.2, Random = new Random(123) });

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.EqualTo(direct.Action));
        Assert.That(metadata.ActionProbability, Is.EqualTo(direct.ActionProbability));
    }

    [Test]
    public async Task GetDecisionAsync_TypedEpsilon_OverridesAdditionalProperties()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);
        var options = new VdmDecisionOptions
        {
            Epsilon = 0.2,
            Random = new ScriptedRandom(doubles: [0.9], ints: [0]),
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [VdmDecisionOptions.EpsilonKey] = 0.0,
                [VdmDecisionOptions.RandomSeedKey] = 1,
            },
        };

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), options)).Answers[0];

        Assert.That(VdmActionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.EqualTo("a"));
        Assert.That(metadata.Exploratory, Is.False);
        Assert.That(metadata.ActionProbability, Is.EqualTo(0.9).Within(1e-12));
    }

    [Test]
    public async Task GetDecisionAsync_InvalidPolicy_Throws()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store);
        var request = ChoiceRequest("a", "b");

        var epsilon = Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions { Epsilon = 1.5, RandomSeed = 1 }));
        Assert.That((await epsilon)!.Message, Does.Contain("Epsilon"));

        var missingSeed = Assert.ThrowsAsync<ArgumentException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions { Epsilon = 0.2 }));
        Assert.That((await missingSeed)!.Message, Does.Contain("Random"));

        var both = Assert.ThrowsAsync<ArgumentException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions { Epsilon = 0.2, Random = new Random(1), RandomSeed = 1 }));
        Assert.That((await both)!.Message, Does.Contain("both"));

        var seedOnly = Assert.ThrowsAsync<ArgumentException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions { RandomSeed = 1 }));
        Assert.That((await seedOnly)!.Message, Does.Contain("Epsilon"));

        var prior = Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions { UnsupportedValue = double.NaN }));
        Assert.That((await prior)!.Message, Does.Contain("finite"));

        var filter = Assert.ThrowsAsync<ArgumentException>(() => client.GetDecisionAsync(request, new VdmDecisionOptions
        {
            Filters = new Dictionary<string, object?> { [" "] = "acme" },
        }));
        var filterException = await filter;
        Assert.That(filterException!.Message, Does.Contain("empty").IgnoreCase);
        Assert.That(filterException.ParamName, Is.EqualTo("options"));
    }

    [Test]
    public async Task GetDecisionAsync_RandomInAdditionalProperties_DoesNotSatisfySeed()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store);
        var options = new DecisionOptions
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [VdmDecisionOptions.EpsilonKey] = 0.2,
                [VdmDecisionOptions.RandomSeedKey] = new Random(1),
            },
        };

        var ex = await Assert.ThrowsAsync<ArgumentException>(() => client.GetDecisionAsync(ChoiceRequest("a", "b"), options));
        Assert.That(ex!.Message, Does.Contain("Random"));
    }

    [Test]
    public async Task GetDecisionAsync_SemanticHead_DoesNotSampleOrAttachAction()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var random = new ScriptedRandom(doubles: [], ints: []);

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            Epsilon = 0.2,
            Random = random,
        })).Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("b"));
        Assert.That(VdmActionMetadata.TryGet(answer, out _), Is.False);
        Assert.That(random.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_NearestHeadEpsilon_SamplesOnce()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));
        var random = new ScriptedRandom(doubles: [0.05], ints: [1]);

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            Epsilon = 0.2,
            Random = random,
        })).Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.EqualTo("b"));
        Assert.That(random.Calls, Is.EqualTo(2));
    }

    [Test]
    public async Task GetDecisionAsync_NearestHeadRefusal_DoesNotSampleTwice()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var vector = embedder.Embed(StateText);
        await store.UpsertAsync(new OutcomeRecord
        {
            Key = "u1",
            Option = "unsupported",
            Outcome = 0.9,
            EvidenceId = "u1",
            Text = StateText,
            Vector = vector,
        });
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store)) { NearestK = 2, MinSupport = 2 };
        var random = new ScriptedRandom(doubles: [0.9], ints: [1]);

        var response = await client.GetDecisionAsync(ChoiceRequest("unsupported", "missing"), new VdmDecisionOptions
        {
            UnsupportedValue = -1,
            Epsilon = 0.2,
            Random = random,
        });

        Assert.That(response.Answers[0], Is.InstanceOf<UnansweredDecisionAnswer>());
        Assert.That(VdmActionMetadata.TryGet(response.Answers[0], out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.EqualTo("missing"));
        Assert.That(random.Calls, Is.EqualTo(2));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_SharedRandom_DoesNotConsultHead()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, "s1");
        await SeedPairAsync(store, embedder, "s2", keySuffix: "2");
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var random = new ScriptedRandom(doubles: [0.05, 0.5], ints: [1, 0]);
        var question = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a"), new DecisionCandidate("b", "b")]);

        var results = await client.DecideNearestOutcomeBatchAsync(["s1", "s2"], question, new VdmDecisionOptions
        {
            Epsilon = 0.2,
            Random = random,
        });

        Assert.That(results, Has.Count.EqualTo(2));
        Assert.That(((ChoiceDecisionAnswer)results[0].Answer).SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(((ChoiceDecisionAnswer)results[1].Answer).SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(results[0].Decision.Action, Is.EqualTo("b"));
        Assert.That(results[1].Decision.Action, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(results[0].Answer, out var first), Is.True);
        Assert.That(first!.Action, Is.EqualTo("b"));
        Assert.That(random.Calls, Is.EqualTo(4));
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(2));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_EmptyStates_ReturnsEmptyAndRejectsInvalidPolicy()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var question = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a"), new DecisionCandidate("b", "b")]);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        var results = await client.DecideNearestOutcomeBatchAsync([], question, cancellationToken: canceled.Token);

        Assert.That(results, Is.Empty);
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
        Assert.That(async () => await client.DecideNearestOutcomeBatchAsync(null!, question, cancellationToken: canceled.Token),
            Throws.ArgumentNullException);
        Assert.That(async () => await client.DecideNearestOutcomeBatchAsync([], question, new VdmDecisionOptions { Epsilon = 1.5 }, canceled.Token),
            Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_NamedQuestions_DoNotConsultHead()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, "s1");
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var random = new ScriptedRandom(doubles: [0.05], ints: [1]);
        var pick = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a"), new DecisionCandidate("b", "b")]);
        var onlyB = new ChoiceDecisionQuestion("only-b", [new DecisionCandidate("b", "b")]);
        var policy = new VdmDecisionOptions { Epsilon = 0.2, Random = random };

        var results = await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeBatchItem("s1", pick, policy),
            new VdmNearestOutcomeBatchItem("s1", onlyB),
            new VdmNearestOutcomeBatchItem("s1", pick),
        ]);

        Assert.That(results, Has.Count.EqualTo(3));
        Assert.That(results.Select(r => r.Answer.QuestionId), Is.EqualTo(new[] { "pick", "only-b", "pick" }));
        Assert.That(((ChoiceDecisionAnswer)results[0].Answer).SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(((ChoiceDecisionAnswer)results[1].Answer).SelectedCandidateId, Is.EqualTo("b"));
        Assert.That(((ChoiceDecisionAnswer)results[2].Answer).SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(results[0].Decision.Action, Is.EqualTo("b"));
        Assert.That(results[1].Decision.Action, Is.Null);
        Assert.That(results[2].Decision.Action, Is.Null);
        Assert.That(random.Calls, Is.EqualTo(2));
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(3));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_SeparateSeeds_DoNotContinueOneSequence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, "s1");
        using var client = new VdmDecisionClient(store);
        var question = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a"), new DecisionCandidate("b", "b")]);

        var seeded = await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, RandomSeed = 19 }),
            new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, RandomSeed = 19 }),
        ]);
        var sequence = new Random(19);
        var first = await client.DecideNearestOutcomeBatchAsync(
            [new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, Random = sequence })]);
        var second = await client.DecideNearestOutcomeBatchAsync(
            [new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, Random = sequence })]);
        var shared = new Random(19);
        var continued = await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, Random = shared }),
            new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 1d, Random = shared }),
        ]);

        Assert.That(seeded[0].Decision.Action, Is.EqualTo(first[0].Decision.Action));
        Assert.That(seeded[1].Decision.Action, Is.EqualTo(first[0].Decision.Action));
        Assert.That(continued.Select(r => r.Decision.Action), Is.EqualTo(new[] { first[0].Decision.Action, second[0].Decision.Action }));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_InvalidLaterItem_DoesNotEmbed()
    {
        var embedder = new ThrowingEmbedder();
        var store = await CreateStoreAsync(embedder, dimensions: 2);
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var question = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a")]);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        Assert.That(async () => await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeBatchItem("s1", question, new VdmDecisionOptions { Epsilon = 0.2, Random = new Random(1) }),
            new VdmNearestOutcomeBatchItem("s2", question, new VdmDecisionOptions { Epsilon = 1.5 }),
        ], canceled.Token), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(async () => await client.DecideNearestOutcomeBatchAsync((IReadOnlyList<VdmNearestOutcomeBatchItem>)[null!], canceled.Token),
            Throws.ArgumentNullException);
        var empty = await client.DecideNearestOutcomeBatchAsync((IReadOnlyList<VdmNearestOutcomeBatchItem>)[], canceled.Token);
        Assert.That(empty, Is.Empty);
        Assert.That(embedder.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideNearestOutcomeBatchAsync_QueryVectors_DoNotEmbed()
    {
        using var inner = new HashEmbeddingGenerator(dimensions: 384);
        var embedder = new BatchCountingEmbedder(inner);
        var store = await CreateStoreAsync(embedder, inner.Dimensions);
        var vector = inner.Embed("s1");
        await store.UpsertAsync(new OutcomeRecord { Key = "a", Option = "a", Outcome = 1.0, EvidenceId = "ea", Text = "s1", Vector = vector });
        await store.UpsertAsync(new OutcomeRecord { Key = "b", Option = "b", Outcome = 0.0, EvidenceId = "eb", Text = "s1", Vector = vector });
        using var client = new VdmDecisionClient(store, new FixedHead("b"));
        var pick = new ChoiceDecisionQuestion("pick", [new DecisionCandidate("a", "a"), new DecisionCandidate("b", "b")]);
        var onlyB = new ChoiceDecisionQuestion("only-b", [new DecisionCandidate("b", "b")]);
        using var canceled = new CancellationTokenSource();
        canceled.Cancel();

        var results = await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeVectorBatchItem(vector, pick),
            new VdmNearestOutcomeVectorBatchItem(vector, onlyB),
        ]);
        var empty = await client.DecideNearestOutcomeBatchAsync((IReadOnlyList<VdmNearestOutcomeVectorBatchItem>)[], canceled.Token);

        Assert.That(results.Select(r => r.Answer.QuestionId), Is.EqualTo(new[] { "pick", "only-b" }));
        Assert.That(((ChoiceDecisionAnswer)results[0].Answer).SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(((ChoiceDecisionAnswer)results[1].Answer).SelectedCandidateId, Is.EqualTo("b"));
        Assert.That(empty, Is.Empty);
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(2));
        Assert.That(embedder.Calls, Is.EqualTo(0));
        Assert.That(async () => await client.DecideNearestOutcomeBatchAsync(
        [
            new VdmNearestOutcomeVectorBatchItem(vector, pick),
            new VdmNearestOutcomeVectorBatchItem(vector, pick, new VdmDecisionOptions { Epsilon = 1.5 }),
        ], canceled.Token), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(2));
        Assert.That(embedder.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_MetadataFilter_ChangesSupportedAnswer()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var vector = embedder.Embed(StateText);
        await store.UpsertAsync(new OutcomeRecord
        {
            Key = "high",
            Option = "high",
            Outcome = 0.9,
            EvidenceId = "h1",
            Text = StateText,
            Vector = vector,
            Metadata = new Dictionary<string, object?> { ["tenant"] = "other" },
        });
        await store.UpsertAsync(new OutcomeRecord
        {
            Key = "low",
            Option = "low",
            Outcome = 0.1,
            EvidenceId = "l1",
            Text = StateText,
            Vector = vector,
            Metadata = new Dictionary<string, object?> { ["tenant"] = "acme" },
        });
        using var client = new VdmDecisionClient(store);
        var request = ChoiceRequest("high", "low");

        var unfiltered = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request)).Answers[0];
        var filtered = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request, new VdmDecisionOptions
        {
            Filters = new Dictionary<string, object?> { ["tenant"] = "acme" },
        })).Answers[0];

        Assert.That(unfiltered.SelectedCandidateId, Is.EqualTo("high"));
        Assert.That(filtered.SelectedCandidateId, Is.EqualTo("low"));
        Assert.That(VdmActionMetadata.TryGet(filtered, out var metadata), Is.True);
        Assert.That(metadata!.Action, Is.Null);
        Assert.That(metadata.EvidenceIdsByOption["low"], Is.EqualTo(new[] { "l1" }));
    }

    [Test]
    public async Task GetDecisionAsync_ExactMatch_KeepsOnlyFingerprintEvidence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var exact = embedder.Embed(StateText).ToArray();
        var near = exact.ToArray();
        near[0] += 0.25f;
        await store.UpsertAsync(new OutcomeRecord { Key = "exact", Option = "a", Outcome = 0.2, EvidenceId = "exact", Text = StateText, Vector = exact });
        await store.UpsertAsync(new OutcomeRecord { Key = "near", Option = "a", Outcome = 0.9, EvidenceId = "near", Text = StateText, Vector = near });
        await store.UpsertAsync(new OutcomeRecord { Key = "b", Option = "b", Outcome = 0.1, EvidenceId = "eb", Text = StateText, Vector = exact });
        using var client = new VdmDecisionClient(store) { NearestK = 2 };

        var open = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            IncludeDecisionTrace = true,
        })).Answers[0];
        var matched = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            ExactMatch = true,
            IncludeDecisionTrace = true,
        })).Answers[0];

        Assert.That(VdmActionMetadata.TryGet(open, out var openMeta), Is.True);
        Assert.That(openMeta!.EvidenceIdsByOption["a"], Is.EquivalentTo(new[] { "exact", "near" }));
        Assert.That(VdmActionMetadata.TryGet(matched, out var matchedMeta), Is.True);
        Assert.That(matchedMeta!.EvidenceIdsByOption["a"], Is.EqualTo(new[] { "exact" }));
        Assert.That(matched.SelectedCandidateId, Is.EqualTo(open.SelectedCandidateId));
    }

    [Test]
    public async Task GetDecisionAsync_IncludeDecisionTrace_AttachesAnswerWithoutSampling()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await SeedPairAsync(store, embedder, StateText);
        using var client = new VdmDecisionClient(store);

        var answer = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(ChoiceRequest("a", "b"), new VdmDecisionOptions
        {
            IncludeDecisionTrace = true,
        })).Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("a"));
        Assert.That(VdmActionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Answer, Is.EqualTo("a"));
        Assert.That(metadata.Action, Is.Null);
        Assert.That(metadata.ActionProbability, Is.Null);
        var blank = Assert.Throws<ArgumentException>(() => metadata.ToLog(" "));
        Assert.That(blank!.ParamName, Is.EqualTo("stateId"));
    }

    static DecisionRequest ChoiceRequest(string left, string right)
        => new([
            new ChoiceDecisionQuestion("pick", [new DecisionCandidate(left, left), new DecisionCandidate(right, right)]),
        ])
        {
            State = JsonSerializer.SerializeToElement(StateText),
        };

    static Task<OutcomeStore> CreateStoreAsync(HashEmbeddingGenerator embedder)
        => CreateStoreAsync(embedder, embedder.Dimensions);

    static async Task<OutcomeStore> CreateStoreAsync(IEmbeddingGenerator<string, Embedding<float>> embedder, int dimensions)
    {
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", dimensions, "text-bag");
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
        await collection.EnsureCollectionExistsAsync();
        return new OutcomeStore(collection, embedder, profile);
    }

    static async Task SeedPairAsync(OutcomeStore store, HashEmbeddingGenerator embedder, string text, string keySuffix = "")
    {
        var vector = embedder.Embed(text);
        await store.UpsertAsync(new OutcomeRecord { Key = "a" + keySuffix, Option = "a", Outcome = 1.0, EvidenceId = "ea" + keySuffix, Text = text, Vector = vector });
        await store.UpsertAsync(new OutcomeRecord { Key = "b" + keySuffix, Option = "b", Outcome = 0.0, EvidenceId = "eb" + keySuffix, Text = text, Vector = vector });
    }

    sealed class BatchCountingEmbedder(HashEmbeddingGenerator inner) : IEmbeddingGenerator<string, Embedding<float>>
    {
        public int Calls { get; private set; }

        public EmbeddingGeneratorMetadata Metadata => inner.Metadata;

        public object? GetService(Type serviceType, object? serviceKey = null)
            => inner.GetService(serviceType, serviceKey);

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            return inner.GenerateAsync(values, options, cancellationToken);
        }

        public void Dispose() => inner.Dispose();
    }

    sealed class ThrowingEmbedder : IEmbeddingGenerator<string, Embedding<float>>
    {
        public int Calls { get; private set; }

        public EmbeddingGeneratorMetadata Metadata { get; } = new(null, null, null, 2);

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            Calls++;
            throw new InvalidOperationException("Embedding should not run.");
        }

        public void Dispose()
        {
        }
    }

    sealed class FixedHead(string choice) : IVdmChoiceHead
    {
        public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
            => new(new VdmChoiceDecision(choice, 0.9, new Dictionary<string, double> { [choice] = 0.9 }, 0d, false, false));
    }

    sealed class ScriptedRandom : Random
    {
        readonly Queue<double> doubles;
        readonly Queue<int> ints;

        public ScriptedRandom(IEnumerable<double> doubles, IEnumerable<int>? ints = null)
        {
            this.doubles = new Queue<double>(doubles);
            this.ints = new Queue<int>(ints ?? []);
        }

        public int Calls { get; private set; }

        public override double NextDouble()
        {
            Calls++;
            return doubles.Count > 0 ? doubles.Dequeue() : throw new InvalidOperationException("No scripted NextDouble value.");
        }

        public override int Next(int maxValue)
        {
            Calls++;
            return ints.Count > 0 ? ints.Dequeue() : throw new InvalidOperationException("No scripted Next value.");
        }
    }
}

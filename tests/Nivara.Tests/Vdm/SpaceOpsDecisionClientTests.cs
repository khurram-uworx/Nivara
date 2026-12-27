using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsDecisionClientTests
{
    [Test]
    public async Task GetDecisionAsync_ChoiceQuestion_SelectsNearestReferenceLabel()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account")),
            new SpaceOpsLabeledReference("account", embedder.Embed("locked out account login")),
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("billing", embedder.Embed("duplicate card charge billing")),
            new SpaceOpsLabeledReference("shipping", embedder.Embed("package delivered tracking shipping")),
            new SpaceOpsLabeledReference("shipping", embedder.Embed("missing box delivery address shipped"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);

        Assert.That(response.Answers, Has.Count.EqualTo(1));
        var answer = (ChoiceDecisionAnswer)response.Answers[0];
        Assert.That(answer.QuestionId, Is.EqualTo("team"));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "account", "billing", "shipping" }));
        Assert.That(answer.Probabilities.Sum(p => p.Value), Is.EqualTo(1.0).Within(1e-9));
        Assert.That(answer.Probabilities.Single(p => p.Id == "billing").Value, Is.GreaterThan(answer.Probabilities.Single(p => p.Id == "account").Value));
    }

    [Test]
    public async Task GetDecisionAsync_BinaryQuestion_MapsTrueProbability()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("true", embedder.Embed("billing refund duplicate charge")),
            new SpaceOpsLabeledReference("true", embedder.Embed("charged twice invoice")),
            new SpaceOpsLabeledReference("false", embedder.Embed("account login password")),
            new SpaceOpsLabeledReference("false", embedder.Embed("shipping delivery tracking"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new BinaryDecisionQuestion("refund", "Is this a billing refund issue?", "billing refund", "not billing refund")
        ])
        {
            State = JsonSerializer.SerializeToElement("duplicate charge refund")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (BinaryDecisionAnswer)response.Answers[0];

        Assert.That(answer.QuestionId, Is.EqualTo("refund"));
        Assert.That(answer.TrueProbability, Is.GreaterThan(0.5));
        Assert.That(answer.TrueProbability, Is.LessThanOrEqualTo(1.0));
    }

    [Test]
    public async Task GetDecisionAsync_ScoreQuestion_ReturnsLevelProbabilitiesAndExpectedScore()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("low", embedder.Embed("minor typo cosmetic")),
            new SpaceOpsLabeledReference("medium", embedder.Embed("feature request improvement")),
            new SpaceOpsLabeledReference("high", embedder.Embed("outage security data loss urgent"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var question = new ScoreDecisionQuestion("urgency",
        [
            new DecisionScoreLevel("low", "Can wait"),
            new DecisionScoreLevel("medium", "Soon"),
            new DecisionScoreLevel("high", "Immediate")
        ], "How urgent is this?");

        var request = new DecisionRequest([question])
        {
            State = JsonSerializer.SerializeToElement("production outage data loss urgent")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ScoreDecisionAnswer)response.Answers[0];

        Assert.That(answer.QuestionId, Is.EqualTo("urgency"));
        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "low", "medium", "high" }));
        Assert.That(answer.Probabilities.Sum(p => p.Value), Is.EqualTo(1.0).Within(1e-9));
        Assert.That(answer.Score, Is.Not.Null);
        Assert.That(answer.Score!.Value, Is.GreaterThan(1.0));
        Assert.That(answer.GetExpectedScore(question), Is.EqualTo(answer.Score!.Value).Within(1e-9));
    }

    [Test]
    public async Task GetDecisionAsync_MissingReferences_ReturnsUnansweredRefusal()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        using var client = new SpaceOpsDecisionClient(embedder, Array.Empty<SpaceOpsLabeledReference>());
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.QuestionId, Is.EqualTo("team"));
        Assert.That(answer.Kind, Is.EqualTo(DecisionKind.Choice));
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
    }

    [Test]
    public async Task GetDecisionAsync_MissingCandidateReference_ReturnsUnansweredRefusal()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
    }

    [Test]
    public async Task GetDecisionAsync_MissingStateAndContents_ThrowsArgumentException()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        using var client = new SpaceOpsDecisionClient(embedder, [new SpaceOpsLabeledReference("a", embedder.Embed("a"))]);
        var request = new DecisionRequest([new BinaryDecisionQuestion("q", "question")]);

        await Assert.ThrowsAsync<ArgumentException>(async () => await client.GetDecisionAsync(request));
    }

    [Test]
    public async Task GetDecisionAsync_UnsupportedContent_ThrowsNotSupportedException()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        using var client = new SpaceOpsDecisionClient(embedder, [new SpaceOpsLabeledReference("true", embedder.Embed("yes"))]);
        var request = new DecisionRequest([new BinaryDecisionQuestion("q", "question")])
        {
            Contents = [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]
        };

        await Assert.ThrowsAsync<NotSupportedException>(async () => await client.GetDecisionAsync(request));
    }

    [Test]
    public async Task GetDecisionAsync_ImageOnlyContents_UsesContentEmbedder()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var billing = embedder.Embed("invoice payment refund charge billed");
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", billing),
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account"))
        };
        var image = new FixedSpaceOpsContentEmbedder(billing);
        var services = new SpaceOpsEmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        var text = new CountingTextEmbedder();
        using var client = new SpaceOpsDecisionClient(text, references) { Services = services };

        var response = await client.GetDecisionAsync(new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("account", "login")
            ], "which desk")
        ])
        {
            Contents = [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]
        });

        var answer = (ChoiceDecisionAnswer)response.Answers[0];
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(image.Calls, Is.EqualTo(1));
        Assert.That(text.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_ImageOptionDescription_ThrowsWithoutScoring()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var text = new CountingTextEmbedder();
        var image = new FixedSpaceOpsContentEmbedder(embedder.Embed("billing"));
        var services = new SpaceOpsEmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new SpaceOpsDecisionClient(text, [new SpaceOpsLabeledReference("billing", embedder.Embed("billing"))])
        {
            Services = services
        };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("billing", [new DataContent(new byte[] { 1 }, "image/png")]),
                new DecisionCandidate("account", "login")
            ], "which")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing")
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("SpaceOpsDecisionClient").And.Message.Contains("not represented"));
        Assert.That(text.Calls, Is.EqualTo(0));
        Assert.That(image.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_MultiQuestion_PreservesRequestOrder()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account")),
            new SpaceOpsLabeledReference("true", embedder.Embed("billing refund duplicate charge")),
            new SpaceOpsLabeledReference("false", embedder.Embed("account login password")),
            new SpaceOpsLabeledReference("high", embedder.Embed("outage security data loss urgent")),
            new SpaceOpsLabeledReference("low", embedder.Embed("minor typo cosmetic"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var scoreQuestion = new ScoreDecisionQuestion("urgency",
        [
            new DecisionScoreLevel("low", "Can wait"),
            new DecisionScoreLevel("high", "Immediate")
        ]);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route"),
            new BinaryDecisionQuestion("refund", "Refund?"),
            scoreQuestion
        ])
        {
            State = JsonSerializer.SerializeToElement("urgent billing refund duplicate charge outage")
        };

        var response = await client.GetDecisionAsync(request);

        Assert.That(response.Answers, Has.Count.EqualTo(3));
        Assert.That(response.Answers[0], Is.InstanceOf<ChoiceDecisionAnswer>());
        Assert.That(response.Answers[1], Is.InstanceOf<BinaryDecisionAnswer>());
        Assert.That(response.Answers[2], Is.InstanceOf<ScoreDecisionAnswer>());
        Assert.That(response.Answers[0].QuestionId, Is.EqualTo("team"));
        Assert.That(response.Answers[1].QuestionId, Is.EqualTo("refund"));
        Assert.That(response.Answers[2].QuestionId, Is.EqualTo("urgency"));
    }

    [Test]
    public async Task GetDecisionAsync_Deterministic_SameInputProducesSameOutput()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account")),
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("shipping", embedder.Embed("package delivered tracking shipping"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ], "Route")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var first = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request)).Answers[0];
        var second = (ChoiceDecisionAnswer)(await client.GetDecisionAsync(request)).Answers[0];

        Assert.That(second.SelectedCandidateId, Is.EqualTo(first.SelectedCandidateId));
        Assert.That(second.Probabilities.Select(p => p.Value), Is.EqualTo(first.Probabilities.Select(p => p.Value)));
    }

    [Test]
    public async Task GetDecisionAsync_AttachesSpaceOpsMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = response.Answers[0];

        Assert.That(SpaceOpsDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Source, Is.EqualTo("spaceops"));
        Assert.That(metadata.Calibrated, Is.False);
        Assert.That(metadata.Abstained, Is.False);
        Assert.That(metadata.Distance, Is.EqualTo(VectorDistance.Cosine));
        Assert.That(metadata.Confidence, Is.GreaterThan(0d));
        Assert.That(metadata.Margin, Is.GreaterThan(0d));
        Assert.That(metadata.Semantics, Does.Contain("not a posterior").IgnoreCase);
    }

    [Test]
    public async Task GetDecisionAsync_MinMarginRefusal_ReturnsUnansweredWithMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("a", embedder.Embed("alpha topic")),
            new SpaceOpsLabeledReference("b", embedder.Embed("alpha topic")) // intentionally ambiguous
        };

        using var client = new SpaceOpsDecisionClient(embedder, references) { MinMargin = 10.0 };
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("q",
            [
                new DecisionCandidate("a", "A"),
                new DecisionCandidate("b", "B")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("alpha topic")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(SpaceOpsDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Abstained, Is.True);
        Assert.That(metadata.Calibrated, Is.False);
    }

    [Test]
    public async Task GetDecisionAsync_PerCallDistanceOverride_UsesRequestedDistance()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references) { Distance = VectorDistance.Cosine };
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request, new SpaceOpsDecisionOptions { Distance = VectorDistance.DotProduct });
        var answer = response.Answers[0];

        Assert.That(SpaceOpsDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Distance, Is.EqualTo(VectorDistance.DotProduct));
    }

    [Test]
    public async Task GetDecisionAsync_AdditionalPropertiesOverride_AppliesDistanceAndMinMargin()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account"))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var options = new DecisionOptions
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [SpaceOpsDecisionOptions.DistanceKey] = "DotProduct",
                [SpaceOpsDecisionOptions.MinMarginKey] = 10.0
            }
        };

        var response = await client.GetDecisionAsync(request, options);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(SpaceOpsDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Distance, Is.EqualTo(VectorDistance.DotProduct));
        Assert.That(metadata.Abstained, Is.True);
    }

    [Test]
    public async Task GetDecisionAsync_MembershipGate_RefusesOutOfScopeQuery()
    {
        using var embedder = new FixedEmbeddingGenerator(new float[] { 0, 0, 0, 0, 0, 0, 0, 1 });
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", new ReadOnlyMemory<float>(new float[] { 1, 0, 0, 0, 0, 0, 0, 0 })),
            new SpaceOpsLabeledReference("billing", new ReadOnlyMemory<float>(new float[] { 0.9f, 0.1f, 0, 0, 0, 0, 0, 0 })),
            new SpaceOpsLabeledReference("account", new ReadOnlyMemory<float>(new float[] { 0.95f, 0.05f, 0, 0, 0, 0, 0, 0 })),
            new SpaceOpsLabeledReference("account", new ReadOnlyMemory<float>(new float[] { 0.85f, 0.15f, 0, 0, 0, 0, 0, 0 }))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references)
        {
            MembershipGateK = 1,
            MembershipQuantile = 0.0
        };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route")
        ])
        {
            State = JsonSerializer.SerializeToElement("unrelated topic")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(SpaceOpsDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Abstained, Is.True);
    }

    [Test]
    public async Task GetDecisionAsync_MembershipGate_NonCosine_ThrowsArgumentException()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 8);
        var references = new[]
        {
            new SpaceOpsLabeledReference("a", new ReadOnlyMemory<float>(new float[] { 1, 0, 0, 0, 0, 0, 0, 0 })),
            new SpaceOpsLabeledReference("b", new ReadOnlyMemory<float>(new float[] { 0, 1, 0, 0, 0, 0, 0, 0 }))
        };

        using var client = new SpaceOpsDecisionClient(embedder, references)
        {
            Distance = VectorDistance.DotProduct,
            MembershipGateK = 1,
            MembershipQuantile = 0.9
        };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("q", [new DecisionCandidate("a", "A"), new DecisionCandidate("b", "B")])
        ])
        {
            State = JsonSerializer.SerializeToElement("a")
        };

        await Assert.ThrowsAsync<ArgumentException>(async () => await client.GetDecisionAsync(request));
    }

    [Test]
    public void CreateReferences_FromFrame_BuildsLabeledReferences()
    {
        using var frame = NivaraFrame.Create(
            ("label", NivaraColumn.Create(new[] { "billing", "account" })),
            ("embedding", NivaraColumn.Create(new[] { new float[] { 1f, 0f }, new float[] { 0f, 1f } })));

        var refs = SpaceOpsDecisionClient.CreateReferences(frame, "label", "embedding");

        Assert.That(refs, Has.Count.EqualTo(2));
        Assert.That(refs[0].Label, Is.EqualTo("billing"));
        Assert.That(refs[0].Embedding.ToArray(), Is.EqualTo(new float[] { 1f, 0f }));
        Assert.That(refs[1].Label, Is.EqualTo("account"));
    }

    [Test]
    public async Task SpaceOpsChoiceHead_ComposesWithVdmDecisionClient()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("account", embedder.Embed("sign in password reset account")),
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed")),
            new SpaceOpsLabeledReference("shipping", embedder.Embed("package delivered tracking shipping"))
        };

        var head = new SpaceOpsChoiceHead(references);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, (IVdmChoiceHead)head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
    }

    [Test]
    public async Task SpaceOpsChoiceHead_MissingReference_FallsBackToVdmNearestOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var references = new[]
        {
            new SpaceOpsLabeledReference("billing", embedder.Embed("invoice payment refund charge billed"))
        };

        var head = new SpaceOpsChoiceHead(references);
        var store = await CreateSeededStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, (IVdmChoiceHead)head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = response.Answers[0];

        Assert.That(answer, Is.InstanceOf<ChoiceDecisionAnswer>());
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.EqualTo("spaceops"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonMissingReference));
        Assert.That(metadata.AbstentionReason, Is.Null);
    }

    static async Task<OutcomeStore> CreateStoreAsync(HashEmbeddingGenerator embedder)
    {
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", 384, "text-bag");
        var vectorStore = new CommunityToolkit.VectorData.InMemory.InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
        await collection.EnsureCollectionExistsAsync();
        return new OutcomeStore(collection, embedder, profile);
    }

    static async Task<OutcomeStore> CreateSeededStoreAsync(HashEmbeddingGenerator embedder)
    {
        var store = await CreateStoreAsync(embedder);
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "billing", Outcome = 1.0, EvidenceId = "b1", Text = "billing refund duplicate charge", Profile = store.Profile.Tag, Vector = embedder.Embed("billing refund duplicate charge") });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "account", Outcome = 0.8, EvidenceId = "a1", Text = "account login password reset", Profile = store.Profile.Tag, Vector = embedder.Embed("account login password reset") });
        return store;
    }

    sealed class FixedEmbeddingGenerator(ReadOnlyMemory<float> vector) : IEmbeddingGenerator<string, Embedding<float>>
    {
        public EmbeddingGeneratorMetadata Metadata { get; } = new("fixed");

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(IEnumerable<string> values, EmbeddingGenerationOptions? options = null, CancellationToken cancellationToken = default)
        {
            var embeddings = new GeneratedEmbeddings<Embedding<float>>();
            foreach (var _ in values)
                embeddings.Add(new Embedding<float>(vector));
            return Task.FromResult(embeddings);
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }

    sealed class CountingTextEmbedder : IEmbeddingGenerator<string, Embedding<float>>
    {
        public int Calls { get; private set; }

        public EmbeddingGeneratorMetadata Metadata { get; } = new("counting");

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            Calls += values.Count();
            throw new InvalidOperationException("The text embedder should not run for an image-only request.");
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose() { }
    }

    sealed class FixedSpaceOpsContentEmbedder(ReadOnlyMemory<float> vector) : IEmbeddingGenerator<DataContent, Embedding<float>>
    {
        public int Calls { get; private set; }

        public EmbeddingGeneratorMetadata Metadata { get; } = new("content", defaultModelDimensions: vector.Length);

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<DataContent> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            var list = values.ToList();
            Calls += list.Count;
            var embeddings = new GeneratedEmbeddings<Embedding<float>>();
            for (int i = 0; i < list.Count; i++)
                embeddings.Add(new Embedding<float>(vector));
            return Task.FromResult(embeddings);
        }

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose() { }
    }

    sealed class SpaceOpsEmbeddingServices : IKeyedServiceProvider
    {
        readonly Dictionary<(Type Type, object? Key), object> services = [];

        public void Add(Type serviceType, object? key, object service) => services[(serviceType, key)] = service;

        public object? GetService(Type serviceType) => GetKeyedService(serviceType, null);

        public object? GetKeyedService(Type serviceType, object? serviceKey)
            => services.TryGetValue((serviceType, serviceKey), out var service) ? service : null;

        public object GetRequiredKeyedService(Type serviceType, object? serviceKey)
            => GetKeyedService(serviceType, serviceKey) ?? throw new InvalidOperationException();
    }
}






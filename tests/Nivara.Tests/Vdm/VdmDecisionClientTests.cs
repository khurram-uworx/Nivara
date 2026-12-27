using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmDecisionClientTests
{
    [Test]
    public async Task GetDecisionAsync_ChoiceQuestionWithHead_ReturnsChoiceAnswer()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f);
        head.Train(
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        ], epochs: 300);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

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
        Assert.That(answer.Probabilities.Single(p => p.Id == "billing").Value, Is.GreaterThan(0.33));
    }

    [Test]
    public async Task GetDecisionAsync_ChoiceSubsetRestriction_UsesHeadSubsetWithoutRenormalizing()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f);
        head.Train(
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        ], epochs: 300);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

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
        var answer = (ChoiceDecisionAnswer)response.Answers[0];
        var headDecision = head.Predict(embedder.Embed("refund duplicate charge billing"));

        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "account", "billing" }));
        Assert.That(answer.Probabilities.Single(p => p.Id == "billing").Value,
            Is.EqualTo(headDecision.Probabilities["billing"]).Within(0.0001));
        Assert.That(answer.Probabilities.Single(p => p.Id == "account").Value,
            Is.EqualTo(headDecision.Probabilities["account"]).Within(0.0001));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
    }

    [Test]
    public async Task GetDecisionAsync_BinaryQuestion_MapsTrueProbability()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var head = new VdmLinearChoiceHead(384, ["true", "false"], learningRate: 0.05f);
        head.Train(
        [
            new LabeledExample(embedder.Embed("billing refund duplicate charge"), "true"),
            new LabeledExample(embedder.Embed("charged twice invoice"), "true"),
            new LabeledExample(embedder.Embed("account login password"), "false"),
            new LabeledExample(embedder.Embed("shipping delivery tracking"), "false")
        ], epochs: 300);

        using var client = new VdmDecisionClient(store, head);
        var request = new DecisionRequest([
            new BinaryDecisionQuestion("refund", "Is this a billing refund issue?", "billing refund", "not billing refund")
        ])
        {
            State = JsonSerializer.SerializeToElement("duplicate charge refund")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (BinaryDecisionAnswer)response.Answers[0];

        Assert.That(answer.QuestionId, Is.EqualTo("refund"));
        Assert.That(answer.TrueProbability, Is.GreaterThan(0.5).And.LessThanOrEqualTo(1.0));
    }

    [Test]
    public async Task GetDecisionAsync_ScoreQuestion_ReturnsLevelProbabilitiesAndExpectedScore()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var head = new VdmLinearChoiceHead(384, ["low", "high"], learningRate: 0.05f);
        head.Train(
        [
            new LabeledExample(embedder.Embed("minor typo cosmetic"), "low"),
            new LabeledExample(embedder.Embed("small visual glitch"), "low"),
            new LabeledExample(embedder.Embed("outage data loss security breach"), "high"),
            new LabeledExample(embedder.Embed("production down urgent"), "high")
        ], epochs: 300);

        using var client = new VdmDecisionClient(store, head);
        var request = new DecisionRequest([
            new ScoreDecisionQuestion("severity",
            [
                new DecisionScoreLevel("low", "minor"),
                new DecisionScoreLevel("high", "critical")
            ], "How severe is this?")
        ])
        {
            State = JsonSerializer.SerializeToElement("production outage data loss")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ScoreDecisionAnswer)response.Answers[0];

        Assert.That(answer.QuestionId, Is.EqualTo("severity"));
        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "low", "high" }));
        Assert.That(answer.Score, Is.Not.Null);
        Assert.That(answer.Score!.Value, Is.GreaterThan(0.5).And.LessThanOrEqualTo(1.0));
        Assert.That(answer.GetExpectedScore((ScoreDecisionQuestion)request.Questions[0]), Is.EqualTo(answer.Score).Within(0.0001));
    }

    [Test]
    public async Task GetDecisionAsync_NoEvidence_ReturnsUnansweredRefusal()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder); // empty store
        using var client = new VdmDecisionClient(store);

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

        Assert.That(response.Answers, Has.Count.EqualTo(1));
        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.QuestionId, Is.EqualTo("team"));
        Assert.That(answer.Kind, Is.EqualTo(DecisionKind.Choice));
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
    }

    [Test]
    public void GetDecisionAsync_MissingStateAndContents_ThrowsArgumentException()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = CreateStoreAsync(embedder).GetAwaiter().GetResult();
        using var client = new VdmDecisionClient(store);

        var request = new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")]);

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.ArgumentException);
    }

    [Test]
    public void GetDecisionAsync_UnsupportedContent_ThrowsNotSupportedException()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = CreateStoreAsync(embedder).GetAwaiter().GetResult();
        using var client = new VdmDecisionClient(store);

        var request = new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")])
        {
            Contents = [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("DataContent").And.Message.Contains("DecisionRequest.Contents").And.Message.Contains("not supported"));
    }

    [Test]
    public async Task GetDecisionAsync_TextOnly_DoesNotResolveContentGenerator()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var image = new FixedContentEmbedder(new float[384]);
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store) { Services = services };

        await client.GetDecisionAsync(new DecisionRequest([new BinaryDecisionQuestion("q1", "ok?")])
        {
            State = JsonSerializer.SerializeToElement("billing refund")
        });

        Assert.That(image.Calls, Is.EqualTo(0));
        Assert.That(embedder.Invocations, Is.EqualTo(1));
    }

    [Test]
    public async Task GetDecisionAsync_ImageOption_UsesKeyedGenerator()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(384);
        using var client = new VdmDecisionClient(store, head) { Services = services };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("photo", [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]),
                new DecisionCandidate("billing", "billing refund")
            ], "which desk")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund")
        };

        var response = await client.GetDecisionAsync(request);

        Assert.That(response.Answers, Has.Count.EqualTo(1));
        Assert.That(image.Calls, Is.EqualTo(1));
        Assert.That(image.Last?.MediaType, Is.EqualTo("image/png"));
    }

    [Test]
    public async Task GetDecisionAsync_VideoLevel_UsesKeyedGenerator()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var video = new FixedContentEmbedder(Vector(384, 0.5f));
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "video", video);
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store, VdmCosineAbstentionChoiceHead.Heuristic(384)) { Services = services };

        await client.GetDecisionAsync(new DecisionRequest([
            new ScoreDecisionQuestion("severity",
            [
                new DecisionScoreLevel("low", [new DataContent(new byte[] { 9 }, "video/mp4")]),
                new DecisionScoreLevel("high", "severe outage")
            ], "rate the clip")
        ])
        {
            State = JsonSerializer.SerializeToElement("outage")
        });

        Assert.That(video.Calls, Is.EqualTo(1));
        Assert.That(image.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_Override_WinsOverService()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var fromServices = new FixedContentEmbedder(Vector(384, 1f));
        var fromOverride = new FixedContentEmbedder(Vector(384, 2f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), null, fromServices);
        var probe = new ProbeHead();
        using var client = new VdmDecisionClient(store, probe)
        {
            Services = services,
            EmbeddingOverrides = new VdmEmbeddingOverrides().Use(fromOverride)
        };

        await client.GetDecisionAsync(new DecisionRequest([
            new BinaryDecisionQuestion("q", [new TextContent("is it the photo?")], [new DataContent(new byte[] { 4 }, "image/png")], [new TextContent("no")])
        ])
        {
            State = JsonSerializer.SerializeToElement("photo")
        });

        Assert.That(probe.Calls, Is.EqualTo(1));
        Assert.That(probe.FirstValue, Is.EqualTo(2f));
        Assert.That(fromOverride.Calls, Is.EqualTo(1));
        Assert.That(fromServices.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_MediaTypeOverride_WinsOverUnkeyedService()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var fromServices = new FixedContentEmbedder(Vector(384, 1f));
        var fromOverride = new FixedContentEmbedder(Vector(384, 3f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), null, fromServices);
        var probe = new ProbeHead();
        using var client = new VdmDecisionClient(store, probe)
        {
            Services = services,
            EmbeddingOverrides = new VdmEmbeddingOverrides().Use("image", fromOverride)
        };

        await client.GetDecisionAsync(new DecisionRequest([
            new BinaryDecisionQuestion("q", [new TextContent("photo?")], [new DataContent(new byte[] { 4 }, "image/png")], [new TextContent("no")])
        ])
        {
            State = JsonSerializer.SerializeToElement("photo")
        });

        Assert.That(probe.FirstValue, Is.EqualTo(3f));
        Assert.That(fromOverride.Calls, Is.EqualTo(1));
        Assert.That(fromServices.Calls, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_ImageInstructionsWithoutGenerator_DoesNotEmbedOrCallHead()
    {
        using var embedder = new CountingEmbedder();
        var store = CreateCountingStoreAsync(embedder).GetAwaiter().GetResult();
        var probe = new ProbeHead();
        using var client = new VdmDecisionClient(store, probe);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("billing", "billing"),
                new DecisionCandidate("shipping", "shipping")
            ], [new DataContent(new byte[] { 1 }, "image/png")])
        ])
        {
            State = JsonSerializer.SerializeToElement("billing")
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("DataContent").And.Message.Contains("DecisionQuestion.Instructions"));
        Assert.That(probe.Calls, Is.EqualTo(0));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_MixedDescription_Throws()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = CreateStoreAsync(embedder).GetAwaiter().GetResult();
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store) { Services = services };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("photo", [new TextContent("caption"), new DataContent(new byte[] { 1 }, "image/png")]),
                new DecisionCandidate("billing", "billing")
            ], "which")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing")
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("cannot be combined with text"));
        Assert.That(image.Calls, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_ShortContentVector_ThrowsInvalidOperationException()
    {
        using var embedder = new CountingEmbedder();
        var store = CreateCountingStoreAsync(embedder).GetAwaiter().GetResult();
        var image = new FixedContentEmbedder(Vector(3, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store) { Services = services };

        var request = new DecisionRequest([new BinaryDecisionQuestion("q", "ok?")])
        {
            Contents = [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<InvalidOperationException>()
            .With.Message.Contains("does not match"));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_ImageOnlyState_SkipsTextEmbedder()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), null, image);
        using var client = new VdmDecisionClient(store) { Services = services };

        var response = await client.GetDecisionAsync(new DecisionRequest([new BinaryDecisionQuestion("q", "ok?")])
        {
            Contents = [new DataContent(new byte[] { 7, 8 }, "image/png")]
        });

        Assert.That(response.Answers, Has.Count.EqualTo(1));
        Assert.That(image.Calls, Is.EqualTo(1));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_TextAndImageState_Throws()
    {
        using var embedder = new CountingEmbedder();
        var store = CreateCountingStoreAsync(embedder).GetAwaiter().GetResult();
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store) { Services = services };

        var request = new DecisionRequest([new BinaryDecisionQuestion("q", "ok?")])
        {
            State = JsonSerializer.SerializeToElement("billing"),
            Contents = [new DataContent(new byte[] { 1 }, "image/png")]
        };

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("cannot be combined with text"));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
        Assert.That(image.Calls, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_LinearHead_ImageOption_ThrowsBeforeHead()
    {
        using var embedder = new CountingEmbedder();
        var store = CreateCountingStoreAsync(embedder).GetAwaiter().GetResult();
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        var ignored = new IgnoringHead();
        using var client = new VdmDecisionClient(store, ignored) { Services = services };

        var request = ImageChoiceRequest();

        Assert.That(async () => await client.GetDecisionAsync(request), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("IgnoringHead").And.Message.Contains("not represented"));
        Assert.That(ignored.Calls, Is.EqualTo(0));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
    }

    [Test]
    public void GetDecisionAsync_NoHead_ImageOption_DoesNotSearch()
    {
        using var embedder = new CountingEmbedder();
        var store = CreateCountingStoreAsync(embedder).GetAwaiter().GetResult();
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        using var client = new VdmDecisionClient(store) { Services = services };

        Assert.That(async () => await client.GetDecisionAsync(ImageChoiceRequest()), Throws.InstanceOf<NotSupportedException>()
            .With.Message.Contains("nearest-outcome"));
        Assert.That(embedder.Invocations, Is.EqualTo(0));
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_Composite_SkipsHeadThatCannotRepresentImage()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var image = new FixedContentEmbedder(Vector(384, 1f));
        var services = new EmbeddingServices();
        services.Add(typeof(IEmbeddingGenerator<DataContent, Embedding<float>>), "image", image);
        var ignored = new IgnoringHead();
        var composite = new VdmCompositeChoiceHead(ignored, VdmCosineAbstentionChoiceHead.Heuristic(384));
        using var client = new VdmDecisionClient(store, composite) { Services = services };

        var response = await client.GetDecisionAsync(ImageChoiceRequest());

        Assert.That(response.Answers, Has.Count.EqualTo(1));
        Assert.That(ignored.Calls, Is.EqualTo(0));
        Assert.That(image.Calls, Is.EqualTo(1));
    }

    static DecisionRequest ImageChoiceRequest()
        => new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("photo", [new DataContent(new byte[] { 1, 2, 3 }, "image/png")]),
                new DecisionCandidate("billing", "billing refund")
            ], "which desk")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund")
        };

    static float[] Vector(int length, float value)
    {
        var values = new float[length];
        Array.Fill(values, value);
        return values;
    }

    const string SharedOptionText = "shared billing route label";

    static DecisionRequest SharedOptionRequest()
        => new([
            SharedQuestion("q1", "Which team should handle the refund billing issue?"),
            new ChoiceDecisionQuestion("q2",
            [
                new DecisionCandidate("shipping", "shipping delivery tracking"),
                new DecisionCandidate("billing", SharedOptionText)
            ], "Which desk should handle the refund billing issue?")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund duplicate charge billing")
        };

    static DecisionRequest SingleSharedQuestionRequest()
        => new([SharedQuestion("q1", "Which team should handle the refund billing issue?")])
        {
            State = JsonSerializer.SerializeToElement("billing refund duplicate charge billing")
        };

    static ChoiceDecisionQuestion SharedQuestion(string id, string instructions)
        => new(id,
        [
            new DecisionCandidate("account", "account login password"),
            new DecisionCandidate("billing", SharedOptionText)
        ], instructions);

    static async Task<OutcomeStore> CreateCountingStoreAsync(CountingEmbedder embedder)
    {
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", 384, "text-bag");
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
        await collection.EnsureCollectionExistsAsync();
        return new OutcomeStore(collection, embedder, profile);
    }

    static async Task<OutcomeStore> CreateStoreAsync(HashEmbeddingGenerator embedder)
    {
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", 384, "text-bag");
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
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

    [Test]
    public async Task GetDecisionAsync_ChoiceQuestion_AttachesVdmMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f);
        head.Train(
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        ], epochs: 300);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.False);
        Assert.That(metadata.Calibrated, Is.False);
        Assert.That(metadata.Confidence, Is.GreaterThan(0.33).And.LessThanOrEqualTo(1.0));
        Assert.That(metadata.AbstentionReason, Is.Null);
        Assert.That(metadata.AbstentionThreshold, Is.Null);
        Assert.That(metadata.HeadId, Is.EqualTo("linear"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_NoEvidence_AttachesRefusalMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Abstained, Is.True);
        Assert.That(metadata.Confidence, Is.EqualTo(0.0));
        Assert.That(metadata.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonMissingEvidence));
        Assert.That(metadata.AbstentionThreshold, Is.Null);
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_NearestMinSupportKnob_RefusesWhenEvidenceInsufficient()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        // minSupport must be <= k (validated by OutcomeStore); use k=2,minSupport=2 with only 1 seeded record.
        using var client = new VdmDecisionClient(store) { NearestK = 2, MinSupport = 2 };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.Abstained, Is.True);
        Assert.That(metadata.Confidence, Is.EqualTo(0.0));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonInsufficientEvidence));
        Assert.That(metadata.AbstentionThreshold, Is.Null);
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_PerCallGoalMinimize_SelectsLowestMeanOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await store.UpsertAsync(new OutcomeRecord { Key = "high-1", Option = "high", Outcome = 0.9, EvidenceId = "h1", Text = "refund duplicate charge billing", Profile = store.Profile.Tag, Vector = embedder.Embed("refund duplicate charge billing") });
        await store.UpsertAsync(new OutcomeRecord { Key = "low-1", Option = "low", Outcome = 0.1, EvidenceId = "l1", Text = "refund duplicate charge billing", Profile = store.Profile.Tag, Vector = embedder.Embed("refund duplicate charge billing") });

        using var client = new VdmDecisionClient(store);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("pick",
            [
                new DecisionCandidate("high", "high outcome"),
                new DecisionCandidate("low", "low outcome")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var maxResponse = await client.GetDecisionAsync(request);
        var maxAnswer = (ChoiceDecisionAnswer)maxResponse.Answers[0];
        Assert.That(maxAnswer.SelectedCandidateId, Is.EqualTo("high"));

        var minResponse = await client.GetDecisionAsync(request, new VdmDecisionOptions { Goal = "minimize" });
        var minAnswer = (ChoiceDecisionAnswer)minResponse.Answers[0];
        Assert.That(minAnswer.SelectedCandidateId, Is.EqualTo("low"));
    }

    [Test]
    public async Task GetDecisionAsync_PerCallMinSupportOverride_OverridesClientDefault()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var client = new VdmDecisionClient(store) { NearestK = 3, MinSupport = 2 };

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var refused = await client.GetDecisionAsync(request);
        Assert.That(refused.Answers[0], Is.InstanceOf<UnansweredDecisionAnswer>());

        var answered = await client.GetDecisionAsync(request, new VdmDecisionOptions { MinSupport = 1 });
        var choice = (ChoiceDecisionAnswer)answered.Answers[0];
        Assert.That(choice.SelectedCandidateId, Is.EqualTo("billing"));
    }

    [Test]
    public async Task GetDecisionAsync_PerCallAdditionalPropertiesOverride_AppliesNearestOutcomeKnobs()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        await store.UpsertAsync(new OutcomeRecord { Key = "high-1", Option = "high", Outcome = 0.9, EvidenceId = "h1", Text = "refund duplicate charge billing", Profile = store.Profile.Tag, Vector = embedder.Embed("refund duplicate charge billing") });
        await store.UpsertAsync(new OutcomeRecord { Key = "low-1", Option = "low", Outcome = 0.1, EvidenceId = "l1", Text = "refund duplicate charge billing", Profile = store.Profile.Tag, Vector = embedder.Embed("refund duplicate charge billing") });

        using var client = new VdmDecisionClient(store);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("pick",
            [
                new DecisionCandidate("high", "high outcome"),
                new DecisionCandidate("low", "low outcome")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var options = new DecisionOptions
        {
            AdditionalProperties = new AdditionalPropertiesDictionary
            {
                [VdmDecisionOptions.GoalKey] = "minimize",
                [VdmDecisionOptions.NearestKKey] = 1,
                [VdmDecisionOptions.MinSupportKey] = 1
            }
        };

        var response = await client.GetDecisionAsync(request, options);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("low"));
    }

    [Test]
    public async Task GetDecisionAsync_HeadThresholdAbstention_ReturnsRefusalWithMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f, abstentionThreshold: 1.0);
        head.Train(
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        ], epochs: 300);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.QuestionId, Is.EqualTo("team"));
        Assert.That(answer.Kind, Is.EqualTo(DecisionKind.Choice));
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.True);
        Assert.That(metadata.Calibrated, Is.False);
        Assert.That(metadata.Confidence, Is.GreaterThan(0.0).And.LessThan(1.0));
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.0));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold));
        Assert.That(metadata.AbstentionThreshold, Is.EqualTo(1.0));
    }

    [Test]
    public async Task GetDecisionAsync_HeadThresholdAbstentionWithNoneOption_ReturnsRefusalWithNoneProbability()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        using var head = new VdmLinearChoiceHead(384, ["account", "billing"], learningRate: 0.05f, includeNone: true, abstentionThreshold: 1.0);
        head.Train(
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing")
        ], epochs: 300);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.True);
        Assert.That(metadata.Calibrated, Is.False);
        Assert.That(metadata.NoneProbability, Is.GreaterThanOrEqualTo(0.0).And.LessThan(1.0));
        Assert.That(metadata.Confidence, Is.GreaterThan(0.0).And.LessThanOrEqualTo(1.0));
        Assert.That(metadata.AbstentionThreshold, Is.EqualTo(1.0));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold).Or.EqualTo(VdmDecisionMetadata.AbstentionReasonNaturalNone));
    }

    [Test]
    public async Task GetDecisionAsync_HeadCalibrated_PropagatesCalibratedMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f);
        LabeledExample[] examples =
        [
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        ];
        head.Train(examples, epochs: 300);
        var calibration = head.CalibrateTemperature(examples);
        Assert.That(calibration.Applied, Is.True);
        Assert.That(head.IsCalibrated, Is.True);

        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments"),
                new DecisionCandidate("shipping", "delivery")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);

        var answer = (ChoiceDecisionAnswer)response.Answers[0];
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.Abstained, Is.False);
        Assert.That(metadata.AbstentionReason, Is.Null);
        Assert.That(metadata.AbstentionThreshold, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_AlternativeHeadImplementation_UsesHeadDecisionAndContext()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new DelegateChoiceHead(context =>
        {
            var probabilities = context.Options.ToDictionary(o => o.Id, o => o.Id == "shipping" ? 0.7 : 0.15, StringComparer.Ordinal);
            return new VdmChoiceDecision(
                Choice: "shipping",
                Confidence: 0.7,
                Probabilities: probabilities,
                NoneProbability: 0.0,
                Abstained: false,
                Calibrated: true);
        });
        using var client = new VdmDecisionClient(store, head);

        var question = new ChoiceDecisionQuestion("team",
        [
            new DecisionCandidate("account", "login"),
            new DecisionCandidate("billing", "payments"),
            new DecisionCandidate("shipping", "delivery")
        ], "Route the issue");
        var request = new DecisionRequest([question])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("shipping"));
        Assert.That(answer.Probabilities.Single(p => p.Id == "shipping").Value, Is.EqualTo(0.7).Within(0.0001));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.Null);
        Assert.That(head.LastContext, Is.Not.Null);
        Assert.That(head.LastContext!.Question.Id, Is.EqualTo("team"));
        Assert.That(head.LastContext.StateText, Is.EqualTo("refund duplicate charge billing"));
        Assert.That(head.LastContext.StateEmbedding.Length, Is.EqualTo(384));
        Assert.That(head.LastContext.Options.Select(o => o.Id), Is.EqualTo(new[] { "account", "billing", "shipping" }));
        Assert.That(head.LastContext.Options.Single(o => o.Id == "billing").Description, Is.EqualTo("payments"));
    }

    [Test]
    public async Task GetDecisionAsync_CosineHead_WiresThroughSharedSeam()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "account login password"),
                new DecisionCandidate("billing", "billing refund duplicate charge billing"),
                new DecisionCandidate("shipping", "shipping delivery tracking")
            ], "Which team should handle the refund billing issue?")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.Probabilities.Select(p => p.Id), Is.EqualTo(new[] { "account", "billing", "shipping" }));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.False);
        Assert.That(metadata.HeadId, Is.EqualTo("cosine"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_HeadNotApplicable_FallsBackToNearestOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new DelegateChoiceHead(_ => null);
        using var client = new VdmDecisionClient(store, head);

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
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonNotApplicable));
        Assert.That(metadata.FallbackReasons, Is.Empty);
    }

    [Test]
    public async Task GetDecisionAsync_HeadAbstainsWithEvidenceAvailable_RefusesWithoutFallback()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new DelegateChoiceHead(_ => new VdmChoiceDecision(
            Choice: "none",
            Confidence: 0.2,
            Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["account"] = 0.2, ["billing"] = 0.1, ["none"] = 0.7 },
            NoneProbability: 0.7,
            Abstained: true,
            Calibrated: true));
        using var client = new VdmDecisionClient(store, head);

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
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.True);
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.7).Within(0.0001));
        Assert.That(metadata.Confidence, Is.EqualTo(0.2).Within(0.0001));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonNaturalNone));
        Assert.That(metadata.AbstentionThreshold, Is.Null);
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_HeadNaturalNone_ReportsReasonAndPreservesConfidence()
    {
        var metadata = await DecideHeadRefusalAsync(new VdmChoiceDecision(
            Choice: "none",
            Confidence: 0.7,
            Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["account"] = 0.3, ["none"] = 0.7 },
            NoneProbability: 0.7,
            Abstained: true,
            Calibrated: false));

        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonNaturalNone));
        Assert.That(metadata.Confidence, Is.EqualTo(0.7).Within(0.0001));
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.7).Within(0.0001));
        Assert.That(metadata.AbstentionThreshold, Is.Null);
        Assert.That(metadata.Source, Is.EqualTo("head"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_HeadThresholdWithoutNone_ReportsThresholdReason()
    {
        var metadata = await DecideHeadRefusalAsync(new VdmChoiceDecision(
            Choice: "billing",
            Confidence: 0.4,
            Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["account"] = 0.3, ["billing"] = 0.4 },
            NoneProbability: 0d,
            Abstained: true,
            Calibrated: false));

        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold));
        Assert.That(metadata.Confidence, Is.EqualTo(0.4).Within(0.0001));
        Assert.That(metadata.NoneProbability, Is.EqualTo(0d));
        Assert.That(metadata.AbstentionThreshold, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_CustomHeadThreshold_PropagatesDecisionThreshold()
    {
        var metadata = await DecideHeadRefusalAsync(new VdmChoiceDecision(
            Choice: "billing",
            Confidence: 0.4,
            Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["account"] = 0.3, ["billing"] = 0.4 },
            NoneProbability: 0d,
            Abstained: true,
            Calibrated: false,
            AbstentionThreshold: 0.55));

        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold));
        Assert.That(metadata.Confidence, Is.EqualTo(0.4).Within(0.0001));
        Assert.That(metadata.AbstentionThreshold, Is.EqualTo(0.55));
        Assert.That(metadata.Source, Is.EqualTo("head"));
    }

    [Test]
    public async Task GetDecisionAsync_HeadThresholdWithNone_ReportsRewriteAsThreshold()
    {
        var metadata = await DecideHeadRefusalAsync(new VdmChoiceDecision(
            Choice: "none",
            Confidence: 0.55,
            Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["billing"] = 0.55, ["none"] = 0.2 },
            NoneProbability: 0.2,
            Abstained: true,
            Calibrated: false));

        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold));
        Assert.That(metadata.Confidence, Is.EqualTo(0.55).Within(0.0001));
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.2).Within(0.0001));
    }

    async Task<VdmDecisionMetadata> DecideHeadRefusalAsync(VdmChoiceDecision decision)
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var head = new DelegateChoiceHead(_ => decision);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];
        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata, Is.Not.Null);
        Assert.That(metadata!.FallbackReason, Is.Null);
        return metadata;
    }

    [Test]
    public async Task GetDecisionAsync_CallerHeadId_OverridesBuiltInKind()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head) { HeadId = "router" };

        var response = await client.GetDecisionAsync(CosineRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("router"));
        Assert.That(metadata.Source, Is.EqualTo("head"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_LinearOptionsMismatch_FallsBackWithReason()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var head = new VdmLinearChoiceHead(384, ["account", "billing"]);
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(TwoOptionRequest("shipping", "billing"));
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.EqualTo("linear"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonOptionsMismatch));
        Assert.That(metadata.FallbackReasons, Is.EqualTo(new[] { VdmDecisionMetadata.FallbackReasonOptionsMismatch }));
        Assert.That(metadata.AbstentionReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_LinearOptionsMismatchWithoutEvidence_KeepsBothReasons()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var head = new VdmLinearChoiceHead(384, ["account", "billing"]);
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(TwoOptionRequest("shipping", "billing"));
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.EqualTo("linear"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonOptionsMismatch));
        Assert.That(metadata.FallbackReasons, Is.EqualTo(new[] { VdmDecisionMetadata.FallbackReasonOptionsMismatch }));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonMissingEvidence));
    }

    [Test]
    public async Task GetDecisionAsync_CosineMissingQuestion_FallsBackWithReason()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(TwoOptionRequest("account", "billing"));
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("cosine"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonMissingQuestion));
        Assert.That(metadata.Source, Is.EqualTo("nearest_outcome"));
    }

    [Test]
    public async Task GetDecisionAsync_CosineNoneLabel_FallsBackWithReason()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("no_match", "no match"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("cosine"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonNoneLabel));
        Assert.That(metadata.Source, Is.EqualTo("nearest_outcome"));
    }

    [Test]
    public async Task GetDecisionAsync_CustomHeadReportsReason_PreservesIt()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new DelegateChoiceHead(context =>
        {
            context.ReportNotApplicable("custom_skip");
            context.ReportNotApplicable("later_skip");
            return null;
        });
        using var client = new VdmDecisionClient(store, head) { HeadId = "custom" };

        var response = await client.GetDecisionAsync(TwoOptionRequest("account", "billing"));
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("custom"));
        Assert.That(metadata.FallbackReason, Is.EqualTo("custom_skip"));
        Assert.That(metadata.FallbackReasons, Is.EqualTo(new[] { "custom_skip" }));
        Assert.That(metadata.Source, Is.EqualTo("nearest_outcome"));
    }

    [Test]
    public async Task GetDecisionAsync_ReservedNoneAfterHeadSkip_RefusesWithoutSearching()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("none", "no match"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var response = await client.GetDecisionAsync(request);
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.EqualTo("cosine"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonNoneLabel));
        Assert.That(metadata.FallbackReasons, Is.EqualTo(new[] { VdmDecisionMetadata.FallbackReasonNoneLabel }));
        Assert.That(metadata.AbstentionReason, Is.Null);
        Assert.That(metadata.Confidence, Is.EqualTo(0d));
    }

    [Test]
    public async Task GetDecisionAsync_ReservedNoneWithoutHead_StillThrows()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateStoreAsync(embedder);
        using var client = new VdmDecisionClient(store);
        var request = new DecisionRequest([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("none", "no match"),
                new DecisionCandidate("billing", "payments")
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

        var ex = await Assert.ThrowsAsync<ArgumentException>(async () => await client.GetDecisionAsync(request));
        Assert.That(ex!.Message, Does.Contain("none"));
    }

    [Test]
    public async Task GetDecisionAsync_SharedOptionText_EmbedsOnceAndMatchesSingleQuestion()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);
        using var token = new CancellationTokenSource();

        var combined = await client.GetDecisionAsync(SharedOptionRequest(), cancellationToken: token.Token);
        var first = (ChoiceDecisionAnswer)combined.Answers[0];

        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(1));
        Assert.That(embedder.Count("account login password"), Is.EqualTo(1));
        Assert.That(embedder.Count("shipping delivery tracking"), Is.EqualTo(1));
        Assert.That(embedder.LastToken(SharedOptionText).IsCancellationRequested, Is.False);

        using var aloneEmbedder = new CountingEmbedder();
        var aloneStore = await CreateCountingStoreAsync(aloneEmbedder);
        using var alone = new VdmDecisionClient(aloneStore, VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384));
        var single = await alone.GetDecisionAsync(SingleSharedQuestionRequest());
        var expected = (ChoiceDecisionAnswer)single.Answers[0];

        Assert.That(first.SelectedCandidateId, Is.EqualTo(expected.SelectedCandidateId));
        Assert.That(first.Probabilities.Select(p => (p.Id, p.Value)), Is.EqualTo(expected.Probabilities.Select(p => (p.Id, p.Value))));
    }

    [Test]
    public async Task GetDecisionAsync_SecondCall_EmbedsSharedTextAgain()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        await client.GetDecisionAsync(SharedOptionRequest());
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(1));

        await client.GetDecisionAsync(SharedOptionRequest());
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(2));
    }

    [Test]
    public async Task GetDecisionAsync_CancelledEmbed_DoesNotPoisonNextCall()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);
        using var cts = new CancellationTokenSource();
        embedder.CancelSource = cts;
        embedder.CancelOn = SharedOptionText;

        Assert.That(
            async () => await client.GetDecisionAsync(SharedOptionRequest(), cancellationToken: cts.Token),
            Throws.InstanceOf<OperationCanceledException>());
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(1));
        Assert.That(embedder.LastToken(SharedOptionText).IsCancellationRequested, Is.True);

        embedder.CancelOn = null;
        var response = await client.GetDecisionAsync(SharedOptionRequest());
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(2));

        using var cleanEmbedder = new CountingEmbedder();
        var cleanStore = await CreateCountingStoreAsync(cleanEmbedder);
        using var clean = new VdmDecisionClient(cleanStore, VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384));
        var expected = await clean.GetDecisionAsync(SharedOptionRequest());
        var actual = (ChoiceDecisionAnswer)response.Answers[0];
        var expectedAnswer = (ChoiceDecisionAnswer)expected.Answers[0];
        Assert.That(actual.SelectedCandidateId, Is.EqualTo(expectedAnswer.SelectedCandidateId));
        Assert.That(actual.Probabilities.Select(p => (p.Id, p.Value)), Is.EqualTo(expectedAnswer.Probabilities.Select(p => (p.Id, p.Value))));
    }

    [Test]
    public async Task GetDecisionAsync_HeadEmbedsStateText_UsesSeededVector()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var head = new EmbeddingProbeHead();
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(SingleSharedQuestionRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(embedder.Count("billing refund duplicate charge billing"), Is.EqualTo(1));
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(1));
        Assert.That(head.StateLookups, Is.EqualTo(2));
        Assert.That(head.OptionLookups, Is.EqualTo(2));
        Assert.That(head.StateVectorsMatch, Is.True);
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("account"));
    }

    [Test]
    public async Task GetDecisionAsync_NoHead_EmbedsStateOnceAndDoesNotEmbedOptions()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        using var client = new VdmDecisionClient(store);

        var response = await client.GetDecisionAsync(SingleSharedQuestionRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(embedder.Count("billing refund duplicate charge billing"), Is.EqualTo(1));
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(0));
        Assert.That(embedder.Count("account login password"), Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_CosineHead_EmbedsOptionAndQuestionTextInOneBatch()
    {
        using var embedder = new CountingEmbedder();
        var store = await CreateCountingStoreAsync(embedder);
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 384);
        using var client = new VdmDecisionClient(store, head);

        await client.GetDecisionAsync(SharedOptionRequest());

        Assert.That(embedder.Invocations, Is.EqualTo(3));
        Assert.That(embedder.BatchSizes, Is.EqualTo(new[] { 1, 3, 2 }));
        Assert.That(embedder.Count(SharedOptionText), Is.EqualTo(1));
    }

    [Test]
    public void ReportNotApplicable_Whitespace_Throws()
    {
        var context = new VdmChoiceContext(
            new float[2],
            "state",
            new ChoiceDecisionQuestion("team", [new DecisionCandidate("account", "login"), new DecisionCandidate("billing", "payments")]),
            [new VdmChoiceOption("account", null), new VdmChoiceOption("billing", null)],
            (_, _) => ValueTask.FromResult<ReadOnlyMemory<float>>(new float[2]),
            nearestK: 1,
            minSupport: 1,
            goal: "maximize");

        Assert.Throws<ArgumentException>(() => context.ReportNotApplicable(" "));
    }

    static DecisionRequest CosineRequest()
        => new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "account login password"),
                new DecisionCandidate("billing", "billing refund duplicate charge billing"),
                new DecisionCandidate("shipping", "shipping delivery tracking")
            ], "Which team should handle the refund billing issue?")
        ])
        {
            State = JsonSerializer.SerializeToElement("billing refund duplicate charge billing")
        };

    static DecisionRequest TwoOptionRequest(string left, string right)
        => new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate(left, left),
                new DecisionCandidate(right, right)
            ])
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

    sealed class DelegateChoiceHead(Func<VdmChoiceContext, VdmChoiceDecision?> decide) : IVdmChoiceHead
    {
        public VdmChoiceContext? LastContext { get; private set; }

        public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        {
            LastContext = context;
            return ValueTask.FromResult(decide(context));
        }
    }

    sealed class EmbeddingProbeHead : IVdmChoiceHead
    {
        public int StateLookups { get; private set; }

        public int OptionLookups { get; private set; }

        public bool StateVectorsMatch { get; private set; }

        public async ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        {
            var first = await context.EmbedTextAsync(context.StateText, cancellationToken).ConfigureAwait(false);
            var second = await context.EmbedTextAsync(context.StateText, cancellationToken).ConfigureAwait(false);
            StateLookups += 2;
            StateVectorsMatch = first.Span.SequenceEqual(second.Span);

            await context.EmbedTextAsync(SharedOptionText, cancellationToken).ConfigureAwait(false);
            await context.EmbedTextAsync(SharedOptionText, cancellationToken).ConfigureAwait(false);
            OptionLookups += 2;

            return new VdmChoiceDecision(
                Choice: "account",
                Confidence: 1d,
                Probabilities: new Dictionary<string, double>(StringComparer.Ordinal) { ["account"] = 1d },
                NoneProbability: 0d,
                Abstained: false,
                Calibrated: false);
        }
    }

    sealed class CountingEmbedder : IEmbeddingGenerator<string, Embedding<float>>, IDisposable
    {
        readonly HashEmbeddingGenerator inner = new(dimensions: 384);
        readonly List<string> texts = [];
        readonly List<CancellationToken> tokens = [];

        public EmbeddingGeneratorMetadata Metadata => inner.Metadata;

        public CancellationTokenSource? CancelSource { get; set; }

        public string? CancelOn { get; set; }

        public int Invocations { get; private set; }

        public List<int> BatchSizes { get; } = [];

        public int Count(string text) => texts.Count(t => string.Equals(t, text, StringComparison.Ordinal));

        public CancellationToken LastToken(string text)
        {
            for (int i = texts.Count - 1; i >= 0; i--)
            {
                if (string.Equals(texts[i], text, StringComparison.Ordinal))
                    return tokens[i];
            }

            throw new InvalidOperationException($"Embedder was not called for '{text}'.");
        }

        public async Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<string> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            var list = values.ToList();
            Invocations++;
            BatchSizes.Add(list.Count);
            foreach (var value in list)
            {
                texts.Add(value);
                tokens.Add(cancellationToken);
                if (CancelOn is not null && string.Equals(value, CancelOn, StringComparison.Ordinal))
                {
                    CancelSource?.Cancel();
                    cancellationToken.ThrowIfCancellationRequested();
                }
            }

            return await inner.GenerateAsync(list, options, cancellationToken).ConfigureAwait(false);
        }

        public object? GetService(Type serviceType, object? serviceKey = null)
            => inner.GetService(serviceType, serviceKey);

        public void Dispose() => inner.Dispose();
    }

    sealed class IgnoringHead : IVdmChoiceHead
    {
        public int Calls { get; private set; }

        public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        {
            Calls++;
            return ValueTask.FromResult<VdmChoiceDecision?>(new VdmChoiceDecision(
                "billing", 1d, new Dictionary<string, double> { ["billing"] = 1d, ["photo"] = 0d }, 0d, false, false));
        }
    }

    sealed class ProbeHead : IVdmContentAwareChoiceHead
    {
        public int Calls { get; private set; }

        public float FirstValue { get; private set; }

        public bool CanRepresent(AIContent content)
        {
            ArgumentNullException.ThrowIfNull(content);
            return true;
        }

        public async ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        {
            Calls++;
            foreach (var option in context.Options)
            {
                if (option.Contents.Count == 1 && option.Contents[0] is DataContent data)
                {
                    var vector = await context.EmbedContentAsync(data, cancellationToken).ConfigureAwait(false);
                    FirstValue = vector.Span[0];
                }
            }

            return new VdmChoiceDecision("true", 1d, new Dictionary<string, double> { ["true"] = 1d, ["false"] = 0d }, 0d, false, false);
        }
    }

    sealed class FixedContentEmbedder(ReadOnlyMemory<float> vector) : IEmbeddingGenerator<DataContent, Embedding<float>>
    {
        public int Calls { get; private set; }

        public DataContent? Last { get; private set; }

        public EmbeddingGeneratorMetadata Metadata { get; } = new("test", defaultModelDimensions: vector.Length);

        public Task<GeneratedEmbeddings<Embedding<float>>> GenerateAsync(
            IEnumerable<DataContent> values,
            EmbeddingGenerationOptions? options = null,
            CancellationToken cancellationToken = default)
        {
            var list = values.ToList();
            Calls += list.Count;
            Last = list.Count == 0 ? null : list[0];
            var results = new List<Embedding<float>>(list.Count);
            for (int i = 0; i < list.Count; i++)
                results.Add(new Embedding<float>(vector));
            return Task.FromResult(new GeneratedEmbeddings<Embedding<float>>(results));
        }

        public object? GetService(Type serviceType, object? serviceKey = null)
            => serviceType == typeof(EmbeddingGeneratorMetadata) ? Metadata :
                serviceType.IsInstanceOfType(this) ? this : null;

        public void Dispose()
        {
        }
    }

    sealed class EmbeddingServices : IKeyedServiceProvider
    {
        readonly Dictionary<(Type Type, object? Key), object> services = [];

        public void Add(Type serviceType, object? key, object service) => services[(serviceType, key)] = service;

        public object? GetService(Type serviceType) => GetKeyedService(serviceType, null);

        public object? GetKeyedService(Type serviceType, object? serviceKey)
            => services.TryGetValue((serviceType, serviceKey), out var service) ? service : null;

        public object GetRequiredKeyedService(Type serviceType, object? serviceKey)
            => GetKeyedService(serviceType, serviceKey) ?? throw new InvalidOperationException($"No service for {serviceType}.");
    }
}

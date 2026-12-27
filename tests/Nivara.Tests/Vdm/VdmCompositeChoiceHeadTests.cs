using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Samples.Vdm;
using NUnit.Framework;
using System.Text.Json;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmCompositeChoiceHeadTests
{
    [Test]
    public async Task DecideAsync_FirstSuccess_DoesNotCallLaterHead()
    {
        var first = new CountingHead(_ => Success("billing"));
        var second = new CountingHead(_ => Success("account"));
        var composite = new VdmCompositeChoiceHead(first, second);

        var decision = await composite.DecideAsync(Context());

        Assert.That(decision!.Choice, Is.EqualTo("billing"));
        Assert.That(first.Calls, Is.EqualTo(1));
        Assert.That(second.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideAsync_NullThenSuccess_ReturnsLaterDecision()
    {
        var first = new CountingHead(_ => null);
        var second = new CountingHead(_ => Success("account", calibrated: true, noneProbability: 0.1));
        var composite = new VdmCompositeChoiceHead(first, second);

        var decision = await composite.DecideAsync(Context());

        Assert.That(decision!.Choice, Is.EqualTo("account"));
        Assert.That(decision.Calibrated, Is.True);
        Assert.That(decision.NoneProbability, Is.EqualTo(0.1));
        Assert.That(second.Calls, Is.EqualTo(1));
    }

    [Test]
    public async Task GetDecisionAsync_NullThenSuccess_PreservesCalibrationAndSource()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new VdmCompositeChoiceHead(
            new CountingHead(_ => null),
            new CountingHead(_ => Success("account", calibrated: true, noneProbability: 0.1)));
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("account"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.1));
        Assert.That(metadata.Abstained, Is.False);
    }

    [Test]
    public async Task DecideAsync_AbstentionWithoutFallthrough_DoesNotCallLaterHead()
    {
        var first = new CountingHead(_ => Abstain(noneProbability: 0.7, confidence: 0.2));
        var second = new CountingHead(_ => Success("billing"));
        var composite = new VdmCompositeChoiceHead([new VdmChoiceHeadStep(first), new VdmChoiceHeadStep(second)]);

        var decision = await composite.DecideAsync(Context());

        Assert.That(decision!.Abstained, Is.True);
        Assert.That(decision.NoneProbability, Is.EqualTo(0.7));
        Assert.That(second.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task DecideAsync_NoneChoiceWithoutAbstainFlag_IsStillFinal()
    {
        var first = new CountingHead(_ => new VdmChoiceDecision(
            "no_match",
            0.4,
            new Dictionary<string, double>(StringComparer.Ordinal) { ["billing"] = 0.4, ["no_match"] = 0.6 },
            0.6,
            Abstained: false,
            Calibrated: false));
        var second = new CountingHead(_ => Success("billing"));
        var composite = new VdmCompositeChoiceHead(first, second);

        var decision = await composite.DecideAsync(Context());

        Assert.That(decision!.Choice, Is.EqualTo("no_match"));
        Assert.That(second.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_AbstentionWithoutFallthrough_RefusesWithHeadMetadata()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new VdmCompositeChoiceHead(new CountingHead(_ => Abstain(noneProbability: 0.7, confidence: 0.2, threshold: 0.55)));
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Abstained, Is.True);
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.7));
        Assert.That(metadata.Confidence, Is.EqualTo(0.2));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonNaturalNone));
        Assert.That(metadata.AbstentionThreshold, Is.EqualTo(0.55));
    }

    [Test]
    public async Task DecideAsync_AbstentionWithFallthrough_UsesLaterSuccess()
    {
        var first = new CountingHead(_ => Abstain());
        var second = new CountingHead(_ => Success("billing", calibrated: true));
        var composite = new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(first, FallThroughOnAbstention: true),
            new VdmChoiceHeadStep(second)]);

        var decision = await composite.DecideAsync(Context());

        Assert.That(decision!.Choice, Is.EqualTo("billing"));
        Assert.That(decision.Calibrated, Is.True);
        Assert.That(first.Calls, Is.EqualTo(1));
        Assert.That(second.Calls, Is.EqualTo(1));
    }

    [Test]
    public async Task GetDecisionAsync_LaterFinalAbstention_RefusesDespiteEvidence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(new CountingHead(_ => Abstain(noneProbability: 0.9, confidence: 0.1)), FallThroughOnAbstention: true),
            new VdmChoiceHeadStep(new CountingHead(_ => Abstain(noneProbability: 0.4, confidence: 0.6)))]);
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.NoneProbability, Is.EqualTo(0.4));
        Assert.That(metadata.Confidence, Is.EqualTo(0.6));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonThreshold));
    }

    [Test]
    public async Task GetDecisionAsync_ExhaustedChain_FallsBackToNearestOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var head = new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(new CountingHead(_ => null), FallThroughOnAbstention: true),
            new VdmChoiceHeadStep(new CountingHead(_ => Abstain()), FallThroughOnAbstention: true)]);
        using var client = new VdmDecisionClient(store, head);

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.Abstained, Is.False);
    }

    [Test]
    public void Constructor_NullOrEmpty_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => new VdmCompositeChoiceHead((IReadOnlyList<VdmChoiceHeadStep>)null!));
        Assert.Throws<ArgumentNullException>(() => new VdmCompositeChoiceHead((IVdmChoiceHead[])null!));
        Assert.Throws<ArgumentException>(() => new VdmCompositeChoiceHead());
        Assert.Throws<ArgumentException>(() => new VdmCompositeChoiceHead(Array.Empty<VdmChoiceHeadStep>()));
        Assert.Throws<ArgumentNullException>(() => new VdmCompositeChoiceHead(new VdmChoiceHeadStep[] { null! }));
        Assert.Throws<ArgumentNullException>(() => new VdmCompositeChoiceHead([new VdmChoiceHeadStep(null!)]));
        Assert.Throws<ArgumentNullException>(() => new VdmCompositeChoiceHead(new IVdmChoiceHead[] { null! }));
    }

    [Test]
    public async Task DecideAsync_Canceled_DoesNotCallHead()
    {
        var head = new CountingHead(_ => Success("billing"));
        var composite = new VdmCompositeChoiceHead(head);
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(async () => await composite.DecideAsync(Context(), cts.Token));
        Assert.That(head.Calls, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_EvidenceFirst_MatchesNearestOutcomeAndSkipsLaterHead()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var later = new CountingHead(_ => Success("account"));
        using var baseline = new VdmDecisionClient(store);
        using var composed = new VdmDecisionClient(store, new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(new VdmNearestOutcomeChoiceHead(store)),
            new VdmChoiceHeadStep(later)]));
        var request = ChoiceRequest();

        var expected = (ChoiceDecisionAnswer)(await baseline.GetDecisionAsync(request)).Answers[0];
        var actual = (ChoiceDecisionAnswer)(await composed.GetDecisionAsync(request)).Answers[0];

        Assert.That(later.Calls, Is.EqualTo(0));
        Assert.That(actual.SelectedCandidateId, Is.EqualTo(expected.SelectedCandidateId));
        Assert.That(actual.Probabilities.Select(p => p.Id), Is.EqualTo(expected.Probabilities.Select(p => p.Id)));
        Assert.That(actual.Probabilities.Select(p => p.Value), Is.EqualTo(expected.Probabilities.Select(p => p.Value)));
        Assert.That(VdmDecisionMetadata.TryGet(actual, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.Calibrated, Is.False);
        Assert.That(metadata.NoneProbability, Is.EqualTo(0d));
        Assert.That(metadata.Abstained, Is.False);
        Assert.That(metadata.HeadId, Is.EqualTo("nearest"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_EvidenceFirstMinimize_MatchesNoHeadClient()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var baseline = new VdmDecisionClient(store);
        using var composed = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));
        var request = ChoiceRequest();
        var options = new VdmDecisionOptions { Goal = "minimize" };

        var expected = (ChoiceDecisionAnswer)(await baseline.GetDecisionAsync(request, options)).Answers[0];
        var actual = (ChoiceDecisionAnswer)(await composed.GetDecisionAsync(request, options)).Answers[0];

        Assert.That(actual.SelectedCandidateId, Is.EqualTo(expected.SelectedCandidateId));
        Assert.That(actual.Probabilities.Select(p => p.Value), Is.EqualTo(expected.Probabilities.Select(p => p.Value)));
        Assert.That(VdmDecisionMetadata.TryGet(actual, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.HeadId, Is.EqualTo("nearest"));
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_InsufficientEvidence_FallsThroughToLaterHead()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var later = new CountingHead(_ => Success("account", calibrated: true));
        using var client = new VdmDecisionClient(store, new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(new VdmNearestOutcomeChoiceHead(store)),
            new VdmChoiceHeadStep(later)]));

        var response = await client.GetDecisionAsync(ChoiceRequest(), new VdmDecisionOptions { MinSupport = 2 });
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(later.Calls, Is.EqualTo(1));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("account"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(metadata.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.Null);
    }

    [Test]
    public async Task GetDecisionAsync_CompositeWinner_ReportsWinnerIdAndDropsSkippedReason()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var first = new IdentifiedHead("linear", context =>
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonOptionsMismatch);
            return null;
        });
        var second = new IdentifiedHead("cosine", _ => Success("billing"));
        using var client = new VdmDecisionClient(store, new VdmCompositeChoiceHead(first, second));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("cosine"));
        Assert.That(metadata.FallbackReason, Is.Null);
        Assert.That(metadata.Source, Is.EqualTo("head"));
    }

    [Test]
    public async Task GetDecisionAsync_CompositeAllNull_KeepsLastReportedReason()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        var first = new IdentifiedHead("linear", context =>
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonOptionsMismatch);
            return null;
        });
        var second = new IdentifiedHead("cosine", context =>
        {
            context.ReportNotApplicable(VdmDecisionMetadata.FallbackReasonMissingQuestion);
            return null;
        });
        using var client = new VdmDecisionClient(store, new VdmCompositeChoiceHead(first, second));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.Null);
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonMissingQuestion));
        Assert.That(metadata.FallbackReasons, Is.EqualTo(new[]
        {
            VdmDecisionMetadata.FallbackReasonOptionsMismatch,
            VdmDecisionMetadata.FallbackReasonMissingQuestion
        }));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonMissingEvidence));
        Assert.That(metadata.Source, Is.EqualTo("nearest_outcome"));
    }

    [Test]
    public async Task GetDecisionAsync_CallerHeadId_OverridesCompositeWinner()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        var winner = new IdentifiedHead("cosine", _ => Success("billing"));
        using var client = new VdmDecisionClient(store, new VdmCompositeChoiceHead(winner)) { HeadId = "router" };

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.HeadId, Is.EqualTo("router"));
    }

    [Test]
    public async Task GetDecisionAsync_NearestHeadAloneWithoutEvidence_RefusesAsNearestOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(answer.Reason, Is.EqualTo(DecisionUnansweredReason.Refusal));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.Confidence, Is.EqualTo(0d));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonMissingEvidence));
        Assert.That(metadata.HeadId, Is.EqualTo("nearest"));
        Assert.That(metadata.FallbackReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonNotApplicable));
        Assert.That(metadata.FallbackReasons, Is.Empty);
    }

    [Test]
    public async Task GetDecisionAsync_NearestHeadAloneBelowSupport_RefusesInsufficientEvidence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));

        var response = await client.GetDecisionAsync(ChoiceRequest(), new VdmDecisionOptions { MinSupport = 2 });
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonInsufficientEvidence));
    }

    [Test]
    public async Task GetDecisionAsync_NearestRefusal_DoesNotSearchAgain()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonMissingEvidence));
    }

    [Test]
    public async Task GetDecisionAsync_NearestRefusalBelowSupport_DoesNotSearchAgain()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new VdmNearestOutcomeChoiceHead(store));

        var response = await client.GetDecisionAsync(ChoiceRequest(), new VdmDecisionOptions { MinSupport = 2 });
        var answer = (UnansweredDecisionAnswer)response.Answers[0];

        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.AbstentionReason, Is.EqualTo(VdmDecisionMetadata.AbstentionReasonInsufficientEvidence));
    }

    [Test]
    public async Task GetDecisionAsync_NearestRefusalThenLaterHead_DoesNotSearchAgain()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        var later = new CountingHead(_ => Success("account", calibrated: true));
        using var client = new VdmDecisionClient(store, new VdmCompositeChoiceHead([
            new VdmChoiceHeadStep(new VdmNearestOutcomeChoiceHead(store)),
            new VdmChoiceHeadStep(later)]));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(later.Calls, Is.EqualTo(1));
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("account"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
    }

    [Test]
    public async Task GetDecisionAsync_NullHead_StillSearchesOnce()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateSeededStoreAsync(embedder);
        using var client = new VdmDecisionClient(store, new CountingHead(_ => null));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(1));
        Assert.That(answer.SelectedCandidateId, Is.EqualTo("billing"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
    }

    [Test]
    public async Task GetDecisionAsync_CustomHeadNearestSource_ReportsNearestOutcome()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        var decision = Success("account", calibrated: true) with { ReportedSource = "nearest_outcome" };
        using var client = new VdmDecisionClient(store, new CountingHead(_ => decision));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(answer.SelectedCandidateId, Is.EqualTo("account"));
        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("nearest_outcome"));
        Assert.That(metadata.Calibrated, Is.True);
        Assert.That(client.TerminalNearestSearchCount, Is.EqualTo(0));
    }

    [Test]
    public async Task GetDecisionAsync_CustomHeadOtherSource_StaysHead()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        var store = await CreateEmptyStoreAsync(embedder);
        var decision = Success("account") with { ReportedSource = "custom" };
        using var client = new VdmDecisionClient(store, new CountingHead(_ => decision));

        var response = await client.GetDecisionAsync(ChoiceRequest());
        var answer = (ChoiceDecisionAnswer)response.Answers[0];

        Assert.That(VdmDecisionMetadata.TryGet(answer, out var metadata), Is.True);
        Assert.That(metadata!.Source, Is.EqualTo("head"));
    }

    [Test]
    public void NearestOutcomeChoiceHead_NullStore_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => new VdmNearestOutcomeChoiceHead(null!));
    }

    static VdmChoiceContext Context()
        => new(
            new float[4],
            "state",
            new ChoiceDecisionQuestion("team", [new DecisionCandidate("account", "login"), new DecisionCandidate("billing", "payments")], "Route the issue"),
            [new VdmChoiceOption("account", "login"), new VdmChoiceOption("billing", "payments")],
            (_, _) => throw new InvalidOperationException("embed"),
            nearestK: 5,
            minSupport: 1,
            goal: "maximize");

    static DecisionRequest ChoiceRequest()
        => new([
            new ChoiceDecisionQuestion("team",
            [
                new DecisionCandidate("account", "login"),
                new DecisionCandidate("billing", "payments")
            ], "Route the issue")
        ])
        {
            State = JsonSerializer.SerializeToElement("refund duplicate charge billing")
        };

    static VdmChoiceDecision Success(string choice, bool calibrated = false, double noneProbability = 0d)
        => new(
            choice,
            0.8,
            new Dictionary<string, double>(StringComparer.Ordinal) { [choice] = 0.8, ["other"] = 0.2 },
            noneProbability,
            Abstained: false,
            calibrated);

    static VdmChoiceDecision Abstain(double noneProbability = 0.7, double confidence = 0.2, double? threshold = null)
        => new(
            "none",
            confidence,
            new Dictionary<string, double>(StringComparer.Ordinal) { ["billing"] = confidence, ["none"] = noneProbability },
            noneProbability,
            Abstained: true,
            Calibrated: true,
            threshold);

    static async Task<OutcomeStore> CreateEmptyStoreAsync(HashEmbeddingGenerator embedder)
    {
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", 384, "text-bag");
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-" + Guid.NewGuid().ToString("N"));
        await collection.EnsureCollectionExistsAsync();
        return new OutcomeStore(collection, embedder, profile);
    }

    static async Task<OutcomeStore> CreateSeededStoreAsync(HashEmbeddingGenerator embedder)
    {
        var store = await CreateEmptyStoreAsync(embedder);
        await store.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "billing", Outcome = 1.0, EvidenceId = "b1", Text = "billing refund duplicate charge", Profile = store.Profile.Tag, Vector = embedder.Embed("billing refund duplicate charge") });
        await store.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "account", Outcome = 0.8, EvidenceId = "a1", Text = "account login password reset", Profile = store.Profile.Tag, Vector = embedder.Embed("account login password reset") });
        return store;
    }

    sealed class IdentifiedHead(string headId, Func<VdmChoiceContext, VdmChoiceDecision?> decide) : IVdmIdentifiedChoiceHead
    {
        public string HeadId => headId;

        public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
            => ValueTask.FromResult(decide(context));
    }

    sealed class CountingHead(Func<VdmChoiceContext, VdmChoiceDecision?> decide) : IVdmChoiceHead
    {
        public int Calls { get; private set; }

        public ValueTask<VdmChoiceDecision?> DecideAsync(VdmChoiceContext context, CancellationToken cancellationToken = default)
        {
            Calls++;
            return ValueTask.FromResult(decide(context));
        }
    }
}

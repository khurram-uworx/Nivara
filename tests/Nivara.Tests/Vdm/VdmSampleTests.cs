using CommunityToolkit.VectorData.InMemory;
using Microsoft.Extensions.AI;
using NUnit.Framework;
using Nivara.Samples.Vdm;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmSampleTests
{
    [Test]
    public async Task HashEmbeddingGenerator_SameText_ProducesDeterministicUnitVector()
    {
        using var generator = new HashEmbeddingGenerator(dimensions: 384);

        var a = (await generator.GenerateAsync(["billing refund payment"])).Single().Vector.ToArray();
        var b = (await generator.GenerateAsync(["billing refund payment"])).Single().Vector.ToArray();

        Assert.That(a, Is.EqualTo(b));
        var norm = Math.Sqrt(a.Sum(x => (double)x * x));
        Assert.That(norm, Is.EqualTo(1.0).Within(1e-5));
    }

    [Test]
    public void VdmLinearChoiceHead_Train_PredictsLabeledOption()
    {
        using var generator = new HashEmbeddingGenerator(dimensions: 384);
        var options = new[] { "account", "billing", "shipping" };
        using var head = new VdmLinearChoiceHead(384, options, learningRate: 0.05f);

        var examples = new List<LabeledExample>
        {
            new(generator.Embed("sign in password reset account"), "account"),
            new(generator.Embed("locked out account login"), "account"),
            new(generator.Embed("invoice payment refund charge billed"), "billing"),
            new(generator.Embed("duplicate card charge billing"), "billing"),
            new(generator.Embed("package delivered tracking shipping"), "shipping"),
            new(generator.Embed("missing box delivery address shipped"), "shipping")
        };

        var summary = head.Train(examples, epochs: 300);
        var decision = head.Predict(generator.Embed("refund duplicate charge billing"));

        Assert.That(summary.FinalLoss, Is.LessThan(0.5f));
        Assert.That(decision.Choice, Is.EqualTo("billing"));
        Assert.That(decision.Probabilities.Keys, Is.EquivalentTo(options));
        Assert.That(decision.Confidence, Is.GreaterThan(0.33));
    }

    [Test]
    public async Task OutcomeStore_NearestOutcome_ReturnsEvidencePerOption()
    {
        const int dimensions = 384;
        using var embedder = new HashEmbeddingGenerator(dimensions);
        var profile = new EmbeddingProfile("nivara-hash-v1", "test", dimensions, "text-bag");
        var vectorStore = new InMemoryVectorStore(new() { EmbeddingGenerator = embedder });
        var collection = vectorStore.GetCollection<string, OutcomeRecord>("outcomes-test");
        await collection.EnsureCollectionExistsAsync();

        var store = new OutcomeStore(collection, embedder, profile);
        await store.EnsureReadyAsync();

        await collection.UpsertAsync(new OutcomeRecord { Key = "a1", Option = "account", Outcome = 0.7, EvidenceId = "a1", Text = "account login", Profile = profile.Tag, Vector = embedder.Embed("account login") });
        await collection.UpsertAsync(new OutcomeRecord { Key = "b1", Option = "billing", Outcome = 1.0, EvidenceId = "b1", Text = "billing refund", Profile = profile.Tag, Vector = embedder.Embed("billing refund") });

        var decision = await store.DecideNearestOutcomeAsync("billing refund charge", ["account", "billing"], k: 1, minSupport: 1, goal: "maximize");

        Assert.That(decision.Options.Keys, Is.EquivalentTo(new[] { "account", "billing" }));
        Assert.That(decision.Options["billing"].Count, Is.EqualTo(1));
        Assert.That(decision.Options["billing"].MeanOutcome, Is.EqualTo(1.0));
        Assert.That(decision.Options["billing"].EvidenceIds, Is.EqualTo(new[] { "b1" }));
        Assert.That(decision.Answer, Is.EqualTo("billing"));
    }
}

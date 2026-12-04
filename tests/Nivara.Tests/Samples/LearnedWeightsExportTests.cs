using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class LearnedWeightsExportTests
{
    static TrainingQuery MakeQuery(string name = "q")
    {
        var chunks = new List<MultiViewChunk>
        {
            new($"{name}#0", "T", "d.md", "Doc", "S", "docs", "c0", null),
            new($"{name}#1", "T", "d.md", "Doc", "S", "docs", "c1", null),
            new($"{name}#2", "T", "d.md", "Doc", "S", "docs", "c2", null),
        };
        var scores = new ViewScores[]
        {
            new(0.9f, 0.1f, 0.2f, null),
            new(0.2f, 0.8f, 0.1f, 0.3f),
            new(0.1f, 0.2f, 0.9f, 0.4f),
        };
        var grades = new Dictionary<int, int> { [0] = 2, [1] = 1 };
        return TrainingSetBuilder.Create(name, [0f, 0f], chunks, scores, grades, "test");
    }

    [Test]
    public void GlobalExport_RoundTripsAndReproducesScores()
    {
        using var model = FusionModel.FromLogits([0.1f, -0.2f, 0.3f, 0.0f]);
        var query = MakeQuery();
        var before = RetrievalEvaluation.Scores(model, query);

        var export = new LearnedWeightsExport(
            LearnedWeightsExport.CurrentSchemaVersion,
            "global",
            42,
            null,
            "fingerprint",
            [0.1f, -0.2f, 0.3f, 0.0f],
            null,
            0,
            null,
            null,
            new LearnedWeightsHyperparameters(10, 0.05f, 0.01f, 5, 42, "listwise"),
            new LearnedWeightsTrainingSummary(1, 0.5, 0.1, 10, 5, false),
            null);

        var dir = Path.Combine(Path.GetTempPath(), "nivara-weights-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "learned-weights.json");
        try
        {
            export.Save(path);
            var loaded = LearnedWeightsExport.Load(path);
            using var restored = loaded.CreateGlobalRanker();
            var after = RetrievalEvaluation.Scores(restored, query);

            Assert.That(after, Is.EqualTo(before).Within(1e-6f));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }

    [Test]
    public void GatedExport_RoundTripsAndReproducesScores()
    {
        using var model = new GatedFusionModel(GateFeatureKind.ScoreStats, 2);
        // mutate params deterministically
        model.Weight.Tensor = Nivara.AutoDiff.ReverseGradTensor<float>.FromMatrix(
            Enumerable.Range(0, TrainingSetBuilder.ViewCount * model.FeatureCount).Select(i => (i - 8) * 0.01f).ToArray(),
            TrainingSetBuilder.ViewCount, model.FeatureCount, requiresGrad: true);
        model.Bias.Tensor = Nivara.AutoDiff.ReverseGradTensor<float>.FromMatrix(
            [0.2f, -0.1f, 0.3f, 0.0f], TrainingSetBuilder.ViewCount, 1, requiresGrad: true);

        var query = MakeQuery();
        var before = RetrievalEvaluation.Scores(model, query);

        var export = new LearnedWeightsExport(
            LearnedWeightsExport.CurrentSchemaVersion,
            "global+gated",
            42,
            null,
            "fingerprint",
            [0f, 0f, 0f, 0f],
            GateFeatureKind.ScoreStats,
            model.FeatureCount,
            Enumerable.Range(0, TrainingSetBuilder.ViewCount * model.FeatureCount).Select(i => (i - 8) * 0.01f).ToArray(),
            [0.2f, -0.1f, 0.3f, 0.0f],
            new LearnedWeightsHyperparameters(10, 0.05f, 0.01f, 5, 42, "listwise"),
            null,
            null);

        var dir = Path.Combine(Path.GetTempPath(), "nivara-weights-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "learned-weights.json");
        try
        {
            export.Save(path);
            var loaded = LearnedWeightsExport.Load(path);
            using var restored = loaded.CreateGatedRanker()!;
            var after = RetrievalEvaluation.Scores(restored, query);

            Assert.That(after, Is.EqualTo(before).Within(1e-6f));
        }
        finally
        {
            Directory.Delete(dir, true);
        }
    }
}

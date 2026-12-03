using NivaraChat.Helpers;
using NivaraChat.Modes;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class RagEvalModeTests
{
    [Test]
    public void ComputeConfigMetrics_FixedPath_ProducesGoldenNumbers()
    {
        var grades = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["c1"] = 2,
            ["c2"] = 1,
            ["c3"] = 0,
        };
        var labelMap = new Dictionary<string, LabelResult>(StringComparer.Ordinal)
        {
            ["c1"] = new(2, 1, 0.0),
            ["c2"] = new(1, 1, 0.0),
            ["c3"] = new(0, 1, 0.0),
        };
        var retrievedIdsByConfig = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["fused"] = ["c1", "c3"],
            ["content-only"] = ["c2", "c3"],
        };

        var metrics = RagEvalMode.ComputeConfigMetrics(retrievedIdsByConfig, grades, labelMap, topK: 2);

        var fused = metrics["fused"];
        Assert.Multiple(() =>
        {
            Assert.That(fused.Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(fused.Recall, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(fused.Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(fused.Ndcg, Is.EqualTo(0.82623465712856003).Within(1e-12));
            Assert.That(fused.UnlabeledHits, Is.EqualTo(0));
        });

        var contentOnly = metrics["content-only"];
        Assert.Multiple(() =>
        {
            Assert.That(contentOnly.Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(contentOnly.Recall, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(contentOnly.Mrr, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(contentOnly.Ndcg, Is.EqualTo(0.2754115523761867).Within(1e-12));
            Assert.That(contentOnly.UnlabeledHits, Is.EqualTo(0));
        });
    }

    [Test]
    public void ComputeConfigMetrics_LearnedConfig_ReportsUnlabeledHitsWithoutSilentlyDropping()
    {
        var grades = new Dictionary<string, int>(StringComparer.Ordinal)
        {
            ["c1"] = 2,
            ["c2"] = 0,
        };
        var labelMap = new Dictionary<string, LabelResult>(StringComparer.Ordinal)
        {
            ["c1"] = new(2, 1, 0.0),
            ["c2"] = new(0, 1, 0.0),
        };
        var retrievedIdsByConfig = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["fused"] = ["c1", "c2"],
            ["learned-global"] = ["c1", "c-unlabeled"],
        };

        var metrics = RagEvalMode.ComputeConfigMetrics(retrievedIdsByConfig, grades, labelMap, topK: 2);

        Assert.Multiple(() =>
        {
            Assert.That(metrics["fused"].UnlabeledHits, Is.EqualTo(0));
            Assert.That(metrics["learned-global"].UnlabeledHits, Is.EqualTo(1));
            Assert.That(metrics["learned-global"].Precision, Is.EqualTo(0.5).Within(1e-12));
            Assert.That(metrics["learned-global"].Recall, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(metrics["learned-global"].Mrr, Is.EqualTo(1.0).Within(1e-12));
        });
    }

    [Test]
    public void ComputeConfigMetrics_CandidateUnion_AllowsLearnedOnlyHitToBeGraded()
    {
        // Simulates RagEvalMode candidate union: all configs contribute retrieved ids.
        var retrievedByConfig = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["fused"] = ["c1", "c2"],
            ["learned-global"] = ["c1", "c3"],
        };

        var candidateIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (var ids in retrievedByConfig.Values)
            foreach (var id in ids)
                candidateIds.Add(id);

        Assert.That(candidateIds, Does.Contain("c3"));

        // Once graded, the learned-only hit is accounted for (not unlabeled).
        var labelMap = new Dictionary<string, LabelResult>(StringComparer.Ordinal)
        {
            ["c1"] = new(2, 1, 0.0),
            ["c2"] = new(0, 1, 0.0),
            ["c3"] = new(1, 1, 0.0),
        };
        var grades = candidateIds.ToDictionary(
            id => id,
            id => labelMap.TryGetValue(id, out var r) ? r.Grade : 0,
            StringComparer.Ordinal);

        var metrics = RagEvalMode.ComputeConfigMetrics(retrievedByConfig, grades, labelMap, topK: 2);

        Assert.Multiple(() =>
        {
            Assert.That(metrics["learned-global"].UnlabeledHits, Is.EqualTo(0));
            Assert.That(metrics["learned-global"].Precision, Is.EqualTo(1.0).Within(1e-12));
            Assert.That(metrics["learned-global"].Recall, Is.EqualTo(1.0).Within(1e-12));
        });
    }
}

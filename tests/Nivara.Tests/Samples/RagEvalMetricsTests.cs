using Nivara.Samples.Chat.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Samples;

[TestFixture]
public class RagEvalMetricsTests
{
    [Test]
    public void PrecisionAtK_CountsHitsOverK()
    {
        var retrieved = new[] { "a", "b", "c" };
        var relevant = new HashSet<string> { "a", "c" };
        Assert.That(RagEvalMetrics.PrecisionAtK(retrieved, relevant, 2), Is.EqualTo(0.5));
    }

    [Test]
    public void RecallAtK_UsesRelevantCount()
    {
        var retrieved = new[] { "a", "b" };
        var relevant = new HashSet<string> { "a", "c" };
        Assert.That(RagEvalMetrics.RecallAtK(retrieved, relevant, 2), Is.EqualTo(0.5));
    }

    [Test]
    public void Mrr_ReturnsReciprocalRank()
    {
        var retrieved = new[] { "x", "a" };
        var relevant = new HashSet<string> { "a" };
        Assert.That(RagEvalMetrics.Mrr(retrieved, relevant), Is.EqualTo(0.5));
    }

    [Test]
    public void NdcgAtK_PerfectOrdering_IsOne()
    {
        var retrieved = new[] { "a", "b" };
        var grades = new Dictionary<string, int> { ["a"] = 2, ["b"] = 1 };
        Assert.That(RagEvalMetrics.NdcgAtK(retrieved, grades, 2), Is.EqualTo(1.0).Within(1e-9));
    }

    [Test]
    public void SignTestPValue_NoDifference_IsOne()
    {
        Assert.That(RagEvalMetrics.SignTestPValue(0, 0), Is.EqualTo(1.0));
    }

    [Test]
    public void EvalGroundTruth_Load_ParsesGrades()
    {
        var dir = Path.Combine(Path.GetTempPath(), "rag-eval-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "queries.tsv");
        File.WriteAllText(path, "q1\tc1:2,c2\tnote\n# comment\n\nq2\tc3\n");

        var queries = EvalGroundTruth.Load(path);
        Assert.That(queries.Count, Is.EqualTo(2));
        Assert.That(queries[0].Relevant["c1"], Is.EqualTo(2));
        Assert.That(queries[0].Relevant["c2"], Is.EqualTo(1));
        Assert.That(queries[0].Notes, Is.EqualTo("note"));
        Assert.That(queries[0].Stratum, Is.EqualTo("curated"));

        Directory.Delete(dir, true);
    }

    [Test]
    public void EvalGroundTruth_Load_BackwardCompat_AndExplicitStratum()
    {
        var dir = Path.Combine(Path.GetTempPath(), "rag-eval-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        var path = Path.Combine(dir, "queries.tsv");
        File.WriteAllText(path, "q1\tc1:1\tauto: heading\nq2\tc2:1\tnote\tgenerated\nq3\tc3:1\t\n");

        var queries = EvalGroundTruth.Load(path);
        Assert.That(queries[0].Stratum, Is.EqualTo("auto-heading"));
        Assert.That(queries[1].Stratum, Is.EqualTo("generated"));
        Assert.That(queries[2].Stratum, Is.EqualTo("curated"));

        Directory.Delete(dir, true);
    }

    [Test]
    public void EvalGroundTruth_NormalizeStratum_RecognizesCanonicalAndAliases()
    {
        Assert.Multiple(() =>
        {
            Assert.That(EvalGroundTruth.NormalizeStratum("curated", ""), Is.EqualTo("curated"));
            Assert.That(EvalGroundTruth.NormalizeStratum("generated", ""), Is.EqualTo("generated"));
            Assert.That(EvalGroundTruth.NormalizeStratum("auto-heading", ""), Is.EqualTo("auto-heading"));
            Assert.That(EvalGroundTruth.NormalizeStratum("auto-title", ""), Is.EqualTo("auto-title"));
            Assert.That(EvalGroundTruth.NormalizeStratum("heading", ""), Is.EqualTo("auto-heading"));
            Assert.That(EvalGroundTruth.NormalizeStratum("title", ""), Is.EqualTo("auto-title"));
            Assert.That(EvalGroundTruth.NormalizeStratum("auto", "auto: heading"), Is.EqualTo("auto-heading"));
            Assert.That(EvalGroundTruth.NormalizeStratum("auto", "auto: fixture"), Is.EqualTo("auto"));
            Assert.That(EvalGroundTruth.NormalizeStratum("", "auto: title"), Is.EqualTo("auto-title"));
            Assert.That(EvalGroundTruth.NormalizeStratum("", "generated candidate"), Is.EqualTo("generated"));
            Assert.That(EvalGroundTruth.NormalizeStratum("", "note"), Is.EqualTo("curated"));
        });
    }

    [Test]
    public void EvalGroundTruth_Stratification_ClassifiesHeadlineVsRegressionCheck()
    {
        Assert.Multiple(() =>
        {
            Assert.That(EvalGroundTruth.IsHeadlineStratum("curated"), Is.True);
            Assert.That(EvalGroundTruth.IsHeadlineStratum("generated"), Is.True);
            Assert.That(EvalGroundTruth.IsHeadlineStratum("auto-heading"), Is.False);
            Assert.That(EvalGroundTruth.IsHeadlineStratum("auto-title"), Is.False);
            Assert.That(EvalGroundTruth.IsHeadlineStratum("auto"), Is.False);
            Assert.That(EvalGroundTruth.IsRegressionCheckStratum("auto-heading"), Is.True);
            Assert.That(EvalGroundTruth.IsRegressionCheckStratum("curated"), Is.False);
            Assert.That(EvalGroundTruth.IsHeadlineStratum("unknown-custom"), Is.False);
        });
    }

    [Test]
    public void EvalGroundTruth_HeadlineSelection_ExcludesAutoStrataFromClaimMetrics()
    {
        var rows = new (string Stratum, double Ndcg)[]
        {
            ("curated", 0.90),
            ("generated", 0.80),
            ("auto-heading", 0.10),
            ("auto-title", 0.20),
        };

        var headline = rows.Where(r => EvalGroundTruth.IsHeadlineStratum(r.Stratum)).Select(r => r.Ndcg).ToList();
        var regression = rows.Where(r => EvalGroundTruth.IsRegressionCheckStratum(r.Stratum)).Select(r => r.Ndcg).ToList();
        var pooledAll = rows.Select(r => r.Ndcg).ToList();

        Assert.Multiple(() =>
        {
            Assert.That(headline, Is.EqualTo(new[] { 0.90, 0.80 }));
            Assert.That(regression, Is.EqualTo(new[] { 0.10, 0.20 }));
            Assert.That(RagEvalMetrics.Mean(headline), Is.EqualTo(0.85).Within(1e-12));
            Assert.That(RagEvalMetrics.Mean(regression), Is.EqualTo(0.15).Within(1e-12));
            Assert.That(RagEvalMetrics.Mean(pooledAll), Is.EqualTo(0.5).Within(1e-12));
            Assert.That(RagEvalMetrics.Mean(headline), Is.Not.EqualTo(RagEvalMetrics.Mean(pooledAll)));
        });
    }
}

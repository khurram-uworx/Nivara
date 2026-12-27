using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmRankingTests
{
    [Test]
    public void RankCandidates_OrdersByDescendingScore()
    {
        var result = VdmRanking.RankCandidates(["a", "b", "c"], [0.2, 0.9, 0.4]);

        Assert.That(result.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "b", "c", "a" }));
        Assert.That(result.Candidates.Select(c => c.Score), Is.EqualTo(new[] { 0.9, 0.4, 0.2 }));
    }

    [Test]
    public void RankCandidates_TiesBreakByOrdinalCandidateId()
    {
        var result = VdmRanking.RankCandidates(["row-b", "row-a", "row-C"], [0.5, 0.5, 0.5]);

        Assert.That(result.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "row-C", "row-a", "row-b" }));
        Assert.That(result.Candidates.All(c => c.Score == 0.5), Is.True);
    }

    [Test]
    public void RankCandidates_RankWeightIsConvenienceNormalizationNotPosterior()
    {
        var result = VdmRanking.RankCandidates(["row-a", "row-b"], [0.9, 0.8]);

        Assert.That(result.Candidates[0].CandidateId, Is.EqualTo("row-a"));
        Assert.That(result.Candidates[0].Score, Is.EqualTo(0.9));
        Assert.That(result.Candidates[1].Score, Is.EqualTo(0.8));
        Assert.That(result.Candidates[0].RankWeight, Is.EqualTo(0.9 / 1.7).Within(1e-12));
        Assert.That(result.Candidates[1].RankWeight, Is.EqualTo(0.8 / 1.7).Within(1e-12));
        Assert.That(result.Candidates.Sum(c => c.RankWeight), Is.EqualTo(1.0).Within(1e-12));
        Assert.That(result.Semantics, Is.EqualTo(VdmRanking.DefaultSemantics));
        Assert.That(result.Semantics, Does.Contain("not a distribution over candidates"));
        Assert.That(result.Semantics, Does.Contain("neither is a posterior"));
        Assert.That(result.Candidates.Select(c => c.CandidateId), Does.Not.Contain("none"));
    }

    [Test]
    public void RankCandidates_AllZeroScores_UsesUniformRankWeights()
    {
        var result = VdmRanking.RankCandidates(["c", "a", "b"], [0, 0, 0]);

        Assert.That(result.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "a", "b", "c" }));
        foreach (var candidate in result.Candidates)
            Assert.That(candidate.RankWeight, Is.EqualTo(1.0 / 3).Within(1e-12));
    }

    [Test]
    public void RankCandidates_ExtremeFiniteScores_KeepsWeightsFinite()
    {
        var huge = VdmRanking.RankCandidates(["a", "b"], [double.MaxValue, double.MaxValue]);
        Assert.That(huge.Candidates[0].RankWeight, Is.EqualTo(0.5).Within(1e-12));
        Assert.That(huge.Candidates[1].RankWeight, Is.EqualTo(0.5).Within(1e-12));

        var tiny = VdmRanking.RankCandidates(["a", "b"], [double.Epsilon, 0d]);
        Assert.That(tiny.Candidates[0].CandidateId, Is.EqualTo("a"));
        Assert.That(tiny.Candidates[0].RankWeight, Is.EqualTo(1.0));
        Assert.That(tiny.Candidates[1].RankWeight, Is.EqualTo(0.0));
    }

    [Test]
    public void RankCandidates_SingleCandidate_ReturnsWeightOne()
    {
        var result = VdmRanking.RankCandidates(["only"], [0.7]);

        Assert.That(result.Candidates, Has.Count.EqualTo(1));
        Assert.That(result.Candidates[0].CandidateId, Is.EqualTo("only"));
        Assert.That(result.Candidates[0].Score, Is.EqualTo(0.7));
        Assert.That(result.Candidates[0].RankWeight, Is.EqualTo(1.0));
    }

    [Test]
    public void RankCandidates_RejectsInvalidInputs()
    {
        Assert.That(() => VdmRanking.RankCandidates(null!, [0.1]), Throws.ArgumentNullException);
        Assert.That(() => VdmRanking.RankCandidates([], ReadOnlySpan<double>.Empty), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(Enumerable.Repeat("c", 513).ToArray(), new double[513]), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a", "a"], [0.1, 0.2]), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", " "], [0.1, 0.2]), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", "b"], [0.1]), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", "b"], [0.1, -0.2]), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], [double.NaN]), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], [double.PositiveInfinity]), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], [double.NegativeInfinity]), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a", "b"], [0.1, 0.2, 0.3]), Throws.ArgumentException);
    }

    [Test]
    public void RankCandidates_AcceptsExactly512CandidatesInScoreOrder()
    {
        var ids = new string[512];
        var scores = new double[512];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = $"c{i:D3}";
            scores[i] = 512 - i;
        }

        var result = VdmRanking.RankCandidates(ids, scores);

        Assert.That(result.Candidates, Has.Count.EqualTo(512));
        Assert.That(result.Candidates.Select(c => c.CandidateId), Is.EqualTo(ids));
        Assert.That(result.Candidates.Select(c => c.Score), Is.EqualTo(scores));
        Assert.That(result.Candidates.Sum(c => c.RankWeight), Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Candidates[0].RankWeight, Is.EqualTo(512d / (512d * 513d / 2d)).Within(1e-12));
        Assert.That(result.Semantics, Is.EqualTo(VdmRanking.DefaultSemantics));
    }

    [Test]
    public void RankCandidates_OrdinalCaseDifferences_AreDistinctAndTieBreakByOrdinal()
    {
        var tied = VdmRanking.RankCandidates(["a", "A"], [0.5, 0.5]);
        Assert.That(tied.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "A", "a" }));

        var scored = VdmRanking.RankCandidates(["A", "a"], [0.2, 0.9]);
        Assert.That(scored.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "a", "A" }));
        Assert.That(scored.Candidates.Select(c => c.Score), Is.EqualTo(new[] { 0.9, 0.2 }));
    }
}

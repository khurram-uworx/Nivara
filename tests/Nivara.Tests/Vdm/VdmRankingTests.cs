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

    [Test]
    public void RankCandidates_DoubleList_MatchesSpanOverload()
    {
        string[] ids = ["b", "a", "c"];
        double[] scores = [0.5, 0.5, 0.2];
        IReadOnlyList<double> asList = new List<double>(scores);

        AssertSameRanking(VdmRanking.RankCandidates(ids, asList), VdmRanking.RankCandidates(ids, scores));
        Assert.That(VdmRanking.RankCandidates(ids, asList).Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "a", "b", "c" }));

        IReadOnlyList<double> zeros = new List<double> { 0d, 0d, 0d };
        AssertSameRanking(
            VdmRanking.RankCandidates(["c", "a", "b"], zeros),
            VdmRanking.RankCandidates(["c", "a", "b"], new[] { 0d, 0d, 0d }));

        IReadOnlyList<double> extreme = new List<double> { double.MaxValue, double.MaxValue };
        AssertSameRanking(
            VdmRanking.RankCandidates(["a", "b"], extreme),
            VdmRanking.RankCandidates(["a", "b"], new[] { double.MaxValue, double.MaxValue }));
    }

    [Test]
    public void RankCandidates_FloatList_MatchesPromotedSpan()
    {
        string[] ids = ["a", "b", "c"];
        float[] scores = [0.25f, float.MaxValue, 0f];
        double[] promoted = [scores[0], scores[1], scores[2]];
        IReadOnlyList<float> asList = new List<float>(scores);

        var fromSpan = VdmRanking.RankCandidates(ids, promoted);
        AssertSameRanking(VdmRanking.RankCandidates(ids, scores), fromSpan);
        AssertSameRanking(VdmRanking.RankCandidates(ids, asList), fromSpan);
        Assert.That(fromSpan.Candidates[0].Score, Is.EqualTo((double)float.MaxValue));
    }

    [Test]
    public void RankCandidates_ListOverloads_RejectNullScores()
    {
        var doubleNull = Assert.Throws<ArgumentNullException>(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<double>)null!));
        Assert.That(doubleNull!.ParamName, Is.EqualTo("scores"));

        var floatNull = Assert.Throws<ArgumentNullException>(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<float>)null!));
        Assert.That(floatNull!.ParamName, Is.EqualTo("scores"));

        var nullIds = Assert.Throws<ArgumentNullException>(() => VdmRanking.RankCandidates(null!, new List<double> { 0.1 }));
        Assert.That(nullIds!.ParamName, Is.EqualTo("candidateIds"));
    }

    [Test]
    public void RankCandidates_ListOverloads_RejectInvalidInputs()
    {
        Assert.That(() => VdmRanking.RankCandidates([], new List<double>()), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", "b"], new List<double> { 0.1 }), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", "a"], (IReadOnlyList<double>)new[] { 0.1, 0.2 }), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a", " "], (IReadOnlyList<double>)new[] { 0.1, 0.2 }), Throws.ArgumentException);
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<double>)new[] { -0.2 }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<double>)new[] { double.NaN }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<float>)new[] { float.NaN }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<float>)new[] { float.PositiveInfinity }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<float>)new[] { float.NegativeInfinity }), Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => VdmRanking.RankCandidates(["a"], (IReadOnlyList<float>)new[] { -1f }), Throws.TypeOf<ArgumentOutOfRangeException>());

        IReadOnlyList<double> tooMany = new double[513];
        Assert.That(() => VdmRanking.RankCandidates(Enumerable.Repeat("c", 513).ToArray(), tooMany), Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    [Test]
    public void RankCandidates_DoubleList_AcceptsExactly512Candidates()
    {
        var ids = new string[512];
        var scores = new double[512];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = $"c{i:D3}";
            scores[i] = 512 - i;
        }

        IReadOnlyList<double> asList = new List<double>(scores);
        AssertSameRanking(VdmRanking.RankCandidates(ids, asList), VdmRanking.RankCandidates(ids, scores));
    }

    [Test]
    public void RankCandidates_CandidateScores_MatchSpanOverload()
    {
        CandidateScore[] rows =
        [
            new("b", 0.5),
            new("a", 0.5),
            new("c", 0.2)
        ];

        var fromSpan = VdmRanking.RankCandidates(["b", "a", "c"], new[] { 0.5, 0.5, 0.2 });
        AssertSameRanking(VdmRanking.RankCandidates(rows), fromSpan);
        AssertSameRanking(VdmRanking.RankCandidates([new CandidateScore("b", 0.5), new CandidateScore("a", 0.5), new CandidateScore("c", 0.2)]), fromSpan);
        Assert.That(fromSpan.Candidates.Select(c => c.CandidateId), Is.EqualTo(new[] { "a", "b", "c" }));

        IReadOnlyList<CandidateScore> zeros = [new CandidateScore("c", 0), new CandidateScore("a", 0), new CandidateScore("b", 0)];
        AssertSameRanking(
            VdmRanking.RankCandidates(zeros),
            VdmRanking.RankCandidates(["c", "a", "b"], new[] { 0d, 0d, 0d }));

        IReadOnlyList<CandidateScore> extreme = [new CandidateScore("a", double.MaxValue), new CandidateScore("b", double.MaxValue)];
        AssertSameRanking(
            VdmRanking.RankCandidates(extreme),
            VdmRanking.RankCandidates(["a", "b"], new[] { double.MaxValue, double.MaxValue }));
    }

    [Test]
    public void RankCandidates_CandidateScores_RejectInvalidInputs()
    {
        var nullList = Assert.Throws<ArgumentNullException>(() => VdmRanking.RankCandidates((IReadOnlyList<CandidateScore>)null!));
        Assert.That(nullList!.ParamName, Is.EqualTo("candidates"));

        var nullRow = Assert.Throws<ArgumentException>(() => VdmRanking.RankCandidates(new CandidateScore[] { null! }));
        Assert.That(nullRow!.ParamName, Is.EqualTo("candidates"));

        var empty = Assert.Throws<ArgumentException>(() => VdmRanking.RankCandidates(Array.Empty<CandidateScore>()));
        Assert.That(empty!.ParamName, Is.EqualTo("candidates"));

        var duplicate = Assert.Throws<ArgumentException>(() => VdmRanking.RankCandidates([new CandidateScore("a", 0.1), new CandidateScore("a", 0.2)]));
        Assert.That(duplicate!.ParamName, Is.EqualTo("candidates"));

        var blank = Assert.Throws<ArgumentException>(() => VdmRanking.RankCandidates([new CandidateScore(" ", 0.1)]));
        Assert.That(blank!.ParamName, Is.EqualTo("candidates"));

        var negative = Assert.Throws<ArgumentOutOfRangeException>(() => VdmRanking.RankCandidates([new CandidateScore("a", -0.2)]));
        Assert.That(negative!.ParamName, Is.EqualTo("candidates"));

        var nan = Assert.Throws<ArgumentOutOfRangeException>(() => VdmRanking.RankCandidates([new CandidateScore("a", double.NaN)]));
        Assert.That(nan!.ParamName, Is.EqualTo("candidates"));

        var tooMany = Assert.Throws<ArgumentOutOfRangeException>(() => VdmRanking.RankCandidates(new CandidateScore[VdmRanking.MaxCandidates + 1]));
        Assert.That(tooMany!.ParamName, Is.EqualTo("candidates"));
    }

    [Test]
    public void RankCandidates_CandidateScores_AcceptsExactlyMaxCandidates()
    {
        int count = VdmRanking.MaxCandidates;
        var rows = new CandidateScore[count];
        var ids = new string[count];
        var scores = new double[count];
        for (int i = 0; i < count; i++)
        {
            ids[i] = $"c{i:D3}";
            scores[i] = count - i;
            rows[i] = new CandidateScore(ids[i], scores[i]);
        }

        AssertSameRanking(VdmRanking.RankCandidates(rows), VdmRanking.RankCandidates(ids, scores));
    }

    [Test]
    public void MaxCandidates_IsTheEnforcedCap()
    {
        Assert.That(VdmRanking.MaxCandidates, Is.EqualTo(512));

        var ids = new string[VdmRanking.MaxCandidates + 1];
        var scores = new double[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            ids[i] = $"c{i}";
            scores[i] = 1;
        }

        Assert.That(() => VdmRanking.RankCandidates(ids, scores), Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    static void AssertSameRanking(CandidateRankingResult actual, CandidateRankingResult expected)
    {
        Assert.That(actual.Semantics, Is.EqualTo(expected.Semantics));
        Assert.That(actual.Candidates, Has.Count.EqualTo(expected.Candidates.Count));
        for (int i = 0; i < expected.Candidates.Count; i++)
        {
            Assert.That(actual.Candidates[i].CandidateId, Is.EqualTo(expected.Candidates[i].CandidateId));
            Assert.That(actual.Candidates[i].Score, Is.EqualTo(expected.Candidates[i].Score));
            Assert.That(actual.Candidates[i].RankWeight, Is.EqualTo(expected.Candidates[i].RankWeight));
        }
    }
}

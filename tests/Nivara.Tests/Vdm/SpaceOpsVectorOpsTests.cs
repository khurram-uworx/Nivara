using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsVectorOpsTests
{
    [Test]
    public void LeaveOneOutCentroidDistances_ThreeRows_ReturnsExpected()
    {
        ReadOnlyMemory<float>[] vectors =
        [
            new float[] { 0f, 0f },
            new float[] { 2f, 0f },
            new float[] { 0f, 2f }
        ];

        var result = SpaceOps.LeaveOneOutCentroidDistances(vectors);

        Assert.That(result.Distances.Count, Is.EqualTo(3));
        Assert.That(result.Distances[0], Is.EqualTo(2d).Within(1e-12));
        Assert.That(result.Distances[1], Is.EqualTo(5d).Within(1e-12));
        Assert.That(result.Distances[2], Is.EqualTo(5d).Within(1e-12));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_TwoRows_ReturnsPairwiseSquaredDistance()
    {
        ReadOnlyMemory<float>[] vectors =
        [
            new float[] { 0f, 0f },
            new float[] { 3f, 4f }
        ];

        var result = SpaceOps.LeaveOneOutCentroidDistances(vectors);

        Assert.That(result.Distances.Count, Is.EqualTo(2));
        Assert.That(result.Distances[0], Is.EqualTo(25d).Within(1e-12));
        Assert.That(result.Distances[1], Is.EqualTo(25d).Within(1e-12));
    }

    [Test]
    public void LeaveOneOutCentroidDistances_InvalidInputs_Throw()
    {
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances([new float[] { 1f, 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances([Array.Empty<float>(), Array.Empty<float>()]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances([new float[] { 1f, 0f }, new float[] { 1f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
        Assert.That(() => SpaceOps.LeaveOneOutCentroidDistances([new float[] { 1f, float.NaN }, new float[] { 1f, 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
    }

    [Test]
    public void KnnOutlierScores_K1_ReturnsNearestOtherSquaredDistance()
    {
        ReadOnlyMemory<float>[] vectors =
        [
            new float[] { 0f },
            new float[] { 1f },
            new float[] { 2f },
            new float[] { 10f }
        ];

        var result = SpaceOps.KnnOutlierScores(vectors, k: 1);

        Assert.That(result.Scores.Count, Is.EqualTo(4));
        Assert.That(result.Scores[0], Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Scores[1], Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Scores[2], Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Scores[3], Is.EqualTo(64d).Within(1e-12));
    }

    [Test]
    public void KnnOutlierScores_K2_ReturnsSecondNearestSquaredDistance()
    {
        ReadOnlyMemory<float>[] vectors =
        [
            new float[] { 0f },
            new float[] { 1f },
            new float[] { 2f },
            new float[] { 10f }
        ];

        var result = SpaceOps.KnnOutlierScores(vectors, k: 2);

        Assert.That(result.Scores.Count, Is.EqualTo(4));
        Assert.That(result.Scores[0], Is.EqualTo(4d).Within(1e-12));
        Assert.That(result.Scores[1], Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Scores[2], Is.EqualTo(4d).Within(1e-12));
        Assert.That(result.Scores[3], Is.EqualTo(81d).Within(1e-12));
    }

    [Test]
    public void KnnOutlierScores_AboveMatrixThreshold_UsesOnTheFlyPath()
    {
        var vectors = new ReadOnlyMemory<float>[4097];
        for (int i = 0; i < vectors.Length; i++)
            vectors[i] = new float[] { 1f, 2f };

        var result = SpaceOps.KnnOutlierScores(vectors, k: 1);

        Assert.That(result.Scores.Count, Is.EqualTo(4097));
        for (int i = 0; i < result.Scores.Count; i++)
            Assert.That(result.Scores[i], Is.EqualTo(0d).Within(1e-12), $"row {i}");
    }

    [Test]
    public void KnnOutlierScores_InvalidInputs_Throw()
    {
        ReadOnlyMemory<float>[] vectors = [new float[] { 0f }, new float[] { 1f }, new float[] { 2f }];

        Assert.That(() => SpaceOps.KnnOutlierScores([new float[] { 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
        Assert.That(() => SpaceOps.KnnOutlierScores(vectors, k: 0),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));
        Assert.That(() => SpaceOps.KnnOutlierScores(vectors, k: 3),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));
        Assert.That(() => SpaceOps.KnnOutlierScores([new float[] { 0f }, new float[] { 1f, 2f }], k: 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
        Assert.That(() => SpaceOps.KnnOutlierScores([new float[] { 0f }, new float[] { float.NaN }], k: 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("vectors"));
    }

    [Test]
    public void MembershipByKnnDistance_Cluster_ReturnsExpectedDistanceAndCutoff()
    {
        double d2 = 1d - Math.Cos(2d * Math.PI / 180d);
        double d3 = 1d - Math.Cos(3d * Math.PI / 180d);
        ReadOnlyMemory<float>[] members =
        [
            Vector(0d),
            Vector(1d),
            Vector(2d),
            Vector(3d)
        ];

        var result = SpaceOps.MembershipByKnnDistance(Vector(0d), members);

        Assert.That(result.K, Is.EqualTo(3));
        Assert.That(result.Quantile, Is.EqualTo(0.95));
        Assert.That(result.Distance, Is.EqualTo(d2).Within(1e-6));
        Assert.That(result.ReferenceCutoff, Is.EqualTo(d3).Within(1e-6));
        Assert.That(result.IsMember, Is.True);
        Assert.That(result.Semantics, Does.Contain("not a posterior"));
    }

    [Test]
    public void MembershipByKnnDistance_OppositeCandidate_IsNotMember()
    {
        ReadOnlyMemory<float>[] members =
        [
            Vector(0d),
            Vector(1d),
            Vector(2d),
            Vector(3d)
        ];

        var result = SpaceOps.MembershipByKnnDistance(Vector(180d), members);

        Assert.That(result.IsMember, Is.False);
        Assert.That(result.Distance, Is.GreaterThan(result.ReferenceCutoff));
    }

    [Test]
    public void MembershipByKnnDistance_ZeroCandidate_DistanceIsOne()
    {
        ReadOnlyMemory<float>[] members =
        [
            new float[] { 1f, 0f },
            new float[] { 0f, 1f }
        ];

        var result = SpaceOps.MembershipByKnnDistance(new float[] { 0f, 0f }, members);

        Assert.That(result.Distance, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.ReferenceCutoff, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.IsMember, Is.True);
    }

    [Test]
    public void MembershipByKnnDistance_DefaultK_UsesMinTenAndCountMinusOne()
    {
        var fiveMembers = new ReadOnlyMemory<float>[5];
        for (int i = 0; i < fiveMembers.Length; i++)
            fiveMembers[i] = Vector(i * 10d);

        var five = SpaceOps.MembershipByKnnDistance(Vector(0d), fiveMembers);
        Assert.That(five.K, Is.EqualTo(4));

        var twentyMembers = new ReadOnlyMemory<float>[20];
        for (int i = 0; i < twentyMembers.Length; i++)
            twentyMembers[i] = Vector(i * 10d);

        var twenty = SpaceOps.MembershipByKnnDistance(Vector(0d), twentyMembers);
        Assert.That(twenty.K, Is.EqualTo(10));
    }

    [Test]
    public void MembershipByKnnDistance_QuantileInterpolation_MatchesType7()
    {
        double d2 = 1d - Math.Cos(2d * Math.PI / 180d);
        double d3 = 1d - Math.Cos(3d * Math.PI / 180d);
        ReadOnlyMemory<float>[] members =
        [
            Vector(0d),
            Vector(1d),
            Vector(2d),
            Vector(3d)
        ];

        var result = SpaceOps.MembershipByKnnDistance(Vector(0d), members, quantile: 0.5);

        Assert.That(result.ReferenceCutoff, Is.EqualTo(d2 + 0.5 * (d3 - d2)).Within(1e-6));
    }

    [Test]
    public void MembershipByKnnDistance_InvalidInputs_Throw()
    {
        ReadOnlyMemory<float>[] members = [new float[] { 1f, 0f }, new float[] { 0f, 1f }];

        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, [new float[] { 1f, 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("members"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(Array.Empty<float>(), members),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("candidate"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { float.NaN, 0f }, members),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("candidate"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f }, members),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("members"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, members, k: -1),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, members, k: 2),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("k"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, members, quantile: -0.1),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("quantile"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, members, quantile: 1.1),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("quantile"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, members, quantile: double.NaN),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("quantile"));
        Assert.That(() => SpaceOps.MembershipByKnnDistance(new float[] { 1f, 0f }, [new float[] { 1f, 0f }, new float[] { float.PositiveInfinity, 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("members"));
    }

    static float[] Vector(double degrees)
    {
        double radians = degrees * Math.PI / 180d;
        return [(float)Math.Cos(radians), (float)Math.Sin(radians)];
    }
}

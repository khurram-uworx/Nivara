using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsNearestReferenceTests
{
    [Test]
    public void NearestReference_Cosine_PicksBestLabelAndMargin()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 1f, 0f },
            new float[] { 0f, 1f },
            new float[] { 0.9f, 0.1f }
        ];
        int[] labelIndices = [0, 1, 0];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, references, labels);

        Assert.That(result.Label, Is.EqualTo("alpha"));
        Assert.That(result.LabelIndex, Is.EqualTo(0));
        Assert.That(result.BestScore, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.SecondBestScore, Is.EqualTo(0d).Within(1e-12));
        Assert.That(result.Margin, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Semantics, Does.Contain("not a posterior"));
    }

    [Test]
    public void NearestReference_TiedMaxima_LastLabelWins()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 1f, 0f },
            new float[] { 1f, 0f }
        ];
        int[] labelIndices = [0, 1];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, references, labels);

        Assert.That(result.Label, Is.EqualTo("beta"));
        Assert.That(result.LabelIndex, Is.EqualTo(1));
        Assert.That(result.Margin, Is.EqualTo(0d).Within(1e-12));
    }

    [Test]
    public void NearestReference_DotProduct_UsesDotScores()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 1f, 0f },
            new float[] { 0f, 3f }
        ];
        int[] labelIndices = [0, 1];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(
            new float[] { 1f, 2f },
            labelIndices,
            references,
            labels,
            VectorDistance.DotProduct);

        Assert.That(result.Label, Is.EqualTo("beta"));
        Assert.That(result.BestScore, Is.EqualTo(6d).Within(1e-12));
        Assert.That(result.SecondBestScore, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.Margin, Is.EqualTo(5d).Within(1e-12));
    }

    [Test]
    public void NearestReference_SquaredEuclidean_UsesNegatedDistance()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 3f, 4f },
            new float[] { 1f, 0f }
        ];
        int[] labelIndices = [0, 1];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(
            new float[] { 0f, 0f },
            labelIndices,
            references,
            labels,
            VectorDistance.SquaredEuclidean);

        Assert.That(result.Label, Is.EqualTo("beta"));
        Assert.That(result.BestScore, Is.EqualTo(-1d).Within(1e-12));
        Assert.That(result.SecondBestScore, Is.EqualTo(-25d).Within(1e-12));
        Assert.That(result.Margin, Is.EqualTo(24d).Within(1e-12));
    }

    [Test]
    public void NearestReference_MultipleReferencesPerLabel_UsesPerLabelMaximum()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 1f, 0f },
            new float[] { 0f, 1f },
            new float[] { 0.9f, 0.1f }
        ];
        int[] labelIndices = [0, 0, 1];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, references, labels);

        Assert.That(result.Label, Is.EqualTo("alpha"));
        Assert.That(result.BestScore, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.SecondBestScore, Is.LessThan(1d));
    }

    [Test]
    public void NearestReference_ZeroQueryCosine_ReturnsZeroScores()
    {
        ReadOnlyMemory<float>[] references =
        [
            new float[] { 1f, 0f },
            new float[] { 0f, 1f }
        ];
        int[] labelIndices = [0, 1];
        string[] labels = ["alpha", "beta"];

        var result = SpaceOps.NearestReference(new float[] { 0f, 0f }, labelIndices, references, labels);

        Assert.That(result.BestScore, Is.EqualTo(0d).Within(1e-12));
        Assert.That(result.SecondBestScore, Is.EqualTo(0d).Within(1e-12));
        Assert.That(result.Label, Is.EqualTo("beta"));
    }

    [Test]
    public void NearestReference_InvalidInputs_Throw()
    {
        ReadOnlyMemory<float>[] references = [new float[] { 1f, 0f }, new float[] { 0f, 1f }];
        int[] labelIndices = [0, 1];
        string[] labels = ["alpha", "beta"];

        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, references, ["only"]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("labels"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, [0], references, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("referenceLabelIndices"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, [0, 2], references, labels),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("referenceLabelIndices"));
        Assert.That(() => SpaceOps.NearestReference(Array.Empty<float>(), labelIndices, references, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("query"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { float.NaN, 0f }, labelIndices, references, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("query"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, [new float[] { 1f, 0f }, Array.Empty<float>()], labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("references"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, [new float[] { 1f, 0f }, new float[] { 1f }], labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("references"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, [new float[] { 1f, 0f }, new float[] { float.PositiveInfinity, 0f }], labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("references"));
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, [0, 0], references, labels),
            Throws.TypeOf<InvalidOperationException>());
        Assert.That(() => SpaceOps.NearestReference(new float[] { 1f, 0f }, labelIndices, references, labels, (VectorDistance)99),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("distance"));
    }
}

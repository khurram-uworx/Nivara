using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class CosineAbstentionChoiceHeadTests
{
    [Test]
    public void Heuristic_Score_ReturnsDeterministicProbabilitiesWithNone()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);

        var state = new float[] { 1f, 0f, 0f, 0f };
        var question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] options =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        string[] labels = ["alpha", "beta"];

        var d1 = head.Score(state, question, options, labels);
        var d2 = head.Score(state, question, options, labels);

        Assert.That(d1.Choice, Is.EqualTo("alpha"));
        Assert.That(d1.Abstained, Is.False);
        Assert.That(d1.Calibrated, Is.False);
        Assert.That(d1.NoneProbability, Is.GreaterThanOrEqualTo(0d).And.LessThanOrEqualTo(1d));
        Assert.That(d1.Probabilities.Keys, Is.EquivalentTo(new[] { "alpha", "beta", "none" }));
        Assert.That(d1.Probabilities.Values.Sum(), Is.EqualTo(1d).Within(1e-6));
        Assert.That(d2.Probabilities["alpha"], Is.EqualTo(d1.Probabilities["alpha"]).Within(1e-9));
        Assert.That(d2.Probabilities["beta"], Is.EqualTo(d1.Probabilities["beta"]).Within(1e-9));
        Assert.That(d2.Probabilities["none"], Is.EqualTo(d1.Probabilities["none"]).Within(1e-9));
    }

    [Test]
    public void Heuristic_Centering_RemovesCommonOffset()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);

        var state = new float[] { 1f, 0f, 0f, 0f };
        var question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] baseOptions =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        ReadOnlyMemory<float>[] shiftedOptions =
        [
            new float[] { 11f, 10f, 10f, 10f },
            new float[] { 10f, 11f, 10f, 10f }
        ];
        string[] labels = ["alpha", "beta"];

        var baseDecision = head.Score(state, question, baseOptions, labels);
        var shiftedDecision = head.Score(state, question, shiftedOptions, labels);

        Assert.That(shiftedDecision.Choice, Is.EqualTo(baseDecision.Choice));
        Assert.That(shiftedDecision.Probabilities["alpha"], Is.EqualTo(baseDecision.Probabilities["alpha"]).Within(1e-6));
        Assert.That(shiftedDecision.Probabilities["beta"], Is.EqualTo(baseDecision.Probabilities["beta"]).Within(1e-6));
        Assert.That(shiftedDecision.Probabilities["none"], Is.EqualTo(baseDecision.Probabilities["none"]).Within(1e-6));
    }

    [Test]
    public void Heuristic_WeakAlignment_AbstainsToNone()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);

        var state = new float[] { 0f, 0f, 0f, 1f };      // orthogonal to options
        var question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] options =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        string[] labels = ["alpha", "beta"];

        var decision = head.Score(state, question, options, labels);

        Assert.That(decision.Abstained, Is.True);
        Assert.That(decision.Choice, Is.EqualTo("none"));
        Assert.That(decision.Confidence, Is.EqualTo(decision.NoneProbability).Within(1e-9));
        Assert.That(decision.Confidence, Is.EqualTo(decision.Probabilities.Values.Max()).Within(1e-9));
        Assert.That(decision.NoneProbability, Is.GreaterThan(decision.Probabilities["alpha"]));
        Assert.That(decision.NoneProbability, Is.GreaterThan(decision.Probabilities["beta"]));
        Assert.That(decision.Probabilities.Keys, Is.EquivalentTo(new[] { "alpha", "beta", "none" }));
    }

    [Test]
    public void Heuristic_Threshold_MapsLowConfidenceToNone()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);

        var state = new float[] { 1f, 0f, 0f, 0f };
        var question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] options =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        string[] labels = ["alpha", "beta"];

        var baseDecision = head.Score(state, question, options, labels);
        Assert.That(baseDecision.Abstained, Is.False);

        var abstained = head.Score(state, question, options, labels, abstentionThreshold: 0.9999d);

        Assert.That(baseDecision.Confidence, Is.LessThan(0.9999d));
        Assert.That(abstained.Abstained, Is.True);
        Assert.That(abstained.Choice, Is.EqualTo("none"));
        Assert.That(abstained.Confidence, Is.EqualTo(baseDecision.Confidence).Within(1e-9));
        Assert.That(abstained.Confidence, Is.GreaterThan(abstained.NoneProbability));
        Assert.That(abstained.NoneProbability, Is.EqualTo(baseDecision.NoneProbability).Within(1e-9));
        Assert.That(abstained.Probabilities.Keys, Is.EquivalentTo(baseDecision.Probabilities.Keys));
        foreach (var key in baseDecision.Probabilities.Keys)
            Assert.That(abstained.Probabilities[key], Is.EqualTo(baseDecision.Probabilities[key]).Within(1e-9));
    }

    [Test]
    public void Heuristic_ThresholdAbstention_KeepsTopOverallConfidence_NotNoneProbability()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);

        var state = new float[] { 1f, 0f, 0f, 0f };
        var question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] options =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        string[] labels = ["alpha", "beta"];

        var baseDecision = head.Score(state, question, options, labels);
        var abstained = head.Score(state, question, options, labels, abstentionThreshold: 0.9999d);

        double topOverall = baseDecision.Probabilities.Values.Max();
        Assert.That(baseDecision.Confidence, Is.EqualTo(topOverall).Within(1e-9));
        Assert.That(abstained.Confidence, Is.EqualTo(topOverall).Within(1e-9));
        Assert.That(abstained.Confidence, Is.Not.EqualTo(abstained.NoneProbability).Within(1e-9));
        Assert.That(abstained.Abstained, Is.True);
        Assert.That(abstained.Choice, Is.EqualTo("none"));
        Assert.That(abstained.Calibrated, Is.False);
        Assert.That(abstained.Probabilities["none"], Is.EqualTo(abstained.NoneProbability).Within(1e-9));
        Assert.That(abstained.Probabilities.Keys, Is.EquivalentTo(new[] { "alpha", "beta", "none" }));
    }

    [Test]
    public void Score_DimensionMismatch_ThrowsArgumentException()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        ReadOnlyMemory<float>[] options = [new float[] { 1f, 0f, 0f, 0f }];
        string[] labels = ["alpha"];

        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f, 0f }, options, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("state"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f, 0f }, new float[] { 1f, 0f }, options, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("question"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f, 0f }, new float[] { 1f, 0f, 0f, 0f }, [new float[] { 1f, 0f }], labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionEmbeddings"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f, 0f }, new float[] { 1f, 0f, 0f, 0f }, options, ["a", "b"]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionLabels"));
    }

    [Test]
    public void Score_ZeroNormOrInvalidInputs_Throw()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 3);
        ReadOnlyMemory<float>[] goodOptions = [new float[] { 1f, 0f, 0f }, new float[] { 0f, 1f, 0f }];
        string[] labels = ["a", "b"];

        Assert.That(() => head.Score(new float[] { 0f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("state"));
        // Question equal to option centroid => centered question is zero-norm.
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 0.5f, 0.5f, 0f }, goodOptions, labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("question"));
        // Option equal to centroid => centered option is zero-norm.
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, [new float[] { 0.5f, 0.5f, 0f }, new float[] { 0.5f, 0.5f, 0f }], labels),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionEmbeddings"));

        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, ["a", "none"]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionLabels"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, labels, calibrationTemperature: 0d),
            Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, labels, abstentionThreshold: 2d),
            Throws.TypeOf<ArgumentOutOfRangeException>());
    }
}

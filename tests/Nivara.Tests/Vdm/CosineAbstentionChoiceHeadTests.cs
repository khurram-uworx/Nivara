using Microsoft.Extensions.AI;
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
        Assert.That(d1.AbstentionThreshold, Is.Null);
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
        Assert.That(baseDecision.AbstentionThreshold, Is.Null);
        Assert.That(abstained.Abstained, Is.True);
        Assert.That(abstained.Choice, Is.EqualTo("none"));
        Assert.That(abstained.AbstentionThreshold, Is.EqualTo(0.9999d));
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
    public async Task DecideAsync_NonFiniteStateEmbedding_NamesContext()
    {
        IVdmChoiceHead head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        var embedding = new float[4];
        embedding[0] = float.PositiveInfinity;
        var applicable = ChoiceContext(embedding, [new VdmChoiceOption("alpha", "alpha")]);
        var none = ChoiceContext(embedding, [new VdmChoiceOption("none", "none")]);

        Assert.That(
            async () => await head.DecideAsync(applicable),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("context"));
        Assert.That(await head.DecideAsync(none), Is.Null);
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
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, ["a", " "]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionLabels"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, ["a", "a"]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionLabels"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, ["a", null!]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("optionLabels"));
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, labels, calibrationTemperature: 0d),
            Throws.TypeOf<ArgumentOutOfRangeException>());
        Assert.That(() => head.Score(new float[] { 1f, 0f, 0f }, new float[] { 1f, 0f, 0f }, goodOptions, labels, abstentionThreshold: 2d),
            Throws.TypeOf<ArgumentOutOfRangeException>());
    }

    [Test]
    public void CalibrateTemperature_Apply_SetsCalibratedAndDoesNotIncreaseNll()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        var examples = CreateCalibrationExamples();

        var result = head.CalibrateTemperature(examples);

        Assert.That(result.Applied, Is.True);
        Assert.That(result.ExampleCount, Is.EqualTo(examples.Count));
        Assert.That(result.Temperature, Is.GreaterThan(0d));
        Assert.That(result.NegativeLogLikelihood, Is.LessThanOrEqualTo(result.BaselineNegativeLogLikelihood + 1e-9));
        Assert.That(head.IsCalibrated, Is.True);
        Assert.That(head.ChoiceTemperature, Is.EqualTo(result.Temperature).Within(1e-12));

        var after = head.Score(examples[0].State, examples[0].Question, examples[0].OptionEmbeddings, examples[0].OptionLabels);
        Assert.That(after.Calibrated, Is.True);
        Assert.That(after.Probabilities.Values.Sum(), Is.EqualTo(1d).Within(1e-6));
    }

    [Test]
    public void CalibrateTemperature_ApplyFalse_DoesNotMutate()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        var examples = CreateCalibrationExamples();
        var beforeTemp = head.ChoiceTemperature;

        var result = head.CalibrateTemperature(examples, apply: false);

        Assert.That(result.Applied, Is.False);
        Assert.That(result.Temperature, Is.GreaterThan(0d));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.ChoiceTemperature, Is.EqualTo(beforeTemp).Within(1e-12));
    }

    [Test]
    public void CalibrateTemperature_RepeatedCalls_AreDeterministic()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        var examples = CreateCalibrationExamples();

        var first = head.CalibrateTemperature(examples, apply: false);
        var second = head.CalibrateTemperature(examples, apply: false);

        Assert.That(second.Temperature, Is.EqualTo(first.Temperature));
        Assert.That(second.NegativeLogLikelihood, Is.EqualTo(first.NegativeLogLikelihood));
        Assert.That(first.Temperature, Is.InRange(Math.Exp(-5.0), Math.Exp(5.0)));
        Assert.That(first.NegativeLogLikelihood, Is.LessThanOrEqualTo(first.BaselineNegativeLogLikelihood + 1e-9));
    }

    [Test]
    public void CalibrateTemperature_LargeJaggedSet_IsDeterministic()
    {
        const int count = 300;
        const int options = 30;
        const int dimensions = 4;
        var random = new Random(5);
        var labels = new string[options];
        var optionEmbeddings = new ReadOnlyMemory<float>[options];
        for (int i = 0; i < options; i++)
        {
            labels[i] = "opt" + i.ToString(System.Globalization.CultureInfo.InvariantCulture);
            optionEmbeddings[i] = UnitVector(random, dimensions, i + 1);
        }

        var question = UnitVector(random, dimensions, 100);
        var examples = new VdmCosineCalibrationExample[count];
        for (int i = 0; i < count; i++)
            examples[i] = new VdmCosineCalibrationExample(UnitVector(random, dimensions, 200 + i), question, optionEmbeddings, labels, labels[i % options]);

        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions);
        var first = head.CalibrateTemperature(examples, apply: false);
        var second = head.CalibrateTemperature(examples, apply: false);

        Assert.That(count * (options + 1), Is.GreaterThanOrEqualTo(8192));
        Assert.That(second.Temperature, Is.EqualTo(first.Temperature));
        Assert.That(second.NegativeLogLikelihood, Is.EqualTo(first.NegativeLogLikelihood));
        Assert.That(first.Temperature, Is.InRange(Math.Exp(-5.0), Math.Exp(5.0)));
        Assert.That(first.NegativeLogLikelihood, Is.LessThanOrEqualTo(first.BaselineNegativeLogLikelihood + 1e-9));
        Assert.That(double.IsFinite(first.NegativeLogLikelihood), Is.True);
    }

    [Test]
    public void CalibrateTemperature_InvalidExamples_Throw()
    {
        var head = VdmCosineAbstentionChoiceHead.Heuristic(dimensions: 4);
        var valid = CreateCalibrationExamples();

        Assert.That(() => head.CalibrateTemperature(null!), Throws.ArgumentNullException);
        Assert.That(() => head.CalibrateTemperature([]), Throws.ArgumentException);
        Assert.That(() => head.CalibrateTemperature([valid[0]]), Throws.ArgumentException);
        Assert.That(() => head.CalibrateTemperature([valid[0], valid[0] with { CorrectOption = "missing" }]), Throws.ArgumentException);
        Assert.That(
            () => head.CalibrateTemperature([valid[0], valid[1] with { OptionLabels = ["alpha", "alpha"] }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("examples"));
    }

    static IReadOnlyList<VdmCosineCalibrationExample> CreateCalibrationExamples()
    {
        ReadOnlyMemory<float> question = new float[] { 1f, 0f, 0f, 0f };
        ReadOnlyMemory<float>[] options =
        [
            new float[] { 1f, 0f, 0f, 0f },
            new float[] { 0f, 1f, 0f, 0f }
        ];
        string[] labels = ["alpha", "beta"];

        return
        [
            new VdmCosineCalibrationExample(new float[] { 0.95f, 0.05f, 0f, 0f }, question, options, labels, "alpha"),
            new VdmCosineCalibrationExample(new float[] { 0.9f, 0.1f, 0f, 0f }, question, options, labels, "alpha"),
            new VdmCosineCalibrationExample(new float[] { 0.05f, 0.95f, 0f, 0f }, question, options, labels, "beta"),
            new VdmCosineCalibrationExample(new float[] { 0.1f, 0.9f, 0f, 0f }, question, options, labels, "beta")
        ];
    }

    static float[] UnitVector(Random random, int dimensions, int salt)
    {
        var values = new float[dimensions];
        double sum = 0.0;
        for (int d = 0; d < dimensions; d++)
        {
            values[d] = (float)(random.NextDouble() + 0.1 + salt * 0.001);
            sum += values[d] * values[d];
        }

        float inv = (float)(1.0 / Math.Sqrt(sum));
        for (int d = 0; d < dimensions; d++)
            values[d] *= inv;
        return values;
    }

    static VdmChoiceContext ChoiceContext(ReadOnlyMemory<float> embedding, IReadOnlyList<VdmChoiceOption> options)
    {
        var candidates = new DecisionCandidate[options.Count];
        for (int i = 0; i < options.Count; i++)
            candidates[i] = new DecisionCandidate(options[i].Id, options[i].Id);
        return new VdmChoiceContext(
            embedding,
            "state",
            new ChoiceDecisionQuestion("q", candidates, "which"),
            options,
            (_, _) => new ValueTask<ReadOnlyMemory<float>>(new float[embedding.Length]),
            nearestK: 5,
            minSupport: 1,
            goal: "maximize");
    }
}

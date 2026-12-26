using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Nn.Initializers;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples.Vdm;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class VdmLinearChoiceHeadTests
{
    static readonly string[] ThreeOptions = ["account", "billing", "shipping"];
    static readonly string[] ProbeTexts = ["billing refund", "account login", "shipping tracking", "duplicate charge", "package delivered", "password reset"];

    [Test]
    public void Predict_Default_IsUncalibratedAndUnscaled()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var embedding = embedder.Embed("billing refund");
        var logits = head.ForwardLogits(embedding);
        var expected = Softmax(logits, 1.0);

        var decision = head.Predict(embedding);

        Assert.That(head.Temperature, Is.EqualTo(1.0));
        Assert.That(head.AbstentionThreshold, Is.Null);
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(decision.Calibrated, Is.False);
        Assert.That(decision.Abstained, Is.False);
        int best = ArgMax(expected);
        Assert.That(decision.Choice, Is.EqualTo(ThreeOptions[best]));
        Assert.That(decision.Confidence, Is.EqualTo(expected[best]).Within(1e-12));
        Assert.That(decision.Probabilities.Keys, Is.EquivalentTo(ThreeOptions));
        Assert.That(decision.Probabilities.Values.Sum(), Is.EqualTo(1.0).Within(1e-12));
        for (int i = 0; i < ThreeOptions.Length; i++)
            Assert.That(decision.Probabilities[ThreeOptions[i]], Is.EqualTo(expected[i]).Within(1e-12));
        Assert.That(decision.NoneProbability, Is.EqualTo(0.0));
    }

    [Test]
    public void Predict_WithTemperature_ScalesLogitDifferences()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        foreach (double temperature in new[] { 0.5, 2.0, 5.0 })
        {
            using var head = new VdmLinearChoiceHead(32, ThreeOptions, temperature: temperature);
            var embedding = embedder.Embed("billing refund");
            var logits = head.ForwardLogits(embedding);
            var decision = head.Predict(embedding);

            Assert.That(head.Temperature, Is.EqualTo(temperature));
            int expectedBest = ArgMax(logits.Select(l => (double)l).ToArray());
            Assert.That(decision.Choice, Is.EqualTo(ThreeOptions[expectedBest]));

            for (int i = 0; i < ThreeOptions.Length; i++)
            {
                for (int j = i + 1; j < ThreeOptions.Length; j++)
                {
                    double pi = decision.Probabilities[ThreeOptions[i]];
                    double pj = decision.Probabilities[ThreeOptions[j]];
                    double expectedLogRatio = ((double)logits[i] - logits[j]) / temperature;
                    Assert.That(Math.Log(pi / pj), Is.EqualTo(expectedLogRatio).Within(1e-9));
                }
            }
        }
    }

    [Test]
    public void Predict_HigherTemperature_FlattensDistribution()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, temperature: 5.0);
        var embedding = FindEmbeddingWithVaryingLogits(head, embedder);
        var logits = head.ForwardLogits(embedding);
        double maxAtOne = Softmax(logits, 1.0).Max();
        double maxAtFive = Softmax(logits, 5.0).Max();

        var decision = head.Predict(embedding);

        Assert.That(decision.Confidence, Is.EqualTo(maxAtFive).Within(1e-12));
        Assert.That(maxAtFive, Is.LessThan(maxAtOne));
    }

    [Test]
    public void Constructor_InvalidOptions_Throw()
    {
        Assert.That(() => new VdmLinearChoiceHead(4, null!), Throws.ArgumentNullException.With.Property("ParamName").EqualTo("options"));
        foreach (string[] options in new[] { new[] { "a", null! }, new[] { "a", "" }, new[] { "a", " " }, new[] { "a", "a" }, new[] { "none", "no_match" }, new[] { "None", "none" }, new[] { "only" } })
        {
            Assert.That(
                () => new VdmLinearChoiceHead(4, options),
                Throws.ArgumentException.With.Property("ParamName").EqualTo("options"));
        }
    }

    [Test]
    public void Constructor_InvalidLearningRate_Throws()
    {
        foreach (float learningRate in new[] { 0f, -0.01f, float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            Assert.That(
                () => new VdmLinearChoiceHead(4, ["a", "b"], learningRate: learningRate),
                Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("learningRate"));
        }
    }

    [Test]
    public void Constructor_IncludeNone_KeepsASingleExistingAlias()
    {
        using var head = new VdmLinearChoiceHead(4, ["account", "no_match"], includeNone: true);
        Assert.That(head.Options, Is.EqualTo(new[] { "account", "no_match" }));

        using var cased = new VdmLinearChoiceHead(4, ["A", "a"]);
        Assert.That(cased.Options, Is.EqualTo(new[] { "A", "a" }));

        using var untrimmed = new VdmLinearChoiceHead(4, ["a", " none "]);
        Assert.That(untrimmed.Options, Is.EqualTo(new[] { "a", " none " }));
    }

    [Test]
    public void Predict_InvalidTemperature_Throws()
    {
        foreach (double temperature in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            Assert.That(
                () => new VdmLinearChoiceHead(4, ["a", "b"], temperature: temperature),
                Throws.InstanceOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("temperature"));
        }
    }

    [Test]
    public async Task DecideAsync_NonFiniteStateEmbedding_NamesContext()
    {
        IVdmChoiceHead head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1);
        var embedding = new float[4];
        embedding[0] = float.NaN;
        var covered = ChoiceContext(embedding, [new VdmChoiceOption("a", null), new VdmChoiceOption("b", null)]);
        var missed = ChoiceContext(embedding, [new VdmChoiceOption("z", null)]);

        Assert.That(
            async () => await head.DecideAsync(covered),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("context"));
        Assert.That(await head.DecideAsync(missed), Is.Null);
    }

    [Test]
    public void Predict_NonFiniteEmbedding_Throws()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1);
        foreach (float bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            var embedding = new float[4];
            embedding[0] = bad;
            Assert.That(
                () => head.Predict(embedding),
                Throws.ArgumentException.With.Property("ParamName").EqualTo("embedding"));
        }
    }

    [Test]
    public void Predict_ThresholdEquality_DoesNotAbstain()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1, abstentionThreshold: 0.5);
        var decision = head.Predict(new float[4]);

        Assert.That(decision.Confidence, Is.EqualTo(0.5));
        Assert.That(decision.Abstained, Is.False);
        Assert.That(decision.Choice, Is.EqualTo(head.Options[0]));
        Assert.That(decision.Probabilities["a"], Is.EqualTo(0.5));
        Assert.That(decision.Probabilities["b"], Is.EqualTo(0.5));
    }

    [Test]
    public void Predict_InvalidAbstentionThreshold_Throws()
    {
        foreach (double threshold in new[] { -0.01, 1.01, double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            Assert.That(
                () => new VdmLinearChoiceHead(4, ["a", "b"], abstentionThreshold: threshold),
                Throws.InstanceOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("abstentionThreshold"));
        }
    }

    [Test]
    public void Predict_ThresholdZero_NeverAbstains()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: 0.0);
        var embedding = embedder.Embed("billing refund");
        var expected = Softmax(head.ForwardLogits(embedding), 1.0);

        var decision = head.Predict(embedding);

        Assert.That(decision.Abstained, Is.False);
        Assert.That(decision.Choice, Is.EqualTo(ThreeOptions[ArgMax(expected)]));
        Assert.That(decision.Confidence, Is.EqualTo(expected.Max()).Within(1e-12));
    }

    [Test]
    public void Predict_ThresholdOne_WithoutNoneOption_AbstainsButKeepsTopChoiceAndConfidence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: 1.0);
        var embedding = embedder.Embed("billing refund");
        var expected = Softmax(head.ForwardLogits(embedding), 1.0);
        int best = ArgMax(expected);

        var decision = head.Predict(embedding);

        Assert.That(decision.Abstained, Is.True);
        Assert.That(decision.Choice, Is.EqualTo(ThreeOptions[best]));
        Assert.That(decision.Confidence, Is.EqualTo(expected.Max()).Within(1e-12));
        Assert.That(decision.NoneProbability, Is.EqualTo(0.0));
        Assert.That(decision.Probabilities.ContainsKey("none"), Is.False);
        Assert.That(decision.AbstentionThreshold, Is.EqualTo(1.0));
    }

    [Test]
    public void Predict_ThresholdOne_WithoutNoneOption_CanResolveToConfiguredAbstentionChoice()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: 1.0)
        {
            ThresholdAbstentionChoice = "none"
        };
        var embedding = embedder.Embed("billing refund");
        var expected = Softmax(head.ForwardLogits(embedding), 1.0);

        var decision = head.Predict(embedding);

        Assert.That(decision.Abstained, Is.True);
        Assert.That(decision.Choice, Is.EqualTo("none"));
        Assert.That(decision.Confidence, Is.EqualTo(expected.Max()).Within(1e-12));
        Assert.That(decision.NoneProbability, Is.EqualTo(0.0));
        Assert.That(decision.Probabilities.ContainsKey("none"), Is.False);
    }

    [Test]
    public void Predict_ThresholdOne_WithNoneOption_ResolvesChoiceToNoneAndKeepsTopConfidence()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ["account", "billing"], includeNone: true, abstentionThreshold: 1.0);
        Assert.That(head.Options, Is.EquivalentTo(new[] { "account", "billing", "none" }));

        ReadOnlyMemory<float> embedding = default;
        double[] expected = [];
        int noneIndex = -1;
        for (int i = 0; i < ProbeTexts.Length; i++)
        {
            var candidate = embedder.Embed(ProbeTexts[i]);
            var candidateProbs = Softmax(head.ForwardLogits(candidate), 1.0);
            int best = ArgMax(candidateProbs);
            int none = head.Options.ToList().FindIndex(o => string.Equals(o, "none", StringComparison.Ordinal));
            if (best != none)
            {
                embedding = candidate;
                expected = candidateProbs;
                noneIndex = none;
                break;
            }
        }
        Assert.That(noneIndex, Is.GreaterThanOrEqualTo(0), "expected an embedding whose argmax is not none");
        Assert.That(embedding.Length, Is.EqualTo(32), "expected an embedding whose argmax is not none");

        var decision = head.Predict(embedding);

        Assert.That(decision.Abstained, Is.True);
        Assert.That(decision.Choice, Is.EqualTo("none"));
        Assert.That(decision.Confidence, Is.EqualTo(expected.Max()).Within(1e-12));
        Assert.That(decision.NoneProbability, Is.EqualTo(expected[noneIndex]).Within(1e-15));
        Assert.That(decision.Probabilities["none"], Is.EqualTo(decision.NoneProbability));
    }

    [Test]
    public void Predict_ThresholdRule_AbstainsExactlyBelowThreshold()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        foreach (double threshold in new[] { 0.25, 0.5, 0.75 })
        {
            using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: threshold);
            foreach (var text in ProbeTexts)
            {
                var embedding = embedder.Embed(text);
                var expected = Softmax(head.ForwardLogits(embedding), 1.0);
                double top = expected.Max();

                var decision = head.Predict(embedding);

                Assert.That(decision.Confidence, Is.EqualTo(top).Within(1e-12));
                Assert.That(decision.Abstained, Is.EqualTo(top < threshold));
                Assert.That(decision.Choice, Is.EqualTo(ThreeOptions[ArgMax(expected)]));
            }
        }
    }

    [Test]
    public void Predict_ExplicitNoneOption_ReportsNoneProbabilityAndNaturalAbstention()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ["account", "billing"], includeNone: true);
        int noneIndex = head.Options.ToList().FindIndex(o => string.Equals(o, "none", StringComparison.Ordinal));
        Assert.That(noneIndex, Is.GreaterThanOrEqualTo(0));

        foreach (var text in ProbeTexts)
        {
            var embedding = embedder.Embed(text);
            var expected = Softmax(head.ForwardLogits(embedding), 1.0);
            int best = ArgMax(expected);
            bool noneWins = best == noneIndex;

            var decision = head.Predict(embedding);

            Assert.That(decision.NoneProbability, Is.EqualTo(expected[noneIndex]).Within(1e-15));
            Assert.That(decision.Probabilities["none"], Is.EqualTo(decision.NoneProbability));
            Assert.That(decision.Abstained, Is.EqualTo(noneWins));
            Assert.That(decision.Choice, Is.EqualTo(noneWins ? "none" : head.Options[best]));
            Assert.That(decision.Confidence, Is.EqualTo(expected[best]).Within(1e-12));
            Assert.That(decision.Calibrated, Is.False);
        }
    }

    [Test]
    public void Predict_ThresholdConfiguredOnly_DoesNotMarkCalibrated()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: 0.5);
        var examples = new[]
        {
            new LabeledExample(embedder.Embed("billing refund"), "account"),
            new LabeledExample(embedder.Embed("account login"), "billing")
        };

        var preview = head.CalibrateTemperature(examples, apply: false);
        var decision = head.Predict(embedder.Embed("billing refund"));

        Assert.That(preview.Applied, Is.False);
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.Temperature, Is.EqualTo(1.0));
        Assert.That(decision.Calibrated, Is.False);
    }

    [Test]
    public void CalibrateTemperature_Apply_SetsCalibratedAndDoesNotIncreaseNll()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 384);
        using var head = new VdmLinearChoiceHead(384, ThreeOptions, learningRate: 0.05f);
        var examples = new[]
        {
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        };
        head.Train(examples, epochs: 300);

        var result = head.CalibrateTemperature(examples);

        Assert.That(result.Applied, Is.True);
        Assert.That(result.ExampleCount, Is.EqualTo(examples.Length));
        Assert.That(result.Temperature, Is.EqualTo(head.Temperature));
        Assert.That(result.Temperature, Is.InRange(Math.Exp(-5.0), Math.Exp(5.0)));
        Assert.That(result.NegativeLogLikelihood, Is.LessThanOrEqualTo(result.BaselineNegativeLogLikelihood + 1e-12));
        Assert.That(head.IsCalibrated, Is.True);
        var decision = head.Predict(embedder.Embed("refund duplicate charge billing"));
        Assert.That(decision.Calibrated, Is.True);
        Assert.That(decision.Probabilities.Values.Sum(), Is.EqualTo(1.0).Within(1e-12));
    }

    [Test]
    public void CalibrateTemperature_ApplyFalse_DoesNotMutateOrMarkCalibrated()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = new[]
        {
            new LabeledExample(embedder.Embed("billing refund"), "account"),
            new LabeledExample(embedder.Embed("account login"), "billing"),
            new LabeledExample(embedder.Embed("shipping tracking"), "shipping")
        };

        var result = head.CalibrateTemperature(examples, apply: false);

        Assert.That(result.Applied, Is.False);
        Assert.That(result.NegativeLogLikelihood, Is.LessThanOrEqualTo(result.BaselineNegativeLogLikelihood + 1e-12));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.Temperature, Is.EqualTo(1.0));
        Assert.That(head.Predict(examples[0].Embedding).Calibrated, Is.False);
    }

    [Test]
    public void CalibrateTemperature_InvalidExamples_Throw()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var valid = new[]
        {
            new LabeledExample(embedder.Embed("billing refund"), "account"),
            new LabeledExample(embedder.Embed("account login"), "billing")
        };

        Assert.That(() => head.CalibrateTemperature(null!), Throws.ArgumentNullException);
        Assert.That(() => head.CalibrateTemperature([]), Throws.ArgumentException);
        Assert.That(() => head.CalibrateTemperature([valid[0]]), Throws.ArgumentException);
        Assert.That(
            () => head.CalibrateTemperature([valid[0], new LabeledExample(new float[31], "account")]),
            Throws.ArgumentException.With.Message.Contains("dimension"));
        Assert.That(
            () => head.CalibrateTemperature([valid[0], new LabeledExample(embedder.Embed("x"), "unknown")]),
            Throws.ArgumentException.With.Message.Contains("Unknown option"));
        Assert.That(
            () => head.CalibrateTemperature([valid[0], new LabeledExample(embedder.Embed("y"), "account")]),
            Throws.ArgumentException.With.Message.Contains("distinct target labels"));
        Assert.That(head.IsCalibrated, Is.False);
    }

    [Test]
    public void CalibrateTemperature_IsDeterministic_AndNotWorseThanGrid()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = new[]
        {
            new LabeledExample(embedder.Embed("sign in password reset account"), "account"),
            new LabeledExample(embedder.Embed("locked out account login"), "account"),
            new LabeledExample(embedder.Embed("invoice payment refund charge billed"), "billing"),
            new LabeledExample(embedder.Embed("duplicate card charge billing"), "billing"),
            new LabeledExample(embedder.Embed("package delivered tracking shipping"), "shipping"),
            new LabeledExample(embedder.Embed("missing box delivery address shipped"), "shipping")
        };

        var first = head.CalibrateTemperature(examples, apply: false);
        var second = head.CalibrateTemperature(examples, apply: false);
        var reference = ScalarGridFit(head, examples);

        Assert.That(second.Temperature, Is.EqualTo(first.Temperature));
        Assert.That(second.NegativeLogLikelihood, Is.EqualTo(first.NegativeLogLikelihood));
        Assert.That(first.NegativeLogLikelihood, Is.LessThanOrEqualTo(reference.NegativeLogLikelihood + 1e-8));
        Assert.That(first.BaselineNegativeLogLikelihood, Is.EqualTo(reference.BaselineNegativeLogLikelihood).Within(1e-12));
        Assert.That(first.NegativeLogLikelihood, Is.LessThanOrEqualTo(first.BaselineNegativeLogLikelihood + 1e-12));
        Assert.That(first.Temperature, Is.InRange(Math.Exp(-5.0), Math.Exp(5.0)));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.Temperature, Is.EqualTo(1.0));
    }

    [Test]
    public void CalibrateTemperature_LargeOptionSet_IsNotWorseThanGrid()
    {
        const int count = 256;
        const int options = 32;
        const int dimensions = 8;
        var names = new string[options];
        for (int i = 0; i < options; i++)
            names[i] = "opt" + i.ToString(System.Globalization.CultureInfo.InvariantCulture);

        var random = new Random(11);
        var examples = new LabeledExample[count];
        for (int i = 0; i < count; i++)
        {
            var embedding = new float[dimensions];
            for (int d = 0; d < dimensions; d++)
                embedding[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            examples[i] = new LabeledExample(embedding, names[i % options]);
        }

        using var head = new VdmLinearChoiceHead(dimensions, names);
        var fitted = head.CalibrateTemperature(examples, apply: false);
        var reference = ScalarGridFit(head, examples);

        Assert.That(count * options, Is.GreaterThanOrEqualTo(8192));
        Assert.That(fitted.NegativeLogLikelihood, Is.LessThanOrEqualTo(reference.NegativeLogLikelihood + 1e-8));
        Assert.That(fitted.NegativeLogLikelihood, Is.LessThanOrEqualTo(fitted.BaselineNegativeLogLikelihood + 1e-12));
        Assert.That(fitted.Temperature, Is.InRange(Math.Exp(-5.0), Math.Exp(5.0)));
        Assert.That(head.IsCalibrated, Is.False);
    }

    [Test]
    public void Constructor_WeightSeed_IsDeterministicAndHonorsIncludeNoneAndThreshold()
    {
        const int seed = 11;
        var embedding = new float[16];
        embedding[0] = 1f;

        using var first = new VdmLinearChoiceHead(16, ["account", "billing"], weightSeed: seed, includeNone: true, abstentionThreshold: 0.5);
        using var second = new VdmLinearChoiceHead(16, ["account", "billing"], weightSeed: seed, includeNone: true, abstentionThreshold: 0.5);
        using var other = new VdmLinearChoiceHead(16, ["account", "billing"], weightSeed: seed + 1, includeNone: true, abstentionThreshold: 0.5);

        Assert.That(first.Options, Is.EqualTo(new[] { "account", "billing", "none" }));
        Assert.That(first.AbstentionThreshold, Is.EqualTo(0.5));
        Assert.That(first.IsCalibrated, Is.False);
        Assert.That(first.ForwardLogits(embedding), Is.EqualTo(second.ForwardLogits(embedding)));
        Assert.That(first.ForwardLogits(embedding), Is.Not.EqualTo(other.ForwardLogits(embedding)));
    }

    [Test]
    public void Train_ReusedBuffers_MatchesFreshPerExampleLoop()
    {
        const int seed = 7;
        const int dimensions = 8;
        const float learningRate = 0.05f;
        string[] options = ["a", "b", "c"];
        var examples = SyntheticExamples(dimensions, options, count: 5, seed: 3);

        using var head = new VdmLinearChoiceHead(dimensions, options, weightSeed: seed, learningRate: learningRate);
        var summary = head.Train(examples, epochs: 4);
        var weight = new float[dimensions * options.Length];
        var bias = new float[options.Length];
        head.CopyParametersTo(weight, bias);

        var reference = TrainFreshReference(dimensions, options, examples, seed, learningRate, epochs: 4);

        Assert.That(weight, Is.EqualTo(reference.Weight));
        Assert.That(bias, Is.EqualTo(reference.Bias));
        Assert.That(summary.FinalLoss, Is.EqualTo(reference.FinalLoss));
        Assert.That(summary.Epochs, Is.EqualTo(4));
        Assert.That(summary.ExampleCount, Is.EqualTo(examples.Length));
    }

    [Test]
    public void Train_InvalidExample_DoesNotUpdateWeights()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1);
        var beforeWeight = new float[8];
        var beforeBias = new float[2];
        head.CopyParametersTo(beforeWeight, beforeBias);

        var bad = new[]
        {
            new LabeledExample(new float[4], "a"),
            new LabeledExample(new float[4], "missing")
        };

        Assert.That(() => head.Train(bad, epochs: 1), Throws.ArgumentException.With.Message.Contains("Unknown option"));

        var afterWeight = new float[8];
        var afterBias = new float[2];
        head.CopyParametersTo(afterWeight, afterBias);
        Assert.That(afterWeight, Is.EqualTo(beforeWeight));
        Assert.That(afterBias, Is.EqualTo(beforeBias));
    }

    [Test]
    public void Train_NonFiniteEmbedding_DoesNotUpdateWeights()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1);
        var beforeWeight = new float[8];
        var beforeBias = new float[2];
        head.CopyParametersTo(beforeWeight, beforeBias);

        var embedding = new float[4];
        embedding[2] = float.NaN;
        var bad = new[] { new LabeledExample(embedding, "a") };

        Assert.That(
            () => head.Train(bad, epochs: 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("examples"));

        var afterWeight = new float[8];
        var afterBias = new float[2];
        head.CopyParametersTo(afterWeight, afterBias);
        Assert.That(afterWeight, Is.EqualTo(beforeWeight));
        Assert.That(afterBias, Is.EqualTo(beforeBias));
    }

    [Test]
    public void CalibrateTemperature_NonFiniteEmbedding_DoesNotMarkCalibrated()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"], weightSeed: 1);
        var embedding = new float[4];
        embedding[0] = float.PositiveInfinity;
        var examples = new[]
        {
            new LabeledExample(embedding, "a"),
            new LabeledExample(new float[4], "b")
        };

        Assert.That(
            () => head.CalibrateTemperature(examples),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("examples"));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.Temperature, Is.EqualTo(1.0));
    }

    [Test]
    public void Calibration_NonFiniteLogits_ThrowsInsteadOfReturningNaN()
    {
        Assert.That(
            () => VdmChoicePolicy.Softmax(new float[] { float.NaN, 0f }, 1.0),
            Throws.InvalidOperationException);
        Assert.That(
            () => VdmTemperatureFit.Solve([float.NaN, 0f, 1f, 0f], 2, [0, 1]),
            Throws.InvalidOperationException.With.Message.Contains("non-finite"));
    }

    [Test]
    public void Train_BatchSizeOne_MatchesPerExampleTrain()
    {
        const int seed = 9;
        const int dimensions = 8;
        string[] options = ["a", "b", "c"];
        var examples = SyntheticExamples(dimensions, options, count: 5, seed: 4);

        using var perExample = new VdmLinearChoiceHead(dimensions, options, weightSeed: seed, learningRate: 0.05f);
        using var batched = new VdmLinearChoiceHead(dimensions, options, weightSeed: seed, learningRate: 0.05f);
        var left = perExample.Train(examples, epochs: 3);
        var right = batched.Train(examples, epochs: 3, batchSize: 1);

        Assert.That(right.FinalLoss, Is.EqualTo(left.FinalLoss));
        AssertParametersEqual(perExample, batched, dimensions, options.Length);
    }

    [Test]
    public void Train_MiniBatch_IsDeterministicAndFinite()
    {
        const int seed = 13;
        const int dimensions = 8;
        string[] options = ["a", "b", "c", "d"];
        var examples = SyntheticExamples(dimensions, options, count: 5, seed: 6);

        using var first = new VdmLinearChoiceHead(dimensions, options, weightSeed: seed, learningRate: 0.05f);
        using var second = new VdmLinearChoiceHead(dimensions, options, weightSeed: seed, learningRate: 0.05f);
        var left = first.Train(examples, epochs: 3, batchSize: 2);
        var right = second.Train(examples, epochs: 3, batchSize: 2);

        Assert.That(left.FinalLoss, Is.EqualTo(right.FinalLoss));
        Assert.That(float.IsFinite(left.FinalLoss), Is.True);
        Assert.That(left.ExampleCount, Is.EqualTo(5));
        AssertParametersEqual(first, second, dimensions, options.Length);
    }

    [Test]
    public void Train_NonPositiveBatchSize_Throws()
    {
        using var head = new VdmLinearChoiceHead(4, ["a", "b"]);
        var examples = new[]
        {
            new LabeledExample(new float[4], "a"),
            new LabeledExample(new float[4], "b")
        };

        Assert.That(
            () => head.Train(examples, epochs: 1, batchSize: 0),
            Throws.InstanceOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("batchSize"));
        Assert.That(
            () => head.Train(examples, epochs: 1, batchSize: -1),
            Throws.InstanceOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("batchSize"));
    }

    [Test]
    public void SelectAbstentionThreshold_MinAccuracy_ApplyFalse_DeterministicAndNoMutation()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        var first = head.SelectAbstentionThreshold(examples, minAccuracy: 0.5, apply: false);
        var second = head.SelectAbstentionThreshold(examples, minAccuracy: 0.5, apply: false);

        Assert.That(first, Is.EqualTo(second));
        Assert.That(first.Found, Is.True);
        Assert.That(first.Applied, Is.False);
        Assert.That(first.TargetAccuracy, Is.EqualTo(0.5));
        Assert.That(first.TargetCoverage, Is.Null);
        Assert.That(first.Threshold, Is.Not.Null);
        Assert.That(first.AnsweredAccuracy + 1e-12, Is.GreaterThanOrEqualTo(0.5));
        Assert.That(first.Coverage, Is.EqualTo(first.AnsweredCount / (double)first.ExampleCount).Within(1e-12));
        Assert.That(head.AbstentionThreshold, Is.Null);
        Assert.That(head.IsCalibrated, Is.False);
    }

    [Test]
    public void SelectAbstentionThreshold_MinAccuracy_Apply_SetsThresholdWithoutMarkingCalibrated()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        var result = head.SelectAbstentionThreshold(examples, minAccuracy: 0.5, apply: true);

        Assert.That(result.Found, Is.True);
        Assert.That(result.Applied, Is.True);
        Assert.That(head.AbstentionThreshold, Is.EqualTo(result.Threshold));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.Temperature, Is.EqualTo(1.0));
    }

    [Test]
    public void SelectAbstentionThreshold_Unattainable_ReturnsNotFound_NoMutation()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        // All labels deliberately wrong relative to head predictions, while keeping >=2 distinct labels.
        var examples = ProbeTexts.Select((text, i) =>
        {
            var emb = embedder.Embed(text);
            var pred = head.Predict(emb).Choice;
            var wrongOptions = ThreeOptions.Where(o => !string.Equals(o, pred, StringComparison.Ordinal)).ToArray();
            var wrong = wrongOptions[i % wrongOptions.Length];
            return new LabeledExample(emb, wrong);
        }).ToArray();

        var before = head.AbstentionThreshold;
        var result = head.SelectAbstentionThreshold(examples, minAccuracy: 1.0, apply: true);

        Assert.That(result.Found, Is.False);
        Assert.That(result.Threshold, Is.Null);
        Assert.That(result.Applied, Is.False);
        Assert.That(result.TargetAccuracy, Is.EqualTo(1.0));
        Assert.That(result.ExampleCount, Is.EqualTo(examples.Length));
        Assert.That(result.Coverage, Is.GreaterThanOrEqualTo(0.0).And.LessThanOrEqualTo(1.0));
        Assert.That(head.AbstentionThreshold, Is.EqualTo(before));
        Assert.That(head.IsCalibrated, Is.False);
    }

    [Test]
    public void SelectAbstentionThreshold_MinCoverage_SelectsMostAccurateThreshold()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        var result = head.SelectAbstentionThreshold(examples, minCoverage: 0.5, apply: false);

        Assert.That(result.Found, Is.True);
        Assert.That(result.TargetCoverage, Is.EqualTo(0.5));
        Assert.That(result.TargetAccuracy, Is.Null);
        Assert.That(result.Coverage + 1e-12, Is.GreaterThanOrEqualTo(0.5));
        Assert.That(result.AnsweredAccuracy, Is.InRange(0.0, 1.0));
    }

    [Test]
    public void SelectAbstentionThreshold_InvalidInputs_Throw()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        Assert.That(() => head.SelectAbstentionThreshold(null!, minAccuracy: 0.5), Throws.ArgumentNullException);
        Assert.That(() => head.SelectAbstentionThreshold([], minAccuracy: 0.5), Throws.ArgumentException);
        Assert.That(() => head.SelectAbstentionThreshold(examples), Throws.ArgumentException);
        Assert.That(() => head.SelectAbstentionThreshold(examples, minAccuracy: 0.5, minCoverage: 0.5), Throws.ArgumentException);
        Assert.That(() => head.SelectAbstentionThreshold(examples, minAccuracy: -0.1), Throws.InstanceOf<ArgumentOutOfRangeException>());
        Assert.That(() => head.SelectAbstentionThreshold(examples, minAccuracy: 1.1), Throws.InstanceOf<ArgumentOutOfRangeException>());
        Assert.That(() => head.SelectAbstentionThreshold(examples, minCoverage: double.NaN), Throws.InstanceOf<ArgumentOutOfRangeException>());
        Assert.That(
            () => head.SelectAbstentionThreshold([examples[0], new LabeledExample(new float[31], "account")], minAccuracy: 0.5),
            Throws.ArgumentException);
        Assert.That(
            () => head.SelectAbstentionThreshold([examples[0], new LabeledExample(embedder.Embed("x"), "unknown")], minAccuracy: 0.5),
            Throws.ArgumentException);
        Assert.That(head.AbstentionThreshold, Is.Null);
        Assert.That(head.IsCalibrated, Is.False);
    }

    [Test]
    public void EvaluateCalibration_KnownSyntheticCase_MatchesManualEceAndBins()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        var diag = head.EvaluateCalibration(examples, binCount: 10);

        var rows = examples.Select(ex =>
        {
            var logits = head.ForwardLogits(ex.Embedding);
            var probs = Softmax(logits, head.Temperature);
            int predicted = ArgMax(probs);
            int label = Array.IndexOf(ThreeOptions, ex.Option);
            double labelProb = probs[label];
            double brier = probs.Select((p, i) => { double y = i == label ? 1.0 : 0.0; return (p - y) * (p - y); }).Sum();
            return new { Confidence = probs[predicted], Correct = string.Equals(ThreeOptions[predicted], ex.Option, StringComparison.Ordinal), LabelProb = labelProb, Brier = brier };
        }).ToArray();

        Assert.That(diag.ExampleCount, Is.EqualTo(examples.Length));
        Assert.That(diag.AnsweredCount, Is.EqualTo(rows.Length));
        Assert.That(diag.Coverage, Is.EqualTo(1.0).Within(1e-12));
        Assert.That(diag.AnsweredAccuracy, Is.EqualTo(rows.Count(r => r.Correct) / (double)rows.Length).Within(1e-12));
        double expectedBrier = rows.Average(r => r.Brier);
        double expectedNll = rows.Average(r => -Math.Log(r.LabelProb));
        Assert.That(diag.BrierScore, Is.EqualTo(expectedBrier).Within(1e-12));
        Assert.That(diag.MeanNegativeLogLikelihood, Is.EqualTo(expectedNll).Within(1e-12));
        Assert.That(diag.Bins.Count, Is.EqualTo(10));

        double expectedEce = 0.0;
        for (int b = 0; b < 10; b++)
        {
            double start = b / 10.0;
            double end = (b + 1) / 10.0;
            var inBin = rows.Where(r => b == 9 ? (r.Confidence >= start && r.Confidence <= end) : (r.Confidence >= start && r.Confidence < end)).ToArray();
            var bin = diag.Bins[b];
            Assert.That(bin.RangeStart, Is.EqualTo(start).Within(1e-12));
            Assert.That(bin.RangeEnd, Is.EqualTo(end).Within(1e-12));
            Assert.That(bin.Count, Is.EqualTo(inBin.Length));
            if (inBin.Length == 0)
            {
                Assert.That(bin.AverageConfidence, Is.EqualTo(0.0));
                Assert.That(bin.Accuracy, Is.EqualTo(0.0));
            }
            else
            {
                double avgConf = inBin.Average(r => r.Confidence);
                double acc = inBin.Count(r => r.Correct) / (double)inBin.Length;
                Assert.That(bin.AverageConfidence, Is.EqualTo(avgConf).Within(1e-12));
                Assert.That(bin.Accuracy, Is.EqualTo(acc).Within(1e-12));
                expectedEce += Math.Abs(avgConf - acc) * inBin.Length / rows.Length;
            }
        }
        Assert.That(diag.ExpectedCalibrationError, Is.EqualTo(expectedEce).Within(1e-12));
    }

    [Test]
    public void EvaluateCalibration_RespectsCurrentAbstentionThreshold_AndDoesNotMutate()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions, abstentionThreshold: 1.0);
        var examples = BuildLabeledExamples(embedder, head);

        var diag = head.EvaluateCalibration(examples, binCount: 5);

        Assert.That(diag.ExampleCount, Is.EqualTo(examples.Length));
        Assert.That(diag.AnsweredCount, Is.EqualTo(0));
        Assert.That(diag.Coverage, Is.EqualTo(0.0));
        Assert.That(diag.AnsweredAccuracy, Is.EqualTo(0.0));
        Assert.That(diag.ExpectedCalibrationError, Is.EqualTo(0.0));
        Assert.That(diag.BrierScore, Is.EqualTo(0.0));
        Assert.That(diag.MeanNegativeLogLikelihood, Is.EqualTo(0.0));
        Assert.That(head.IsCalibrated, Is.False);
        Assert.That(head.AbstentionThreshold, Is.EqualTo(1.0));
        Assert.That(head.Predict(embedder.Embed("billing refund")).Calibrated, Is.False);
    }

    [Test]
    public void EvaluateCalibration_InvalidInputs_Throw()
    {
        using var embedder = new HashEmbeddingGenerator(dimensions: 32);
        using var head = new VdmLinearChoiceHead(32, ThreeOptions);
        var examples = BuildLabeledExamples(embedder, head);

        Assert.That(() => head.EvaluateCalibration(null!), Throws.ArgumentNullException);
        Assert.That(() => head.EvaluateCalibration([]), Throws.ArgumentException);
        Assert.That(() => head.EvaluateCalibration([examples[0]]), Throws.ArgumentException);
        Assert.That(() => head.EvaluateCalibration(examples, binCount: 0), Throws.InstanceOf<ArgumentOutOfRangeException>());
        Assert.That(
            () => head.EvaluateCalibration([examples[0], new LabeledExample(embedder.Embed("y"), examples[0].Option)]),
            Throws.ArgumentException.With.Message.Contains("distinct target labels"));
        Assert.That(head.IsCalibrated, Is.False);
    }

    static (double Temperature, double NegativeLogLikelihood, double BaselineNegativeLogLikelihood) ScalarGridFit(
        VdmLinearChoiceHead head,
        IReadOnlyList<LabeledExample> examples)
    {
        const double min = -5.0;
        const double max = 5.0;
        const int steps = 200;
        const int refineIterations = 80;
        const double phi = 0.6180339887498949;

        var logits = new float[examples.Count][];
        var labels = new int[examples.Count];
        for (int i = 0; i < examples.Count; i++)
        {
            logits[i] = head.ForwardLogits(examples[i].Embedding);
            labels[i] = Array.IndexOf(head.Options.ToArray(), examples[i].Option);
        }

        double baseline = ScalarNll(logits, labels, 1.0);
        double bestLog = 0.0;
        double bestNll = baseline;
        double step = (max - min) / steps;
        for (int i = 0; i <= steps; i++)
        {
            double logTemperature = min + i * step;
            double nll = ScalarNll(logits, labels, Math.Exp(logTemperature));
            if (nll < bestNll)
            {
                bestNll = nll;
                bestLog = logTemperature;
            }
        }

        double lo = Math.Max(min, bestLog - step);
        double hi = Math.Min(max, bestLog + step);
        double a = lo;
        double b = hi;
        double c = b - phi * (b - a);
        double d = a + phi * (b - a);
        double fc = ScalarNll(logits, labels, Math.Exp(c));
        double fd = ScalarNll(logits, labels, Math.Exp(d));
        for (int iteration = 0; iteration < refineIterations && b - a > 1e-9; iteration++)
        {
            if (fc < fd)
            {
                b = d;
                d = c;
                fd = fc;
                c = b - phi * (b - a);
                fc = ScalarNll(logits, labels, Math.Exp(c));
            }
            else
            {
                a = c;
                c = d;
                fc = fd;
                d = a + phi * (b - a);
                fd = ScalarNll(logits, labels, Math.Exp(d));
            }
        }

        double fittedLog = 0.5 * (a + b);
        double fittedTemperature = Math.Exp(fittedLog);
        double fittedNll = ScalarNll(logits, labels, fittedTemperature);
        if (!(fittedNll <= bestNll))
        {
            fittedTemperature = Math.Exp(bestLog);
            fittedNll = bestNll;
        }

        return (fittedTemperature, fittedNll, baseline);
    }

    static double ScalarNll(float[][] logits, int[] labels, double temperature)
    {
        double total = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            var row = logits[i];
            double max = double.NegativeInfinity;
            for (int k = 0; k < row.Length; k++)
            {
                double scaled = row[k] / temperature;
                if (scaled > max) max = scaled;
            }

            double sumExp = 0.0;
            for (int k = 0; k < row.Length; k++)
                sumExp += Math.Exp(row[k] / temperature - max);

            total += Math.Log(sumExp) + max - row[labels[i]] / temperature;
        }

        return total / logits.Length;
    }

    static void AssertParametersEqual(VdmLinearChoiceHead left, VdmLinearChoiceHead right, int dimensions, int options)
    {
        var leftWeight = new float[dimensions * options];
        var rightWeight = new float[dimensions * options];
        var leftBias = new float[options];
        var rightBias = new float[options];
        left.CopyParametersTo(leftWeight, leftBias);
        right.CopyParametersTo(rightWeight, rightBias);
        Assert.That(rightWeight, Is.EqualTo(leftWeight));
        Assert.That(rightBias, Is.EqualTo(leftBias));
    }

    static LabeledExample[] SyntheticExamples(int dimensions, string[] options, int count, int seed)
    {
        var random = new Random(seed);
        var examples = new LabeledExample[count];
        for (int i = 0; i < count; i++)
        {
            var embedding = new float[dimensions];
            for (int d = 0; d < dimensions; d++)
                embedding[d] = (float)(random.NextDouble() * 2.0 - 1.0);
            examples[i] = new LabeledExample(embedding, options[i % options.Length]);
        }
        return examples;
    }

    static (float[] Weight, float[] Bias, float FinalLoss) TrainFreshReference(
        int dimensions,
        string[] options,
        LabeledExample[] examples,
        int seed,
        float learningRate,
        int epochs)
    {
        using var linear = new Linear<float>(dimensions, options.Length, bias: true, weightInitializer: new KaimingUniformInitializer<float>(seed));
        using var optimizer = new Adam<float>(learningRate);
        optimizer.AddParameterGroup(linear.GetParameters().Values);
        var lossFn = new CrossEntropyLoss<float>(Reduction.Mean);
        float lastLoss = 0f;
        for (int epoch = 0; epoch < epochs; epoch++)
        {
            float epochLoss = 0f;
            foreach (var example in examples)
            {
                int label = Array.IndexOf(options, example.Option);
                var x = ReverseGradTensor<float>.FromMatrix(example.Embedding.ToArray(), 1, dimensions, requiresGrad: false);
                var target = new float[options.Length];
                target[label] = 1f;
                var y = ReverseGradTensor<float>.FromMatrix(target, 1, options.Length, requiresGrad: false);
                using (GradientUtils.Grad())
                {
                    var logits = linear.Forward(x);
                    var loss = lossFn.Forward(logits, y);
                    loss.Backward();
                    optimizer.Step();
                    optimizer.ZeroGrad();
                    epochLoss += loss[0];
                }
            }
            lastLoss = epochLoss / examples.Length;
        }

        linear.Weight!.Tensor.Data.TryGetSpan(out var weightSpan);
        linear.Bias!.Tensor.Data.TryGetSpan(out var biasSpan);
        return (weightSpan.ToArray(), biasSpan.ToArray(), lastLoss);
    }

    static LabeledExample[] BuildLabeledExamples(HashEmbeddingGenerator embedder, VdmLinearChoiceHead head)
    {
        var examples = new List<LabeledExample>();
        for (int i = 0; i < ProbeTexts.Length; i++)
        {
            var emb = embedder.Embed(ProbeTexts[i]);
            var pred = head.Predict(emb).Choice;
            // Mix correct and incorrect labels deterministically while guaranteeing >=2 distinct labels.
            string wrong = ThreeOptions.First(o => !string.Equals(o, pred, StringComparison.Ordinal));
            string label = i % 2 == 0 ? pred : wrong;
            examples.Add(new LabeledExample(emb, label));
        }

        if (examples.Select(e => e.Option).Distinct(StringComparer.Ordinal).Count() < 2 && examples.Count > 1)
        {
            var alt = ThreeOptions.First(o => !string.Equals(o, examples[0].Option, StringComparison.Ordinal));
            examples[1] = new LabeledExample(examples[1].Embedding, alt);
        }

        return examples.ToArray();
    }

    static ReadOnlyMemory<float> FindEmbeddingWithVaryingLogits(VdmLinearChoiceHead head, HashEmbeddingGenerator embedder)
    {
        foreach (var text in ProbeTexts)
        {
            var embedding = embedder.Embed(text);
            var logits = head.ForwardLogits(embedding);
            if (logits.Max() - logits.Min() > 1e-3)
                return embedding;
        }
        Assert.Fail("expected an embedding with non-identical logits");
        return default;
    }

    static double[] Softmax(float[] logits, double temperature)
    {
        double max = double.NegativeInfinity;
        for (int i = 0; i < logits.Length; i++)
        {
            double scaled = logits[i] / temperature;
            if (scaled > max) max = scaled;
        }

        var probs = new double[logits.Length];
        double sum = 0.0;
        for (int i = 0; i < logits.Length; i++)
        {
            probs[i] = Math.Exp(logits[i] / temperature - max);
            sum += probs[i];
        }
        for (int i = 0; i < probs.Length; i++)
            probs[i] /= sum;
        return probs;
    }

    static int ArgMax(double[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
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






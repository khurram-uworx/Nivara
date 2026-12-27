using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public sealed class SilkVdmLinearChoiceHeadTests
{
    static readonly string[] Options = ["account", "billing", "shipping"];

    [Test]
    public void Constructor_NullRuntime_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>(() => new SilkVdmLinearChoiceHead(null!, 4, Options, weightSeed: 1));
    }

    [Test]
    public void Constructor_TooFewOptions_ThrowsArgumentException()
    {
        using var runtime = CreateRuntimeOrIgnore();
        Assert.Throws<ArgumentException>(() => new SilkVdmLinearChoiceHead(runtime, 4, ["only"], weightSeed: 1));
    }

    [Test]
    [Category("Gpu")]
    public void ForwardLogits_IdenticalWeights_MatchCpuWithinBoundAndArgMax()
    {
        using var runtime = CreateRuntimeOrIgnore();
        using var cpu = new VdmLinearChoiceHead(8, Options, weightSeed: 3, learningRate: 0.05f);
        using var silk = new SilkVdmLinearChoiceHead(runtime, 8, Options, weightSeed: 3, learningRate: 0.05f);
        var weight = new float[8 * Options.Length];
        var bias = new float[Options.Length];
        cpu.CopyParametersTo(weight, bias);
        var silkWeight = new float[weight.Length];
        var silkBias = new float[bias.Length];
        silk.CopyParametersTo(silkWeight, silkBias);
        Assert.That(silkWeight, Is.EqualTo(weight));
        Assert.That(silkBias, Is.EqualTo(bias));

        var embedding = Unit(8, 11);
        var cpuLogits = cpu.ForwardLogits(embedding);
        var silkLogits = silk.ForwardLogits(embedding);
        AssertMaxAbs(silkLogits, cpuLogits, 2e-4f);
        Assert.That(ArgMax(silkLogits), Is.EqualTo(ArgMax(cpuLogits)));
    }

    [Test]
    [Category("Gpu")]
    public void Train_OneStep_WeightsMatchCpuWithinBound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        using var cpu = new VdmLinearChoiceHead(6, Options, weightSeed: 5, learningRate: 0.05f);
        using var silk = new SilkVdmLinearChoiceHead(runtime, 6, Options, weightSeed: 5, learningRate: 0.05f);
        var examples = new LabeledExample[]
        {
            new(Unit(6, 1), "account"),
            new(Unit(6, 2), "billing"),
            new(Unit(6, 3), "shipping")
        };

        cpu.Train(examples, epochs: 1);
        silk.Train(examples, epochs: 1);

        var cpuWeight = new float[6 * Options.Length];
        var cpuBias = new float[Options.Length];
        var silkWeight = new float[cpuWeight.Length];
        var silkBias = new float[cpuBias.Length];
        cpu.CopyParametersTo(cpuWeight, cpuBias);
        silk.CopyParametersTo(silkWeight, silkBias);
        AssertMaxAbs(silkWeight, cpuWeight, 5e-4f);
        AssertMaxAbs(silkBias, cpuBias, 5e-4f);
    }

    [Test]
    [Category("Gpu")]
    public void Train_SeparableHashFixture_ServesTheSameChoice()
    {
        using var runtime = CreateRuntimeOrIgnore();
        const int dimensions = 16;
        var examples = new LabeledExample[]
        {
            new(Axis(dimensions, 0), "account"),
            new(Axis(dimensions, 1), "billing"),
            new(Axis(dimensions, 2), "shipping"),
            new(Axis(dimensions, 0, 0.5f), "account"),
            new(Axis(dimensions, 1, 0.5f), "billing"),
            new(Axis(dimensions, 2, 0.5f), "shipping")
        };
        using var cpu = new VdmLinearChoiceHead(dimensions, Options, weightSeed: 1, learningRate: 0.05f);
        using var silk = new SilkVdmLinearChoiceHead(runtime, dimensions, Options, weightSeed: 1, learningRate: 0.05f);
        cpu.Train(examples, epochs: 40);
        silk.Train(examples, epochs: 40);

        var query = Axis(dimensions, 1, 0.8f);
        Assert.That(silk.Predict(query).Choice, Is.EqualTo(cpu.Predict(query).Choice));
    }

    [Test]
    [Category("Gpu")]
    public async Task DecideAsync_OptionsMismatch_ReportsBeforeDeviceWork()
    {
        using var runtime = CreateRuntimeOrIgnore();
        using var silk = new SilkVdmLinearChoiceHead(runtime, 4, Options, weightSeed: 1);
        var context = ChoiceContext(["other", "billing"]);

        var decision = await silk.DecideAsync(context);

        Assert.That(decision, Is.Null);
        Assert.That(context.NotApplicableReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonOptionsMismatch));
    }

    static VdmChoiceContext ChoiceContext(string[] ids)
    {
        var candidates = ids.Select(id => new DecisionCandidate(id, id)).ToArray();
        var options = ids.Select(id => new VdmChoiceOption(id, id)).ToArray();
        return new VdmChoiceContext(
            new float[4],
            "state",
            new ChoiceDecisionQuestion("team", candidates),
            options,
            (_, _) => ValueTask.FromResult<ReadOnlyMemory<float>>(new float[4]),
            nearestK: 1,
            minSupport: 1,
            goal: "maximize");
    }

    static SilkRuntime CreateRuntimeOrIgnore()
    {
        try
        {
            return new SilkRuntime(enableQueueProfiling: false);
        }
        catch (Exception ex)
        {
            Assert.Ignore($"OpenCL/Silk runtime unavailable: {ex.Message}");
            return null!;
        }
    }

    static float[] Unit(int dimensions, int seed)
    {
        var random = new Random(seed);
        var values = new float[dimensions];
        double sum = 0;
        for (int i = 0; i < dimensions; i++)
        {
            values[i] = (float)(random.NextDouble() * 2 - 1);
            sum += values[i] * values[i];
        }
        float inv = (float)(1 / Math.Sqrt(sum));
        for (int i = 0; i < dimensions; i++)
            values[i] *= inv;
        return values;
    }

    static float[] Axis(int dimensions, int index, float scale = 1f)
    {
        var values = new float[dimensions];
        values[index] = scale;
        return values;
    }

    static int ArgMax(float[] values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    static void AssertMaxAbs(float[] actual, float[] expected, float bound)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length));
        float max = 0f;
        for (int i = 0; i < actual.Length; i++)
            max = MathF.Max(max, MathF.Abs(actual[i] - expected[i]));
        Assert.That(max, Is.LessThanOrEqualTo(bound), $"max abs {max} exceeds {bound}");
    }
}

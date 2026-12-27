using Microsoft.Extensions.AI;
using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public sealed class SilkVdmCosineAbstentionChoiceHeadTests
{
    [Test]
    public void Constructor_NullRuntime_ThrowsArgumentNullException()
    {
        Assert.Throws<ArgumentNullException>(() => new SilkVdmCosineAbstentionChoiceHead(null!, 4));
    }

    [Test]
    [Category("Gpu")]
    public void Score_MatchesCpuChoiceAndLogitBound()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var cpu = VdmCosineAbstentionChoiceHead.Heuristic(8);
        var silk = new SilkVdmCosineAbstentionChoiceHead(runtime, 8);
        var state = Unit(8, 1);
        var question = Unit(8, 2);
        var options = new ReadOnlyMemory<float>[] { Unit(8, 3), Unit(8, 4), Unit(8, 5) };
        var labels = new[] { "account", "billing", "shipping" };

        var cpuDecision = cpu.Score(state, question, options, labels);
        var silkDecision = silk.Score(state, question, options, labels);

        Assert.That(silkDecision.Choice, Is.EqualTo(cpuDecision.Choice));
        Assert.That(silkDecision.Abstained, Is.EqualTo(cpuDecision.Abstained));
        foreach (var label in silkDecision.Probabilities.Keys)
            Assert.That(silkDecision.Probabilities[label], Is.EqualTo(cpuDecision.Probabilities[label]).Within(2e-4));
    }

    [Test]
    [Category("Gpu")]
    public void Score_ZeroNorm_ThrowsArgumentException()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var silk = new SilkVdmCosineAbstentionChoiceHead(runtime, 4);
        var zero = new float[4];
        var option = Unit(4, 1);
        var ex = Assert.Throws<ArgumentException>(() => silk.Score(zero, option, [option], ["account"]));
        Assert.That(ex!.Message, Does.Contain("norm"));
    }

    [Test]
    [Category("Gpu")]
    public async Task DecideAsync_BlankQuestion_ReportsMissingQuestion()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var silk = new SilkVdmCosineAbstentionChoiceHead(runtime, 4);
        var context = ChoiceContext(["account", "billing"], instructions: null);

        var decision = await silk.DecideAsync(context);

        Assert.That(decision, Is.Null);
        Assert.That(context.NotApplicableReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonMissingQuestion));
    }

    [Test]
    [Category("Gpu")]
    public async Task DecideAsync_NoneLabel_ReportsNoneLabel()
    {
        using var runtime = CreateRuntimeOrIgnore();
        var silk = new SilkVdmCosineAbstentionChoiceHead(runtime, 4);
        var context = ChoiceContext(["none", "billing"], instructions: "Route the issue");

        var decision = await silk.DecideAsync(context);

        Assert.That(decision, Is.Null);
        Assert.That(context.NotApplicableReason, Is.EqualTo(VdmDecisionMetadata.FallbackReasonNoneLabel));
    }

    static VdmChoiceContext ChoiceContext(string[] ids, string? instructions)
    {
        var candidates = ids.Select(id => new DecisionCandidate(id, id)).ToArray();
        var options = ids.Select(id => new VdmChoiceOption(id, id)).ToArray();
        var question = instructions is null
            ? new ChoiceDecisionQuestion("team", candidates)
            : new ChoiceDecisionQuestion("team", candidates, instructions);
        return new VdmChoiceContext(
            new float[4],
            "state",
            question,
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
}

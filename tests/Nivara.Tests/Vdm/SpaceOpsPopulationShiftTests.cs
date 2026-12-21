using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsPopulationShiftTests
{
    [Test]
    public void PopulationShiftRbfMmd_IdenticalPopulations_ReturnsPValueOne()
    {
        var a = RepeatedVector(2, 1f, 1f);
        var b = RepeatedVector(2, 1f, 1f);

        var result = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 19, seed: 42);

        Assert.That(result.PValue, Is.EqualTo(1d).Within(1e-12));
        Assert.That(result.EffectSize, Is.EqualTo(0d).Within(1e-12));
        Assert.That(result.Shifted, Is.False);
        Assert.That(result.Permutations, Is.EqualTo(19));
        Assert.That(result.Bandwidth, Is.EqualTo(1d));
        Assert.That(result.Alpha, Is.EqualTo(0.05));
        Assert.That(result.Semantics, Does.Contain("p-value is not P(shifted)"));
    }

    [Test]
    public void PopulationShiftRbfMmd_IdenticalPopulations_ReportsNoShiftWithNearZeroEffect()
    {
        var a = RepeatedVector(3, 1f, 1f);
        var b = RepeatedVector(3, 1f, 1f);

        var result = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 19, seed: 42);

        Assert.That(result.Shifted, Is.False);
        Assert.That(result.PValue, Is.GreaterThanOrEqualTo(0.05d));
        Assert.That(result.EffectSize, Is.EqualTo(0d).Within(1e-9));
    }

    [Test]
    public void PopulationShiftRbfMmd_WellSeparatedPopulations_ReturnsSmallPValue()
    {
        var a = RepeatedVector(10, 0f, 0f);
        var b = RepeatedVector(10, 10f, 10f);

        var result = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 99, seed: 42);

        Assert.That(result.PValue, Is.LessThanOrEqualTo(0.05));
        Assert.That(result.Shifted, Is.True);
        Assert.That(result.EffectSize, Is.GreaterThan(0d));
    }

    [Test]
    public void PopulationShiftRbfMmd_TwoPointPopulations_EffectSizeMatchesClosedForm()
    {
        ReadOnlyMemory<float>[] a = [new float[] { 0f }, new float[] { 0f }];
        ReadOnlyMemory<float>[] b = [new float[] { 1f }, new float[] { 1f }];

        var result = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 19, seed: 42);

        double expected = 2d * (1d - Math.Exp(-0.5));
        Assert.That(result.EffectSize, Is.EqualTo(Math.Sqrt(expected)).Within(1e-12));
        Assert.That(result.PValue, Is.GreaterThanOrEqualTo(1d / 20d).And.LessThanOrEqualTo(1d));
    }

    [Test]
    public void PopulationShiftRbfMmd_SameSeed_IsDeterministic()
    {
        ReadOnlyMemory<float>[] a = [new float[] { 0f }, new float[] { 1f }, new float[] { 2f }];
        ReadOnlyMemory<float>[] b = [new float[] { 1f }, new float[] { 2f }, new float[] { 3f }];

        var first = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 19, seed: 7);
        var second = SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 19, seed: 7);

        Assert.That(first.PValue, Is.EqualTo(second.PValue));
        Assert.That(first.EffectSize, Is.EqualTo(second.EffectSize));
        Assert.That(first.Shifted, Is.EqualTo(second.Shifted));
    }

    [Test]
    public void PopulationShiftRbfMmd_RowLimits_Throw()
    {
        var tooManyA = new ReadOnlyMemory<float>[513];
        for (int i = 0; i < tooManyA.Length; i++)
            tooManyA[i] = new float[] { 1f };
        ReadOnlyMemory<float>[] small = [new float[] { 0f }, new float[] { 1f }];

        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(tooManyA, small),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("a"));

        var a = new ReadOnlyMemory<float>[600];
        var b = new ReadOnlyMemory<float>[600];
        for (int i = 0; i < 600; i++)
        {
            a[i] = new float[] { i };
            b[i] = new float[] { i + 1 };
        }

        var limits = new PopulationShiftLimits(MaxRowsPerPopulation: 2000, MaxCombinedRows: 1000);
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, limits: limits),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("b"));
    }

    [Test]
    public void PopulationShiftRbfMmd_KernelExceedsArrayLimit_Throws()
    {
        var a = new ReadOnlyMemory<float>[46341];
        ReadOnlyMemory<float>[] b = [new float[] { 0f }, new float[] { 1f }];
        var limits = new PopulationShiftLimits(int.MaxValue, int.MaxValue);

        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, limits: limits),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("limits"));
    }

    [Test]
    public void PopulationShiftRbfMmd_InvalidInputs_Throw()
    {
        ReadOnlyMemory<float>[] a = [new float[] { 0f, 0f }, new float[] { 1f, 0f }];
        ReadOnlyMemory<float>[] b = [new float[] { 0f, 1f }, new float[] { 1f, 1f }];

        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(null!, b),
            Throws.TypeOf<ArgumentNullException>());
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, null!),
            Throws.TypeOf<ArgumentNullException>());
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd([new float[] { 0f }], b),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("a"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, [new float[] { 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("b"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, permutations: 18),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("permutations"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: 0d),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("bandwidth"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: double.NaN),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("bandwidth"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, bandwidth: double.PositiveInfinity),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("bandwidth"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, alpha: 0d),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("alpha"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, alpha: 1d),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("alpha"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, b, alpha: double.NaN),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("alpha"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd(a, [new float[] { 0f }, new float[] { 1f, 0f }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("b"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd([new float[] { 0f, 0f }, new float[] { float.NaN, 0f }], b),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("a"));
        Assert.That(() => SpaceOps.PopulationShiftRbfMmd([Array.Empty<float>(), Array.Empty<float>()], b),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("a"));
    }

    [Test]
    public void PopulationShiftLimits_Defaults_MatchReferencePosture()
    {
        var limits = new PopulationShiftLimits();

        Assert.That(limits.MaxRowsPerPopulation, Is.EqualTo(512));
        Assert.That(limits.MaxCombinedRows, Is.EqualTo(1024));
    }

    static ReadOnlyMemory<float>[] RepeatedVector(int count, float x, float y)
    {
        var vectors = new ReadOnlyMemory<float>[count];
        for (int i = 0; i < count; i++)
            vectors[i] = new float[] { x, y };
        return vectors;
    }
}

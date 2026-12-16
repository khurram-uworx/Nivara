using Nivara.AI;
using NUnit.Framework;

namespace Nivara.Tests.Vdm;

[TestFixture]
public class SpaceOpsCompareChoiceLogitsTests
{
    [Test]
    public void CompareChoiceLogits_SameOptionsAndLogits_NoChanges()
    {
        string[] options = ["a", "b"];
        double[] logits = [1d, 2d, 0.5d];

        var result = SpaceOps.CompareChoiceLogits(options, logits, options, logits, rowCount: 1);

        Assert.That(result.SameOptionSet, Is.True);
        Assert.That(result.Added, Is.Empty);
        Assert.That(result.Removed, Is.Empty);
        Assert.That(result.ComparedOptions, Is.EqualTo(new[] { "a", "b", "none" }));
        Assert.That(result.Rows.Count, Is.EqualTo(1));

        var row = result.Rows[0];
        Assert.That(row.BaseChoice, Is.EqualTo("b"));
        Assert.That(row.VariantChoice, Is.EqualTo("b"));
        Assert.That(row.ChoiceChanged, Is.False);
        Assert.That(row.AbstentionChanged, Is.False);
        Assert.That(row.BaseTies, Is.EqualTo(new[] { "b" }));
        Assert.That(row.VariantTies, Is.EqualTo(new[] { "b" }));
        Assert.That(row.MaxSharedLogitDelta, Is.EqualTo(0d).Within(1e-12));
        Assert.That(row.SharedScoresUnchanged, Is.True);
    }

    [Test]
    public void CompareChoiceLogits_AddedRemovedOptions_ReportsSetDifferences()
    {
        string[] baseOptions = ["a", "b"];
        string[] variantOptions = ["b", "c"];
        double[] baseLogits = [1d, 2d, 0.5d];
        double[] variantLogits = [1d, 2d, 0.5d];

        var result = SpaceOps.CompareChoiceLogits(
            baseOptions,
            baseLogits,
            variantOptions,
            variantLogits,
            rowCount: 1);

        Assert.That(result.SameOptionSet, Is.False);
        Assert.That(result.Added, Is.EqualTo(new[] { "c" }));
        Assert.That(result.Removed, Is.EqualTo(new[] { "a" }));
        Assert.That(result.ComparedOptions, Is.EqualTo(new[] { "b", "none" }));

        var row = result.Rows[0];
        Assert.That(row.BaseChoice, Is.EqualTo("b"));
        Assert.That(row.VariantChoice, Is.EqualTo("c"));
        Assert.That(row.ChoiceChanged, Is.True);
        Assert.That(row.AbstentionChanged, Is.False);
        Assert.That(row.MaxSharedLogitDelta, Is.EqualTo(1d).Within(1e-12));
        Assert.That(row.SharedScoresUnchanged, Is.False);
    }

    [Test]
    public void CompareChoiceLogits_AbstentionChange_ReportsChange()
    {
        string[] options = ["a", "b"];
        double[] baseLogits = [1d, 0d, 2d];
        double[] variantLogits = [1d, 0d, 0d];

        var result = SpaceOps.CompareChoiceLogits(options, baseLogits, options, variantLogits, rowCount: 1);

        var row = result.Rows[0];
        Assert.That(row.BaseChoice, Is.EqualTo("none"));
        Assert.That(row.VariantChoice, Is.EqualTo("a"));
        Assert.That(row.ChoiceChanged, Is.True);
        Assert.That(row.AbstentionChanged, Is.True);
        Assert.That(row.BaseTies, Is.EqualTo(new[] { "none" }));
        Assert.That(row.VariantTies, Is.EqualTo(new[] { "a" }));
    }

    [Test]
    public void CompareChoiceLogits_TiesUseAtol()
    {
        string[] options = ["a", "b"];
        double[] logits = [1d, 1d + 5e-7, 0d];

        var loose = SpaceOps.CompareChoiceLogits(options, logits, options, logits, rowCount: 1, atol: 1e-6);
        var strict = SpaceOps.CompareChoiceLogits(options, logits, options, logits, rowCount: 1, atol: 1e-9);

        Assert.That(loose.Rows[0].BaseChoice, Is.EqualTo("b"));
        Assert.That(loose.Rows[0].BaseTies, Is.EqualTo(new[] { "a", "b" }));
        Assert.That(strict.Rows[0].BaseTies, Is.EqualTo(new[] { "b" }));
    }

    [Test]
    public void CompareChoiceLogits_ReorderedOptions_SameOptionSet()
    {
        string[] baseOptions = ["a", "b"];
        string[] variantOptions = ["b", "a"];
        double[] baseLogits = [1d, 2d, 0.5d];
        double[] variantLogits = [2d, 1d, 0.5d];

        var result = SpaceOps.CompareChoiceLogits(
            baseOptions,
            baseLogits,
            variantOptions,
            variantLogits,
            rowCount: 1);

        Assert.That(result.SameOptionSet, Is.True);
        Assert.That(result.ComparedOptions, Is.EqualTo(new[] { "a", "b", "none" }));
        Assert.That(result.Rows[0].BaseChoice, Is.EqualTo("b"));
        Assert.That(result.Rows[0].VariantChoice, Is.EqualTo("b"));
        Assert.That(result.Rows[0].ChoiceChanged, Is.False);
        Assert.That(result.Rows[0].MaxSharedLogitDelta, Is.EqualTo(0d).Within(1e-12));
    }

    [Test]
    public void CompareChoiceLogits_SharedScoresWithinAtol_ReportsUnchanged()
    {
        string[] options = ["a", "b"];
        double[] baseLogits = [1d, 2d, 0.5d];
        double[] variantLogits = [1d, 2d, 0.5d + 5e-7];

        var loose = SpaceOps.CompareChoiceLogits(options, baseLogits, options, variantLogits, rowCount: 1, atol: 1e-6);
        var strict = SpaceOps.CompareChoiceLogits(options, baseLogits, options, variantLogits, rowCount: 1, atol: 1e-9);

        Assert.That(loose.Rows[0].MaxSharedLogitDelta, Is.EqualTo(5e-7).Within(1e-12));
        Assert.That(loose.Rows[0].SharedScoresUnchanged, Is.True);
        Assert.That(strict.Rows[0].SharedScoresUnchanged, Is.False);
    }

    [Test]
    public void CompareChoiceLogits_RowOverload_MatchesFlatOverload()
    {
        string[] options = ["a", "b"];
        ReadOnlyMemory<double>[] baseRows =
        [
            new double[] { 1d, 2d, 0.5d },
            new double[] { 0.5d, 1d, 2d }
        ];
        ReadOnlyMemory<double>[] variantRows =
        [
            new double[] { 1d, 2d, 0.5d },
            new double[] { 0.5d, 1d, 2d }
        ];

        var rowResult = SpaceOps.CompareChoiceLogits(options, baseRows, options, variantRows);
        var flatResult = SpaceOps.CompareChoiceLogits(
            options,
            [1d, 2d, 0.5d, 0.5d, 1d, 2d],
            options,
            [1d, 2d, 0.5d, 0.5d, 1d, 2d],
            rowCount: 2);

        Assert.That(rowResult.SameOptionSet, Is.EqualTo(flatResult.SameOptionSet));
        Assert.That(rowResult.ComparedOptions, Is.EqualTo(flatResult.ComparedOptions));
        Assert.That(rowResult.Rows.Count, Is.EqualTo(2));
        Assert.That(rowResult.Rows[0].BaseChoice, Is.EqualTo("b"));
        Assert.That(rowResult.Rows[1].BaseChoice, Is.EqualTo("none"));
        Assert.That(rowResult.Rows[1].MaxSharedLogitDelta, Is.EqualTo(flatResult.Rows[1].MaxSharedLogitDelta).Within(1e-12));
    }

    [Test]
    public void CompareChoiceLogits_WhitespaceOption_IsAllowed()
    {
        string[] options = ["a", " "];
        double[] logits = [1d, 2d, 0.5d];

        var result = SpaceOps.CompareChoiceLogits(options, logits, options, logits, rowCount: 1);

        Assert.That(result.SameOptionSet, Is.True);
        Assert.That(result.ComparedOptions, Is.EqualTo(new[] { "a", " ", "none" }));
    }

    [Test]
    public void CompareChoiceLogits_InvalidInputs_Throw()
    {
        string[] options = ["a", "b"];
        double[] logits = [1d, 2d, 0.5d];

        Assert.That(() => SpaceOps.CompareChoiceLogits(null!, logits, options, logits, 1),
            Throws.TypeOf<ArgumentNullException>());
        Assert.That(() => SpaceOps.CompareChoiceLogits([], logits, options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseOptions"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(["a", "none"], logits, options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseOptions"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(["a", "a"], logits, options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseOptions"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(["a", ""], logits, options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseOptions"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, logits, options, logits, 0),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("rowCount"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, [1d, 2d], options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseLogitsFlat"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, logits, options, [1d, 2d], 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("variantLogitsFlat"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, [1d, double.NaN, 0.5d], options, logits, 1),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseLogitsFlat"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, logits, options, logits, 1, atol: -1d),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("atol"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, logits, options, logits, 1, atol: double.NaN),
            Throws.TypeOf<ArgumentOutOfRangeException>().With.Property("ParamName").EqualTo("atol"));
    }

    [Test]
    public void CompareChoiceLogits_RowOverload_InvalidInputs_Throw()
    {
        string[] options = ["a", "b"];
        ReadOnlyMemory<double>[] rows = [new double[] { 1d, 2d, 0.5d }];

        Assert.That(() => SpaceOps.CompareChoiceLogits(options, null!, options, rows),
            Throws.TypeOf<ArgumentNullException>());
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, rows, options, []),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("variantLogits"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, [new double[] { 1d, 2d }], options, rows),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("baseLogits"));
        Assert.That(() => SpaceOps.CompareChoiceLogits(options, rows, options, [new double[] { 1d, 2d }]),
            Throws.ArgumentException.With.Property("ParamName").EqualTo("variantLogits"));
    }
}

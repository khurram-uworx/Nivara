using Nivara.Expressions;
using Nivara.Helpers;
using NUnit.Framework;

namespace Nivara.Tests.Query;

[TestFixture]
public class FilterRunTests
{
    [Test]
    public void TwoWhere_Collect_SharesOneIndexAndOneFilterPhase()
    {
        using var frame = NivaraFrame.Create(
            ("N", NivaraColumn.Create(new[] { 1, 2, 3, 4, 5 })),
            ("S", NivaraColumn.Create(new[] { "a", "b", "c", "d", "e" })));
        ColumnFilterHelper.ResetReflectionInvokeCount();

        var query = frame.AsQueryFrame()
            .Where(ColumnExpressions.Col("N") >= ColumnExpressions.Lit(2))
            .Where(ColumnExpressions.Col("N") <= ColumnExpressions.Lit(4));
        using var result = query.Collect();

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(result.RowCount, Is.EqualTo(3));
        Assert.That(result.GetColumn<int>("N")[0], Is.EqualTo(2));
        Assert.That(result.GetColumn<int>("N")[1], Is.EqualTo(3));
        Assert.That(result.GetColumn<int>("N")[2], Is.EqualTo(4));
        Assert.That(result.GetColumn<string>("S")[0], Is.EqualTo("b"));
        Assert.That(result.GetColumn<string>("S")[2], Is.EqualTo("d"));

        var line = query.GetExecutionDiagnostics()?.PhaseLine ?? "";
        var filterPhases = line.Split(' ', StringSplitOptions.RemoveEmptyEntries)
            .Count(part => part.StartsWith("Filter=", StringComparison.Ordinal));
        Assert.That(filterPhases, Is.EqualTo(1), line);
    }

    [Test]
    public void TwoWhere_NullInFilterColumn_ExcludesNull()
    {
        using var frame = NivaraFrame.Create(
            ("N", NivaraColumn.CreateFromNullable(new int?[] { 1, null, 3, 4 })));
        ColumnFilterHelper.ResetReflectionInvokeCount();

        using var result = frame.AsQueryFrame()
            .Where(ColumnExpressions.Col("N") >= ColumnExpressions.Lit(2))
            .Where(ColumnExpressions.Col("N") <= ColumnExpressions.Lit(3))
            .Collect();

        Assert.That(ColumnFilterHelper.ReflectionInvokeCount, Is.EqualTo(0));
        Assert.That(result.RowCount, Is.EqualTo(1));
        Assert.That(result.GetColumn<int>("N")[0], Is.EqualTo(3));
    }

    [Test]
    public void TwoWhere_NoMatch_ReturnsEmptyFrame()
    {
        using var frame = NivaraFrame.Create(
            ("N", NivaraColumn.Create(new[] { 1, 2, 3 })));

        using var result = frame.AsQueryFrame()
            .Where(ColumnExpressions.Col("N") > ColumnExpressions.Lit(10))
            .Where(ColumnExpressions.Col("N") < ColumnExpressions.Lit(0))
            .Collect();

        Assert.That(result.RowCount, Is.EqualTo(0));
        Assert.That(result.ColumnNames, Does.Contain("N"));
    }
}

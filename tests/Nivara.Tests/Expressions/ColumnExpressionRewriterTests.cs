using Nivara.Expressions;
using Nivara.Operations;
using NUnit.Framework;

namespace Nivara.Tests.Expressions;

[TestFixture]
public sealed class ColumnExpressionRewriterTests
{
    [Test]
    public void Substitute_ReplacesMatchingColumnReference()
    {
        var expr = ColumnExpressions.Col("a");
        var map = new Dictionary<string, ColumnExpression>(StringComparer.OrdinalIgnoreCase)
        {
            ["a"] = ColumnExpressions.Col("x")
        };

        var rewritten = ColumnExpressionRewriter.Substitute(expr, map);

        var col = rewritten as dynamic;
        Assert.That(((ColumnReference)rewritten).ColumnName, Is.EqualTo("x"));
    }

    [Test]
    public void Substitute_IsCaseInsensitive()
    {
        var expr = ColumnExpressions.Col("Salary");
        var map = new Dictionary<string, ColumnExpression>
        {
            ["salary"] = ColumnExpressions.Col("BaseSalary")
        };

        var rewritten = ColumnExpressionRewriter.Substitute(expr, map);

        Assert.That(((ColumnReference)rewritten).ColumnName, Is.EqualTo("BaseSalary"));
    }

    [Test]
    public void Substitute_InlinesNestedExpression()
    {
        // b + 1, where b = (a * 2)
        var inner = ColumnExpressions.Col("a") * 2;
        var outer = ColumnExpressions.Col("b") + 1;
        var map = new Dictionary<string, ColumnExpression>(StringComparer.OrdinalIgnoreCase)
        {
            ["b"] = inner
        };

        var rewritten = ColumnExpressionRewriter.Substitute(outer, map);

        Assert.That(rewritten.ToString(), Is.EqualTo("((a * 2) + 1)"));
    }

    [Test]
    public void Substitute_LeavesUnmappedReferences()
    {
        var expr = ColumnExpressions.Col("keep");
        var map = new Dictionary<string, ColumnExpression>
        {
            ["other"] = ColumnExpressions.Lit(1)
        };

        var rewritten = ColumnExpressionRewriter.Substitute(expr, map);

        Assert.That(ReferenceEquals(rewritten, expr), Is.True);
    }

    [Test]
    public void RenameReferences_RenamesMatchingColumn()
    {
        var expr = ColumnExpressions.Col("old") > 10;

        var rewritten = ColumnExpressionRewriter.RenameReferences(expr, new Dictionary<string, string>
        {
            ["old"] = "new"
        });

        Assert.That(rewritten.ToString(), Is.EqualTo("(new > 10)"));
    }

    [Test]
    public void Rewrite_HandlesAllNodeTypes()
    {
        var col = ColumnExpressions.Col("a");
        var lit = ColumnExpressions.Lit(5);
        var binary = col + lit;
        var comparison = col > lit;
        var scalar = new ScalarExpression(BinaryOperator.Add, col, 3);
        var notExpr = ColumnExpressions.Not(col > lit);
        var conditional = new ConditionalExpression(ColumnExpressions.Col("flag"), ColumnExpressions.Col("t"), ColumnExpressions.Col("f"));
        var isNull = new IsNullExpression(col);
        var isNotNull = new IsNotNullExpression(col);
        var window = new WindowExpression(WindowFunctionKind.CumulativeSum, ColumnExpressions.Col("v"));

        var map = new Dictionary<string, ColumnExpression>(StringComparer.OrdinalIgnoreCase)
        {
            ["a"] = ColumnExpressions.Col("x"),
            ["flag"] = ColumnExpressions.Col("flag2"),
            ["t"] = ColumnExpressions.Col("t2"),
            ["f"] = ColumnExpressions.Col("f2"),
            ["v"] = ColumnExpressions.Col("v2")
        };

        Assert.That(ColumnExpressionRewriter.Substitute(binary, map).ToString(), Is.EqualTo("(x + 5)"));
        Assert.That(ColumnExpressionRewriter.Substitute(comparison, map).ToString(), Is.EqualTo("(x > 5)"));
        Assert.That(ColumnExpressionRewriter.Substitute(scalar, map).ToString(), Is.EqualTo("(x + 3)"));
        Assert.That(ColumnExpressionRewriter.Substitute(notExpr, map).ToString(), Is.EqualTo("!((x > 5))"));
        Assert.That(ColumnExpressionRewriter.Substitute(conditional, map).ToString(), Is.EqualTo("(flag2 ? t2 : f2)"));
        Assert.That(ColumnExpressionRewriter.Substitute(isNull, map).ToString(), Is.EqualTo("(x is null)"));
        Assert.That(ColumnExpressionRewriter.Substitute(isNotNull, map).ToString(), Is.EqualTo("(x is not null)"));
        Assert.That(ColumnExpressionRewriter.Substitute(window, map).ToString(), Does.Contain("v2"));
    }
}

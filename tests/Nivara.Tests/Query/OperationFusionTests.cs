using Nivara.Expressions;
using Nivara.Optimization;
using Nivara.Operations;
using Nivara.Query;
using NUnit.Framework;

namespace Nivara.Tests.Query;

[TestFixture]
public sealed class OperationFusionTests
{
    static NivaraFrame CreateFrame()
    {
        return NivaraFrame.Create(
            ("Name", NivaraColumn<string>.Create(new[] { "Alice", "Bob", "Charlie", "Dave" })),
            ("Age", NivaraColumn<int>.Create(new[] { 30, 25, 35, 20 })),
            ("Salary", NivaraColumn<int>.Create(new[] { 50000, 40000, 60000, 30000 })),
            ("Dept", NivaraColumn<string>.Create(new[] { "Eng", "Sales", "Eng", "Sales" })));
    }

    static NivaraFrame CreateFrameWithNulls()
    {
        return NivaraFrame.Create(
            ("Name", NivaraColumn<string>.Create(new[] { "Alice", "Bob", "Charlie", "Dave" })),
            ("Age", NivaraColumnFactory.CreateFromNullable(new int?[] { 30, null, 35, 20 })),
            ("Salary", NivaraColumn<int>.Create(new[] { 50000, 40000, 60000, 30000 })));
    }

        static QueryPlan PlanFor(NivaraFrame frame, params IQueryOperation[] operations)
    {
        var cols = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        foreach (var name in frame.ColumnNames)
            cols[name] = frame.GetColumn(name);
        return new QueryPlan(new Nivara.Helpers.MemoryQuerySource(cols, frame.Schema), operations);
    }

    static void AssertFrameEqual(NivaraFrame expected, NivaraFrame actual)
    {
        Assert.That(actual.RowCount, Is.EqualTo(expected.RowCount));
        Assert.That(actual.ColumnNames.ToArray(), Is.EqualTo(expected.ColumnNames.ToArray()));

        foreach (var name in expected.ColumnNames)
        {
            var e = expected.GetColumn(name);
            var a = actual.GetColumn(name);
            Assert.That(a.ElementType, Is.EqualTo(e.ElementType), $"Type mismatch for {name}");
            Assert.That(a.Length, Is.EqualTo(e.Length), $"Length mismatch for {name}");
            for (int i = 0; i < e.Length; i++)
            {
                Assert.That(a.IsNull(i), Is.EqualTo(e.IsNull(i)), $"Null mismatch for {name}[{i}]");
                if (!e.IsNull(i))
                    Assert.That(a.GetValue(i), Is.EqualTo(e.GetValue(i)), $"Value mismatch for {name}[{i}]");
            }
        }
    }

    [Test]
    public void FilterFilter_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Age") > 25),
            new FilterOperation(ColumnExpressions.Col("Salary") > 45000));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1), "Should fuse two filters into one");

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
            Assert.That(fused.RowCount, Is.EqualTo(2));
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void ProjectionProjection_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new ProjectionOperation(new Dictionary<string, string?> { ["Name"] = "Person", ["Age"] = null, ["Salary"] = null }),
            new ProjectionOperation(new Dictionary<string, string?> { ["Person"] = "Name", ["Salary"] = null }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));
        Assert.That(optimized.Operations[0], Is.TypeOf<ProjectionOperation>());

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
            Assert.That(fused.ColumnNames.ToArray(), Is.EqualTo(new[] { "Name", "Salary" }));
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void SelectSelect_InlinesExpressionsAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("Salary") * 2, ColumnExpressions.Col("Name") }, new[] { "DoubleSalary", "Name" }),
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("DoubleSalary") + 1000, ColumnExpressions.Col("Name") }, new[] { "Adjusted", "Name" }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void FilterProjection_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Age") > 25),
            new ProjectionOperation(new Dictionary<string, string?> { ["Name"] = null, ["Salary"] = "Pay" }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
            Assert.That(fused.ColumnNames.ToArray(), Is.EqualTo(new[] { "Name", "Pay" }));
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void ProjectionFilter_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new ProjectionOperation(new Dictionary<string, string?> { ["Name"] = "Person", ["Age"] = "Years", ["Salary"] = null }),
            new FilterOperation(ColumnExpressions.Col("Years") > 25));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void FilterSelect_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Age") > 25),
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("Name"), ColumnExpressions.Col("Salary") * 2 }, new[] { "Name", "DoubleSalary" }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void SelectFilter_FusesAndPreservesSelectThenFilterSemantics()
    {
        var frame = CreateFrame();
        // Select computes DoubleSalary alias, Filter uses that alias (select must run before filter).
        var plan = PlanFor(frame,
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("Name"), ColumnExpressions.Col("Salary") * 2 }, new[] { "Name", "DoubleSalary" }),
            new FilterOperation(ColumnExpressions.Col("DoubleSalary") > 90000));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
            Assert.That(fused.RowCount, Is.EqualTo(2)); // 100000, 120000
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void SelectProjection_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("Name"), ColumnExpressions.Col("Salary") * 2, ColumnExpressions.Col("Age") }, new[] { "Name", "DoubleSalary", "Age" }),
            new ProjectionOperation(new Dictionary<string, string?> { ["DoubleSalary"] = "Pay", ["Name"] = null }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
            Assert.That(fused.ColumnNames.ToArray(), Is.EqualTo(new[] { "Pay", "Name" }));
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void ProjectionSelect_FusesAndPreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new ProjectionOperation(new Dictionary<string, string?> { ["Name"] = "Person", ["Salary"] = "Pay", ["Age"] = null }),
            new SelectOperation(new ColumnExpression[] { ColumnExpressions.Col("Person"), ColumnExpressions.Col("Pay") + 1 }, new[] { "Person", "PayPlus" }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void SortSort_StableMerge_PreservesResults()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new SortOperation(new[] { new SortKey("Name", SortDirection.Ascending) }, stable: true),
            new SortOperation(new[] { new SortKey("Dept", SortDirection.Ascending) }, stable: true));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));
        var merged = (SortOperation)optimized.Operations[0];
        Assert.That(merged.SortKeys.Select(k => k.ColumnName).ToArray(), Is.EqualTo(new[] { "Dept", "Name" }));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void SortSort_UnstableSecond_DoesNotFuse()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new SortOperation(new[] { new SortKey("Name", SortDirection.Ascending) }, stable: true),
            new SortOperation(new[] { new SortKey("Dept", SortDirection.Ascending) }, stable: false));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(2));
    }

    [Test]
    public void FilterChain_FusesToFixedPoint()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Age") > 20),
            new FilterOperation(ColumnExpressions.Col("Age") < 40),
            new FilterOperation(ColumnExpressions.Col("Salary") >= 40000));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        Assert.That(optimized.Operations.Count, Is.EqualTo(1));

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void FilterProjection_WithNulls_PreservesNullMask()
    {
        var frame = CreateFrameWithNulls();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Salary") > 0),
            new ProjectionOperation(new Dictionary<string, string?> { ["Name"] = null, ["Age"] = null }));

        var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
        var optimized = optimizer.Optimize(plan);

        var baseline = new QueryExecutor().Execute(plan);
        var fused = new QueryExecutor().Execute(optimized);
        try
        {
            AssertFrameEqual(baseline, fused);
        }
        finally
        {
            baseline.Dispose();
            fused.Dispose();
        }
    }

    [Test]
    public void Fusion_RecordsOperationDiagnostics()
    {
        var frame = CreateFrame();
        var plan = PlanFor(frame,
            new FilterOperation(ColumnExpressions.Col("Age") > 25),
            new FilterOperation(ColumnExpressions.Col("Salary") > 45000));

        var collector = new Nivara.Diagnostics.OperationDiagnosticsCollector(100, true);
        using (Nivara.Diagnostics.DiagnosticsTracker.BeginScope(collector))
        {
            var optimizer = new QueryOptimizer(new OptimizationEngine(new[] { new OperationFusionRule() }));
            var optimized = optimizer.Optimize(plan);
            Assert.That(optimized.Operations.Count, Is.EqualTo(1));
        }

        Assert.That(collector.GetRecordedOperations().Any(d => d.OperationType == "OperatorFusion"), Is.True);
    }
}

using Nivara.Diagnostics;
using Nivara.Expressions;
using Nivara.Operations;
using Nivara.Query;

namespace Nivara.Optimization;

/// <summary>
/// Optimization rule that fuses adjacent unary operators to reduce intermediate materialization.
/// </summary>
internal sealed class OperationFusionRule : OptimizationRule
{
    const int MaxPasses = 16;

    /// <inheritdoc />
    public override string Name => "Operation Fusion";

    /// <inheritdoc />
    public override string Description => "Fuses adjacent Select/Filter/Projection/Sort operators to reduce intermediate allocations";

    /// <inheritdoc />
    public override int Priority => 80;

    /// <inheritdoc />
    public override bool CanApply(QueryPlan plan)
    {
        if (plan == null || plan.Operations.Count < 2)
            return false;

        for (int i = 0; i < plan.Operations.Count - 1; i++)
        {
            if (CanFuseOperations(plan.Operations[i], plan.Operations[i + 1]))
                return true;
        }

        return false;
    }

    /// <inheritdoc />
    public override QueryPlan Apply(QueryPlan plan)
    {
        ArgumentNullException.ThrowIfNull(plan);

        var operations = plan.Operations.ToList();
        var changed = false;

        for (int pass = 0; pass < MaxPasses; pass++)
        {
            var fused = TryFuseOnce(operations);
            if (!fused)
                break;

            changed = true;
        }

        if (!changed)
            return plan;

        RecordFusionDiagnostics(plan.Operations.Count, operations.Count);
        return new QueryPlan(plan.Source, operations);
    }

    static bool TryFuseOnce(List<IQueryOperation> operations)
    {
        for (int i = 0; i < operations.Count - 1; i++)
        {
            var merged = FuseOperations(operations[i], operations[i + 1]);
            if (merged == null)
                continue;

            operations[i] = merged;
            operations.RemoveAt(i + 1);
            return true;
        }

        return false;
    }

    static void RecordFusionDiagnostics(int originalCount, int optimizedCount)
    {
        var sink = DiagnosticsTracker.CurrentSink;
        if (sink == null || !sink.IsEnabled)
            return;

        var fusedCount = originalCount - optimizedCount;
        if (fusedCount <= 0)
            return;

        sink.RecordOperation(new OperationDiagnostics(
            "OperatorFusion",
            KernelType.Scalar,
            fusedCount,
            typeof(object),
            false,
            0,
            TimeSpan.Zero,
            $"Fused {fusedCount} adjacent operator(s): {originalCount} -> {optimizedCount} operations"));
    }

    static bool CanFuseOperations(IQueryOperation first, IQueryOperation second)
    {
        return (first, second) switch
        {
            (FilterOperation, FilterOperation) => true,
            (ProjectionOperation, ProjectionOperation) => true,
            (SelectOperation, SelectOperation) => true,
            (FilterOperation, ProjectionOperation) => true,
            (ProjectionOperation, FilterOperation) => true,
            (FilterOperation, SelectOperation) => true,
            (SelectOperation, FilterOperation) => true,
            (SelectOperation, ProjectionOperation) => true,
            (ProjectionOperation, SelectOperation) => true,
            (SortOperation firstSort, SortOperation secondSort) => CanFuseSorts(firstSort, secondSort),
            _ => false
        };
    }

    static IQueryOperation? FuseOperations(IQueryOperation first, IQueryOperation second)
    {
        return (first, second) switch
        {
            (FilterOperation f1, FilterOperation f2) => FuseFilters(f1, f2),
            (ProjectionOperation p1, ProjectionOperation p2) => FuseProjections(p1, p2),
            (SelectOperation s1, SelectOperation s2) => FuseSelects(s1, s2),
            (FilterOperation f, ProjectionOperation p) => FuseFilterProjection(f, p),
            (ProjectionOperation p, FilterOperation f) => FuseProjectionFilter(p, f),
            (FilterOperation f, SelectOperation s) => FuseFilterSelect(f, s),
            (SelectOperation s, FilterOperation f) => FuseSelectFilter(s, f),
            (SelectOperation s, ProjectionOperation p) => FuseSelectProjection(s, p),
            (ProjectionOperation p, SelectOperation s) => FuseProjectionSelect(p, s),
            (SortOperation s1, SortOperation s2) => FuseSorts(s1, s2),
            _ => null
        };
    }

    static FilterOperation FuseFilters(FilterOperation first, FilterOperation second)
    {
        var combined = new BinaryExpression(BinaryOperator.And, first.Condition, second.Condition);
        return new FilterOperation(combined);
    }

    static ProjectionOperation? FuseProjections(ProjectionOperation first, ProjectionOperation second)
    {
        var composed = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);

        foreach (var (middleName, finalName) in second.ColumnMappings)
        {
            if (!TryFindOriginalByProducedName(first.ColumnMappings, middleName, out var originalName))
                return null;

            composed[originalName] = finalName ?? middleName;
        }

        return new ProjectionOperation(composed);
    }

    static bool TryFindOriginalByProducedName(IReadOnlyDictionary<string, string?> mappings, string producedName, out string originalName)
    {
        foreach (var (source, renamed) in mappings)
        {
            var output = renamed ?? source;
            if (string.Equals(output, producedName, StringComparison.OrdinalIgnoreCase))
            {
                originalName = source;
                return true;
            }
        }

        originalName = string.Empty;
        return false;
    }

    static SelectOperation FuseSelects(SelectOperation first, SelectOperation second)
    {
        var substitution = new Dictionary<string, ColumnExpression>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < first.Columns.Count; i++)
        {
            var outputName = GetSelectOutputName(first, i);
            substitution[outputName] = first.Columns[i];
        }

        var rewritten = new ColumnExpression[second.Columns.Count];
        for (int i = 0; i < second.Columns.Count; i++)
            rewritten[i] = ColumnExpressionRewriter.Substitute(second.Columns[i], substitution);

        var outputNames = GetSelectOutputNames(second);
        return new SelectOperation(rewritten, outputNames);
    }

    static IQueryOperation? FuseFilterProjection(FilterOperation filter, ProjectionOperation projection)
    {
        return new FusedFilterProjectionOperation(filter.Condition, projection.ColumnMappings);
    }

    static IQueryOperation? FuseProjectionFilter(ProjectionOperation projection, FilterOperation filter)
    {
        var reverseMap = BuildReverseProjectionMap(projection.ColumnMappings);
        if (reverseMap == null)
            return null;

        var rewrittenCondition = ColumnExpressionRewriter.RenameReferences(filter.Condition, reverseMap);
        return new FusedFilterProjectionOperation(rewrittenCondition, projection.ColumnMappings);
    }

    static Dictionary<string, string>? BuildReverseProjectionMap(IReadOnlyDictionary<string, string?> mappings)
    {
        var reverse = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var (source, renamed) in mappings)
        {
            var output = renamed ?? source;
            if (!reverse.TryAdd(output, source))
            {
                // Ambiguous reverse mapping - skip fusion.
                if (!string.Equals(reverse[output], source, StringComparison.OrdinalIgnoreCase))
                    return null;
            }
        }

        return reverse;
    }

    static IQueryOperation FuseFilterSelect(FilterOperation filter, SelectOperation select)
    {
        return new FusedFilterSelectOperation(filter.Condition, select.Columns.ToArray(), GetSelectOutputNames(select));
    }

    static IQueryOperation FuseSelectFilter(SelectOperation select, FilterOperation filter)
    {
        // Preserve select-then-filter semantics (no error-order change).
        return new FusedSelectFilterOperation(select.Columns.ToArray(), GetSelectOutputNames(select), filter.Condition);
    }

    static SelectOperation FuseSelectProjection(SelectOperation select, ProjectionOperation projection)
    {
        var outputExprs = new List<ColumnExpression>();
        var outputNames = new List<string>();

        foreach (var (sourceName, renamed) in projection.ColumnMappings)
        {
            var index = FindSelectOutputIndex(select, sourceName);
            if (index < 0)
                throw new InvalidOperationException($"Projection source '{sourceName}' was not found in select outputs during fusion.");

            outputExprs.Add(select.Columns[index]);
            outputNames.Add(renamed ?? sourceName);
        }

        return new SelectOperation(outputExprs.ToArray(), outputNames.ToArray());
    }

    static SelectOperation? FuseProjectionSelect(ProjectionOperation projection, SelectOperation select)
    {
        var reverseMap = BuildReverseProjectionMap(projection.ColumnMappings);
        if (reverseMap == null)
            return null;

        var rewritten = new ColumnExpression[select.Columns.Count];
        for (int i = 0; i < select.Columns.Count; i++)
            rewritten[i] = ColumnExpressionRewriter.RenameReferences(select.Columns[i], reverseMap);

        return new SelectOperation(rewritten, GetSelectOutputNames(select));
    }

    static bool CanFuseSorts(SortOperation first, SortOperation second)
    {
        // Only merge when the second sort is stable, so first's ordering remains as tiebreaker.
        return second.IsStable;
    }

    static SortOperation? FuseSorts(SortOperation first, SortOperation second)
    {
        if (!second.IsStable)
            return null;

        var merged = new List<SortKey>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var key in second.SortKeys)
        {
            if (seen.Add(key.ColumnName))
                merged.Add(new SortKey(key.ColumnName, key.Direction, key.NullOrdering));
        }

        foreach (var key in first.SortKeys)
        {
            if (seen.Add(key.ColumnName))
                merged.Add(new SortKey(key.ColumnName, key.Direction, key.NullOrdering));
        }

        return new SortOperation(merged, second.IsStable);
    }

    static string GetSelectOutputName(SelectOperation select, int index)
    {
        if (select.OutputNames != null)
            return select.OutputNames[index];

        var expr = select.Columns[index];
        if (expr is ColumnReference colRef)
            return colRef.ColumnName;

        return expr.Name;
    }

    static string[] GetSelectOutputNames(SelectOperation select)
    {
        var names = new string[select.Columns.Count];
        for (int i = 0; i < select.Columns.Count; i++)
            names[i] = GetSelectOutputName(select, i);
        return names;
    }

    static int FindSelectOutputIndex(SelectOperation select, string name)
    {
        for (int i = 0; i < select.Columns.Count; i++)
        {
            if (string.Equals(GetSelectOutputName(select, i), name, StringComparison.OrdinalIgnoreCase))
                return i;
        }

        return -1;
    }
}

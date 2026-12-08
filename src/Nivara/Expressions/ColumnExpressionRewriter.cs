using Nivara.Operations;

namespace Nivara.Expressions;

/// <summary>
/// Rewrites <see cref="ColumnExpression"/> trees for optimizer/operator-fusion use.
/// Fails loudly on unknown node types to avoid silent mis-rewrites.
/// </summary>
internal static class ColumnExpressionRewriter
{
    /// <summary>
    /// Replaces <see cref="ColumnReference"/> nodes whose names are present in <paramref name="map"/>.
    /// Matching is case-insensitive.
    /// </summary>
    public static ColumnExpression Substitute(ColumnExpression expression, IReadOnlyDictionary<string, ColumnExpression> map)
    {
        ArgumentNullException.ThrowIfNull(expression);
        ArgumentNullException.ThrowIfNull(map);

        if (map.Count == 0)
            return expression;

        return Rewrite(expression, colRef =>
        {
            if (map.TryGetValue(colRef.ColumnName, out var replacement))
                return replacement;

            foreach (var kvp in map)
            {
                if (string.Equals(kvp.Key, colRef.ColumnName, StringComparison.OrdinalIgnoreCase))
                    return kvp.Value;
            }

            return colRef;
        }, _ => null);
    }

    /// <summary>
    /// Renames <see cref="ColumnReference"/> nodes using <paramref name="renameMap"/>.
    /// Matching is case-insensitive. Names not present in the map are kept.
    /// </summary>
    public static ColumnExpression RenameReferences(ColumnExpression expression, IReadOnlyDictionary<string, string> renameMap)
    {
        ArgumentNullException.ThrowIfNull(expression);
        ArgumentNullException.ThrowIfNull(renameMap);

        if (renameMap.Count == 0)
            return expression;

        return Rewrite(expression, colRef =>
        {
            if (TryGetRename(renameMap, colRef.ColumnName, out var renamed))
                return new ColumnReference(renamed, colRef.ResultType == typeof(object) ? null : colRef.ResultType);

            return colRef;
        }, _ => null);
    }

    static bool TryGetRename(IReadOnlyDictionary<string, string> map, string name, out string renamed)
    {
        if (map.TryGetValue(name, out renamed!))
            return true;

        foreach (var kvp in map)
        {
            if (string.Equals(kvp.Key, name, StringComparison.OrdinalIgnoreCase))
            {
                renamed = kvp.Value;
                return true;
            }
        }

        renamed = string.Empty;
        return false;
    }

    static ColumnExpression Rewrite(
        ColumnExpression expression,
        Func<ColumnReference, ColumnExpression> columnReferenceRewriter,
        Func<ColumnExpression, ColumnExpression?> custom)
    {
        var customResult = custom(expression);
        if (customResult is not null)
            return customResult;

        switch (expression)
        {
            case ColumnReference colRef:
                return columnReferenceRewriter(colRef);

            case LiteralExpression:
                return expression;

            case BinaryExpression binary:
                {
                    var left = Rewrite(binary.Left, columnReferenceRewriter, custom);
                    var right = Rewrite(binary.Right, columnReferenceRewriter, custom);
                    if (ReferenceEquals(left, binary.Left) && ReferenceEquals(right, binary.Right))
                        return binary;
                    return new BinaryExpression(binary.Operator, left, right);
                }

            case ComparisonExpression comparison:
                {
                    var left = Rewrite(comparison.Left, columnReferenceRewriter, custom);
                    var right = Rewrite(comparison.Right, columnReferenceRewriter, custom);
                    if (ReferenceEquals(left, comparison.Left) && ReferenceEquals(right, comparison.Right))
                        return comparison;
                    return new ComparisonExpression(comparison.Operator, left, right);
                }

            case ScalarExpression scalar:
                {
                    var column = Rewrite(scalar.Column, columnReferenceRewriter, custom);
                    if (ReferenceEquals(column, scalar.Column))
                        return scalar;
                    return new ScalarExpression(scalar.Operator, column, scalar.Scalar);
                }

            case NotExpression notExpr:
                {
                    var operand = Rewrite(notExpr.Operand, columnReferenceRewriter, custom);
                    if (ReferenceEquals(operand, notExpr.Operand))
                        return notExpr;
                    return new NotExpression(operand);
                }

            case ConditionalExpression conditional:
                {
                    var test = Rewrite(conditional.Test, columnReferenceRewriter, custom);
                    var trueValue = Rewrite(conditional.TrueValue, columnReferenceRewriter, custom);
                    var falseValue = Rewrite(conditional.FalseValue, columnReferenceRewriter, custom);
                    if (ReferenceEquals(test, conditional.Test)
                        && ReferenceEquals(trueValue, conditional.TrueValue)
                        && ReferenceEquals(falseValue, conditional.FalseValue))
                    {
                        return conditional;
                    }

                    return new ConditionalExpression(test, trueValue, falseValue);
                }

            case IsNullExpression isNull:
                {
                    var operand = Rewrite(isNull.Operand, columnReferenceRewriter, custom);
                    if (ReferenceEquals(operand, isNull.Operand))
                        return isNull;
                    return new IsNullExpression(operand);
                }

            case IsNotNullExpression isNotNull:
                {
                    var operand = Rewrite(isNotNull.Operand, columnReferenceRewriter, custom);
                    if (ReferenceEquals(operand, isNotNull.Operand))
                        return isNotNull;
                    return new IsNotNullExpression(operand);
                }

            case WindowExpression window:
                return RewriteWindow(window, columnReferenceRewriter, custom);

            default:
                throw new NotSupportedException(
                    $"ColumnExpressionRewriter does not support expression node type '{expression.GetType().Name}'. " +
                    "Add explicit handling to avoid silent mis-rewrite.");
        }
    }

    /// <summary>
    /// Collects all column names referenced by an expression tree.
    /// </summary>
    public static HashSet<string> GetReferencedColumns(ColumnExpression expression)
    {
        ArgumentNullException.ThrowIfNull(expression);
        var columns = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        CollectReferencedColumns(expression, columns);
        return columns;
    }

    static void CollectReferencedColumns(ColumnExpression expression, HashSet<string> columns)
    {
        switch (expression)
        {
            case ColumnReference colRef:
                columns.Add(colRef.ColumnName);
                break;
            case LiteralExpression:
                break;
            case BinaryExpression binary:
                CollectReferencedColumns(binary.Left, columns);
                CollectReferencedColumns(binary.Right, columns);
                break;
            case ComparisonExpression comparison:
                CollectReferencedColumns(comparison.Left, columns);
                CollectReferencedColumns(comparison.Right, columns);
                break;
            case ScalarExpression scalar:
                CollectReferencedColumns(scalar.Column, columns);
                break;
            case NotExpression notExpr:
                CollectReferencedColumns(notExpr.Operand, columns);
                break;
            case ConditionalExpression conditional:
                CollectReferencedColumns(conditional.Test, columns);
                CollectReferencedColumns(conditional.TrueValue, columns);
                CollectReferencedColumns(conditional.FalseValue, columns);
                break;
            case IsNullExpression isNull:
                CollectReferencedColumns(isNull.Operand, columns);
                break;
            case IsNotNullExpression isNotNull:
                CollectReferencedColumns(isNotNull.Operand, columns);
                break;
            case WindowExpression window:
                if (window.Source is not null)
                    CollectReferencedColumns(window.Source, columns);
                foreach (var p in window.PartitionBy)
                    CollectReferencedColumns(p, columns);
                foreach (var o in window.OrderBy)
                    CollectReferencedColumns(o.Key, columns);
                break;
            default:
                throw new NotSupportedException(
                    $"ColumnExpressionRewriter does not support expression node type '{expression.GetType().Name}'. " +
                    "Add explicit handling to avoid silent mis-rewrite.");
        }
    }

    static ColumnExpression RewriteWindow(
        WindowExpression window,
        Func<ColumnReference, ColumnExpression> columnReferenceRewriter,
        Func<ColumnExpression, ColumnExpression?> custom)
    {
        if (WindowFunctionHelpers.IsRankFamily(window.Kind))
        {
            var changed = false;
            var partitionBy = window.PartitionBy;
            if (partitionBy.Count > 0)
            {
                var rewritten = new List<ColumnExpression>(partitionBy.Count);
                foreach (var p in partitionBy)
                {
                    var r = Rewrite(p, columnReferenceRewriter, custom);
                    changed |= !ReferenceEquals(r, p);
                    rewritten.Add(r);
                }

                if (changed)
                    partitionBy = rewritten;
            }

            var orderBy = window.OrderBy;
            if (orderBy.Count > 0)
            {
                var rewrittenOrder = new List<SortExpressionKey>(orderBy.Count);
                var orderChanged = false;
                foreach (var key in orderBy)
                {
                    var r = Rewrite(key.Key, columnReferenceRewriter, custom);
                    if (!ReferenceEquals(r, key.Key))
                    {
                        orderChanged = true;
                        rewrittenOrder.Add(new SortExpressionKey(r, key.Direction, key.NullOrdering));
                    }
                    else
                    {
                        rewrittenOrder.Add(key);
                    }
                }

                if (orderChanged)
                {
                    orderBy = rewrittenOrder;
                    changed = true;
                }
            }

            if (!changed)
                return window;

            return new WindowExpression(window.Kind, partitionBy, orderBy);
        }

        var source = window.Source ?? throw new NotSupportedException(
            $"WindowExpression kind '{window.Kind}' has no source and is not a rank family.");

        var rewrittenSource = Rewrite(source, columnReferenceRewriter, custom);
        if (ReferenceEquals(rewrittenSource, source))
            return window;

        return window.Kind switch
        {
            WindowFunctionKind.RollingSum or WindowFunctionKind.RollingMean
                or WindowFunctionKind.RollingMin or WindowFunctionKind.RollingMax =>
                new WindowExpression(window.Kind, rewrittenSource, window.WindowSize!.Value, window.MinPeriods, window.NullHandler),

            WindowFunctionKind.CumulativeSum or WindowFunctionKind.CumulativeMax
                or WindowFunctionKind.CumulativeMin or WindowFunctionKind.CumulativeProduct
                or WindowFunctionKind.CumulativeCount =>
                new WindowExpression(window.Kind, rewrittenSource, window.NullHandler),

            WindowFunctionKind.Shift or WindowFunctionKind.Lead =>
                new WindowExpression(window.Kind, rewrittenSource, window.Periods!.Value, window.FillValue),

            WindowFunctionKind.Quantile or WindowFunctionKind.Median =>
                new WindowExpression(window.Kind, rewrittenSource, window.Quantile ?? 0.5),

            _ => throw new NotSupportedException(
                $"ColumnExpressionRewriter does not support window kind '{window.Kind}'. " +
                "Add explicit handling to avoid silent mis-rewrite.")
        };
    }
}

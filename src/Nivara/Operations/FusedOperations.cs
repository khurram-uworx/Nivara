using Nivara.Exceptions;
using Nivara.Expressions;
using Nivara.Helpers;
using Nivara.Query;

namespace Nivara.Operations;

/// <summary>
/// Fused filter + projection: evaluates a boolean condition once, materializes only projected columns for matching rows.
/// </summary>
sealed class FusedFilterProjectionOperation : IQueryOperation
{
    readonly ColumnExpression condition;
    readonly Dictionary<string, string?> columnMappings;

    public FusedFilterProjectionOperation(ColumnExpression condition, IReadOnlyDictionary<string, string?> columnMappings)
    {
        this.condition = condition ?? throw new ArgumentNullException(nameof(condition));
        ArgumentNullException.ThrowIfNull(columnMappings);
        this.columnMappings = new Dictionary<string, string?>(columnMappings, StringComparer.OrdinalIgnoreCase);
    }

    public string OperationType => $"{Query.OperationType.Filter}+{Query.OperationType.Projection}";

    public Schema TransformSchema(Schema inputSchema)
    {
        ArgumentNullException.ThrowIfNull(inputSchema);
        condition.Validate(inputSchema);

        var projectedColumns = new List<(string Name, Type Type)>();
        foreach (var (originalName, newName) in columnMappings)
        {
            if (!inputSchema.HasColumn(originalName))
                throw new QuerySchemaValidationException($"Projection column '{originalName}' not found in schema.");

            projectedColumns.Add((newName ?? originalName, inputSchema.GetColumnType(originalName)));
        }

        return new Schema(projectedColumns);
    }

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input)
        => Execute(input, default);

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Count == 0)
            return input;

        ct.ThrowIfCancellationRequested();
        var evaluator = new FusedExpressionEvaluator();
        var mask = evaluator.EvaluateBoolean(condition, input);

        var result = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        foreach (var (originalName, newName) in columnMappings)
        {
            if (!input.TryGetValue(originalName, out var column))
                throw new ColumnNotFoundException(originalName, input.Keys);

            var finalName = newName ?? originalName;
            result[finalName] = ColumnFilterHelper.CreateFilteredColumn(column, GetSelectedIndices(mask, ct));
        }

        return result;
    }

    public ValueTask<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(
        IReadOnlyDictionary<string, IColumn> input,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return new(Execute(input, ct));
    }

    internal static List<int> GetSelectedIndices(NivaraColumn<bool> mask, CancellationToken ct)
    {
        var indices = new List<int>();
        for (int i = 0; i < mask.Length; i++)
        {
            if ((i & 255) == 0)
                ct.ThrowIfCancellationRequested();
            if (mask[i] == true)
                indices.Add(i);
        }

        return indices;
    }
}

/// <summary>
/// Fused filter + select: computes mask once, filters only columns referenced by select expressions, then evaluates select.
/// Preserves filter-then-select semantics.
/// </summary>
sealed class FusedFilterSelectOperation : IQueryOperation
{
    readonly ColumnExpression condition;
    readonly ColumnExpression[] columns;
    readonly string[] outputNames;

    public FusedFilterSelectOperation(ColumnExpression condition, ColumnExpression[] columns, string[] outputNames)
    {
        this.condition = condition ?? throw new ArgumentNullException(nameof(condition));
        this.columns = columns ?? throw new ArgumentNullException(nameof(columns));
        this.outputNames = outputNames ?? throw new ArgumentNullException(nameof(outputNames));
        if (columns.Length == 0)
            throw new ArgumentException("Must specify at least one column expression", nameof(columns));
        if (outputNames.Length != columns.Length)
            throw new ArgumentException("outputNames must match columns length", nameof(outputNames));
    }

    public string OperationType => $"{Query.OperationType.Filter}+{Query.OperationType.Select}";

    public Schema TransformSchema(Schema inputSchema)
    {
        ArgumentNullException.ThrowIfNull(inputSchema);
        condition.Validate(inputSchema);

        foreach (var column in columns)
            column.Validate(inputSchema);

        var selected = new List<(string Name, Type Type)>(columns.Length);
        for (int i = 0; i < columns.Length; i++)
            selected.Add((outputNames[i], GetColumnType(columns[i], inputSchema)));

        return new Schema(selected);
    }

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input)
        => Execute(input, default);

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Count == 0)
            return input;

        ct.ThrowIfCancellationRequested();
        var evaluator = new FusedExpressionEvaluator();
        var mask = evaluator.EvaluateBoolean(condition, input);
        var indices = FusedFilterProjectionOperation.GetSelectedIndices(mask, ct);

        var needed = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var expr in columns)
        {
            foreach (var name in ColumnExpressionRewriter.GetReferencedColumns(expr))
                needed.Add(name);
        }

        // Literal-only select expressions still need row-count context.
        if (needed.Count == 0 && input.Count > 0)
            needed.Add(input.Keys.First());

        var filteredInput = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        foreach (var name in needed)
        {
            if (!input.TryGetValue(name, out var column))
                throw new ColumnNotFoundException(name, input.Keys);

            filteredInput[name] = ColumnFilterHelper.CreateFilteredColumn(column, indices);
        }

        var selected = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < columns.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            selected[outputNames[i]] = evaluator.Evaluate(columns[i], filteredInput);
        }

        return selected;
    }

    public ValueTask<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(
        IReadOnlyDictionary<string, IColumn> input,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return new(Execute(input, ct));
    }

    static Type GetColumnType(ColumnExpression expression, Schema inputSchema)
    {
        if (expression is ColumnReference columnRef)
            return inputSchema.GetColumnType(columnRef.ColumnName);

        return expression.ResultType;
    }
}

/// <summary>
/// Fused select + filter: evaluates select on full input, then applies filter mask on select output.
/// Preserves select-then-filter semantics (no error-order change).
/// </summary>
sealed class FusedSelectFilterOperation : IQueryOperation
{
    readonly ColumnExpression[] columns;
    readonly string[] outputNames;
    readonly ColumnExpression condition;

    public FusedSelectFilterOperation(ColumnExpression[] columns, string[] outputNames, ColumnExpression condition)
    {
        this.columns = columns ?? throw new ArgumentNullException(nameof(columns));
        this.outputNames = outputNames ?? throw new ArgumentNullException(nameof(outputNames));
        this.condition = condition ?? throw new ArgumentNullException(nameof(condition));
        if (columns.Length == 0)
            throw new ArgumentException("Must specify at least one column expression", nameof(columns));
        if (outputNames.Length != columns.Length)
            throw new ArgumentException("outputNames must match columns length", nameof(outputNames));
    }

    public string OperationType => $"{Query.OperationType.Select}+{Query.OperationType.Filter}";

    public Schema TransformSchema(Schema inputSchema)
    {
        ArgumentNullException.ThrowIfNull(inputSchema);

        foreach (var column in columns)
            column.Validate(inputSchema);

        var selected = new List<(string Name, Type Type)>(columns.Length);
        for (int i = 0; i < columns.Length; i++)
            selected.Add((outputNames[i], GetColumnType(columns[i], inputSchema)));

        var selectedSchema = new Schema(selected);
        condition.Validate(selectedSchema);
        return selectedSchema;
    }

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input)
        => Execute(input, default);

    public IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Count == 0)
            return input;

        ct.ThrowIfCancellationRequested();
        var evaluator = new FusedExpressionEvaluator();

        var selected = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < columns.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            selected[outputNames[i]] = evaluator.Evaluate(columns[i], input);
        }

        var mask = evaluator.EvaluateBoolean(condition, selected);
        var indices = FusedFilterProjectionOperation.GetSelectedIndices(mask, ct);

        var filtered = new Dictionary<string, IColumn>(StringComparer.OrdinalIgnoreCase);
        foreach (var kvp in selected)
        {
            ct.ThrowIfCancellationRequested();
            filtered[kvp.Key] = ColumnFilterHelper.CreateFilteredColumn(kvp.Value, indices);
        }

        return filtered;
    }

    public ValueTask<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(
        IReadOnlyDictionary<string, IColumn> input,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return new(Execute(input, ct));
    }

    static Type GetColumnType(ColumnExpression expression, Schema inputSchema)
    {
        if (expression is ColumnReference columnRef)
            return inputSchema.GetColumnType(columnRef.ColumnName);

        return expression.ResultType;
    }
}

using Nivara.Expressions;
using Nivara.Helpers;

namespace Nivara.Operations;

/// <summary>
/// Applies a run of filters as one selection index and one gather.
/// A second <see cref="FilterOperation"/> must not materialize a column of its own.
/// </summary>
static class FilterRun
{
    internal static IReadOnlyDictionary<string, IColumn> Apply(
        IReadOnlyDictionary<string, IColumn> input,
        IReadOnlyList<FilterOperation> filters,
        CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        if (input.Count == 0 || filters.Count == 0)
            return input;

        var rowCount = input.Values.First().Length;
        if (rowCount == 0)
            return input;

        var selected = SelectIndices(input, filters, rowCount, ct);
        var result = new Dictionary<string, IColumn>(input.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var (name, column) in input)
        {
            ct.ThrowIfCancellationRequested();
            result[name] = IndexGather.Gather(column, selected);
        }

        return result;
    }

    internal static int[] SelectIndices(
        IReadOnlyDictionary<string, IColumn> input,
        IReadOnlyList<FilterOperation> filters,
        int rowCount,
        CancellationToken ct)
    {
        var evaluator = new FusedExpressionEvaluator();
        int[]? selected = null;
        foreach (var filter in filters)
        {
            ct.ThrowIfCancellationRequested();
            var mask = evaluator.EvaluateBoolean(filter.Condition, input);
            if (mask.Length != rowCount)
                throw new ArgumentException("Filter mask length does not match the frame");

            selected = selected == null
                ? TrueIndices(mask, ct)
                : Intersect(selected, mask, ct);

            if (selected.Length == 0)
                break;
        }

        return selected ?? [];
    }

    static int[] TrueIndices(NivaraColumn<bool> mask, CancellationToken ct)
    {
        var indices = new List<int>();
        for (int i = 0; i < mask.Length; i++)
        {
            if ((i & 255) == 0)
                ct.ThrowIfCancellationRequested();
            if (mask[i] == true)
                indices.Add(i);
        }

        return indices.ToArray();
    }

    static int[] Intersect(int[] selected, NivaraColumn<bool> mask, CancellationToken ct)
    {
        var next = new List<int>(selected.Length);
        for (int i = 0; i < selected.Length; i++)
        {
            if ((i & 255) == 0)
                ct.ThrowIfCancellationRequested();
            int index = selected[i];
            if (mask[index] == true)
                next.Add(index);
        }

        return next.ToArray();
    }
}

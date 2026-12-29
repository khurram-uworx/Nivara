using Nivara.Diagnostics;
using Nivara.Expressions;
using Nivara.Helpers;
using Nivara.Operations;
using Nivara.Query;

namespace Nivara.Execution;

/// <summary>
/// Reads one chunk, applies every leading filter as one index, and gathers
/// survivors before the chunks are concatenated. A following sort gathers
/// each column once from that index.
/// </summary>
static class RowGroupGather
{
    internal static bool CanApply(QueryPlan plan)
        => plan.Source is ICountedChunkSource
           && plan.Source.CanReadInChunks
           && plan.Operations.Count > 0
           && plan.Operations[0] is FilterOperation;

    internal static (IReadOnlyDictionary<string, IColumn> columns, int consumed) Execute(
        QueryPlan plan,
        ExecutionDiagnostics? diagnostics,
        CancellationToken ct)
    {
        var counted = (ICountedChunkSource)plan.Source;
        return Run(
            plan,
            diagnostics,
            ct,
            index => new ValueTask<IReadOnlyDictionary<string, IColumn>>(plan.Source.ReadChunk(index, 1)),
            counted).AsTask().GetAwaiter().GetResult();
    }

    internal static Task<(IReadOnlyDictionary<string, IColumn> columns, int consumed)> ExecuteAsync(
        QueryPlan plan,
        ExecutionDiagnostics? diagnostics,
        CancellationToken ct)
    {
        var counted = (ICountedChunkSource)plan.Source;
        return Run(
            plan,
            diagnostics,
            ct,
            index => plan.Source.ReadChunkAsync(index, 1, ct),
            counted).AsTask();
    }

    static async ValueTask<(IReadOnlyDictionary<string, IColumn> columns, int consumed)> Run(
        QueryPlan plan,
        ExecutionDiagnostics? diagnostics,
        CancellationToken ct,
        Func<int, ValueTask<IReadOnlyDictionary<string, IColumn>>> read,
        ICountedChunkSource counted)
    {
        var filters = LeadingFilters(plan);
        var sort = FollowingSort(plan, filters.Count);
        int consumed = filters.Count + (sort == null ? 0 : 1);
        PushCombinedPredicate(plan.Source, filters);

        var groups = new List<IReadOnlyDictionary<string, IColumn>>();
        var refs = new List<(int Group, int Local)>();
        IReadOnlyDictionary<string, IColumn>? emptyColumns = null;
        double scanMs = 0;
        double filterMs = 0;
        long rowsRead = 0;

        for (int chunk = 0; chunk < counted.ChunkCount; chunk++)
        {
            ct.ThrowIfCancellationRequested();
            var readWatch = System.Diagnostics.Stopwatch.StartNew();
            var columns = await read(chunk).ConfigureAwait(false);
            readWatch.Stop();
            scanMs += readWatch.Elapsed.TotalMilliseconds;

            if (columns == null || columns.Count == 0 || columns.Values.All(c => c.Length == 0))
                continue;

            int rowCount = columns.Values.First().Length;
            rowsRead += rowCount;

            var filterWatch = System.Diagnostics.Stopwatch.StartNew();
            var selected = FilterRun.SelectIndices(columns, filters, rowCount, ct);
            filterWatch.Stop();
            filterMs += filterWatch.Elapsed.TotalMilliseconds;

            if (selected.Length == 0)
            {
                emptyColumns ??= EmptyLike(columns);
                DisposeColumns(columns);
                continue;
            }

            int group = groups.Count;
            groups.Add(columns);
            for (int i = 0; i < selected.Length; i++)
                refs.Add((group, selected[i]));
        }

        diagnostics?.AddPhase("scan", scanMs);
        diagnostics?.AddPhase(Query.OperationType.Filter, filterMs);
        diagnostics?.AddRowsRead(rowsRead);

        if (refs.Count == 0)
        {
            DisposeGroups(groups);
            return (emptyColumns ?? counted.CreateEmptyColumns(), consumed);
        }

        var refsArray = refs.ToArray();
        IReadOnlyDictionary<string, IColumn> result;
        if (sort == null)
            result = GatherAndAppend(groups, refsArray);
        else
        {
            var sortWatch = System.Diagnostics.Stopwatch.StartNew();
            result = SortAndGather(groups, refsArray, sort, ct);
            sortWatch.Stop();
            diagnostics?.AddPhase(Query.OperationType.Sort, sortWatch.Elapsed.TotalMilliseconds);
        }

        DisposeGroups(groups);
        return (result, consumed);
    }

    static void PushCombinedPredicate(IQuerySource source, List<FilterOperation> filters)
    {
        if (source is not IPredicatePushdownSource push || filters.Count == 0)
            return;

        ColumnExpression combined = filters[0].Condition;
        for (int i = 1; i < filters.Count; i++)
            combined = new BinaryExpression(BinaryOperator.And, combined, filters[i].Condition);

        if (push.CanPushdownFilter(combined, source.Schema))
            push.ApplyFilterPredicate(combined, source.Schema);
    }

    static List<FilterOperation> LeadingFilters(QueryPlan plan)
    {
        var filters = new List<FilterOperation>();
        foreach (var operation in plan.Operations)
        {
            if (operation is not FilterOperation filter)
                break;
            filters.Add(filter);
        }

        return filters;
    }

    static SortOperation? FollowingSort(QueryPlan plan, int filterCount)
        => plan.Operations.Count > filterCount && plan.Operations[filterCount] is SortOperation sort
            ? sort
            : null;

    static IReadOnlyDictionary<string, IColumn> GatherAndAppend(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        (int Group, int Local)[] refs)
    {
        var identity = new int[refs.Length];
        for (int i = 0; i < identity.Length; i++)
            identity[i] = i;

        var names = groups[0].Keys.ToArray();
        var result = new Dictionary<string, IColumn>(names.Length, StringComparer.OrdinalIgnoreCase);
        foreach (var name in names)
            result[name] = GatherColumn(groups, name, refs, identity);
        return result;
    }

    static IReadOnlyDictionary<string, IColumn> SortAndGather(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        (int Group, int Local)[] refs,
        SortOperation sort,
        CancellationToken ct)
    {
        if (sort.SortKeys.Count == 1
            && TryPrimitiveOrder(groups, refs, sort.SortKeys[0], out var primitiveOrder))
            return GatherInOrder(groups, refs, primitiveOrder);

        var identity = new int[refs.Length];
        for (int i = 0; i < identity.Length; i++)
            identity[i] = i;

        var keys = new Dictionary<string, IColumn>(sort.SortKeys.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var key in sort.SortKeys)
            keys[key.ColumnName] = GatherColumn(groups, key.ColumnName, refs, identity);

        var order = sort.ComputeIndices(keys, refs.Length, ct);
        foreach (var key in keys.Values)
            key.Dispose();
        var names = groups[0].Keys.ToArray();
        var result = new Dictionary<string, IColumn>(names.Length, StringComparer.OrdinalIgnoreCase);
        foreach (var name in names)
            result[name] = GatherColumn(groups, name, refs, order);
        return result;
    }

    static bool TryPrimitiveOrder(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        (int Group, int Local)[] refs,
        SortKey key,
        out int[] order)
    {
        order = null!;
        if (groups.Count == 0 || refs.Length == 0 || !groups[0].TryGetValue(key.ColumnName, out var sample))
            return false;

        bool descending = key.Direction == SortDirection.Descending;
        if (sample is NivaraColumn<long> && TryMaterialize<long>(groups, refs, key.ColumnName, out var longs))
        {
            order = PrimitiveKeySort.Sort(longs, descending);
            return true;
        }

        if (sample is NivaraColumn<int> && TryMaterialize<int>(groups, refs, key.ColumnName, out var ints))
        {
            order = PrimitiveKeySort.Sort(ints, descending);
            return true;
        }

        if (sample is NivaraColumn<double> && TryMaterialize<double>(groups, refs, key.ColumnName, out var doubles))
        {
            order = PrimitiveKeySort.Sort(doubles, descending);
            return true;
        }

        if (sample is NivaraColumn<float> && TryMaterialize<float>(groups, refs, key.ColumnName, out var floats))
        {
            order = PrimitiveKeySort.Sort(floats, descending);
            return true;
        }

        return false;
    }

    static bool TryMaterialize<T>(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        (int Group, int Local)[] refs,
        string name,
        out T[] keys)
    {
        keys = new T[refs.Length];
        int groupCount = groups.Count;
        var counts = new int[groupCount];
        for (int i = 0; i < refs.Length; i++)
            counts[refs[i].Group]++;

        var offsets = new int[groupCount];
        int sum = 0;
        for (int g = 0; g < groupCount; g++)
        {
            offsets[g] = sum;
            sum += counts[g];
        }

        var locals = new int[refs.Length];
        var origins = new int[refs.Length];
        var cursor = new int[groupCount];
        for (int i = 0; i < refs.Length; i++)
        {
            int group = refs[i].Group;
            int slot = offsets[group] + cursor[group]++;
            locals[slot] = refs[i].Local;
            origins[slot] = i;
        }

        for (int g = 0; g < groupCount; g++)
        {
            if (counts[g] == 0)
                continue;
            if (groups[g][name] is not NivaraColumn<T> column || !column.TryGetSpan(out var span))
                return false;
            int offset = offsets[g];
            int count = counts[g];
            for (int j = 0; j < count; j++)
                keys[origins[offset + j]] = span[locals[offset + j]];
        }

        return true;
    }

    static IReadOnlyDictionary<string, IColumn> GatherInOrder(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        (int Group, int Local)[] refs,
        int[] order)
    {
        var names = groups[0].Keys.ToArray();
        var result = new Dictionary<string, IColumn>(names.Length, StringComparer.OrdinalIgnoreCase);
        foreach (var name in names)
            result[name] = GatherOrdered(groups, name, refs, order);
        return result;
    }

    static IColumn GatherOrdered(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        string name,
        (int Group, int Local)[] refs,
        int[] order)
    {
        var sample = groups[0][name];
        if (sample is NivaraColumn<long> && OrderedGather<long>.TryGather(groups, name, refs, order) is { } longs)
            return longs;
        if (sample is NivaraColumn<int> && OrderedGather<int>.TryGather(groups, name, refs, order) is { } ints)
            return ints;
        if (sample is NivaraColumn<double> && OrderedGather<double>.TryGather(groups, name, refs, order) is { } doubles)
            return doubles;
        if (sample is NivaraColumn<float> && OrderedGather<float>.TryGather(groups, name, refs, order) is { } floats)
            return floats;
        if (sample is NivaraColumn<string> && OrderedGather<string>.TryGather(groups, name, refs, order) is { } texts)
            return texts;
        if (sample is NivaraColumn<bool> && OrderedGather<bool>.TryGather(groups, name, refs, order) is { } flags)
            return flags;
        return GatherColumn(groups, name, refs, order);
    }

    static class OrderedGather<T>
    {
        public static NivaraColumn<T>? TryGather(
            List<IReadOnlyDictionary<string, IColumn>> groups,
            string name,
            (int Group, int Local)[] refs,
            int[] order)
        {
            int n = order.Length;
            int groupCount = groups.Count;
            var counts = new int[groupCount];
            for (int dest = 0; dest < n; dest++)
                counts[refs[order[dest]].Group]++;

            var offsets = new int[groupCount];
            int sum = 0;
            for (int g = 0; g < groupCount; g++)
            {
                offsets[g] = sum;
                sum += counts[g];
            }

            var locals = new int[n];
            var dests = new int[n];
            var cursor = new int[groupCount];
            for (int dest = 0; dest < n; dest++)
            {
                var source = refs[order[dest]];
                int slot = offsets[source.Group] + cursor[source.Group]++;
                locals[slot] = source.Local;
                dests[slot] = dest;
            }

            var values = new T[n];
            for (int g = 0; g < groupCount; g++)
            {
                if (counts[g] == 0)
                    continue;
                if (groups[g][name] is not NivaraColumn<T> column || !column.TryGetSpan(out var span))
                    return null;
                int offset = offsets[g];
                int count = counts[g];
                for (int j = 0; j < count; j++)
                    values[dests[offset + j]] = span[locals[offset + j]];
            }

            return NivaraColumn<T>.CreateFromOwnedArray(values);
        }
    }

    static IColumn GatherColumn(
        List<IReadOnlyDictionary<string, IColumn>> groups,
        string name,
        (int Group, int Local)[] refs,
        int[] order)
    {
        var columns = new IColumn[groups.Count];
        for (int g = 0; g < groups.Count; g++)
            columns[g] = groups[g][name];
        return ((IIndexGather)columns[0]).GatherAcross(columns, refs, order);
    }

    static IReadOnlyDictionary<string, IColumn> EmptyLike(IReadOnlyDictionary<string, IColumn> prototype)
    {
        var result = new Dictionary<string, IColumn>(prototype.Count, StringComparer.OrdinalIgnoreCase);
        foreach (var (name, column) in prototype)
            result[name] = IndexGather.Gather(column, []);
        return result;
    }

    static void DisposeGroups(List<IReadOnlyDictionary<string, IColumn>> groups)
    {
        foreach (var group in groups)
            DisposeColumns(group);
    }

    static void DisposeColumns(IReadOnlyDictionary<string, IColumn> columns)
    {
        foreach (var column in columns.Values)
            column.Dispose();
    }
}

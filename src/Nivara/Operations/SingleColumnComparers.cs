using System.Collections.Concurrent;
using System.Reflection;

namespace Nivara.Operations;

/// <summary>
/// Multi-column comparer that pre-captures all column references once via
/// <c>Func&lt;int, int, int&gt;</c> delegates, eliminating per-comparison
/// dictionary lookup and per-type dispatch.
/// Stable sort via original-index tiebreaker.
/// </summary>
internal sealed class PreCapturedMultiColumnComparer : IComparer<int>
{
    readonly Func<int, int, int>[] keyComparers;

    public PreCapturedMultiColumnComparer(Func<int, int, int>[] keyComparers)
    {
        this.keyComparers = keyComparers;
    }

    public int Compare(int x, int y)
    {
        for (int i = 0; i < keyComparers.Length; i++)
        {
            int cmp = keyComparers[i](x, y);
            if (cmp != 0)
                return cmp;
        }
        return x.CompareTo(y);
    }
}

/// <summary>
/// Factory methods that create <see cref="Func{Int32, Int32, Int32}"/> delegates
/// for each column type, capturing the column (or backing array) once at creation time.
/// </summary>
internal static class SortKeyComparerFactory
{
    static readonly MethodInfo s_createTyped = typeof(SortKeyComparerFactory).GetMethod(nameof(CreateBoxed), BindingFlags.NonPublic | BindingFlags.Static)!;
    static readonly ConcurrentDictionary<Type, Func<IColumn, SortKey, Func<int, int, int>?>?> keyComparerDispatch = new();

    public static Func<int, int, int>? TryCreateKeyComparer(IColumn column, SortKey sortKey)
    {
        var dispatcher = keyComparerDispatch.GetOrAdd(column.GetType(), static columnType =>
        {
            if (!columnType.IsGenericType || columnType.GetGenericTypeDefinition() != typeof(NivaraColumn<>))
                return null;

            var elementType = columnType.GetGenericArguments()[0];
            if (!typeof(IComparable<>).MakeGenericType(elementType).IsAssignableFrom(elementType))
                return null;

            var method = s_createTyped.MakeGenericMethod(elementType);
            return (Func<IColumn, SortKey, Func<int, int, int>?>)Delegate.CreateDelegate(typeof(Func<IColumn, SortKey, Func<int, int, int>?>), method);
        });

        return dispatcher is not null ? dispatcher(column, sortKey) : null;
    }

    static Func<int, int, int>? CreateBoxed<T>(IColumn column, SortKey key) where T : IComparable<T>
        => Create((NivaraColumn<T>)column, key);

    static Func<int, int, int> Create<T>(NivaraColumn<T> col, SortKey key) where T : IComparable<T>
    {
        bool desc = key.Direction == SortDirection.Descending;
        NullOrdering nullOrd = key.NullOrdering;

        if (col.TryGetSpan(out _))
        {
            var data = col.ToArray();
            return (x, y) =>
            {
                int cmp = ElementOrder.Compare(data[x], data[y]);
                if (cmp != 0) return desc ? -cmp : cmp;
                return 0;
            };
        }
        else
        {
            var c = col;
            return (x, y) =>
            {
                bool xNull = c.IsNull(x);
                bool yNull = c.IsNull(y);
                if (xNull && yNull) return 0;
                if (xNull) return nullOrd == NullOrdering.NullsFirst ? -1 : 1;
                if (yNull) return nullOrd == NullOrdering.NullsFirst ? 1 : -1;
                int cmp = ElementOrder.Compare(c[x], c[y]);
                if (cmp != 0) return desc ? -cmp : cmp;
                return 0;
            };
        }
    }

    public static bool TryCreatePreCapturedComparer(
        IReadOnlyDictionary<string, IColumn> input, IReadOnlyList<SortKey> sortKeys, out IComparer<int> comparer)
    {
        comparer = null!;
        var keyComparers = new Func<int, int, int>[sortKeys.Count];

        for (int i = 0; i < sortKeys.Count; i++)
        {
            if (!input.TryGetValue(sortKeys[i].ColumnName, out var column))
                return false;

            var kc = TryCreateKeyComparer(column, sortKeys[i]);
            if (kc == null)
                return false;

            keyComparers[i] = kc;
        }

        comparer = new PreCapturedMultiColumnComparer(keyComparers);
        return true;
    }
}

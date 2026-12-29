using System.Buffers;

namespace Nivara.Operations;

/// <summary>
/// Sorts row indices by one null-free primitive key using <see cref="Array.Sort{TKey,TValue}(TKey[],TValue[])"/>.
/// <see cref="Array.Sort{T}(T[])"/> is not stable, so equal-key runs are put back into ascending original-index
/// order. That is the tie order <see cref="PreCapturedMultiColumnComparer"/> already returns, in both directions.
/// </summary>
static class PrimitiveKeySort
{
    public static bool TrySort(IColumn column, SortKey key, int rowCount, out int[] indices)
    {
        indices = null!;
        bool descending = key.Direction == SortDirection.Descending;
        if (column is NivaraColumn<int> ints && ints.TryGetSpan(out var intSpan) && intSpan.Length == rowCount)
        {
            indices = Sort(intSpan, descending, static (left, right) => left == right);
            return true;
        }

        if (column is NivaraColumn<long> longs && longs.TryGetSpan(out var longSpan) && longSpan.Length == rowCount)
        {
            indices = Sort(longSpan, descending, static (left, right) => left == right);
            return true;
        }

        if (column is NivaraColumn<double> doubles && doubles.TryGetSpan(out var doubleSpan) && doubleSpan.Length == rowCount)
        {
            indices = Sort(doubleSpan, descending, static (left, right) => left == right || (double.IsNaN(left) && double.IsNaN(right)));
            return true;
        }

        if (column is NivaraColumn<float> floats && floats.TryGetSpan(out var floatSpan) && floatSpan.Length == rowCount)
        {
            indices = Sort(floatSpan, descending, static (left, right) => left == right || (float.IsNaN(left) && float.IsNaN(right)));
            return true;
        }

        return false;
    }

    internal static int[] Sort(ReadOnlySpan<int> keys, bool descending)
        => Sort(keys, descending, static (left, right) => left == right);

    internal static int[] Sort(ReadOnlySpan<long> keys, bool descending)
        => Sort(keys, descending, static (left, right) => left == right);

    internal static int[] Sort(ReadOnlySpan<double> keys, bool descending)
        => Sort(keys, descending, static (left, right) => left == right || (double.IsNaN(left) && double.IsNaN(right)));

    internal static int[] Sort(ReadOnlySpan<float> keys, bool descending)
        => Sort(keys, descending, static (left, right) => left == right || (float.IsNaN(left) && float.IsNaN(right)));

    static int[] Sort<T>(ReadOnlySpan<T> keys, bool descending, Func<T, T, bool> same)
    {
        int n = keys.Length;
        var copy = new T[n];
        keys.CopyTo(copy);
        var indices = new int[n];
        for (int i = 0; i < n; i++)
            indices[i] = i;
        Array.Sort(copy, indices);
        RepairTies(copy, indices, same);
        if (descending)
            ReverseRuns(copy, indices, same);
        return indices;
    }

    static void RepairTies<T>(T[] keys, int[] indices, Func<T, T, bool> same)
    {
        int n = indices.Length;
        int start = 0;
        for (int i = 1; i <= n; i++)
        {
            if (i == n || !same(keys[i], keys[start]))
            {
                if (i - start > 1)
                    Array.Sort(indices, start, i - start);
                start = i;
            }
        }
    }

    static void ReverseRuns<T>(T[] keys, int[] indices, Func<T, T, bool> same)
    {
        int n = indices.Length;
        var keyScratch = ArrayPool<T>.Shared.Rent(n);
        var indexScratch = ArrayPool<int>.Shared.Rent(n);
        try
        {
            int dest = 0;
            int end = n;
            while (end > 0)
            {
                int start = end - 1;
                while (start > 0 && same(keys[start - 1], keys[end - 1]))
                    start--;
                int length = end - start;
                Array.Copy(keys, start, keyScratch, dest, length);
                Array.Copy(indices, start, indexScratch, dest, length);
                dest += length;
                end = start;
            }

            keyScratch.AsSpan(0, n).CopyTo(keys);
            indexScratch.AsSpan(0, n).CopyTo(indices);
        }
        finally
        {
            ArrayPool<T>.Shared.Return(keyScratch);
            ArrayPool<int>.Shared.Return(indexScratch);
        }
    }
}

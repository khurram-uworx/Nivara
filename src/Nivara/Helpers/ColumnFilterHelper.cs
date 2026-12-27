using Nivara.Storage;
using System.Reflection;

namespace Nivara.Helpers;

static class ColumnFilterHelper
{
    internal const int ConcatCoalesceMaxChunkRows = 10_000;

    /// <summary>
    /// Counts calls to <see cref="CreateFilteredColumn"/> and <see cref="ReorderColumn"/>.
    /// The row-group gather path must not increment this.
    /// </summary>
    internal static int ReflectionInvokeCount { get; private set; }

    internal static void ResetReflectionInvokeCount() => ReflectionInvokeCount = 0;

    static readonly MethodInfo s_createFilteredColumnTyped = getMethod(nameof(createFilteredColumnTyped));
    static readonly MethodInfo s_reorderColumnTyped = getMethod(nameof(reorderColumnTyped));
    static readonly MethodInfo s_createEmptyColumnTyped = getMethod(nameof(createEmptyColumnTyped));
    static readonly MethodInfo s_concatenateColumnsTyped = getMethod(nameof(concatenateColumnsTyped));
    static readonly MethodInfo s_concatenatePreservingChunksTyped = getMethod(nameof(concatenatePreservingChunksTyped));
    static readonly MethodInfo s_createNullColumnTyped = getMethod(nameof(createNullColumnTyped));
    static readonly MethodInfo s_scatterPartsTyped = getMethod(nameof(scatterPartsTyped));

    static MethodInfo getMethod(string name)
        => typeof(ColumnFilterHelper).GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static)!;

    /// <summary>
    /// Creates a new column containing only the values at the specified indices,
    /// preserving the source column's element type (including nullable element types such as
    /// <c>NivaraColumn&lt;int?&gt;</c>).
    /// </summary>
    public static IColumn CreateFilteredColumn(IColumn column, List<int> indices)
    {
        ReflectionInvokeCount++;
        var elementType = column.ElementType;
        return (IColumn)s_createFilteredColumnTyped
            .MakeGenericMethod(elementType)
            .Invoke(null, new object[] { column, indices })!;
    }

    /// <summary>
    /// Reorders a column using the specified indices,
    /// preserving the source column's element type (including nullable element types).
    /// </summary>
    public static IColumn ReorderColumn(IColumn column, int[] indices)
    {
        ReflectionInvokeCount++;
        var elementType = column.ElementType;
        return (IColumn)s_reorderColumnTyped
            .MakeGenericMethod(elementType)
            .Invoke(null, new object[] { column, indices })!;
    }

    /// <summary>
    /// Creates an empty column of the specified element type.
    /// </summary>
    public static IColumn CreateEmptyColumn(Type elementType)
    {
        var targetType = elementType;
        return (IColumn)s_createEmptyColumnTyped
            .MakeGenericMethod(targetType)
            .Invoke(null, null)!;
    }

    /// <summary>
    /// Concatenates columns of the same element type,
    /// preserving the source element type (including nullable element types).
    /// </summary>
    public static IColumn ConcatenateColumns(List<IColumn> columns)
    {
        if (columns.Count == 1)
            return columns[0];

        var elementType = columns[0].ElementType;

        foreach (var column in columns)
            if (column.ElementType != elementType)
                throw new ArgumentException(
                    $"Cannot concatenate columns of different types: {column.ElementType.Name} vs {columns[0].ElementType.Name}");

        return (IColumn)s_concatenateColumnsTyped
            .MakeGenericMethod(elementType)
            .Invoke(null, new object[] { columns })!;
    }

    /// <summary>
    /// Concatenates columns while keeping each input storage as a chunk, then applies
    /// <see cref="CoalesceConcatChunks{T}"/>. Flat inputs are chunks too. Unlike
    /// <see cref="ConcatenateColumns"/>, this does not copy every flat column into one array.
    /// </summary>
    /// <exception cref="ArgumentException">Thrown when <paramref name="columns"/> is empty, element types differ, or a column is not a <see cref="NivaraColumn{T}"/>.</exception>
    internal static IColumn ConcatenatePreservingChunks(List<IColumn> columns)
    {
        ArgumentNullException.ThrowIfNull(columns);
        if (columns.Count == 0)
            throw new ArgumentException("Cannot concatenate an empty column list.", nameof(columns));

        if (columns.Count == 1)
            return columns[0];

        var elementType = columns[0].ElementType;
        foreach (var column in columns)
            if (column.ElementType != elementType)
                throw new ArgumentException(
                    $"Cannot concatenate columns of different types: {column.ElementType.Name} vs {elementType.Name}");

        return (IColumn)s_concatenatePreservingChunksTyped
            .MakeGenericMethod(elementType)
            .Invoke(null, new object[] { columns })!;
    }

    /// <summary>
    /// Creates a column filled with null values of the specified element type.
    /// </summary>
    public static IColumn CreateNullColumn(Type elementType, int length)
    {
        var targetType = elementType;
        return (IColumn)s_createNullColumnTyped
            .MakeGenericMethod(targetType)
            .Invoke(null, new object[] { length })!;
    }

    /// <summary>
    /// Scatters concatenated partition results back to the original row order in a single pass.
    /// <paramref name="positions"/> maps each concatenated position to its target row
    /// (<c>result[positions[i]] = value[i]</c>); partition boundaries are derived from the part lengths.
    /// </summary>
    public static IColumn ScatterPartsColumn(IReadOnlyList<IColumn> parts, int[] positions)
    {
        var elementType = parts[0].ElementType;

        foreach (var column in parts)
            if (column.ElementType != elementType)
                throw new ArgumentException(
                    $"Cannot scatter columns of different types: {column.ElementType.Name} vs {parts[0].ElementType.Name}");

        return (IColumn)s_scatterPartsTyped
            .MakeGenericMethod(elementType)
            .Invoke(null, new object[] { parts, positions })!;
    }

    static IColumn createFilteredColumnTyped<T>(IColumn column, List<int> indices)
    {
        if (typeof(T).IsValueType && column is NivaraColumn<T> typed)
        {
            if (Nullable.GetUnderlyingType(typeof(T)) != null)
            {
                // Nullable-element column (T is TValue?): nulls may be stored in-value (no source
                // bitmap), and IsNull detects them for nullable element types. Always consult IsNull
                // (don't gate on HasNulls, which is false for in-value nulls) and build a mask-based
                // result so the round-trip element type is preserved and HasNulls stays meaningful.
                var filteredValues = new T[indices.Count];
                var nullMask = new bool[indices.Count];
                bool anyNull = false;
                for (int i = 0; i < indices.Count; i++)
                {
                    int index = indices[i];
                    if (typed.IsNull(index))
                    {
                        nullMask[i] = true;
                        anyNull = true;
                    }
                    else
                    {
                        filteredValues[i] = typed[index];
                    }
                }
                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(filteredValues, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(filteredValues);
            }

            {
                var filteredValues = new T[indices.Count];
                var nullMask = new bool[indices.Count];
                bool hasNulls = typed.HasNulls;
                bool anyNull = false;

                for (int i = 0; i < indices.Count; i++)
                {
                    int index = indices[i];
                    if (hasNulls && typed.IsNull(index))
                    {
                        nullMask[i] = true;
                        anyNull = true;
                    }
                    else
                    {
                        filteredValues[i] = typed[index];
                    }
                }

                if (!anyNull)
                    return NivaraColumn<T>.CreateFromOwnedArray(filteredValues);
                return NivaraColumn<T>.CreateFromSpans(filteredValues, nullMask);
            }
        }

        if (typeof(T).IsValueType)
        {
            var filteredValues = new T[indices.Count];
            var nullMask = new bool[indices.Count];

            for (int i = 0; i < indices.Count; i++)
            {
                var value = column.GetValue(indices[i]);
                if (value != null)
                {
                    filteredValues[i] = (T)value;
                }
                else
                {
                    nullMask[i] = true;
                }
            }

            return NivaraColumn<T>.CreateFromSpans(filteredValues, nullMask);
        }
        else
        {
            var filteredArray = new T[indices.Count];
            for (int i = 0; i < indices.Count; i++)
            {
                var value = column.GetValue(indices[i]);
                filteredArray[i] = (T)value!;
            }

            return NivaraColumn.Create(filteredArray);
        }
    }

    static IColumn reorderColumnTyped<T>(IColumn column, int[] indices)
    {
        if (typeof(T).IsValueType && column is NivaraColumn<T> typed)
        {
            if (Nullable.GetUnderlyingType(typeof(T)) != null)
            {
                var reorderedValues = new T[indices.Length];
                var nullMask = new bool[indices.Length];
                bool anyNull = false;
                for (int i = 0; i < indices.Length; i++)
                {
                    int index = indices[i];
                    if (typed.IsNull(index))
                    {
                        nullMask[i] = true;
                        anyNull = true;
                    }
                    else
                    {
                        reorderedValues[i] = typed[index];
                    }
                }
                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(reorderedValues, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(reorderedValues);
            }

            {
                var reorderedValues = new T[indices.Length];
                var nullMask = new bool[indices.Length];
                bool hasNulls = typed.HasNulls;
                bool anyNull = false;
                for (int i = 0; i < indices.Length; i++)
                {
                    int index = indices[i];
                    if (hasNulls && typed.IsNull(index))
                    {
                        nullMask[i] = true;
                        anyNull = true;
                    }
                    else
                    {
                        reorderedValues[i] = typed[index];
                    }
                }

                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(reorderedValues, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(reorderedValues);
            }
        }

        if (typeof(T).IsValueType)
        {
            var reorderedValues = new T[indices.Length];
            var nullMask = new bool[indices.Length];

            for (int i = 0; i < indices.Length; i++)
            {
                var value = column.GetValue(indices[i]);
                if (value != null)
                {
                    reorderedValues[i] = (T)value;
                }
                else
                {
                    nullMask[i] = true;
                }
            }

            return NivaraColumn<T>.CreateFromSpans(reorderedValues, nullMask);
        }
        else
        {
            var reorderedArray = new T[indices.Length];
            for (int i = 0; i < indices.Length; i++)
            {
                var value = column.GetValue(indices[i]);
                reorderedArray[i] = (T)value!;
            }

            return NivaraColumn.Create(reorderedArray);
        }
    }

    static IColumn createEmptyColumnTyped<T>()
    {
        if (typeof(T).IsValueType)
            return NivaraColumn.Create(Array.Empty<T>());

        return NivaraColumn.Create(Array.Empty<T>());
    }

    static List<ColumnStorage<T>> CoalesceConcatChunks<T>(List<ColumnStorage<T>> chunks)
    {
        var coalesced = new List<ColumnStorage<T>>();
        int i = 0;
        while (i < chunks.Count)
        {
            int groupStart = i;
            int groupLength = chunks[i].Length;
            i++;

            while (i < chunks.Count && chunks[i].Length > 0
                   && groupLength + chunks[i].Length <= ConcatCoalesceMaxChunkRows)
            {
                groupLength += chunks[i].Length;
                i++;
            }

            if (groupStart == i - 1)
            {
                // Single chunk (or empty) — keep as-is; FromChunkStorages drops empties.
                coalesced.Add(chunks[groupStart]);
                continue;
            }

            // Merge groupStart..i-1 into one ColumnStorage.
            bool hasNulls = false;
            for (int k = groupStart; k < i; k++)
                hasNulls |= chunks[k].HasNulls;

            var values = new T[groupLength];
            bool[]? mask = hasNulls ? new bool[groupLength] : null;
            int offset = 0;
            for (int k = groupStart; k < i; k++)
            {
                var storage = chunks[k];
                storage.Data.Span.CopyTo(values.AsSpan(offset));

                if (mask is not null)
                {
                    var chunkMask = storage.NullMask;
                    if (chunkMask.Length > 0)
                        chunkMask.CopyTo(mask.AsSpan(offset));
                }

                offset += storage.Length;
            }

            var merged = mask is null
                ? new ColumnStorage<T>(values)
                : new ColumnStorage<T>(values, new ReadOnlyMemory<bool>(mask));
            coalesced.Add(merged);
        }

        return coalesced;
    }

    static IColumn concatenateColumnsTyped<T>(List<IColumn> columns)
    {
        if (columns.Count == 1)
            return columns[0];

        if (columns.All(c => c is NivaraColumn<T>))
        {
            var storages = new IColumnStorage<T>[columns.Count];
            bool anyChunked = false;
            for (int i = 0; i < columns.Count; i++)
            {
                var storage = ((NivaraColumn<T>)columns[i]).Storage;
                storages[i] = storage;
                anyChunked |= storage is ChunkedColumn<T>;
            }

            // Preserve chunk boundaries only when the input already carries them, but coalesce
            // adjacent *small* chunks so repeated concat of an accumulator does not grow one
            // chunk per call (see ADR-010). Arrow import/export do not run through this path,
            // so their per-column chunk counts stay untouched.
            if (anyChunked)
            {
                var flattened = new List<ColumnStorage<T>>();
                foreach (var storage in storages)
                {
                    if (storage is ChunkedColumn<T> chunked)
                        flattened.AddRange(chunked.ChunkStorages);
                    else if (storage is ColumnStorage<T> flat)
                        flattened.Add(flat);
                    else
                        throw new ArgumentException(
                            $"Cannot concatenate storage of runtime type {storage.GetType().Name} with chunked storage without copying.");
                }

                var coalesced = CoalesceConcatChunks<T>(flattened);
                return new NivaraColumn<T>(ChunkedColumn<T>.FromChunkStorages(coalesced));
            }
        }

        var totalLength = columns.Sum(c => c.Length);

        if (typeof(T).IsValueType && columns.All(c => c is NivaraColumn<T>))
        {
            if (Nullable.GetUnderlyingType(typeof(T)) != null)
            {
                var concatenatedValues = new T[totalLength];
                var nullMask = new bool[totalLength];
                bool anyNull = false;
                int currentIndex = 0;
                foreach (var column in columns)
                {
                    var typedColumn = (NivaraColumn<T>)column;
                    for (int i = 0; i < column.Length; i++)
                    {
                        if (typedColumn.IsNull(i))
                        {
                            nullMask[currentIndex] = true;
                            anyNull = true;
                        }
                        else
                        {
                            concatenatedValues[currentIndex] = typedColumn[i];
                        }
                        currentIndex++;
                    }
                }
                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(concatenatedValues, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(concatenatedValues);
            }

            {
                var concatenatedValues = new T[totalLength];
                var nullMask = new bool[totalLength];

                int currentIndex = 0;
                foreach (var column in columns)
                {
                    var typedColumn = (NivaraColumn<T>)column;
                    for (int i = 0; i < column.Length; i++)
                    {
                        if (typedColumn.IsNull(i))
                            nullMask[currentIndex] = true;
                        else
                            concatenatedValues[currentIndex] = typedColumn[i];
                        currentIndex++;
                    }
                }

                if (!nullMask.Any())
                    return NivaraColumn<T>.CreateFromOwnedArray(concatenatedValues);
                return NivaraColumn<T>.CreateFromSpans(concatenatedValues, nullMask);
            }
        }

        if (typeof(T).IsValueType)
        {
            var concatenatedValues = new T[totalLength];
            var nullMask = new bool[totalLength];

            int currentIndex = 0;
            foreach (var column in columns)
            {
                for (int i = 0; i < column.Length; i++)
                {
                    var value = column.GetValue(i);
                    if (value != null)
                    {
                        concatenatedValues[currentIndex] = (T)value;
                    }
                    else
                    {
                        nullMask[currentIndex] = true;
                    }
                    currentIndex++;
                }
            }

            return NivaraColumn<T>.CreateFromSpans(concatenatedValues, nullMask);
        }
        else
        {
            var concatenatedArray = new T[totalLength];

            int currentIndex = 0;
            foreach (var column in columns)
            {
                for (int i = 0; i < column.Length; i++)
                {
                    concatenatedArray[currentIndex] = (T)column.GetValue(i)!;
                    currentIndex++;
                }
            }

            return NivaraColumn.Create(concatenatedArray);
        }
    }

    static IColumn concatenatePreservingChunksTyped<T>(List<IColumn> columns)
    {
        var flattened = new List<ColumnStorage<T>>();
        foreach (var column in columns)
        {
            if (column is not NivaraColumn<T> typed)
                throw new ArgumentException(
                    $"Cannot preserve chunks for column of runtime type {column.GetType().Name}; expected {typeof(NivaraColumn<T>).Name}.");

            var storage = typed.Storage;
            if (storage is ChunkedColumn<T> chunked)
                flattened.AddRange(chunked.ChunkStorages);
            else if (storage is ColumnStorage<T> flat)
                flattened.Add(flat);
            else
                throw new ArgumentException(
                    $"Cannot preserve chunks for storage of runtime type {storage.GetType().Name}.");
        }

        var coalesced = CoalesceConcatChunks(flattened);
        var joined = ChunkedColumn<T>.FromChunkStorages(coalesced);
        // A single surviving input storage is shared, not copied. The result column owns its
        // storage, and disposing it must not dispose a caller's column (WriteParquetBatchAsync
        // disposes the assembled frame). ChunkedColumn.Dispose does not dispose its chunks.
        if (joined is ColumnStorage<T> surviving && ReferencesStorage(flattened, surviving))
            joined = CopyStorage(surviving);
        return new NivaraColumn<T>(joined);
    }

    static bool ReferencesStorage<T>(List<ColumnStorage<T>> inputs, ColumnStorage<T> candidate)
    {
        foreach (var input in inputs)
            if (ReferenceEquals(input, candidate))
                return true;
        return false;
    }

    static ColumnStorage<T> CopyStorage<T>(ColumnStorage<T> source)
    {
        var values = new T[source.Length];
        source.Data.Span.CopyTo(values);
        var mask = source.NullMask;
        if (mask.Length == 0)
            return new ColumnStorage<T>(values);

        var maskCopy = new bool[source.Length];
        mask.CopyTo(maskCopy);
        return new ColumnStorage<T>(values, new ReadOnlyMemory<bool>(maskCopy));
    }

    static IColumn createNullColumnTyped<T>(int length)
    {
        if (typeof(T).IsValueType)
        {
            var nullMask = new bool[length];
            Array.Fill(nullMask, true);
            return NivaraColumn<T>.CreateFromSpans(new T[length], nullMask);
        }
        else
        {
            var nullArray = new T[length];
            return NivaraColumn.Create(nullArray);
        }
    }

    static IColumn scatterPartsTyped<T>(IReadOnlyList<IColumn> parts, int[] positions)
    {
        if (typeof(T).IsValueType && parts.All(p => p is NivaraColumn<T>))
        {
            if (Nullable.GetUnderlyingType(typeof(T)) != null)
            {
                var result = new T[positions.Length];
                var nullMask = new bool[positions.Length];
                bool anyNull = false;
                int pos = 0;
                foreach (NivaraColumn<T> part in parts)
                {
                    for (int i = 0; i < part.Length; i++)
                    {
                        int target = positions[pos];
                        if (part.IsNull(i))
                        {
                            nullMask[target] = true;
                            anyNull = true;
                        }
                        else
                        {
                            result[target] = part[i];
                        }
                        pos++;
                    }
                }
                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(result, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(result);
            }

            {
                var result = new T[positions.Length];
                var nullMask = new bool[positions.Length];
                bool anyNull = false;
                int pos = 0;
                foreach (NivaraColumn<T> part in parts)
                {
                    bool hasNulls = part.HasNulls;
                    for (int i = 0; i < part.Length; i++)
                    {
                        int target = positions[pos];
                        if (hasNulls && part.IsNull(i))
                        {
                            nullMask[target] = true;
                            anyNull = true;
                        }
                        else
                        {
                            result[target] = part[i];
                        }
                        pos++;
                    }
                }

                if (anyNull)
                    return NivaraColumn<T>.CreateFromSpans(result, nullMask);
                return NivaraColumn<T>.CreateFromOwnedArray(result);
            }
        }

        if (typeof(T).IsValueType)
        {
            var result = new T[positions.Length];
            var nullMask = new bool[positions.Length];

            int pos = 0;
            foreach (var part in parts)
            {
                for (int i = 0; i < part.Length; i++)
                {
                    var value = part.GetValue(i);
                    if (value != null)
                        result[positions[pos]] = (T)value;
                    else
                        nullMask[positions[pos]] = true;
                    pos++;
                }
            }

            return NivaraColumn<T>.CreateFromSpans(result, nullMask);
        }
        else
        {
            var result = new T[positions.Length];

            int pos = 0;
            foreach (var part in parts)
            {
                for (int i = 0; i < part.Length; i++)
                {
                    result[positions[pos]] = (T)part.GetValue(i)!;
                    pos++;
                }
            }

            return NivaraColumn.Create(result);
        }
    }
}

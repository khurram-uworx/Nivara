using System.Numerics.Tensors;
using Nivara.Storage;

namespace Nivara.IO;

interface ILeasedArrowChunks
{
    int ChunkCount { get; }

    IColumn ChunkColumn(int index);
}

/// <summary>
/// Two or more leased Arrow chunks. Construction does not flatten the values buffers.
/// <see cref="IColumnStorage{T}.Data"/> and <see cref="IColumnStorage{T}.AsSpan"/> materialise a contiguous
/// copy on first request, matching <see cref="ChunkedColumn{T}"/>. That copy is not the storage.
/// </summary>
sealed class LeasedArrowChunkStorage<T> : IColumnStorage<T>, ILeasedArrowChunks
    where T : unmanaged
{
    readonly LeasedArrowColumnStorage<T>[] chunks;
    readonly int[] starts;
    readonly int length;
    readonly object materializeLock = new();
    bool disposed;
    T[]? materializedData;

    LeasedArrowChunkStorage(IReadOnlyList<LeasedArrowColumnStorage<T>> chunks)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        if (chunks.Count < 2)
            throw new ArgumentException("A leased chunk column requires at least two chunks.", nameof(chunks));

        this.chunks = new LeasedArrowColumnStorage<T>[chunks.Count];
        starts = new int[chunks.Count + 1];
        for (int i = 0; i < chunks.Count; i++)
        {
            var storage = chunks[i] ?? throw new ArgumentException("Chunks cannot be null.", nameof(chunks));
            if (storage.Length == 0)
                throw new ArgumentException("Chunks cannot be empty.", nameof(chunks));

            this.chunks[i] = storage;
            starts[i + 1] = starts[i] + storage.Length;
        }

        length = starts[^1];
    }

    /// <summary>
    /// Collapses zero or one leased chunk to the smallest storage. Two or more stay chunked.
    /// </summary>
    internal static IColumnStorage<T> Collapse(IReadOnlyList<LeasedArrowColumnStorage<T>> chunks)
    {
        ArgumentNullException.ThrowIfNull(chunks);
        return chunks.Count switch
        {
            0 => new ColumnStorage<T>(ReadOnlySpan<T>.Empty),
            1 => chunks[0],
            _ => new LeasedArrowChunkStorage<T>(chunks),
        };
    }

    internal LeasedArrowColumnStorage<T> Chunk(int index)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return chunks[index];
    }

    IColumn ILeasedArrowChunks.ChunkColumn(int index) => new NivaraColumn<T>(Chunk(index));

    int ILeasedArrowChunks.ChunkCount => ChunkCount;

    internal int ChunkCount
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return chunks.Length;
        }
    }

    public int Length
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return length;
        }
    }

    public bool IsVectorizable => ColumnStorageFactory.IsVectorizable<T>();

    public bool HasNulls
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return false;
        }
    }

    public ReadOnlySpan<bool> NullMask
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return ReadOnlySpan<bool>.Empty;
        }
    }

    public T this[int index]
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            if ((uint)index >= (uint)length)
                throw new IndexOutOfRangeException($"Index {index} is out of range for chunked storage of length {length}");

            int chunkIndex = FindChunk(index);
            return chunks[chunkIndex][index - starts[chunkIndex]];
        }
    }

    public IColumnStorage<T> Slice(int start, int sliceLength)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (start < 0)
            throw new ArgumentOutOfRangeException(nameof(start), "Start index cannot be negative");
        if (sliceLength < 0)
            throw new ArgumentOutOfRangeException(nameof(sliceLength), "Length cannot be negative");
        if (start + sliceLength > length)
            throw new ArgumentOutOfRangeException(nameof(sliceLength), "Start + length exceeds storage bounds");

        if (sliceLength == 0)
            return new ColumnStorage<T>(ReadOnlySpan<T>.Empty);

        var slice = new List<LeasedArrowColumnStorage<T>>();
        int remaining = sliceLength;
        int position = start;
        int chunkIndex = FindChunk(start);
        while (remaining > 0)
        {
            int withinChunk = position - starts[chunkIndex];
            int take = Math.Min(remaining, chunks[chunkIndex].Length - withinChunk);
            slice.Add((LeasedArrowColumnStorage<T>)chunks[chunkIndex].Slice(withinChunk, take));
            position += take;
            remaining -= take;
            chunkIndex++;
        }

        return Collapse(slice);
    }

    public ReadOnlyMemory<T> Data
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            EnsureMaterialized();
            return materializedData;
        }
    }

    ReadOnlyMemory<bool>? IColumnStorage<T>.NullMaskMemory
    {
        get
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            return null;
        }
    }

    bool IColumnStorage<T>.TryGetHashCodes(out ReadOnlySpan<int> hashes)
    {
        hashes = default;
        return false;
    }

    ReadOnlySpan<T> IColumnStorage<T>.AsSpan()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        EnsureMaterialized();
        return materializedData;
    }

    bool IColumnStorage<T>.TryGetSpan(out ReadOnlySpan<T> span)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        span = default;
        return false;
    }

    bool IColumnStorage<T>.TryGetReadOnlyTensorSpan(out ReadOnlyTensorSpan<T> span)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        span = default;
        return false;
    }

    Span<T> IColumnStorage<T>.AsWritableSpan() =>
        throw new NotSupportedException(
            "Cannot expose a writable span over leased Arrow chunks; writing to a materialised copy would be silent data loss.");

    public void Dispose()
    {
        if (disposed)
            return;

        disposed = true;
        lock (materializeLock)
            Volatile.Write(ref materializedData, null);

        for (int i = 0; i < chunks.Length; i++)
            chunks[i].Dispose();
    }

    void EnsureMaterialized()
    {
        if (Volatile.Read(ref materializedData) is not null)
            return;

        lock (materializeLock)
        {
            if (Volatile.Read(ref materializedData) is not null)
                return;

            var data = new T[length];
            int offset = 0;
            for (int i = 0; i < chunks.Length; i++)
            {
                var span = ((IColumnStorage<T>)chunks[i]).AsSpan();
                span.CopyTo(data.AsSpan(offset));
                offset += span.Length;
            }

            Volatile.Write(ref materializedData, data);
        }
    }

    int FindChunk(int index)
    {
        int lo = 0;
        int hi = chunks.Length - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) >> 1;
            if (starts[mid] <= index)
                lo = mid;
            else
                hi = mid - 1;
        }

        return lo;
    }
}

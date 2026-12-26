using Apache.Arrow;
using Nivara.Storage;
using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;

namespace Nivara.IO;

/// <summary>
/// Null-free view over one retained Arrow values buffer.
/// </summary>
/// <remarks>
/// The nested manager is the single owner of the <see cref="ArrowBuffer"/> lease.
/// A slice is a consumer of that same manager: it does not release the lease, and it
/// becomes unreadable when the owner is disposed. That is stricter than
/// <see cref="ColumnStorage{T}.Slice"/>, whose dispose does not free the shared array.
/// <see cref="MemoryManager{T}.GetSpan"/> is writable because the base class requires it.
/// Callers must not write through it. <see cref="IColumnStorage{T}.AsWritableSpan"/> throws.
/// <see cref="MemoryManager{T}.Pin"/> throws. This path does not pin.
/// There is no cached <c>Tensor&lt;T&gt;</c>: the tensor-api probe constructs tensors from a
/// <c>T[]</c>, and copying into one would break the alias. <c>TryGetReadOnlyTensorSpan</c>
/// returns false.
/// </remarks>
sealed class LeasedArrowColumnStorage<T> : IColumnStorage<T>
    where T : unmanaged
{
    readonly Lease lease;
    readonly int start;
    readonly int length;
    readonly bool ownsLease;
    bool disposed;

    LeasedArrowColumnStorage(Lease lease, int start, int length, bool ownsLease)
    {
        this.lease = lease;
        this.start = start;
        this.length = length;
        this.ownsLease = ownsLease;
    }

    /// <summary>
    /// Retains <paramref name="values"/> and views <paramref name="count"/> elements
    /// starting at <paramref name="elementStart"/>. The caller has already proved the
    /// window is aligned and exactly the slice.
    /// </summary>
    /// <remarks>
    /// A <c>byte[]</c> buffer is leasable because the retained <c>Memory</c> roots the array.
    /// A buffer constructed from <c>IMemoryOwner&lt;byte&gt;</c> is leasable because
    /// <c>ArrowBuffer.Retain</c> refcounts that handle. Apache.Arrow 23 has no public way to
    /// see the handle, so that check reads the private field. A <c>NativeMemoryManager</c>
    /// wrapped only as <c>ReadOnlyMemory&lt;byte&gt;</c> is not leasable: <c>Retain</c> does not
    /// stop the reader from disposing it. Call <see cref="OwnCopy"/> for that shape.
    /// </remarks>
    internal static bool TryRetain(ArrowBuffer values, int elementStart, int count, out LeasedArrowColumnStorage<T>? storage)
    {
        if (!CanLease(values))
        {
            storage = null;
            return false;
        }

        var retained = values.Retain();
        try
        {
            storage = new LeasedArrowColumnStorage<T>(new Lease(retained), elementStart, count, ownsLease: true);
            return true;
        }
        catch
        {
            retained.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Copies <paramref name="bytes"/> into a <c>byte[]</c> this storage owns, then leases that array.
    /// Used when the source buffer cannot be retained. The result is not an alias of the source.
    /// </summary>
    internal static LeasedArrowColumnStorage<T> OwnCopy(ReadOnlySpan<byte> bytes, int count)
    {
        var owned = new byte[bytes.Length];
        bytes.CopyTo(owned);
        if (!TryRetain(new ArrowBuffer(owned), 0, count, out var storage) || storage is null)
            throw new InvalidOperationException("An owned byte[] copy must be leasable.");

        return storage;
    }

    /// <summary>
    /// Retains the values buffer for export. The element offset is the start of this view
    /// inside that buffer.
    /// </summary>
    internal (ArrowBuffer Buffer, int ElementOffset) ExportLease()
    {
        ThrowIfDisposed();
        return (lease.RetainBuffer(), start);
    }

    static bool CanLease(ArrowBuffer buffer)
    {
        if (MemoryMarshal.TryGetArray(buffer.Memory, out var segment) && (segment.Array is not null || buffer.Length == 0))
            return true;

        return HasRetainedHandle(buffer);
    }

    static bool HasRetainedHandle(ArrowBuffer buffer)
    {
        object boxed = buffer;
        return typeof(ArrowBuffer).GetField(
            "_handle",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?.GetValue(boxed) is not null;
    }

    public int Length
    {
        get
        {
            ThrowIfDisposed();
            return length;
        }
    }

    public bool IsVectorizable => ColumnStorageFactory.IsVectorizable<T>();

    public bool HasNulls
    {
        get
        {
            ThrowIfDisposed();
            return false;
        }
    }

    public ReadOnlySpan<bool> NullMask
    {
        get
        {
            ThrowIfDisposed();
            return ReadOnlySpan<bool>.Empty;
        }
    }

    public T this[int index]
    {
        get
        {
            ThrowIfDisposed();
            if ((uint)index >= (uint)length)
                throw new IndexOutOfRangeException($"Index {index} is out of range for storage of length {length}");

            return lease.GetSpan()[start + index];
        }
    }

    public IColumnStorage<T> Slice(int sliceStart, int sliceLength)
    {
        ThrowIfDisposed();
        if (sliceStart < 0)
            throw new ArgumentOutOfRangeException(nameof(sliceStart), "Start index cannot be negative");
        if (sliceLength < 0)
            throw new ArgumentOutOfRangeException(nameof(sliceLength), "Length cannot be negative");
        if (sliceStart + sliceLength > length)
            throw new ArgumentOutOfRangeException(nameof(sliceLength), "Start + length exceeds storage bounds");

        if (sliceLength == 0)
            return new ColumnStorage<T>(ReadOnlySpan<T>.Empty);

        return new LeasedArrowColumnStorage<T>(lease, start + sliceStart, sliceLength, ownsLease: false);
    }

    public ReadOnlyMemory<T> Data
    {
        get
        {
            ThrowIfDisposed();
            return lease.Window(start, length);
        }
    }

    ReadOnlyMemory<bool>? IColumnStorage<T>.NullMaskMemory
    {
        get
        {
            ThrowIfDisposed();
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
        ThrowIfDisposed();
        return lease.GetSpan().Slice(start, length);
    }

    bool IColumnStorage<T>.TryGetSpan(out ReadOnlySpan<T> span)
    {
        ThrowIfDisposed();
        span = lease.GetSpan().Slice(start, length);
        return true;
    }

    bool IColumnStorage<T>.TryGetReadOnlyTensorSpan(out ReadOnlyTensorSpan<T> span)
    {
        ThrowIfDisposed();
        span = default;
        return false;
    }

    Span<T> IColumnStorage<T>.AsWritableSpan() =>
        throw new InvalidOperationException(
            "Cannot expose a writable span over a retained Arrow values buffer. The buffer is read-only.");

    public void Dispose()
    {
        if (disposed)
            return;

        disposed = true;
        if (ownsLease)
            ((IDisposable)lease).Dispose();
    }

    void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(disposed || lease.IsReleased, this);

    /// <summary>
    /// Owns one retained <see cref="ArrowBuffer"/>. <see cref="GetSpan"/> reinterprets its
    /// bytes as <typeparamref name="T"/> and must not be written. <see cref="Pin"/> throws
    /// rather than pinning.
    /// </summary>
    sealed class Lease : MemoryManager<T>
    {
        ArrowBuffer buffer;
        int released;

        internal Lease(ArrowBuffer retained) => buffer = retained;

        internal bool IsReleased => Volatile.Read(ref released) != 0;

        internal ArrowBuffer RetainBuffer()
        {
            ObjectDisposedException.ThrowIf(IsReleased, this);
            return buffer.Retain();
        }

        internal ReadOnlyMemory<T> Window(int elementStart, int count)
        {
            ObjectDisposedException.ThrowIf(IsReleased, this);
            return CreateMemory(elementStart, count);
        }

        public override Span<T> GetSpan()
        {
            ObjectDisposedException.ThrowIf(IsReleased, this);
            // AsMemory stores a read-only buffer in a Memory<T>. Do not write the span.
            var bytes = MemoryMarshal.AsMemory(buffer.Memory).Span;
            return MemoryMarshal.Cast<byte, T>(bytes);
        }

        public override MemoryHandle Pin(int elementIndex = 0) =>
            throw new NotSupportedException("Zero-copy Arrow import does not pin the values buffer.");

        public override void Unpin()
        {
        }

        protected override bool TryGetArray(out ArraySegment<T> segment)
        {
            segment = default;
            return false;
        }

        protected override void Dispose(bool disposing)
        {
            if (Interlocked.Exchange(ref released, 1) != 0)
                return;

            buffer.Dispose();
            buffer = default;
        }
    }
}

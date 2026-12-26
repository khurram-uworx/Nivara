using System.Buffers;
using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using Apache.Arrow;
using Nivara.Storage;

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
    /// Apache.Arrow 23 <c>ArrowBuffer.Retain</c> refcounts only a buffer constructed from
    /// <c>IMemoryOwner&lt;byte&gt;</c>. A <c>ReadOnlyMemory&lt;byte&gt;</c> buffer whose object is a
    /// <c>MemoryManager&lt;byte&gt;</c> — the shape <c>ArrowStreamReader</c> uses for
    /// <c>NativeMemoryManager</c> — is freed when that manager is disposed, and Retain does not
    /// stop that. Those buffers are rejected here rather than aliased into a use-after-free.
    /// A <c>byte[]</c>-backed buffer stays alive because the retained <c>Memory</c> roots the array.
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

    static bool CanLease(ArrowBuffer buffer)
    {
        const System.Reflection.BindingFlags flags =
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        object boxed = buffer;
        if (typeof(ArrowBuffer).GetField("_handle", flags)?.GetValue(boxed) is not null)
            return true;

        var objectField = typeof(ReadOnlyMemory<byte>).GetField("_object", flags);
        if (objectField is null)
            return false;

        var owner = objectField.GetValue(buffer.Memory);
        return owner is null || owner.GetType().IsArray;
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

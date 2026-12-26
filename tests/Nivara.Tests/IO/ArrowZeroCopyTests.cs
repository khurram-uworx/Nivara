using System.Buffers;
using System.Reflection;
using Nivara.Helpers;
using Nivara.Storage;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Apache.Arrow;
using Apache.Arrow.Ipc;
using Apache.Arrow.Types;
using Nivara.Diagnostics;
using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

/// <summary>
/// Evidence for the zero-copy export path added by #835 and extended by #836. Every test here
/// pins a claim about that path: the Arrow data buffer aliases the column's backing array, a
/// slice offset is preserved, the Arrow array outlives the column, an aliased buffer survives
/// IPC serialization when its length is not an 8-byte multiple, and a null-bearing column
/// shares its values buffer while its validity bitmap is rebuilt from the null mask.
/// </summary>
[TestFixture]
public class ArrowZeroCopyTests
{
    static readonly ArrowConversionOptions ZeroCopy = new() { UseZeroCopy = true };

    static Int32Array Int32ArrayOf(Table table) => (Int32Array)table.Column(0).Data.Array(0);

    [Test]
    public void ToArrowTable_ZeroCopyFlatPrimitive_SharesColumnBackingArray()
    {
        var column = NivaraColumn.Create(new[] { 10, 20, 30, 40 });
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        var dataBuffer = Int32ArrayOf(table).Data.Buffers[1];
        Assert.That(dataBuffer.Length, Is.EqualTo(column.Length * sizeof(int)));

        // MemoryMarshal.TryGetArray cannot see through a MemoryManager<byte>, so aliasing is
        // proven by observing a write through the column's writable span.
        column.AsWritableSpan()[2] = 99;

        Assert.That(
            Int32ArrayOf(table).Values.Slice(0, column.Length).ToArray(),
            Is.EqualTo(new[] { 10, 20, 99, 40 }));
    }

    [Test]
    public void ToArrowTable_ZeroCopySlicedColumn_PreservesOffsetAndValues()
    {
        var source = NivaraColumn.Create(new[] { 1, 2, 3, 4, 5 });
        var slice = source.Slice(2, 3);
        var frame = NivaraFrame.Create("values", slice);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        var array = Int32ArrayOf(table);
        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(3));
            Assert.That(array.Offset, Is.EqualTo(0));
            Assert.That(array.Values.Slice(0, 3).ToArray(), Is.EqualTo(new[] { 3, 4, 5 }));
        });

        slice.AsWritableSpan()[0] = 30;
        Assert.That(Int32ArrayOf(table).Values.Slice(0, 3).ToArray(), Is.EqualTo(new[] { 30, 4, 5 }));
    }

    [Test]
    public void ToArrowTable_ZeroCopyColumn_AfterColumnDisposed_ArrowArrayStillReads()
    {
        var column = NivaraColumn.Create(new[] { 7, 8, 9 });
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        column.Dispose();

        Assert.That(Int32ArrayOf(table).Values.Slice(0, 3).ToArray(), Is.EqualTo(new[] { 7, 8, 9 }));
    }

    [Test]
    public void ToArrowTable_ZeroCopyThreeRowIntColumn_IPCRoundTrip()
    {
        var column = NivaraColumn.Create(new[] { -1, 0, 1234567 });
        var frame = NivaraFrame.Create("values", column);
        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        Assert.That(
            Int32ArrayOf(table).Data.Buffers[1].Length,
            Is.EqualTo(12),
            "3 ints is 12 bytes - not an 8-byte multiple, which is the alignment case under test.");

        using var stream = new MemoryStream();
        using (var writer = new ArrowStreamWriter(stream, table.Schema, leaveOpen: true))
        {
            writer.WriteStart();
            writer.WriteRecordBatch(new RecordBatch(
                table.Schema,
                new IArrowArray[] { Int32ArrayOf(table) },
                (int)table.RowCount));
            writer.WriteEnd();
        }

        stream.Position = 0;

        using var reader = new ArrowStreamReader(stream);
        using var readBack = reader.ReadNextRecordBatch();
        Assert.That(readBack, Is.Not.Null);

        var readBackArray = (Int32Array)readBack!.Arrays.First();
        Assert.Multiple(() =>
        {
            Assert.That(readBackArray.Length, Is.EqualTo(3));
            Assert.That(readBackArray.Values.Slice(0, 3).ToArray(), Is.EqualTo(new[] { -1, 0, 1234567 }));
        });
    }

    [Test]
    public void ToArrowArray_ZeroCopySeries_MatchesTablePath()
    {
        using var series = NivaraSeries.Create(new[] { 11, 12, 13 });

        var array = (Int32Array)ArrowInterop.ToArrowArray(series, ZeroCopy);

        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(3));
            Assert.That(array.NullCount, Is.EqualTo(0));
            Assert.That(array.Values.Slice(0, 3).ToArray(), Is.EqualTo(new[] { 11, 12, 13 }));
        });
    }

    [Test]
    public unsafe void ToArrowTable_ZeroCopyDataBuffer_PinAtByteOffset_PointsAtThatElement()
    {
        var column = NivaraColumn.Create(new[] { 10, 20, 30, 40 });
        var frame = NivaraFrame.Create("values", column);
        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        var dataBuffer = Int32ArrayOf(table).Data.Buffers[1];
        using var handle = dataBuffer.Memory.Slice(sizeof(int), sizeof(int)).Pin();

        Assert.That(*(int*)handle.Pointer, Is.EqualTo(20));
    }

    [Test]
    public unsafe void ToArrowTable_ZeroCopySlicedBuffer_PinAtZero_PointsAtSliceStart()
    {
        var source = NivaraColumn.Create(new[] { 1, 2, 3, 4, 5 });
        var slice = source.Slice(2, 3);
        var frame = NivaraFrame.Create("values", slice);
        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);

        var dataBuffer = Int32ArrayOf(table).Data.Buffers[1];
        using var handle = dataBuffer.Memory.Pin();

        Assert.That(*(int*)handle.Pointer, Is.EqualTo(3));
    }

    [Test]
    public void ToArrowTable_ZeroCopyNullBearingColumn_BuildsValidityAndSharesValues()
    {
        var column = NivaraColumn.CreateFromNullable(new int?[] { 1, null, 3, null });
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        var copyPathTable = ArrowInterop.ToArrowTable(frame);

        var array = Int32ArrayOf(table);
        var copyPathArray = (Int32Array)copyPathTable.Column(0).Data.Array(0);

        Assert.Multiple(() =>
        {
            Assert.That(array.NullCount, Is.EqualTo(2));
            Assert.That(array.IsNull(1), Is.True);
            Assert.That(array.IsNull(3), Is.True);
            Assert.That(array.IsNull(0), Is.False);
            Assert.That(array.IsNull(2), Is.False);
            Assert.That(
                array.Data.Buffers[0].Span.ToArray(),
                Is.EqualTo(copyPathArray.Data.Buffers[0].Span.ToArray()),
                "the rebuilt validity bitmap must match the copying path bit for bit");
        });

        column.AsWritableSpan()[2] = 99;
        Assert.That(Int32ArrayOf(table).Values[2], Is.EqualTo(99));
    }

    [Test]
    public void ToArrowTable_ZeroCopyNullBearingColumn_RoundTripsNulls()
    {
        var column = NivaraColumn.CreateFromNullable(new int?[] { 1, null, 3, null });
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        var roundTrip = ArrowInterop.FromArrowTable(table);
        var roundTripColumn = roundTrip.GetColumn<int>("values");

        Assert.Multiple(() =>
        {
            Assert.That(roundTripColumn.Length, Is.EqualTo(4));
            Assert.That(roundTripColumn.IsNull(1), Is.True);
            Assert.That(roundTripColumn.IsNull(3), Is.True);
            Assert.That(roundTripColumn[0], Is.EqualTo(1));
            Assert.That(roundTripColumn[2], Is.EqualTo(3));
        });
    }

    [Test]
    public void ToArrowTable_ZeroCopySlicedNullBearingColumn_PreservesMaskOffset()
    {
        var source = NivaraColumn.CreateFromNullable(new int?[] { null, 2, null, 4, 5 });
        var slice = source.Slice(1, 3);
        var frame = NivaraFrame.Create("values", slice);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        var array = Int32ArrayOf(table);

        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(3));
            Assert.That(array.NullCount, Is.EqualTo(1));
            Assert.That(array.IsNull(1), Is.True);
            Assert.That(array.IsNull(0), Is.False);
            Assert.That(array.IsNull(2), Is.False);
            Assert.That(array.Values[0], Is.EqualTo(2));
            Assert.That(array.Values[2], Is.EqualTo(4));
        });
    }

    [Test]
    public void ToArrowTable_ZeroCopyEmptyColumn_ProducesEmptyArray()
    {
        var column = NivaraColumn.Create(System.Array.Empty<int>());
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        var array = Int32ArrayOf(table);

        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(0));
            Assert.That(array.NullCount, Is.EqualTo(0));
            Assert.That(array.Data.Buffers[1].IsEmpty, Is.True);
        });
    }

    [Test]
    public void ToArrowTable_ZeroCopyAllNullColumn_ReportsEveryRowNull()
    {
        var column = NivaraColumn.CreateFromNullable(new int?[] { null, null, null });
        var frame = NivaraFrame.Create("values", column);

        var table = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        var array = Int32ArrayOf(table);

        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(3));
            Assert.That(array.NullCount, Is.EqualTo(3));
            Assert.That(array.IsNull(0), Is.True);
            Assert.That(array.IsNull(1), Is.True);
            Assert.That(array.IsNull(2), Is.True);
        });
    }

    [Test]
    public void ToArrowTable_ZeroCopyStringColumn_ThrowsUnsupportedTypeNamingColumn()
    {
        var column = NivaraColumn.Create(new[] { "alpha", "beta" });
        var frame = NivaraFrame.Create("labels", column);

        var exception = Assert.Throws<UnsupportedTypeException>(
            () => ArrowInterop.ToArrowTable(frame, ZeroCopy));

        Assert.Multiple(() =>
        {
            Assert.That(exception!.UnsupportedType, Is.EqualTo(typeof(string)));
            Assert.That(exception.Message, Does.Contain("labels"));
            Assert.That(exception.Message, Does.Contain("copying path"));
        });
    }

    [Test]
    public void ToArrowArray_ZeroCopyNullBearingSeries_PreservesNulls()
    {
        var column = NivaraColumn.CreateFromNullable(new int?[] { 1, null });
        using var series = new NivaraSeries<int>(column);

        var array = (Int32Array)ArrowInterop.ToArrowArray(series, ZeroCopy);

        Assert.Multiple(() =>
        {
            Assert.That(array.Length, Is.EqualTo(2));
            Assert.That(array.NullCount, Is.EqualTo(1));
            Assert.That(array.IsNull(1), Is.True);
            Assert.That(array.Values[0], Is.EqualTo(1));
        });
    }

    [Test]
    public void FromArrowTable_ZeroCopyIntFloatHalf_AliasesValuesBuffer()
    {
        AssertAliased(new[] { 10, 20, 30 }, Int32Type.Default, bytes => bytes[0] = 99);
        AssertAliased(new[] { 1.5f, -2.5f }, FloatType.Default, bytes =>
            MemoryMarshal.AsBytes(new[] { 9.25f }.AsSpan()).CopyTo(bytes));
        AssertAliased(new Half[] { (Half)1.5f, (Half)(-2.25f) }, new HalfFloatType(), bytes =>
            MemoryMarshal.AsBytes(new[] { (Half)4f }.AsSpan()).CopyTo(bytes));
    }

    [Test]
    public void FromArrowTable_ZeroCopyFalse_DoesNotAliasValuesBuffer()
    {
        var bytes = IntBytes(1, 2, 3);
        var column = Import<int>(Int32Type.Default, bytes, new ArrowConversionOptions());

        bytes[0] = 99;

        Assert.That(new[] { column[0], column[1], column[2] }, Is.EqualTo(new[] { 1, 2, 3 }));
    }

    [Test]
    public void FromArrowTable_ZeroCopySlice_SharesLeaseUntilOwnerDispose()
    {
        var bytes = IntBytes(10, 20, 30, 40);
        var frame = TableFrame(Int32Type.Default, bytes, ZeroCopy);
        var column = frame.GetColumn<int>("values");
        var slice = column.Slice(1, 2);
        var other = column.Slice(0, 2);

        bytes[4] = 99;

        Assert.That(slice[0], Is.Not.EqualTo(20));
        slice.Dispose();
        Assert.That(column[1], Is.Not.EqualTo(20));
        Assert.That(other[1], Is.Not.EqualTo(20));

        frame.Dispose();

        Assert.Throws<ObjectDisposedException>(() => { var _ = other[0]; });
        Assert.DoesNotThrow(() => other.Dispose());
    }

    [Test]
    public void FromArrowTable_ZeroCopy_ReadableAfterReaderDisposed()
    {
        var values = new[] { 1, 2, 3, 4 };
        var frame = NivaraFrame.Create("values", NivaraColumn.Create(values));
        var table = ArrowInterop.ToArrowTable(frame);

        using var stream = new MemoryStream();
        using (var writer = new ArrowStreamWriter(stream, table.Schema, leaveOpen: true))
        {
            writer.WriteStart();
            writer.WriteRecordBatch(new RecordBatch(table.Schema, new IArrowArray[] { (Int32Array)table.Column(0).Data.Array(0) }, 4));
            writer.WriteEnd();
        }

        stream.Position = 0;
        var reader = new ArrowStreamReader(stream);
        var batch = reader.ReadNextRecordBatch();
        Assert.That(batch, Is.Not.Null);
        var read = Table.TableFromRecordBatches(batch!.Schema, new[] { batch });
        DiagnosticsTracker.IsEnabled = true;
        DiagnosticsTracker.ClearRecordedOperations();
        try
        {
            var imported = ArrowInterop.FromArrowTable(read, ZeroCopy).GetColumn<int>("values");
            batch.Dispose();
            reader.Dispose();

            Assert.That(new[] { imported[0], imported[1], imported[2], imported[3] }, Is.EqualTo(values));
            var notes = DiagnosticsTracker.GetRecordedOperations()
                .Single(op => op.OperationType == "ArrowInterop.FromArrowTable").Notes;
            Assert.That(notes, Does.Contain("copied"));
            Assert.That(notes, Does.Not.Contain("alias"));

            imported.Dispose();
            Assert.Throws<ObjectDisposedException>(() => { var _ = imported[0]; });
        }
        finally
        {
            DiagnosticsTracker.ClearRecordedOperations();
            DiagnosticsTracker.IsEnabled = false;
        }
    }

    [Test]
    public void ToArrowTable_ZeroCopyLeasedImport_SharesValuesBuffer()
    {
        var bytes = IntBytes(1, 2, 3, 4);
        var frame = TableFrame(Int32Type.Default, bytes, ZeroCopy);

        var exported = ArrowInterop.ToArrowTable(frame, ZeroCopy);
        bytes[0] = 99;

        var array = (Int32Array)exported.Column(0).Data.Array(0);
        Assert.That(array.GetValue(0), Is.Not.EqualTo(1));
        Assert.That(array.GetValue(1), Is.EqualTo(2));
    }

    [Test]
    public void ToArrowTable_PreserveLeasedChunks_EmitsOneArrayPerChunk()
    {
        var first = IntBytes(10, 20);
        var second = IntBytes(30, 40);
        var field = new Field("values", Int32Type.Default, nullable: true);
        var chunks = new IArrowArray[]
        {
            (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(first) })),
            (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(second) }))
        };
        var options = new ArrowConversionOptions { UseZeroCopy = true, PreserveChunkStructure = true };
        var imported = ArrowInterop.FromArrowTable(
            new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, chunks) }),
            options);
        var exported = ArrowInterop.ToArrowTable(imported, options);

        Assert.That(exported.Column(0).Data.ArrayCount, Is.EqualTo(2));
        first[0] = 99;
        var chunk = (Int32Array)exported.Column(0).Data.Array(0);
        Assert.That(chunk.GetValue(0), Is.Not.EqualTo(10));
        Assert.That(((Int32Array)exported.Column(0).Data.Array(1)).GetValue(0), Is.EqualTo(30));
    }

    [Test]
    public void FromArrowTable_ZeroCopyRetain_KeepsBufferAfterSourceDispose()
    {
        var bytes = IntBytes(7, 8, 9);
        var owner = new CountingOwner(bytes);
        var source = OwnedBuffer(owner);
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, source });
        var column = ImportArray<int>((Int32Array)ArrowArrayFactory.BuildArray(data), Int32Type.Default, ZeroCopy);

        source.Dispose();

        Assert.That(new[] { column[0], column[1], column[2] }, Is.EqualTo(new[] { 7, 8, 9 }));
        Assert.That(owner.DisposeCount, Is.EqualTo(0));

        column.Dispose();
        Assert.DoesNotThrow(() => column.Dispose());
        Assert.That(owner.DisposeCount, Is.EqualTo(1));
        Assert.Throws<ObjectDisposedException>(() => { var _ = column[0]; });
    }

    [Test]
    public void FromArrowTable_ZeroCopyNullBearingStringAndUnpreservedChunks_Throw()
    {
        var nullBytes = IntBytes(1, 2, 3);
        var nulls = new[] { false, true, false };
        var nullData = new ArrayData(Int32Type.Default, 3, 1, 0, new[]
        {
            new ArrowBuffer(ArrowValidityMask.ToValidityBitmap(nulls)),
            new ArrowBuffer(nullBytes)
        });
        var nullEx = Assert.Throws<UnsupportedTypeException>(() =>
            ImportArray<int>((Int32Array)ArrowArrayFactory.BuildArray(nullData), Int32Type.Default, ZeroCopy));
        Assert.That(nullEx!.Message, Does.Contain("null-bearing"));
        Assert.That(nullEx.Message, Does.Contain("values"));

        var text = NivaraFrame.Create("labels", NivaraColumn.Create(new[] { "a", "b" }));
        var textEx = Assert.Throws<UnsupportedTypeException>(() =>
            ArrowInterop.FromArrowTable(ArrowInterop.ToArrowTable(text), ZeroCopy));
        Assert.That(textEx!.Message, Does.Contain("labels"));

        var first = IntBytes(1, 2);
        var second = IntBytes(3, 4);
        var field = new Field("values", Int32Type.Default, nullable: true);
        var chunks = new IArrowArray[]
        {
            (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(first) })),
            (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(second) }))
        };
        var table = new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, chunks) });
        var chunkEx = Assert.Throws<UnsupportedTypeException>(() => ArrowInterop.FromArrowTable(table, ZeroCopy));
        Assert.That(chunkEx!.Message, Does.Contain("PreserveChunkStructure"));
        Assert.That(chunkEx.Message, Does.Contain("values"));
    }

    [Test]
    public void FromArrowTable_ZeroCopyPreserveChunks_AliasesEachChunkAndRecordsDiagnostics()
    {
        DiagnosticsTracker.IsEnabled = true;
        DiagnosticsTracker.ClearRecordedOperations();
        try
        {
            var first = IntBytes(10, 20);
            var second = IntBytes(30, 40);
            var field = new Field("values", Int32Type.Default, nullable: true);
            var chunks = new IArrowArray[]
            {
                (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(first) })),
                (Int32Array)ArrowArrayFactory.BuildArray(new ArrayData(Int32Type.Default, 2, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(second) }))
            };
            var options = new ArrowConversionOptions { UseZeroCopy = true, PreserveChunkStructure = true };
            var table = new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, chunks) });
            var column = ArrowInterop.FromArrowTable(table, options).GetColumn<int>("values");

            first[0] = 99;

            Assert.That(column[0], Is.Not.EqualTo(10));
            Assert.That(column[2], Is.EqualTo(30));
            Assert.That(column.Storage, Is.InstanceOf<LeasedArrowChunkStorage<int>>());

            var notes = DiagnosticsTracker.GetRecordedOperations()
                .Single(op => op.OperationType == "ArrowInterop.FromArrowTable").Notes;
            Assert.That(notes, Does.Contain("alias"));
            Assert.That(notes, Does.Contain("chunks=2"));
            Assert.That(notes, Does.Contain("null-free"));
        }
        finally
        {
            DiagnosticsTracker.ClearRecordedOperations();
            DiagnosticsTracker.IsEnabled = false;
        }
    }

    [Test]
    public void ConcatenateColumns_LeasedWithChunked_ThrowsInsteadOfDropping()
    {
        var leased = Import<int>(Int32Type.Default, IntBytes(1, 2, 3), ZeroCopy);
        var chunked = new NivaraColumn<int>(new ChunkedColumn<int>(new[]
        {
            new ColumnStorage<int>(new[] { 4, 5 }),
            new ColumnStorage<int>(new[] { 6, 7 })
        }));

        var exception = Assert.Throws<TargetInvocationException>(() =>
            ColumnFilterHelper.ConcatenateColumns(new List<IColumn> { chunked, leased }));

        Assert.That(exception!.InnerException, Is.InstanceOf<ArgumentException>());
        Assert.That(exception.InnerException!.Message, Does.Contain("LeasedArrowColumnStorage"));
    }

    static void AssertAliased<T>(T[] values, IArrowType type, Action<byte[]> mutate) where T : unmanaged
    {
        var bytes = new byte[values.Length * Unsafe.SizeOf<T>()];
        MemoryMarshal.AsBytes(values.AsSpan()).CopyTo(bytes);
        var column = Import<T>(type, bytes, ZeroCopy);
        mutate(bytes);
        Assert.That(column[0], Is.Not.EqualTo(values[0]));
        Assert.That(column[1], Is.EqualTo(values[1]));
    }

    static NivaraColumn<T> Import<T>(IArrowType type, byte[] bytes, ArrowConversionOptions options) where T : unmanaged
    {
        var data = new ArrayData(type, bytes.Length / Unsafe.SizeOf<T>(), 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(bytes) });
        return ImportArray<T>((IArrowArray)ArrowArrayFactory.BuildArray(data), type, options);
    }

    static NivaraColumn<T> ImportArray<T>(IArrowArray array, IArrowType type, ArrowConversionOptions options)
    {
        var field = new Field("values", type, nullable: true);
        var table = new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, new[] { array }) });
        return ArrowInterop.FromArrowTable(table, options).GetColumn<T>("values");
    }

    static NivaraFrame TableFrame(IArrowType type, byte[] bytes, ArrowConversionOptions options)
    {
        var data = new ArrayData(type, bytes.Length / sizeof(int), 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(bytes) });
        var field = new Field("values", type, nullable: true);
        return ArrowInterop.FromArrowTable(
            new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, new[] { ArrowArrayFactory.BuildArray(data) }) }),
            options);
    }

    static byte[] IntBytes(params int[] values)
    {
        var bytes = new byte[values.Length * sizeof(int)];
        MemoryMarshal.AsBytes(values.AsSpan()).CopyTo(bytes);
        return bytes;
    }

    static ArrowBuffer OwnedBuffer(IMemoryOwner<byte> owner)
    {
        var ctor = typeof(ArrowBuffer).GetConstructor(
            BindingFlags.Instance | BindingFlags.NonPublic,
            binder: null,
            new[] { typeof(IMemoryOwner<byte>) },
            modifiers: null);
        Assert.That(ctor, Is.Not.Null);
        return (ArrowBuffer)ctor!.Invoke(new object[] { owner });
    }

    sealed class CountingOwner : MemoryManager<byte>
    {
        readonly byte[] data;
        int disposeCount;

        public CountingOwner(byte[] data) => this.data = data;

        public int DisposeCount => Volatile.Read(ref disposeCount);

        public override Span<byte> GetSpan() => data;

        public override MemoryHandle Pin(int elementIndex = 0) =>
            throw new NotSupportedException();

        public override void Unpin()
        {
        }

        protected override void Dispose(bool disposing)
        {
            Interlocked.Increment(ref disposeCount);
            System.Array.Clear(data);
        }
    }
}

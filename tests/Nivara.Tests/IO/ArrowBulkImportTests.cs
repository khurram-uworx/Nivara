using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Apache.Arrow;
using Apache.Arrow.Types;
using Nivara.IO;
using Nivara.Storage;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
public class ArrowBulkImportTests
{
    static readonly ArrowConversionOptions Preserve = new() { PreserveChunkStructure = true };
    static readonly ArrowConversionOptions ZeroCopy = new() { UseZeroCopy = true };

    [Test]
    public void FromArrowTable_NullFreeInt_MatchesValuesAndOmitsNullMask()
    {
        var column = ImportInt(Values(1, 2, 3, 4));

        Assert.That(column.HasNulls, Is.False);
        Assert.That(column.Storage, Is.InstanceOf<ColumnStorage<int>>());
        Assert.That(new[] { column[0], column[1], column[2], column[3] }, Is.EqualTo(new[] { 1, 2, 3, 4 }));
    }

    [Test]
    public void FromArrowTable_AllNullInt_NullSlotsAreDefault()
    {
        var column = ImportInt(Primitive(new[] { 9, 8, 7 }, new[] { true, true, true }, 3));

        Assert.That(column.NullCount, Is.EqualTo(3));
        Assert.That(column[0], Is.EqualTo(0));
        Assert.That(column[1], Is.EqualTo(0));
        Assert.That(column[2], Is.EqualTo(0));
        Assert.That(column.IsNull(0), Is.True);
        Assert.That(column.IsNull(2), Is.True);
    }

    [Test]
    public void FromArrowTable_MixedNullInt_ScrubsUndefinedNullSlots()
    {
        var column = ImportInt(Primitive(new[] { 5, 99, 7 }, new[] { false, true, false }, 1));

        Assert.That(column.IsNull(1), Is.True);
        Assert.That(column[0], Is.EqualTo(5));
        Assert.That(column[1], Is.EqualTo(0));
        Assert.That(column[2], Is.EqualTo(7));
    }

    [Test]
    public void FromArrowTable_SlicedInt_AppliesElementOffset()
    {
        var array = Primitive(new[] { 10, 20, 30, 99, 50 }, new[] { false, false, false, true, false }, 1, offset: 2, length: 3);
        var column = ImportInt(array);

        Assert.That(array.Data.Offset, Is.EqualTo(2));
        Assert.That(column.Length, Is.EqualTo(3));
        Assert.That(column.IsNull(1), Is.True);
        Assert.That(column[0], Is.EqualTo(30));
        Assert.That(column[1], Is.EqualTo(0));
        Assert.That(column[2], Is.EqualTo(50));
    }

    [Test]
    public void FromArrowTable_MultiChunkInt_FlattenMatchesPreserve()
    {
        var first = Primitive(new[] { 1, 2 }, new[] { false, false }, 0);
        var second = Primitive(new[] { 99, 4 }, new[] { true, false }, 1);
        var third = Primitive(new[] { 5, 6, 7 }, new[] { false, false, false }, 0);
        var table = TableOf(new IArrowArray[] { first, second, third });

        var flat = ArrowInterop.FromArrowTable(table).GetColumn<int>("values");
        var preserved = ArrowInterop.FromArrowTable(table, Preserve).GetColumn<int>("values");

        Assert.That(flat.Storage, Is.InstanceOf<ColumnStorage<int>>());
        Assert.That(preserved.Storage, Is.InstanceOf<ChunkedColumn<int>>());
        Assert.That(((ChunkedColumn<int>)preserved.Storage).ChunkStorages.Length, Is.EqualTo(3));
        Assert.That(preserved.Length, Is.EqualTo(flat.Length));
        for (int i = 0; i < flat.Length; i++)
        {
            Assert.That(preserved.IsNull(i), Is.EqualTo(flat.IsNull(i)), $"null {i}");
            Assert.That(preserved[i], Is.EqualTo(flat[i]), $"value {i}");
        }

        Assert.That(flat.IsNull(2), Is.True);
        Assert.That(flat[2], Is.EqualTo(0));
        Assert.That(flat[3], Is.EqualTo(4));
        Assert.That(flat[6], Is.EqualTo(7));
    }

    [Test]
    public void FromArrowTable_HalfMixedAndSliced_MatchesValuesAndNulls()
    {
        var physical = new[] { (Half)1.5f, (Half)9f, (Half)(-2f), (Half)4f };
        var array = Primitive<Half>(physical, new[] { false, true, false, false }, 1, new HalfFloatType(), offset: 1, length: 3);
        var column = Import<Half>(array, new HalfFloatType());

        Assert.That(column.Length, Is.EqualTo(3));
        Assert.That(column.IsNull(0), Is.True);
        Assert.That(column[0], Is.EqualTo((Half)0f));
        Assert.That(column[1], Is.EqualTo((Half)(-2f)));
        Assert.That(column[2], Is.EqualTo((Half)4f));
    }

    [Test]
    public void FromArrowTable_AllNullIntWithShortValuesBuffer_DoesNotThrow()
    {
        var validity = ArrowValidityMask.ToValidityBitmap(new[] { true, true, true });
        var data = new ArrayData(Int32Type.Default, 3, 3, 0, new[] { new ArrowBuffer(validity), ArrowBuffer.Empty });
        var column = ImportInt((Int32Array)ArrowArrayFactory.BuildArray(data));

        Assert.That(column.NullCount, Is.EqualTo(3));
        Assert.That(column[0], Is.EqualTo(0));
        Assert.That(column[1], Is.EqualTo(0));
        Assert.That(column[2], Is.EqualTo(0));
    }

    [Test]
    public void FromArrowTable_UseZeroCopyTrue_DoesNotAliasValuesBuffer()
    {
        var bytes = new byte[12];
        MemoryMarshal.AsBytes(new[] { 1, 2, 3 }.AsSpan()).CopyTo(bytes);
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(bytes) });
        var column = ImportInt((Int32Array)ArrowArrayFactory.BuildArray(data), ZeroCopy);

        bytes[0] = 99;

        Assert.That(column[0], Is.EqualTo(1));
        Assert.That(column[1], Is.EqualTo(2));
        Assert.That(column[2], Is.EqualTo(3));
    }

    [Test]
    public void FromArrowTable_IneligibleColumns_StillRoundTrip()
    {
        var frame = NivaraFrame.Create(
            ("text", NivaraColumn.Create(new string?[] { "a", null, "c" }!)),
            ("flag", NivaraColumn.CreateFromNullable(new bool?[] { true, null, false })),
            ("when", NivaraColumn.CreateFromNullable(new DateTime?[] { new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc), null, new DateTime(2024, 6, 7, 8, 9, 10, DateTimeKind.Utc) })));

        var imported = ArrowInterop.FromArrowTable(ArrowInterop.ToArrowTable(frame));

        var text = imported.GetColumn<string>("text");
        Assert.That(text[0], Is.EqualTo("a"));
        Assert.That(text.IsNull(1), Is.True);
        Assert.That(text[2], Is.EqualTo("c"));

        var flag = imported.GetColumn<bool>("flag");
        Assert.That(flag[0], Is.True);
        Assert.That(flag.IsNull(1), Is.True);
        Assert.That(flag[2], Is.False);

        var when = imported.GetColumn<DateTime>("when");
        Assert.That(when[0], Is.EqualTo(new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc)));
        Assert.That(when.IsNull(1), Is.True);
        Assert.That(when[2], Is.EqualTo(new DateTime(2024, 6, 7, 8, 9, 10, DateTimeKind.Utc)));
    }

    [Test]
    public void FromArrowTable_EligiblePrimitiveTypes_RoundTripMatchesValues()
    {
        AssertRoundTrip(new byte[] { 1, 2, 0 });
        AssertRoundTrip(new sbyte[] { -1, 2, 0 });
        AssertRoundTrip(new short[] { -2, 3, 0 });
        AssertRoundTrip(new ushort[] { 2, 3, 0 });
        AssertRoundTrip(new[] { -4, 5, 0 });
        AssertRoundTrip(new uint[] { 4, 5, 0 });
        AssertRoundTrip(new long[] { -6, 7, 0 });
        AssertRoundTrip(new ulong[] { 6, 7, 0 });
        AssertRoundTrip(new float[] { -1.5f, 2.5f, 0f });
        AssertRoundTrip(new double[] { -1.5, 2.5, 0 });
        AssertRoundTrip(new Half[] { (Half)1.5f, (Half)(-2.25f), (Half)0f });
    }

    [Test]
    public void FromArrowTable_MisalignedInt_FallsBackAndImportsValues()
    {
        var raw = new byte[1 + (3 * sizeof(int))];
        MemoryMarshal.AsBytes(new[] { 7, 8, 9 }.AsSpan()).CopyTo(raw.AsSpan(1));
        var memory = new ReadOnlyMemory<byte>(raw, 1, 3 * sizeof(int));
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(memory) });
        var array = (Int32Array)ArrowArrayFactory.BuildArray(data);
        var destination = new int[3];

        Assert.That(ArrowInterop.TryCopyPrimitiveValues(array, destination), Is.False);

        var column = ImportInt(array);
        Assert.That(new[] { column[0], column[1], column[2] }, Is.EqualTo(new[] { 7, 8, 9 }));
    }

    [Test]
    public void FromArrowTable_ThrowingPrimitiveArray_DoesNotCallValueAccessor()
    {
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, ValueBuffer(new[] { 4, 5, 6 }) });
        var column = Import<int>(new ThrowingIntArray(data), Int32Type.Default);

        Assert.That(new[] { column[0], column[1], column[2] }, Is.EqualTo(new[] { 4, 5, 6 }));
        Assert.That(column.HasNulls, Is.False);
    }

    [Test]
    public void FromArrowArray_NullFreeInt_MatchesValuesAndOmitsNullMask()
    {
        var series = ArrowInterop.FromArrowArray<int>(Values(1, 2, 3, 4));

        Assert.That(series.Values.HasNulls, Is.False);
        Assert.That(series.Values.Storage, Is.InstanceOf<ColumnStorage<int>>());
        Assert.That(new[] { series.Values[0], series.Values[1], series.Values[2], series.Values[3] }, Is.EqualTo(new[] { 1, 2, 3, 4 }));
    }

    [Test]
    public void FromArrowArray_MixedNullInt_ScrubsUndefinedNullSlots()
    {
        var series = ArrowInterop.FromArrowArray<int>(Primitive(new[] { 5, 99, 7 }, new[] { false, true, false }, 1));

        Assert.That(series.Values.IsNull(1), Is.True);
        Assert.That(series.Values[0], Is.EqualTo(5));
        Assert.That(series.Values[1], Is.EqualTo(0));
        Assert.That(series.Values[2], Is.EqualTo(7));
    }

    [Test]
    public void FromArrowArray_SlicedInt_AppliesElementOffset()
    {
        var array = Primitive(new[] { 10, 20, 30, 99, 50 }, new[] { false, false, false, true, false }, 1, offset: 2, length: 3);
        var series = ArrowInterop.FromArrowArray<int>(array);

        Assert.That(series.Values.Length, Is.EqualTo(3));
        Assert.That(series.Values.IsNull(1), Is.True);
        Assert.That(series.Values[0], Is.EqualTo(30));
        Assert.That(series.Values[1], Is.EqualTo(0));
        Assert.That(series.Values[2], Is.EqualTo(50));
    }

    [Test]
    public void FromArrowArray_HalfMixed_ScrubsNullSlot()
    {
        var array = Primitive<Half>(new[] { (Half)1.5f, (Half)9f, (Half)(-2f) }, new[] { false, true, false }, 1, new HalfFloatType());
        var series = ArrowInterop.FromArrowArray<Half>(array);

        Assert.That(series.Values.IsNull(1), Is.True);
        Assert.That(series.Values[0], Is.EqualTo((Half)1.5f));
        Assert.That(series.Values[1], Is.EqualTo((Half)0f));
        Assert.That(series.Values[2], Is.EqualTo((Half)(-2f)));
    }

    [Test]
    public void FromArrowArray_ThrowingPrimitiveArray_DoesNotCallValueAccessor()
    {
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, ValueBuffer(new[] { 4, 5, 6 }) });
        var series = ArrowInterop.FromArrowArray<int>(new ThrowingIntArray(data));

        Assert.That(new[] { series.Values[0], series.Values[1], series.Values[2] }, Is.EqualTo(new[] { 4, 5, 6 }));
        Assert.That(series.Values.HasNulls, Is.False);
    }

    [Test]
    public void FromArrowArray_UseZeroCopyTrue_DoesNotAliasValuesBuffer()
    {
        var bytes = new byte[12];
        MemoryMarshal.AsBytes(new[] { 1, 2, 3 }.AsSpan()).CopyTo(bytes);
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(bytes) });
        var series = ArrowInterop.FromArrowArray<int>((Int32Array)ArrowArrayFactory.BuildArray(data), ZeroCopy);

        bytes[0] = 99;

        Assert.That(series.Values[0], Is.EqualTo(1));
        Assert.That(series.Values[1], Is.EqualTo(2));
        Assert.That(series.Values[2], Is.EqualTo(3));
    }

    [Test]
    public void FromArrowArray_IneligibleTypes_StillRoundTrip()
    {
        var text = ArrowInterop.FromArrowArray<string>(ArrowInterop.ToArrowArray(new NivaraSeries<string>(NivaraColumn.Create(new string[] { "a", null!, "c" }))));
        Assert.That(text.Values[0], Is.EqualTo("a"));
        Assert.That(text.Values.IsNull(1), Is.True);
        Assert.That(text.Values[2], Is.EqualTo("c"));

        var flag = ArrowInterop.FromArrowArray<bool>(ArrowInterop.ToArrowArray(new NivaraSeries<bool>(NivaraColumn.CreateFromNullable(new bool?[] { true, null, false }))));
        Assert.That(flag.Values[0], Is.True);
        Assert.That(flag.Values.IsNull(1), Is.True);
        Assert.That(flag.Values[2], Is.False);

        var when = ArrowInterop.FromArrowArray<DateTime>(ArrowInterop.ToArrowArray(new NivaraSeries<DateTime>(NivaraColumn.CreateFromNullable(new DateTime?[]
        {
            new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc),
            null,
            new DateTime(2024, 6, 7, 8, 9, 10, DateTimeKind.Utc)
        }))));
        Assert.That(when.Values[0], Is.EqualTo(new DateTime(2024, 1, 2, 3, 4, 5, DateTimeKind.Utc)));
        Assert.That(when.Values.IsNull(1), Is.True);
        Assert.That(when.Values[2], Is.EqualTo(new DateTime(2024, 6, 7, 8, 9, 10, DateTimeKind.Utc)));
    }

    [Test]
    public void TryCopyPrimitiveValues_OffsetSlice_CopiesLogicalElementsOnly()
    {
        var array = Primitive(new[] { 1, 2, 3, 4 }, new[] { false, false, false, false }, 0, offset: 2, length: 2);
        var destination = new int[2];

        Assert.That(ArrowInterop.TryCopyPrimitiveValues(array, destination), Is.True);
        Assert.That(destination, Is.EqualTo(new[] { 3, 4 }));
    }

    [Test]
    public void TryCopyPrimitiveValues_ShortBuffer_ReturnsFalse()
    {
        var data = new ArrayData(Int32Type.Default, 3, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(new byte[4]) });
        var array = (Int32Array)ArrowArrayFactory.BuildArray(data);

        Assert.That(ArrowInterop.TryCopyPrimitiveValues(array, new int[3]), Is.False);
    }

    [Test]
    public void TryCopyPrimitiveValues_MisalignedBuffer_ReturnsFalse()
    {
        var raw = new byte[1 + sizeof(int)];
        var memory = new ReadOnlyMemory<byte>(raw, 1, sizeof(int));
        var data = new ArrayData(Int32Type.Default, 1, 0, 0, new[] { ArrowBuffer.Empty, new ArrowBuffer(memory) });
        var array = (Int32Array)ArrowArrayFactory.BuildArray(data);

        Assert.That(ArrowInterop.TryCopyPrimitiveValues(array, new int[1]), Is.False);
    }

    [Test]
    public void TryCopyPrimitiveValues_WrongType_ReturnsFalse()
    {
        var array = new BooleanArray.Builder().Append(true).Build();

        Assert.That(ArrowInterop.TryCopyPrimitiveValues(array, new int[1]), Is.False);
    }

    [Test]
    public void ConvertArrowColumnToNivaraColumnInt_Removed_NoNullableIntImportPath()
    {
        var method = typeof(ArrowInterop).GetMethod(
            "ConvertArrowColumnToNivaraColumnInt",
            BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance);

        Assert.That(method, Is.Null);
    }

    [Test]
    [Category("Performance")]
    public void FromArrowTable_NullFreeInt_DoesNotAllocateNullableIntArray()
    {
        TimingGuards.RequireOptimizedBuildForTiming();

        const int length = 100_000;
        var values = new int[length];
        for (int i = 0; i < length; i++)
            values[i] = i;

        var table = TableOf(new Int32Array.Builder().AppendRange(values).Build());
        long before = GC.GetAllocatedBytesForCurrentThread();
        var column = ArrowInterop.FromArrowTable(table).GetColumn<int>("values");
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.That(allocated, Is.LessThan(8L * length));
        Assert.That(column[length - 1], Is.EqualTo(length - 1));
        Assert.That(column.HasNulls, Is.False);
    }

    static void AssertRoundTrip<T>(T[] values)
    {
        var frame = NivaraFrame.Create(("v", NivaraColumn.Create(values)));
        var imported = ArrowInterop.FromArrowTable(ArrowInterop.ToArrowTable(frame)).GetColumn<T>("v");

        Assert.That(imported.HasNulls, Is.False, typeof(T).Name);
        Assert.That(imported.Length, Is.EqualTo(values.Length));
        for (int i = 0; i < values.Length; i++)
            Assert.That(imported[i], Is.EqualTo(values[i]), $"{typeof(T).Name}[{i}]");
    }

    static NivaraColumn<int> ImportInt(IArrowArray array, ArrowConversionOptions? options = null)
        => Import<int>(array, Int32Type.Default, options);

    static NivaraColumn<T> Import<T>(IArrowArray array, IArrowType type, ArrowConversionOptions? options = null)
    {
        var field = new Field("values", type, nullable: true);
        var table = new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, new[] { array }) });
        return ArrowInterop.FromArrowTable(table, options).GetColumn<T>("values");
    }

    static Table TableOf(IArrowArray arrays)
        => TableOf(new[] { arrays });

    static Table TableOf(IArrowArray[] arrays)
    {
        var field = new Field("values", Int32Type.Default, nullable: true);
        return new Table(new Apache.Arrow.Schema(new[] { field }, null), new[] { new Column(field, arrays) });
    }

    static Int32Array Values(params int[] values)
        => new Int32Array.Builder().AppendRange(values).Build();

    static Int32Array Primitive(int[] values, bool[] nulls, int nullCount, int offset = 0, int? length = null)
        => (Int32Array)PrimitiveArray(values, nulls, nullCount, Int32Type.Default, offset, length);

    static IArrowArray Primitive<T>(T[] values, bool[] nulls, int nullCount, IArrowType type, int offset = 0, int? length = null) where T : unmanaged
        => PrimitiveArray(values, nulls, nullCount, type, offset, length);

    static IArrowArray PrimitiveArray<T>(T[] values, bool[] nulls, int nullCount, IArrowType type, int offset, int? length) where T : unmanaged
    {
        int logicalLength = length ?? values.Length - offset;
        var data = new ArrayData(type, logicalLength, nullCount, offset, new[]
        {
            new ArrowBuffer(ArrowValidityMask.ToValidityBitmap(nulls)),
            ValueBuffer(values)
        });
        return ArrowArrayFactory.BuildArray(data);
    }

    static ArrowBuffer ValueBuffer<T>(T[] values) where T : unmanaged
    {
        var bytes = new byte[values.Length * Unsafe.SizeOf<T>()];
        MemoryMarshal.AsBytes(values.AsSpan()).CopyTo(bytes);
        return new ArrowBuffer(bytes);
    }

    sealed class ThrowingIntArray : IArrowArray
    {
        public ThrowingIntArray(ArrayData data) => Data = data;

        public ArrayData Data { get; }

        public int Length => Data.Length;

        public int Offset => Data.Offset;

        public int NullCount => Data.NullCount;

        public bool IsNull(int index) => throw new InvalidOperationException("value accessor");

        public bool IsValid(int index) => throw new InvalidOperationException("value accessor");

        public void Accept(IArrowArrayVisitor visitor) => throw new InvalidOperationException("value accessor");

        public void Dispose()
        {
        }
    }
}

using Nivara.IO;
using NUnit.Framework;
using System.IO.Compression;

namespace Nivara.Tests.IO;

[TestFixture]
public sealed class NpzRoundTripTests
{
    private string testDirectory = null!;

    [SetUp]
    public void SetUp()
    {
        testDirectory = Path.Combine(Path.GetTempPath(), "NivaraNpzTests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(testDirectory);
    }

    [TearDown]
    public void TearDown()
    {
        if (Directory.Exists(testDirectory))
            Directory.Delete(testDirectory, recursive: true);
    }

    [Test]
    public void RoundTrip_AllSupportedNumericTypes_PreservesSchemaOrderValuesAndNulls()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "all-numeric.npz");
        using var frame = NivaraFrame.Create(
            ("Bool", NivaraColumn<bool>.Create([true, false, true])),
            ("Int8", NivaraColumn<sbyte>.Create([sbyte.MinValue, 0, sbyte.MaxValue])),
            ("UInt8", NivaraColumn<byte>.Create([byte.MinValue, 1, byte.MaxValue])),
            ("Int16", NivaraColumn<short>.Create([short.MinValue, 0, short.MaxValue])),
            ("UInt16", NivaraColumn<ushort>.Create([ushort.MinValue, 1, ushort.MaxValue])),
            ("Int32", NivaraColumn<int>.Create([int.MinValue, 0, int.MaxValue])),
            ("UInt32", NivaraColumn<uint>.Create([uint.MinValue, 1u, uint.MaxValue])),
            ("Int64", NivaraColumn<long>.Create([long.MinValue, 0L, long.MaxValue])),
            ("UInt64", NivaraColumn<ulong>.Create([ulong.MinValue, 1UL, ulong.MaxValue])),
            ("Float16", NivaraColumn<Half>.Create([(Half)1.5, (Half)(-2.0), Half.MaxValue])),
            ("Float32", NivaraColumn<float>.Create([-1.5f, 0f, 42.25f])),
            ("Float64", NivaraColumn<double>.Create([double.MinValue, 0d, Math.PI])));

        // Act
        frame.SaveNpz(path);
        using var loaded = NivaraFrameNpzExtensions.LoadNpz(path);

        // Assert
        Assert.That(loaded.RowCount, Is.EqualTo(3));
        Assert.That(loaded.ColumnNames.ToArray(), Is.EqualTo(frame.ColumnNames.ToArray()));
        Assert.That(loaded.Schema.GetColumnType("Bool"), Is.EqualTo(typeof(bool)));
        Assert.That(loaded.Schema.GetColumnType("Int32"), Is.EqualTo(typeof(int)));
        Assert.That(loaded.Schema.GetColumnType("Float64"), Is.EqualTo(typeof(double)));

        Assert.That(loaded.GetColumn<bool>("Bool").ToArray(), Is.EqualTo(new[] { true, false, true }));
        Assert.That(loaded.GetColumn<sbyte>("Int8").ToArray(), Is.EqualTo(new[] { sbyte.MinValue, (sbyte)0, sbyte.MaxValue }));
        Assert.That(loaded.GetColumn<byte>("UInt8").ToArray(), Is.EqualTo(new[] { byte.MinValue, (byte)1, byte.MaxValue }));
        Assert.That(loaded.GetColumn<short>("Int16").ToArray(), Is.EqualTo(new[] { short.MinValue, (short)0, short.MaxValue }));
        Assert.That(loaded.GetColumn<ushort>("UInt16").ToArray(), Is.EqualTo(new[] { ushort.MinValue, (ushort)1, ushort.MaxValue }));
        Assert.That(loaded.GetColumn<int>("Int32").ToArray(), Is.EqualTo(new[] { int.MinValue, 0, int.MaxValue }));
        Assert.That(loaded.GetColumn<uint>("UInt32").ToArray(), Is.EqualTo(new[] { uint.MinValue, 1u, uint.MaxValue }));
        Assert.That(loaded.GetColumn<long>("Int64").ToArray(), Is.EqualTo(new[] { long.MinValue, 0L, long.MaxValue }));
        Assert.That(loaded.GetColumn<ulong>("UInt64").ToArray(), Is.EqualTo(new[] { ulong.MinValue, 1UL, ulong.MaxValue }));
        Assert.That(loaded.GetColumn<Half>("Float16").ToArray(), Is.EqualTo(new[] { (Half)1.5, (Half)(-2.0), Half.MaxValue }));
        Assert.That(loaded.GetColumn<float>("Float32").ToArray(), Is.EqualTo(new[] { -1.5f, 0f, 42.25f }));
        Assert.That(loaded.GetColumn<double>("Float64").ToArray(), Is.EqualTo(new[] { double.MinValue, 0d, Math.PI }));
    }

    [Test]
    public void RoundTrip_NullableNumericColumns_PreservesNullMasks()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "nulls.npz");
        using var frame = NivaraFrame.Create(
            ("I32", NivaraColumnFactory.CreateFromNullable(new int?[] { 1, null, 3, null })),
            ("F64", NivaraColumnFactory.CreateFromNullable(new double?[] { 1.5, null, null, 4.0 })),
            ("AllNull", NivaraColumnFactory.CreateFromNullable(new int?[] { null, null, null, null })),
            ("NoNull", NivaraColumn<int>.Create([10, 20, 30, 40])));

        // Act
        frame.SaveNpz(path);
        using var loaded = NivaraFrameNpzExtensions.LoadNpz(path);

        // Assert
        AssertIntNulls(loaded.GetColumn<int>("I32"), [1, null, 3, null]);
        AssertDoubleNulls(loaded.GetColumn<double>("F64"), [1.5, null, null, 4.0]);
        AssertIntNulls(loaded.GetColumn<int>("AllNull"), [null, null, null, null]);
        AssertIntNulls(loaded.GetColumn<int>("NoNull"), [10, 20, 30, 40]);
        Assert.That(loaded.GetColumn<int>("NoNull").HasNulls, Is.False);
    }

    [Test]
    public void RoundTrip_EmptyFrame_PreservesSchema()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "empty.npz");
        using var frame = NivaraFrame.Create(
            ("A", NivaraColumn<int>.Create(Array.Empty<int>())),
            ("B", NivaraColumn<double>.Create(Array.Empty<double>())));

        // Act
        frame.SaveNpz(path);
        using var loaded = NivaraFrameNpzExtensions.LoadNpz(path);

        // Assert
        Assert.That(loaded.RowCount, Is.EqualTo(0));
        Assert.That(loaded.ColumnNames.ToArray(), Is.EqualTo(new[] { "A", "B" }));
        Assert.That(loaded.Schema.GetColumnType("A"), Is.EqualTo(typeof(int)));
        Assert.That(loaded.Schema.GetColumnType("B"), Is.EqualTo(typeof(double)));
    }

    [Test]
    public async Task AsyncAndStreamOverloads_RoundTrip()
    {
        // Arrange
        var filePath = Path.Combine(testDirectory, "async-file.npz");
        var streamPath = Path.Combine(testDirectory, "async-stream.npz");
        using var frame = NivaraFrame.Create(
            ("Id", NivaraColumn<int>.Create([1, 2, 3])),
            ("Value", NivaraColumnFactory.CreateFromNullable(new double?[] { 1.0, null, 3.0 })));

        // Act
        await frame.SaveNpzAsync(filePath);
        await using (var fs = new FileStream(streamPath, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            await frame.SaveNpzToStreamAsync(fs);
        }

        using var fromFile = await NivaraFrameNpzExtensions.LoadNpzAsync(filePath);
        NivaraFrame fromStream;
        await using (var fs = new FileStream(streamPath, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            fromStream = await NivaraFrameNpzExtensions.LoadNpzFromStreamAsync(fs);
        }

        // Assert
        using (fromStream)
        {
            Assert.That(fromFile.GetColumn<int>("Id").ToArray(), Is.EqualTo(new[] { 1, 2, 3 }));
            AssertDoubleNulls(fromFile.GetColumn<double>("Value"), [1.0, null, 3.0]);
            Assert.That(fromStream.GetColumn<int>("Id").ToArray(), Is.EqualTo(new[] { 1, 2, 3 }));
            AssertDoubleNulls(fromStream.GetColumn<double>("Value"), [1.0, null, 3.0]);
        }
    }

    [Test]
    public void SaveNpz_UnsupportedType_ThrowsUnsupportedTypeException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "unsupported.npz");
        using var frame = NivaraFrame.Create(("Name", NivaraColumn<string>.Create(["a", "b"])));

        // Act / Assert
        var ex = Assert.Throws<UnsupportedTypeException>(() => frame.SaveNpz(path));
        Assert.That(ex!.Message, Does.Contain("String").Or.Contain("supported"));
    }

    [Test]
    public void LoadNpz_MissingManifest_ThrowsDataCorruptionException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "missing-manifest.npz");
        using (var zip = System.IO.Compression.ZipFile.Open(path, System.IO.Compression.ZipArchiveMode.Create))
        {
            var entry = zip.CreateEntry("x.npy");
            using var s = entry.Open();
            s.WriteByte(0);
        }

        // Act / Assert
        var ex = Assert.Throws<DataCorruptionException>(() => NivaraFrameNpzExtensions.LoadNpz(path));
        Assert.That(ex!.Message, Does.Contain("__schema__.json"));
    }

    [Test]
    public void LoadNpz_BigEndianDtype_ThrowsDataCorruptionException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "big-endian.npz");
        WriteSingleColumnNpz(path, "A", "int32", ">i4", [1, 2, 3], nullMask: null);

        // Act / Assert
        var ex = Assert.Throws<DataCorruptionException>(() => NivaraFrameNpzExtensions.LoadNpz(path));
        Assert.That(ex!.Message, Does.Contain("big-endian").IgnoreCase);
    }

    [Test]
    public void LoadNpz_FortranOrder_ThrowsDataCorruptionException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "fortran.npz");
        WriteSingleColumnNpz(path, "A", "int32", "<i4", [1, 2, 3], nullMask: null, fortranOrder: true);

        // Act / Assert
        var ex = Assert.Throws<DataCorruptionException>(() => NivaraFrameNpzExtensions.LoadNpz(path));
        Assert.That(ex!.Message, Does.Contain("Fortran").IgnoreCase);
    }

    [Test]
    public void LoadNpz_Non1DShape_ThrowsDataCorruptionException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "2d.npz");
        WriteSingleColumnNpz(path, "A", "int32", "<i4", [1, 2, 3, 4], nullMask: null, shape: [2, 2]);

        // Act / Assert
        var ex = Assert.Throws<DataCorruptionException>(() => NivaraFrameNpzExtensions.LoadNpz(path));
        Assert.That(ex!.Message, Does.Contain("1D").IgnoreCase);
    }

    [Test]
    public void LoadNpz_NullMaskLengthMismatch_ThrowsDataCorruptionException()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "mask-mismatch.npz");
        WriteSingleColumnNpz(path, "A", "int32", "<i4", [1, 2, 3], nullMask: [true, false]);

        // Act / Assert
        var ex = Assert.Throws<DataCorruptionException>(() => NivaraFrameNpzExtensions.LoadNpz(path));
        Assert.That(ex!.Message, Does.Contain("length").IgnoreCase);
    }

    [Test]
    public async Task SaveNpzAsync_CanceledToken_Throws()
    {
        // Arrange
        var path = Path.Combine(testDirectory, "cancelled.npz");
        using var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        // Act / Assert
        await Assert.ThrowsAsync<OperationCanceledException>(async () => await frame.SaveNpzAsync(path, cts.Token));
    }

    static void WriteSingleColumnNpz(string path, string name, string typeCode, string descr, int[] values, bool[]? nullMask, bool fortranOrder = false, int[]? shape = null)
    {
        shape ??= [values.Length];
        using var zip = System.IO.Compression.ZipFile.Open(path, System.IO.Compression.ZipArchiveMode.Create);
        var nullMaskField = nullMask is null ? string.Empty : $",\"nullMaskEntry\":\"{name}.__nullmask__.npy\"";
        var nullable = nullMask is null ? "false" : "true";
        var manifest = $"{{\"format\":\"nivara-npz\",\"version\":1,\"nullMaskSemantic\":\"nivara_true_means_null\",\"columns\":[{{\"name\":\"{name}\",\"typeCode\":\"{typeCode}\",\"nullable\":{nullable},\"npyEntry\":\"{name}.npy\"{nullMaskField}}}]}}";
        WriteTextEntry(zip, "__schema__.json", manifest);
        WriteNpyInt32Entry(zip, $"{name}.npy", descr, values, fortranOrder, shape);
        if (nullMask is not null)
        {
            var maskBytes = nullMask.Select(b => b ? (byte)1 : (byte)0).ToArray();
            WriteNpyRawEntry(zip, $"{name}.__nullmask__.npy", "|b1", maskBytes, fortranOrder: false, shape: [nullMask.Length]);
        }
    }

    static void WriteTextEntry(System.IO.Compression.ZipArchive zip, string name, string text)
    {
        var entry = zip.CreateEntry(name);
        using var s = entry.Open();
        using var w = new StreamWriter(s);
        w.Write(text);
    }

    static void WriteNpyInt32Entry(System.IO.Compression.ZipArchive zip, string name, string descr, int[] values, bool fortranOrder, int[] shape)
    {
        var bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
            System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * 4, 4), values[i]);
        WriteNpyRawEntry(zip, name, descr, bytes, fortranOrder, shape);
    }

    static void WriteNpyRawEntry(System.IO.Compression.ZipArchive zip, string name, string descr, byte[] payload, bool fortranOrder, int[] shape)
    {
        var entry = zip.CreateEntry(name);
        using var s = entry.Open();
        var shapeStr = shape.Length == 1 ? $"({shape[0]},)" : "(" + string.Join(", ", shape) + ")";
        var dict = $"{{'descr': '{descr}', 'fortran_order': {(fortranOrder ? "True" : "False")}, 'shape': {shapeStr}, }}";
        var preamble = 10;
        var unpaddedLen = dict.Length + 1;
        var total = preamble + unpaddedLen;
        var padding = (64 - (total % 64)) % 64;
        var headerLen = unpaddedLen + padding;
        Span<byte> prefix = stackalloc byte[10];
        prefix[0] = 0x93; prefix[1] = (byte)'N'; prefix[2] = (byte)'U'; prefix[3] = (byte)'M'; prefix[4] = (byte)'P'; prefix[5] = (byte)'Y';
        prefix[6] = 1; prefix[7] = 0;
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(prefix.Slice(8, 2), (ushort)headerLen);
        s.Write(prefix);
        var headerBytes = System.Text.Encoding.ASCII.GetBytes(dict + new string(' ', padding) + "\n");
        s.Write(headerBytes);
        s.Write(payload);
    }

    static void AssertIntNulls(NivaraColumn<int> column, int?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] is null)
            {
                Assert.That(column.IsNull(i), Is.True, $"Expected null at index {i}");
            }
            else
            {
                Assert.That(column.IsNull(i), Is.False, $"Expected non-null at index {i}");
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value));
            }
        }
    }

    static void AssertDoubleNulls(NivaraColumn<double> column, double?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] is null)
            {
                Assert.That(column.IsNull(i), Is.True, $"Expected null at index {i}");
            }
            else
            {
                Assert.That(column.IsNull(i), Is.False, $"Expected non-null at index {i}");
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value).Within(1e-12));
            }
        }
    }
}

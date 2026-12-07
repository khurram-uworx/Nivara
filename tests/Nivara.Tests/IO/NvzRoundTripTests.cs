using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
[Category("Feature")]
public sealed class NvzRoundTripTests
{
    string tempDirectory = null!;

    [SetUp]
    public void SetUp()
    {
        tempDirectory = Path.Combine(Path.GetTempPath(), $"nivara_nvz_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
    }

    [TearDown]
    public void TearDown()
    {
        if (Directory.Exists(tempDirectory))
            Directory.Delete(tempDirectory, true);
    }

    [Test]
    public void RoundTrip_AllSupportedScalarTypes_PreservesSchemaOrderValuesAndNulls()
    {
        var path = Path.Combine(tempDirectory, "all-types.nvz");
        var dt = new DateTime(2026, 12, 07, 10, 30, 0, DateTimeKind.Utc);
        var dto = new DateTimeOffset(2026, 12, 07, 10, 30, 0, TimeSpan.FromMinutes(90));
        var guid = Guid.Parse("00112233-4455-6677-8899-aabbccddeeff");

        var frame = NivaraFrame.Create(
            ("Bool", NivaraColumn<bool>.Create([true, false, true])),
            ("Int8", NivaraColumn<sbyte>.Create([sbyte.MinValue, 0, sbyte.MaxValue])),
            ("UInt8", NivaraColumn<byte>.Create([byte.MinValue, 1, byte.MaxValue])),
            ("Int16", NivaraColumn<short>.Create([short.MinValue, 0, short.MaxValue])),
            ("UInt16", NivaraColumn<ushort>.Create([ushort.MinValue, 1, ushort.MaxValue])),
            ("Int32", NivaraColumn<int>.Create([int.MinValue, 0, int.MaxValue])),
            ("UInt32", NivaraColumn<uint>.Create([uint.MinValue, 1u, uint.MaxValue])),
            ("Int64", NivaraColumn<long>.Create([long.MinValue, 0L, long.MaxValue])),
            ("UInt64", NivaraColumn<ulong>.Create([ulong.MinValue, 1UL, ulong.MaxValue])),
            ("Float16", NivaraColumn<Half>.Create([(Half)1.5, Half.Zero, (Half)(-2.25)])),
            ("Float32", NivaraColumn<float>.Create([-1.5f, 0f, 42.25f])),
            ("Float64", NivaraColumn<double>.Create([-1.5d, 0d, 42.25d])),
            ("Decimal", NivaraColumn<decimal>.Create([123.456m, 0m, -9.99m])),
            ("DateTimeUtc", NivaraColumn<DateTime>.Create([dt, dt.AddMinutes(1), dt.AddMinutes(2)])),
            ("DateTimeOffset", NivaraColumn<DateTimeOffset>.Create([dto, dto.AddHours(1), dto.AddHours(-2)])),
            ("Duration", NivaraColumn<TimeSpan>.Create([TimeSpan.Zero, TimeSpan.FromSeconds(5), TimeSpan.FromDays(-1)])),
            ("Guid", NivaraColumn<Guid>.Create([guid, Guid.Empty, guid])),
            ("Char", NivaraColumn<char>.Create(['a', 'Ж', '\u0000'])),
            ("String", NivaraColumn<string>.Create(["hello", "привет", string.Empty]))
        );

        frame.SaveNivara(path);
        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        Assert.That(loaded.RowCount, Is.EqualTo(frame.RowCount));
        Assert.That(loaded.ColumnNames.ToArray(), Is.EqualTo(frame.ColumnNames.ToArray()));

        Assert.That(loaded.GetColumn<bool>("Bool").ToArray(), Is.EqualTo(new[] { true, false, true }));
        Assert.That(loaded.GetColumn<sbyte>("Int8").ToArray(), Is.EqualTo(new sbyte[] { sbyte.MinValue, 0, sbyte.MaxValue }));
        Assert.That(loaded.GetColumn<byte>("UInt8").ToArray(), Is.EqualTo(new byte[] { byte.MinValue, 1, byte.MaxValue }));
        Assert.That(loaded.GetColumn<short>("Int16").ToArray(), Is.EqualTo(new short[] { short.MinValue, 0, short.MaxValue }));
        Assert.That(loaded.GetColumn<ushort>("UInt16").ToArray(), Is.EqualTo(new ushort[] { ushort.MinValue, 1, ushort.MaxValue }));
        Assert.That(loaded.GetColumn<int>("Int32").ToArray(), Is.EqualTo(new[] { int.MinValue, 0, int.MaxValue }));
        Assert.That(loaded.GetColumn<uint>("UInt32").ToArray(), Is.EqualTo(new uint[] { uint.MinValue, 1u, uint.MaxValue }));
        Assert.That(loaded.GetColumn<long>("Int64").ToArray(), Is.EqualTo(new[] { long.MinValue, 0L, long.MaxValue }));
        Assert.That(loaded.GetColumn<ulong>("UInt64").ToArray(), Is.EqualTo(new ulong[] { ulong.MinValue, 1UL, ulong.MaxValue }));
        Assert.That(loaded.GetColumn<Half>("Float16").ToArray(), Is.EqualTo(new[] { (Half)1.5, Half.Zero, (Half)(-2.25) }));
        Assert.That(loaded.GetColumn<float>("Float32").ToArray(), Is.EqualTo(new[] { -1.5f, 0f, 42.25f }));
        Assert.That(loaded.GetColumn<double>("Float64").ToArray(), Is.EqualTo(new[] { -1.5d, 0d, 42.25d }));
        Assert.That(loaded.GetColumn<decimal>("Decimal").ToArray(), Is.EqualTo(new[] { 123.456m, 0m, -9.99m }));
        Assert.That(loaded.GetColumn<DateTime>("DateTimeUtc").ToArray(), Is.EqualTo(new[] { dt, dt.AddMinutes(1), dt.AddMinutes(2) }));
        Assert.That(loaded.GetColumn<DateTime>("DateTimeUtc")[0].Kind, Is.EqualTo(DateTimeKind.Utc));
        Assert.That(loaded.GetColumn<DateTimeOffset>("DateTimeOffset").ToArray(), Is.EqualTo(new[] { dto, dto.AddHours(1), dto.AddHours(-2) }));
        Assert.That(loaded.GetColumn<TimeSpan>("Duration").ToArray(), Is.EqualTo(new[] { TimeSpan.Zero, TimeSpan.FromSeconds(5), TimeSpan.FromDays(-1) }));
        Assert.That(loaded.GetColumn<Guid>("Guid").ToArray(), Is.EqualTo(new[] { guid, Guid.Empty, guid }));
        Assert.That(loaded.GetColumn<char>("Char").ToArray(), Is.EqualTo(new[] { 'a', 'Ж', '\u0000' }));
        Assert.That(loaded.GetColumn<string>("String").ToArray(), Is.EqualTo(new[] { "hello", "привет", string.Empty }));
    }

    [Test]
    public void RoundTrip_NullableValueTypesAndStrings_PreservesNullMasks()
    {
        var path = Path.Combine(tempDirectory, "nulls.nvz");
        var frame = NivaraFrame.Create(
            ("Int", NivaraColumnFactory.CreateFromNullable(new int?[] { 1, null, 3, null })),
            ("Double", NivaraColumnFactory.CreateFromNullable(new double?[] { null, 2.5, null, 4.0 })),
            ("DateTime", NivaraColumnFactory.CreateFromNullable(new DateTime?[] { new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc), null, null, new DateTime(2026, 1, 2, 0, 0, 0, DateTimeKind.Utc) })),
            ("Decimal", NivaraColumnFactory.CreateFromNullable(new decimal?[] { 1.1m, null, 2.2m, null })),
            ("String", NivaraColumn<string>.CreateFromOwnedArrays(["a", string.Empty, "c", string.Empty], [false, true, false, true]))
        );

        frame.SaveNivara(path);
        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        AssertIntNulls(loaded.GetColumn<int>("Int"), new int?[] { 1, null, 3, null });
        AssertDoubleNulls(loaded.GetColumn<double>("Double"), new double?[] { null, 2.5, null, 4.0 });
        AssertNullableNulls(loaded.GetColumn<DateTime>("DateTime"), new DateTime?[] { new DateTime(2026, 1, 1, 0, 0, 0, DateTimeKind.Utc), null, null, new DateTime(2026, 1, 2, 0, 0, 0, DateTimeKind.Utc) });
        AssertNullableNulls(loaded.GetColumn<decimal>("Decimal"), new decimal?[] { 1.1m, null, 2.2m, null });

        var str = loaded.GetColumn<string>("String");
        Assert.That(str.IsNull(0), Is.False);
        Assert.That(str[0], Is.EqualTo("a"));
        Assert.That(str.IsNull(1), Is.True);
        Assert.That(str.IsNull(2), Is.False);
        Assert.That(str[2], Is.EqualTo("c"));
        Assert.That(str.IsNull(3), Is.True);
    }

    [Test]
    public void RoundTrip_SlicedColumn_PreservesVisibleValues()
    {
        var path = Path.Combine(tempDirectory, "sliced.nvz");
        var source = NivaraColumn<int>.Create([10, 20, 30, 40, 50]);
        var sliced = (NivaraColumn<int>)source.Slice(1, 3);
        var frame = NivaraFrame.Create(("A", sliced));

        frame.SaveNivara(path);
        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        Assert.That(loaded.GetColumn<int>("A").ToArray(), Is.EqualTo(new[] { 20, 30, 40 }));
    }

    [Test]
    public void RoundTrip_ChunkedRowGroupsAndScan_PreservesValues()
    {
        var path = Path.Combine(tempDirectory, "chunked.nvz");
        var values = Enumerable.Range(0, 25).ToArray();
        var frame = NivaraFrame.Create(("Id", NivaraColumn<int>.Create(values)));
        frame.SaveNivara(path, new NivaraWriteOptions { RowGroupRows = 10 });

        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);
        Assert.That(loaded.GetColumn<int>("Id").ToArray(), Is.EqualTo(values));

        var scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path);
        using var scanned = scan.Collect();
        Assert.That(scanned.GetColumn<int>("Id").ToArray(), Is.EqualTo(values));
    }

    [Test]
    public void RoundTrip_EmptyFrame_PreservesSchema()
    {
        var path = Path.Combine(tempDirectory, "empty.nvz");
        var frame = NivaraFrame.Create(
            ("A", NivaraColumn<int>.Create(Array.Empty<int>())),
            ("B", NivaraColumn<string>.Create(Array.Empty<string>())));

        frame.SaveNivara(path);
        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        Assert.That(loaded.RowCount, Is.EqualTo(0));
        Assert.That(loaded.ColumnNames.ToArray(), Is.EqualTo(new[] { "A", "B" }));
    }

    [Test]
    public void AsyncAndStreamOverloads_RoundTrip()
    {
        var path = Path.Combine(tempDirectory, "async.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));

        frame.SaveNivaraAsync(path).GetAwaiter().GetResult();
        using (var loaded = NivaraFrameNvzExtensions.LoadNivaraAsync(path).GetAwaiter().GetResult())
            Assert.That(loaded.GetColumn<int>("A").ToArray(), Is.EqualTo(new[] { 1, 2, 3 }));

        using var ms = new MemoryStream();
        frame.SaveNivaraToStreamAsync(ms).GetAwaiter().GetResult();
        ms.Position = 0;
        using (var loaded = NivaraFrameNvzExtensions.LoadNivaraFromStreamAsync(ms).GetAwaiter().GetResult())
            Assert.That(loaded.GetColumn<int>("A").ToArray(), Is.EqualTo(new[] { 1, 2, 3 }));
    }

    [Test]
    public async Task SaveNivaraAsync_CanceledToken_Throws()
    {
        var path = Path.Combine(tempDirectory, "cancel.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3])));
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAsync<OperationCanceledException>(async () => await frame.SaveNivaraAsync(path, cancellationToken: cts.Token));
    }

    [Test]
    public void SaveNivara_NonUtcDateTime_Throws()
    {
        var path = Path.Combine(tempDirectory, "localdt.nvz");
        var local = new DateTime(2026, 12, 7, 12, 0, 0, DateTimeKind.Local);
        var frame = NivaraFrame.Create(("Dt", NivaraColumn<DateTime>.Create([local])));

        var ex = Assert.Throws<NivaraIOException>(() => frame.SaveNivara(path));
        Assert.That(ex!.Message, Does.Contain("UTC"));
    }

    [Test]
    public void LoadNivara_CorruptChecksum_ThrowsActionableError()
    {
        var path = Path.Combine(tempDirectory, "corrupt.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1, 2, 3, 4, 5])));
        frame.SaveNivara(path, new NivaraWriteOptions { Compression = NvzCompression.None });

        var bytes = File.ReadAllBytes(path);
        bytes[^1] ^= 0xFF;
        File.WriteAllBytes(path, bytes);

        var ex = Assert.Throws<NivaraIOException>(() => NivaraFrameNvzExtensions.LoadNivara(path));
        Assert.That(ex!.Message, Does.Contain("Checksum mismatch").Or.Contain("Invalid .nvz"));
    }

    [Test]
    public void LoadNivara_UnsupportedVersion_FailsFast()
    {
        var path = Path.Combine(tempDirectory, "version.nvz");
        var frame = NivaraFrame.Create(("A", NivaraColumn<int>.Create([1])));
        frame.SaveNivara(path);

        // Corrupt manifest version by a simple targeted rewrite: replace "version":1
        var bytes = File.ReadAllBytes(path);
        var text = System.Text.Encoding.UTF8.GetString(bytes);
        var replaced = text.Replace("\"version\":1", "\"version\":2", StringComparison.Ordinal);
        File.WriteAllBytes(path, System.Text.Encoding.UTF8.GetBytes(replaced));

        var ex = Assert.Throws<NivaraIOException>(() => NivaraFrameNvzExtensions.LoadNivara(path));
        Assert.That(ex!.Message, Does.Contain("version").IgnoreCase);
    }

    static void AssertIntNulls(NivaraColumn<int> column, int?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i].HasValue)
            {
                Assert.That(column.IsNull(i), Is.False);
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value));
            }
            else
            {
                Assert.That(column.IsNull(i), Is.True);
            }
        }
    }

    static void AssertDoubleNulls(NivaraColumn<double> column, double?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i].HasValue)
            {
                Assert.That(column.IsNull(i), Is.False);
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value));
            }
            else
            {
                Assert.That(column.IsNull(i), Is.True);
            }
        }
    }

    static void AssertNullableNulls<T>(NivaraColumn<T> column, T?[] expected) where T : struct
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i].HasValue)
            {
                Assert.That(column.IsNull(i), Is.False);
                Assert.That(column[i], Is.EqualTo(expected[i]!.Value));
            }
            else
            {
                Assert.That(column.IsNull(i), Is.True);
            }
        }
    }
}

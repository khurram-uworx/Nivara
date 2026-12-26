using Nivara.Helpers;
using Nivara.IO;
using Nivara.Query;
using Nivara.Storage;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
public sealed class RowGroupChunkAssemblyTests
{
    const int LargeGroupRows = 10_001;
    const int SmallGroupRows = 5_000;

    string tempDirectory = null!;

    [SetUp]
    public void SetUp()
    {
        tempDirectory = Path.Combine(Path.GetTempPath(), $"nivara_rg_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDirectory);
    }

    [TearDown]
    public void TearDown()
    {
        if (Directory.Exists(tempDirectory))
            Directory.Delete(tempDirectory, true);
    }

    [Test]
    public void LoadNivara_TwoLargeRowGroups_PreservesChunksAndNulls()
    {
        var path = Path.Combine(tempDirectory, "large.nvz");
        var expected = ExpectedRows(LargeGroupRows, 2);
        WriteNvz(path, expected, LargeGroupRows);

        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        AssertTwoChunks<int>(loaded.GetColumn("Id"), LargeGroupRows);
        AssertTwoChunks<string>(loaded.GetColumn("Name"), LargeGroupRows);
        AssertMatches(loaded.GetColumn("Id"), expected.Ids);
        AssertMatches(loaded.GetColumn("Name"), expected.Names);
    }

    [Test]
    public void ReadChunk_TwoLargeNvzRowGroups_ReturnsOnlyFirstGroup()
    {
        var path = Path.Combine(tempDirectory, "large-chunk.nvz");
        var expected = ExpectedRows(LargeGroupRows, 2);
        WriteNvz(path, expected, LargeGroupRows);

        using var scan = NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(path);
        var chunk = scan.ToQueryPlan().Source.ReadChunk(0, 1);

        var ids = (NivaraColumn<int>)chunk["Id"];
        Assert.That(ids.Length, Is.EqualTo(LargeGroupRows));
        Assert.That(ids.Storage, Is.InstanceOf<ColumnStorage<int>>());
        Assert.That(ids[0], Is.EqualTo(0));
        Assert.That(ids.IsNull(1), Is.True);
        Assert.That(ids[LargeGroupRows - 1], Is.EqualTo(LargeGroupRows - 1));
        Assert.That(((NivaraColumn<string>)chunk["Name"]).GetValue(1), Is.Null);
    }

    [Test]
    public void LoadNivara_TwoSmallRowGroups_PreservesValuesAndNulls()
    {
        var path = Path.Combine(tempDirectory, "small.nvz");
        var expected = ExpectedRows(SmallGroupRows, 2);
        WriteNvz(path, expected, SmallGroupRows);

        using var loaded = NivaraFrameNvzExtensions.LoadNivara(path);

        AssertMatches(loaded.GetColumn("Id"), expected.Ids);
        AssertMatches(loaded.GetColumn("Name"), expected.Names);
    }

    [Test]
    public void ReadParquet_TwoLargeRowGroups_PreservesChunksAndNulls()
    {
        var path = Path.Combine(tempDirectory, "large.parquet");
        var expected = ExpectedRows(LargeGroupRows, 2);
        WriteParquet(path, expected, LargeGroupRows);

        using var loaded = NivaraParquetReader.ReadParquet(path);

        AssertTwoChunks<int>(loaded.GetColumn("Id"), LargeGroupRows);
        AssertTwoChunks<string>(loaded.GetColumn("Name"), LargeGroupRows);
        AssertMatches(loaded.GetColumn("Id"), expected.Ids);
        AssertMatches(loaded.GetColumn("Name"), expected.Names);

        using var source = new ParquetLazySource(path);
        var executed = source.Execute();
        AssertTwoChunks<int>(executed["Id"], LargeGroupRows);
        AssertMatches(executed["Id"], expected.Ids);
        AssertMatches(executed["Name"], expected.Names);
    }

    [Test]
    public void ReadChunk_TwoLargeParquetRowGroups_ReturnsOnlyFirstGroup()
    {
        var path = Path.Combine(tempDirectory, "large-chunk.parquet");
        var expected = ExpectedRows(LargeGroupRows, 2);
        WriteParquet(path, expected, LargeGroupRows);

        using var source = new ParquetLazySource(path);
        var chunk = source.ReadChunk(0, 1);

        var ids = (NivaraColumn<int>)chunk["Id"];
        Assert.That(ids.Length, Is.EqualTo(LargeGroupRows));
        Assert.That(ids.Storage, Is.InstanceOf<ColumnStorage<int>>());
        Assert.That(ids[0], Is.EqualTo(0));
        Assert.That(ids.IsNull(1), Is.True);
        Assert.That(ids[LargeGroupRows - 1], Is.EqualTo(LargeGroupRows - 1));
        Assert.That(((NivaraColumn<string>)chunk["Name"]).GetValue(1), Is.Null);
    }

    [Test]
    public void ConcatenatePreservingChunks_EmptyPlusFlat_DisposeResult_LeavesInputReadable()
    {
        var input = NivaraColumn.CreateFromNullable(new int?[] { 1, null, 3 });
        var empty = NivaraColumn.Create(Array.Empty<int>());

        var result = ColumnFilterHelper.ConcatenatePreservingChunks([empty, input]);
        result.Dispose();

        Assert.That(input.IsDisposed, Is.False);
        Assert.That(input[0], Is.EqualTo(1));
        Assert.That(input.IsNull(1), Is.True);
        Assert.That(input[2], Is.EqualTo(3));
    }

    [Test]
    public void ConcatenatePreservingChunks_TwoLargeFlats_DisposeResult_LeavesInputsReadable()
    {
        var left = NivaraColumn.Create(Enumerable.Range(0, LargeGroupRows).ToArray());
        var right = NivaraColumn.Create(Enumerable.Range(LargeGroupRows, LargeGroupRows).ToArray());

        var result = ColumnFilterHelper.ConcatenatePreservingChunks([left, right]);
        result.Dispose();

        Assert.That(left[0], Is.EqualTo(0));
        Assert.That(left[LargeGroupRows - 1], Is.EqualTo(LargeGroupRows - 1));
        Assert.That(right[0], Is.EqualTo(LargeGroupRows));
        Assert.That(right[LargeGroupRows - 1], Is.EqualTo(LargeGroupRows * 2 - 1));
    }

    [Test]
    public void WriteParquetBatch_EmptyPlusData_LeavesInputReadable()
    {
        var path = Path.Combine(tempDirectory, "batch-empty.parquet");
        using var empty = NivaraFrame.Create(
            ("Id", NivaraColumn.Create(Array.Empty<int>())),
            ("Name", NivaraColumn.Create(Array.Empty<string>())));
        using var data = NivaraFrame.Create(
            ("Id", NivaraColumn.CreateFromNullable(new int?[] { 1, null, 3 })),
            ("Name", NivaraColumn.Create(new string?[] { "a", null, "c" }!)));

        NivaraParquetWriter.WriteParquetBatch(
            [empty, data],
            path,
            ParquetWriteOptions.Default.With(compression: ParquetCompression.None));

        Assert.That(data.GetColumn<int>("Id")[0], Is.EqualTo(1));
        Assert.That(data.GetColumn<int>("Id").IsNull(1), Is.True);
        Assert.That(data.GetColumn<string>("Name").GetValue(1), Is.Null);
        Assert.That(data.GetColumn<string>("Name")[2], Is.EqualTo("c"));
    }

    [Test]
    public void WriteParquet_ChunkedColumn_RoundTripsValuesAndDoesNotMaterialise()
    {
        var path = Path.Combine(tempDirectory, "chunked-write.parquet");
        var expected = ExpectedRows(LargeGroupRows, 2);
        var id = (NivaraColumn<int>)ColumnFilterHelper.ConcatenatePreservingChunks(
        [
            NivaraColumn.CreateFromNullable(expected.Ids[..LargeGroupRows]),
            NivaraColumn.CreateFromNullable(expected.Ids[LargeGroupRows..]),
        ]);
        var name = (NivaraColumn<string>)ColumnFilterHelper.ConcatenatePreservingChunks(
        [
            NivaraColumn.Create(expected.Names[..LargeGroupRows]!),
            NivaraColumn.Create(expected.Names[LargeGroupRows..]!),
        ]);

        using var frame = NivaraFrame.Create(("Id", id), ("Name", name));
        NivaraParquetWriter.WriteParquet(
            frame,
            path,
            ParquetWriteOptions.Default.With(compression: ParquetCompression.None));

        Assert.That(((ChunkedColumn<int>)id.Storage).IsMaterialized, Is.False);
        Assert.That(((ChunkedColumn<string>)name.Storage).IsMaterialized, Is.False);

        using var loaded = NivaraParquetReader.ReadParquet(path);
        AssertMatches(loaded.GetColumn("Id"), expected.Ids);
        AssertMatches(loaded.GetColumn("Name"), expected.Names);
    }

    [Test]
    public void WriteParquet_ChunkedHalf_RoundTripsWithoutMaterialising()
    {
        var path = Path.Combine(tempDirectory, "chunked-half.parquet");
        var masked = new ColumnStorage<Half>(
            new ReadOnlyMemory<Half>([(Half)1.5f, (Half)0]),
            new ReadOnlyMemory<bool>([false, true]));
        var second = new ColumnStorage<Half>([(Half)2.5f, (Half)3.5f]);
        var column = new NivaraColumn<Half>(new ChunkedColumn<Half>([masked, second]));

        using var frame = NivaraFrame.Create(("HalfColumn", column));
        NivaraParquetWriter.WriteParquet(
            frame,
            path,
            ParquetWriteOptions.Default.With(compression: ParquetCompression.None));

        Assert.That(((ChunkedColumn<Half>)column.Storage).IsMaterialized, Is.False);

        using var loaded = NivaraParquetReader.ReadParquet(path);
        var result = loaded.GetColumn<Half>("HalfColumn");
        Assert.That(result[0], Is.EqualTo((Half)1.5f));
        Assert.That(result.IsNull(1), Is.True);
        Assert.That(result.GetValue(1), Is.Null);
        Assert.That(result[2], Is.EqualTo((Half)2.5f));
        Assert.That(result[3], Is.EqualTo((Half)3.5f));
    }

    [Test]
    public void ReadParquet_TwoSmallRowGroups_PreservesValuesAndNulls()
    {
        var path = Path.Combine(tempDirectory, "small.parquet");
        var expected = ExpectedRows(SmallGroupRows, 2);
        WriteParquet(path, expected, SmallGroupRows);

        using var loaded = NivaraParquetReader.ReadParquet(path);

        AssertMatches(loaded.GetColumn("Id"), expected.Ids);
        AssertMatches(loaded.GetColumn("Name"), expected.Names);
    }

    static (int?[] Ids, string?[] Names) ExpectedRows(int groupRows, int groups)
    {
        var count = groupRows * groups;
        var ids = new int?[count];
        var names = new string?[count];
        for (int i = 0; i < count; i++)
        {
            if (i % groupRows == 1)
                continue;

            ids[i] = i;
            names[i] = "n" + i.ToString();
        }

        return (ids, names);
    }

    static void WriteNvz(string path, (int?[] Ids, string?[] Names) expected, int groupRows)
    {
        using var frame = NivaraFrame.Create(
            ("Id", NivaraColumn.CreateFromNullable(expected.Ids)),
            ("Name", NivaraColumn.Create(expected.Names!)));
        frame.SaveNivara(path, new NivaraWriteOptions
        {
            RowGroupRows = groupRows,
            Compression = NvzCompression.None,
        });
    }

    static void WriteParquet(string path, (int?[] Ids, string?[] Names) expected, int groupRows)
    {
        using var frame = NivaraFrame.Create(
            ("Id", NivaraColumn.CreateFromNullable(expected.Ids)),
            ("Name", NivaraColumn.Create(expected.Names!)));
        NivaraParquetWriter.WriteParquet(
            frame,
            path,
            ParquetWriteOptions.Default.With(rowGroupSize: groupRows, compression: ParquetCompression.None));
    }

    static void AssertTwoChunks<T>(IColumn column, int groupRows)
    {
        var typed = (NivaraColumn<T>)column;
        Assert.That(typed.Storage, Is.InstanceOf<ChunkedColumn<T>>());
        var chunks = ((ChunkedColumn<T>)typed.Storage).ChunkStorages;
        Assert.That(chunks.Length, Is.EqualTo(2));
        Assert.That(chunks[0].Length, Is.EqualTo(groupRows));
        Assert.That(chunks[1].Length, Is.EqualTo(groupRows));
    }

    static void AssertMatches(IColumn column, int?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] is null)
            {
                Assert.That(column.IsNull(i), Is.True);
                Assert.That(column.GetValue(i), Is.Null);
            }
            else
            {
                Assert.That(column.IsNull(i), Is.False);
                Assert.That(column.GetValue(i), Is.EqualTo(expected[i]));
            }
        }
    }

    static void AssertMatches(IColumn column, string?[] expected)
    {
        Assert.That(column.Length, Is.EqualTo(expected.Length));
        for (int i = 0; i < expected.Length; i++)
        {
            if (expected[i] is null)
            {
                Assert.That(column.IsNull(i), Is.True);
                Assert.That(column.GetValue(i), Is.Null);
            }
            else
            {
                Assert.That(column.IsNull(i), Is.False);
                Assert.That(column.GetValue(i), Is.EqualTo(expected[i]));
            }
        }
    }
}

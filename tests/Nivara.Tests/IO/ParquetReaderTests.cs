using Nivara.Exceptions;
using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
public class ParquetReaderTests
{
    [Test]
    public void ReadParquet_NullFilePath_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => NivaraParquetReader.ReadParquet((string)null!));
    }

    [Test]
    public async Task ReadParquetAsync_NullFilePath_ThrowsArgumentNullException()
    {
        // Act & Assert
        await Assert.ThrowsAsync<ArgumentNullException>(async () => await NivaraParquetReader.ReadParquetAsync((string)null!));
    }

    [Test]
    public void ReadParquet_NullStream_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => NivaraParquetReader.ReadParquet((Stream)null!));
    }

    [Test]
    public async Task ReadParquetAsync_NullStream_ThrowsArgumentNullException()
    {
        // Act & Assert
        await Assert.ThrowsAsync<ArgumentNullException>(async () => await NivaraParquetReader.ReadParquetAsync((Stream)null!));
    }

    [Test]
    public void ReadParquet_NonExistentFile_ThrowsFileNotFoundException()
    {
        // Arrange
        var nonExistentPath = "non_existent_file.parquet";

        // Act & Assert
        Assert.Throws<FileNotFoundException>(() => NivaraParquetReader.ReadParquet(nonExistentPath));
    }

    [Test]
    public async Task ReadParquetAsync_NonExistentFile_ThrowsFileNotFoundException()
    {
        // Arrange
        var nonExistentPath = "non_existent_file.parquet";

        // Act & Assert
        await Assert.ThrowsAsync<FileNotFoundException>(async () => await NivaraParquetReader.ReadParquetAsync(nonExistentPath));
    }

    [Test]
    public void ReadParquetStreaming_NullFilePath_ThrowsArgumentNullException()
    {
        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => NivaraParquetReader.ReadParquetStreaming((string)null!).ToList());
    }

    [Test]
    public void ParquetReadOptions_DefaultValues_AreCorrect()
    {
        // Arrange & Act
        var options = new ParquetReadOptions();

        // Assert
        Assert.That(options.StreamRowGroups, Is.False);
        Assert.That(options.BatchSize, Is.EqualTo(1000));
        Assert.That(options.ValidateSchema, Is.True);
        Assert.That(options.Columns, Is.Null);
    }

    [Test]
    public void ScanAsQueryFrame_Columns_ReadsOnlyTheNamedColumns()
    {
        var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".parquet");
        try
        {
            var frame = NivaraFrame.Create(
                ("Keep", NivaraColumn.Create(new[] { 1, 2 })),
                ("Drop", NivaraColumn.Create(new[] { "a", "b" })));
            frame.ToParquet(path);

            using var query = NivaraParquetReader.ScanAsQueryFrame(path, new ParquetReadOptions { Columns = ["Keep"] });
            using var read = query.Collect();

            Assert.That(read.ColumnNames, Is.EqualTo(new[] { "Keep" }));
            Assert.That(read.GetColumn<int>("Keep").GetValue(1), Is.EqualTo(2));
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    [Test]
    public void ScanAsQueryFrame_MissingColumn_Throws()
    {
        var path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".parquet");
        try
        {
            var frame = NivaraFrame.Create(("Keep", NivaraColumn.Create(new[] { 1 })));
            frame.ToParquet(path);

            var ex = Assert.Throws<QueryExecutionException>(() =>
            {
                using var query = NivaraParquetReader.ScanAsQueryFrame(path, new ParquetReadOptions { Columns = ["Missing"] });
                using var read = query.Collect();
            });
            Assert.That(ex!.InnerException, Is.TypeOf<ArgumentException>());
            Assert.That(ex.Message, Does.Contain("Missing"));
        }
        finally
        {
            if (File.Exists(path))
                File.Delete(path);
        }
    }

    [Test]
    public async Task ReadParquet_DictionaryEncodedStringColumn_ReturnsSharedStrings()
    {
        var directory = CreateDictionaryTempDir();
        try
        {
            var path = CreateDictionaryParquet(directory, withNulls: false);

            using var sync = NivaraParquetReader.ReadParquet(path);
            using var async = await NivaraParquetReader.ReadParquetAsync(path);

            foreach (var result in new[] { sync, async })
            {
                Assert.That(result.RowCount, Is.EqualTo(2500));
                var column = result.GetColumn<string>("Category");
                Assert.That(column[0], Is.EqualTo("category-0"));
                Assert.That(column[7], Is.EqualTo("category-7"));
                Assert.That(column[1008], Is.EqualTo("category-0"));
                Assert.That(ReferenceEquals(column.GetValue(0), column.GetValue(8)), Is.True);
            }
        }
        finally
        {
            Directory.Delete(directory, true);
        }
    }

    [Test]
    public async Task ScanAsQueryFrame_DictionaryEncodedStringColumn_ReadsChunksAndStreaming()
    {
        var directory = CreateDictionaryTempDir();
        try
        {
            var path = CreateDictionaryParquet(directory, withNulls: false);

            using var query = NivaraParquetReader.ScanAsQueryFrame(path);
            using var whole = query.Collect();
            Assert.That(whole.RowCount, Is.EqualTo(2500));
            Assert.That(whole.GetColumn<string>("Category")[2407], Is.EqualTo("category-7"));

            var chunks = new List<NivaraFrame>();
            await foreach (var chunk in query.AsStream(chunkSize: 100))
                chunks.Add(chunk);
            try
            {
                Assert.That(chunks.Select(c => c.RowCount), Is.EqualTo(new[] { 1000, 1000, 500 }));
                Assert.That(chunks[1].GetColumn<string>("Category")[0], Is.EqualTo("category-0"));
                Assert.That(chunks[2].GetColumn<string>("Category")[499], Is.EqualTo("category-3"));
            }
            finally
            {
                foreach (var chunk in chunks)
                    chunk.Dispose();
            }

            var streaming = NivaraParquetReader.ReadParquetStreaming(path).ToList();
            try
            {
                Assert.That(streaming.Select(c => c.RowCount), Is.EqualTo(new[] { 1000, 1000, 500 }));
                Assert.That(streaming[0].GetColumn<string>("Category")[999], Is.EqualTo("category-7"));
                Assert.That(streaming[2].GetColumn<string>("Category")[0], Is.EqualTo("category-0"));
            }
            finally
            {
                foreach (var chunk in streaming)
                    chunk.Dispose();
            }
        }
        finally
        {
            Directory.Delete(directory, true);
        }
    }

    [Test]
    public void ReadParquet_DictionaryEncodedNullableStringColumnWithNulls_PreservesNullMask()
    {
        var directory = CreateDictionaryTempDir();
        try
        {
            var path = CreateDictionaryParquet(directory, withNulls: true);

            using var result = NivaraParquetReader.ReadParquet(path);

            var column = result.GetColumn<string>("Category");
            Assert.That(column.HasNulls, Is.True);
            for (int i = 0; i < result.RowCount; i++)
            {
                bool expectedNull = i % 13 == 0;
                Assert.That(column.IsNull(i), Is.EqualTo(expectedNull), $"Null mismatch at index {i}");
                if (!expectedNull)
                    Assert.That(column[i], Is.EqualTo($"category-{i % 8}"), $"Value mismatch at index {i}");
            }
        }
        finally
        {
            Directory.Delete(directory, true);
        }
    }

    private static string CreateDictionaryTempDir()
    {
        var directory = Path.Combine(Path.GetTempPath(), "NivaraParquetDictionaryReaderTests", Guid.NewGuid().ToString());
        Directory.CreateDirectory(directory);
        return directory;
    }

    private static string CreateDictionaryParquet(string directory, bool withNulls)
    {
        var path = Path.Combine(directory, "dictionary.parquet");
        var categories = Enumerable.Range(0, 2500)
            .Select(i => withNulls && i % 13 == 0 ? null! : $"category-{i % 8}")
            .ToArray();
        var frame = NivaraFrame.Create(
            ("Category", NivaraColumn.Create(categories)),
            ("Index", NivaraColumn.Create(Enumerable.Range(0, 2500).ToArray())));
        try
        {
            NivaraParquetWriter.WriteParquet(
                frame,
                path,
                ParquetWriteOptions.Default.With(rowGroupSize: 1000).WithDictionaryEncoding());
        }
        finally
        {
            frame.Dispose();
        }

        return path;
    }
}

using Nivara;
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
}

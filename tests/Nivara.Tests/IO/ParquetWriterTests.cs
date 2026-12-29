using Nivara.IO;
using NUnit.Framework;

namespace Nivara.Tests.IO;

[TestFixture]
public class ParquetWriterTests
{
    [Test]
    public void WriteParquet_WithValidFrame_CreatesFile()
    {
        // Arrange
        var intColumn = NivaraColumn.Create(new[] { 1, 2, 3, 4, 5 });
        var stringColumn = NivaraColumn.Create(new[] { "a", "b", "c", "d", "e" });
        var frame = NivaraFrame.Create(
            ("IntColumn", intColumn),
            ("StringColumn", stringColumn)
        );

        var tempFile = Path.GetTempFileName();
        var options = ParquetWriteOptions.Default.With(validateSchema: true);

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquet(frame, tempFile, options));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public async Task WriteParquetAsync_WithValidFrame_CreatesFile()
    {
        // Arrange
        var doubleColumn = NivaraColumn.Create(new[] { 1.1, 2.2, 3.3 });
        var boolColumn = NivaraColumn.Create(new[] { true, false, true });
        var frame = NivaraFrame.Create(
            ("DoubleColumn", doubleColumn),
            ("BoolColumn", boolColumn)
        );

        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert - should not throw
            await Assert.DoesNotThrowAsync(async () => await NivaraParquetWriter.WriteParquetAsync(frame, tempFile));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithEmptyFrame_CreatesValidFile()
    {
        // Arrange
        var emptyColumn = NivaraColumn.Create(Array.Empty<int>());
        var frame = NivaraFrame.Create(("EmptyColumn", emptyColumn));

        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquet(frame, tempFile));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithNullFrame_ThrowsArgumentNullException()
    {
        // Arrange
        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert
            Assert.Throws<ArgumentNullException>(() => NivaraParquetWriter.WriteParquet(null!, tempFile));
        }
        finally
        {
            // Cleanup
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithNullFilePath_ThrowsArgumentNullException()
    {
        // Arrange
        var column = NivaraColumn.Create(new[] { 1, 2, 3 });
        var frame = NivaraFrame.Create(("TestColumn", column));

        try
        {
            // Act & Assert
            Assert.Throws<ArgumentNullException>(() => NivaraParquetWriter.WriteParquet(frame, (string)null!));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
        }
    }

    [Test]
    public void WriteParquet_WithStream_WritesSuccessfully()
    {
        // Arrange
        var longColumn = NivaraColumn.Create(new[] { 100L, 200L, 300L });
        var frame = NivaraFrame.Create(("LongColumn", longColumn));

        using var stream = new MemoryStream();
        var options = ParquetWriteOptions.Default;

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquet(frame, stream, options));

            // Verify data was written
            Assert.That(stream.Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
        }
    }

    [Test]
    public void WriteParquetBatch_WithMultipleFrames_WritesSuccessfully()
    {
        // Arrange
        var frame1 = NivaraFrame.Create(
            ("IntColumn", NivaraColumn.Create(new[] { 1, 2 })),
            ("StringColumn", NivaraColumn.Create(new[] { "a", "b" }))
        );

        var frame2 = NivaraFrame.Create(
            ("IntColumn", NivaraColumn.Create(new[] { 3, 4 })),
            ("StringColumn", NivaraColumn.Create(new[] { "c", "d" }))
        );

        var frames = new[] { frame1, frame2 };
        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquetBatch(frames, tempFile));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame1.Dispose();
            frame2.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquetBatch_WithIncompatibleSchemas_ThrowsDataSchemaValidationException()
    {
        // Arrange
        var frame1 = NivaraFrame.Create(
            ("IntColumn", NivaraColumn.Create(new[] { 1, 2 }))
        );

        var frame2 = NivaraFrame.Create(
            ("StringColumn", NivaraColumn.Create(new[] { "a", "b" }))
        );

        var frames = new[] { frame1, frame2 };
        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert
            Assert.Throws<DataSchemaValidationException>(() => NivaraParquetWriter.WriteParquetBatch(frames, tempFile));
        }
        finally
        {
            // Cleanup
            frame1.Dispose();
            frame2.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithNullableValues_HandlesNullsCorrectly()
    {
        // Arrange
        var nullableIntArray = new int?[] { 1, null, 3, null, 5 };
        var intColumn = NivaraColumn.CreateFromNullable(nullableIntArray);

        var stringArray = new string[] { "a", null!, "c", null!, "e" };
        var stringColumn = NivaraColumn.Create(stringArray);

        var frame = NivaraFrame.Create(
            ("NullableIntColumn", intColumn),
            ("NullableStringColumn", stringColumn)
        );

        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquet(frame, tempFile));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithDateTimeColumn_WritesSuccessfully()
    {
        // Arrange
        var dateTimeColumn = NivaraColumn.Create(new[]
        {
            new DateTime(2023, 1, 1),
            new DateTime(2023, 6, 15),
            new DateTime(2023, 12, 31)
        });

        var frame = NivaraFrame.Create(("DateTimeColumn", dateTimeColumn));
        var tempFile = Path.GetTempFileName();

        try
        {
            // Act & Assert - should not throw
            Assert.DoesNotThrow(() => NivaraParquetWriter.WriteParquet(frame, tempFile));

            // Verify file was created
            Assert.That(File.Exists(tempFile), Is.True);
            Assert.That(new FileInfo(tempFile).Length, Is.GreaterThan(0));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public async Task WriteParquet_WithSmallRowGroupSize_WritesMultipleRowGroupsAndRoundTrips()
    {
        // Arrange
        var values = Enumerable.Range(0, 2500).Select(i => i * 2).ToArray();
        var frame = NivaraFrame.Create(("Index", NivaraColumn.Create(values)));
        var tempFile = Path.GetTempFileName();

        try
        {
            // Act
            NivaraParquetWriter.WriteParquet(frame, tempFile, ParquetWriteOptions.Default.With(rowGroupSize: 1000));

            // Assert - file contains one row group per 1000 rows
            using var fileStream = new FileStream(tempFile, FileMode.Open, FileAccess.Read);
            await using var parquetReader = await Parquet.ParquetReader.CreateAsync(fileStream);
            Assert.That(parquetReader.RowGroupCount, Is.EqualTo(3));

            // All row groups round-trip through the Nivara reader
            var roundTrip = NivaraParquetReader.ReadParquet(tempFile);
            Assert.That(roundTrip.RowCount, Is.EqualTo(2500));
            Assert.That(roundTrip.GetColumn<int>("Index")[2499], Is.EqualTo(4998));
            Assert.That(roundTrip.GetColumn<int>("Index")[1000], Is.EqualTo(2000));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(tempFile))
                File.Delete(tempFile);
        }
    }

    [Test]
    public void WriteParquet_WithGzipCompression_RoundTripsAndCompresses()
    {
        // Arrange
        var strings = Enumerable.Range(0, 5000).Select(i => $"row-{i % 50}").ToArray();
        var frame = NivaraFrame.Create(("Name", NivaraColumn.Create(strings)));
        var gzipFile = Path.GetTempFileName();
        var noneFile = Path.GetTempFileName();

        try
        {
            // Act
            NivaraParquetWriter.WriteParquet(frame, gzipFile, ParquetWriteOptions.Default.With(compression: ParquetCompression.Gzip));
            NivaraParquetWriter.WriteParquet(frame, noneFile, ParquetWriteOptions.Default.With(compression: ParquetCompression.None));

            // Assert - data round-trips under the configured compression
            var roundTrip = NivaraParquetReader.ReadParquet(gzipFile);
            Assert.That(roundTrip.RowCount, Is.EqualTo(5000));
            Assert.That(roundTrip.GetColumn<string>("Name")[123], Is.EqualTo(strings[123]));

            // Gzip should compress the repetitive data better than no compression
            Assert.That(new FileInfo(gzipFile).Length, Is.LessThan(new FileInfo(noneFile).Length));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(gzipFile))
                File.Delete(gzipFile);
            if (File.Exists(noneFile))
                File.Delete(noneFile);
        }
    }

    [Test]
    public async Task WriteParquet_WithDictionaryEncoding_EncodesLowCardinalityStringsOnly()
    {
        // Arrange
        var categories = Enumerable.Range(0, 5000).Select(i => $"category-{i % 8}").ToArray();
        var traces = Enumerable.Range(0, 5000).Select(i => $"trace-{i:D8}").ToArray();
        var frame = NivaraFrame.Create(
            ("Category", NivaraColumn.Create(categories)),
            ("Trace", NivaraColumn.Create(traces)));
        var plainFile = Path.GetTempFileName();
        var dictionaryFile = Path.GetTempFileName();

        try
        {
            // Act
            NivaraParquetWriter.WriteParquet(frame, plainFile);
            NivaraParquetWriter.WriteParquet(frame, dictionaryFile, ParquetWriteOptions.Default.WithDictionaryEncoding());

            // Assert - dictionary-enabled file is smaller and marks only the low-cardinality column
            Assert.That(new FileInfo(dictionaryFile).Length, Is.LessThan(new FileInfo(plainFile).Length));
            await using (var plainStream = new FileStream(plainFile, FileMode.Open, FileAccess.Read))
            await using (var plainReader = await Parquet.ParquetReader.CreateAsync(plainStream))
            {
                var plainMeta = plainReader.Metadata!.RowGroups![0].Columns![0].MetaData!;
                Assert.That(plainMeta.Encodings, Does.Not.Contain(Parquet.Meta.Encoding.PLAIN_DICTIONARY));
            }

            await using (var dictStream = new FileStream(dictionaryFile, FileMode.Open, FileAccess.Read))
            await using (var dictReader = await Parquet.ParquetReader.CreateAsync(dictStream))
            {
                var columns = dictReader.Metadata!.RowGroups![0].Columns!;
                Assert.That(columns[0].MetaData!.Encodings, Does.Contain(Parquet.Meta.Encoding.PLAIN_DICTIONARY));
                Assert.That(columns[1].MetaData!.Encodings, Does.Not.Contain(Parquet.Meta.Encoding.PLAIN_DICTIONARY));
            }

            using var roundTrip = NivaraParquetReader.ReadParquet(dictionaryFile);
            Assert.That(roundTrip.RowCount, Is.EqualTo(5000));
            Assert.That(roundTrip.GetColumn<string>("Category")[4321], Is.EqualTo(categories[4321]));
            Assert.That(roundTrip.GetColumn<string>("Trace")[4321], Is.EqualTo(traces[4321]));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(plainFile))
                File.Delete(plainFile);
            if (File.Exists(dictionaryFile))
                File.Delete(dictionaryFile);
        }
    }

    [Test]
    public void With_AfterDictionaryEncoding_PreservesDictionaryEncoding()
    {
        var options = ParquetWriteOptions.Default.WithDictionaryEncoding().With(rowGroupSize: 500);
        Assert.That(options.DictionaryEncoding, Is.True);
        Assert.That(options.RowGroupSize, Is.EqualTo(500));
        Assert.That(options.WithDictionaryEncoding(false).DictionaryEncoding, Is.False);
    }

    [Test]
    public void WriteParquet_WithWriteMetadataDisabled_DoesNotRestoreExtendedTypes()
    {
        // Arrange
        var halfValues = new Half[] { (Half)1.5f, (Half)2.5f, (Half)3.5f };
        var frame = NivaraFrame.Create(("Measurement", NivaraColumn.Create(halfValues)));
        var noMetadataFile = Path.GetTempFileName();
        var withMetadataFile = Path.GetTempFileName();

        try
        {
            // Act
            NivaraParquetWriter.WriteParquet(frame, noMetadataFile, ParquetWriteOptions.Default.With(writeMetadata: false));
            NivaraParquetWriter.WriteParquet(frame, withMetadataFile);

            // Assert - without metadata the widened on-disk representation is read back
            var noMetadata = NivaraParquetReader.ReadParquet(noMetadataFile);
            Assert.That(noMetadata.Schema.GetColumnType("Measurement"), Is.EqualTo(typeof(float)));

            // With default metadata the original CLR type is restored
            var withMetadata = NivaraParquetReader.ReadParquet(withMetadataFile);
            Assert.That(withMetadata.Schema.GetColumnType("Measurement"), Is.EqualTo(typeof(Half)));
            Assert.That(withMetadata.GetColumn<Half>("Measurement")[0], Is.EqualTo((Half)1.5f));
        }
        finally
        {
            // Cleanup
            frame.Dispose();
            if (File.Exists(noMetadataFile))
                File.Delete(noMetadataFile);
            if (File.Exists(withMetadataFile))
                File.Delete(withMetadataFile);
        }
    }
}

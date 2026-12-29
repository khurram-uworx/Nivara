using Nivara.Helpers;
using Nivara.Storage;
using Parquet.Schema;

namespace Nivara.IO;

/// <summary>
/// Provides functionality for writing Nivara data structures to Parquet files
/// </summary>
/// <remarks>
/// This class supports both file-based and stream-based writing operations,
/// with configurable compression and row group sizes for optimal performance.
/// </remarks>
public static class NivaraParquetWriter
{
    /// <summary>
    /// Writes a NivaraFrame to a Parquet file asynchronously
    /// </summary>
    /// <param name="frame">The NivaraFrame to write</param>
    /// <param name="filePath">The path where the Parquet file will be created</param>
    /// <param name="options">Optional Parquet writing options</param>
    /// <param name="cancellationToken">Token to cancel the operation</param>
    /// <exception cref="ArgumentNullException">Thrown when frame or filePath is null</exception>
    /// <exception cref="NivaraIOException">Thrown when file writing fails</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled</exception>
    public static async Task WriteParquetAsync(NivaraFrame frame, string filePath, ParquetWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);

        options ??= ParquetWriteOptions.Default;

        try
        {
            using var fileStream = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            await WriteParquetAsync(frame, fileStream, options, cancellationToken);
        }
        catch (Exception ex) when (ex is not NivaraIOException)
        {
            throw new NivaraIOException($"Failed to write Parquet file: {ex.Message}", ex)
            {
                FilePath = filePath,
                OperationContext = "ParquetWriter.WriteParquetAsync"
            };
        }
    }

    /// <summary>
    /// Writes a NivaraFrame to a Parquet stream asynchronously
    /// </summary>
    /// <param name="frame">The NivaraFrame to write</param>
    /// <param name="stream">The stream to write the Parquet data to</param>
    /// <param name="options">Optional Parquet writing options</param>
    /// <param name="cancellationToken">Token to cancel the operation</param>
    /// <exception cref="ArgumentNullException">Thrown when frame or stream is null</exception>
    /// <exception cref="NivaraIOException">Thrown when stream writing fails</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled</exception>
    public static async Task WriteParquetAsync(NivaraFrame frame, Stream stream, ParquetWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);

        options ??= ParquetWriteOptions.Default;

        try
        {
            if (frame.ColumnCount == 0)
            {
                await WriteEmptyParquetFile(stream, cancellationToken);
                return;
            }

            if (options.ValidateSchema)
            {
                ValidateFrameSchema(frame);
            }

            await ConvertNivaraFrameToParquet(frame, stream, options, cancellationToken);
        }
        catch (Exception ex) when (ex is not NivaraIOException and not UnsupportedTypeException and not DataSchemaValidationException)
        {
            throw new NivaraIOException($"Failed to write Parquet stream: {ex.Message}", ex)
            {
                OperationContext = "ParquetWriter.WriteParquetAsync"
            };
        }
    }

    /// <summary>
    /// Writes a NivaraFrame to a Parquet file synchronously
    /// </summary>
    /// <param name="frame">The NivaraFrame to write</param>
    /// <param name="filePath">The path where the Parquet file will be created</param>
    /// <param name="options">Optional Parquet writing options</param>
    public static void WriteParquet(NivaraFrame frame, string filePath, ParquetWriteOptions? options = null)
    {
        WriteParquetAsync(frame, filePath, options).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Writes a NivaraFrame to a Parquet stream synchronously
    /// </summary>
    /// <param name="frame">The NivaraFrame to write</param>
    /// <param name="stream">The stream to write the Parquet data to</param>
    /// <param name="options">Optional Parquet writing options</param>
    public static void WriteParquet(NivaraFrame frame, Stream stream, ParquetWriteOptions? options = null)
    {
        WriteParquetAsync(frame, stream, options).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Writes multiple NivaraFrames to a single Parquet file asynchronously
    /// </summary>
    /// <param name="frames">The NivaraFrames to write</param>
    /// <param name="filePath">The path where the Parquet file will be created</param>
    /// <param name="options">Optional Parquet writing options</param>
    /// <param name="cancellationToken">Token to cancel the operation</param>
    /// <exception cref="ArgumentNullException">Thrown when frames or filePath is null</exception>
    /// <exception cref="DataSchemaValidationException">Thrown when frames have incompatible schemas</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled</exception>
    public static async Task WriteParquetBatchAsync(IEnumerable<NivaraFrame> frames, string filePath, ParquetWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(filePath);

        options ??= ParquetWriteOptions.Default;

        try
        {
            using var fileStream = new FileStream(filePath, FileMode.Create, FileAccess.Write);
            await WriteParquetBatchAsync(frames, fileStream, options, cancellationToken);
        }
        catch (Exception ex) when (ex is not NivaraIOException and not DataSchemaValidationException)
        {
            throw new NivaraIOException($"Failed to write Parquet batch file: {ex.Message}", ex)
            {
                FilePath = filePath,
                OperationContext = "ParquetWriter.WriteParquetBatchAsync"
            };
        }
    }

    /// <summary>
    /// Writes multiple NivaraFrames to a Parquet stream asynchronously
    /// </summary>
    /// <param name="frames">The NivaraFrames to write</param>
    /// <param name="stream">The stream to write the Parquet data to</param>
    /// <param name="options">Optional Parquet writing options</param>
    /// <param name="cancellationToken">Token to cancel the operation</param>
    /// <exception cref="ArgumentNullException">Thrown when frames or stream is null</exception>
    /// <exception cref="DataSchemaValidationException">Thrown when frames have incompatible schemas</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled</exception>
    public static async Task WriteParquetBatchAsync(IEnumerable<NivaraFrame> frames, Stream stream, ParquetWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(stream);

        options ??= ParquetWriteOptions.Default;

        var frameList = frames.ToList();
        if (frameList.Count == 0)
        {
            await WriteEmptyParquetFile(stream, cancellationToken);
            return;
        }

        if (frameList.Count == 1)
        {
            await WriteParquetAsync(frameList[0], stream, options, cancellationToken);
            return;
        }

        // Validate schema compatibility
        if (options.ValidateSchema)
        {
            ValidateFrameSchemaCompatibility(frameList);
        }

        // Concatenate frames and write as single frame
        var concatenatedFrame = ConcatenateFrames(frameList);
        try
        {
            await WriteParquetAsync(concatenatedFrame, stream, options, cancellationToken);
        }
        finally
        {
            concatenatedFrame.Dispose();
        }
    }

    /// <summary>
    /// Writes multiple NivaraFrames to a single Parquet file synchronously
    /// </summary>
    /// <param name="frames">The NivaraFrames to write</param>
    /// <param name="filePath">The path where the Parquet file will be created</param>
    /// <param name="options">Optional Parquet writing options</param>
    public static void WriteParquetBatch(IEnumerable<NivaraFrame> frames, string filePath, ParquetWriteOptions? options = null)
    {
        WriteParquetBatchAsync(frames, filePath, options).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Writes multiple NivaraFrames to a Parquet stream synchronously
    /// </summary>
    /// <param name="frames">The NivaraFrames to write</param>
    /// <param name="stream">The stream to write the Parquet data to</param>
    /// <param name="options">Optional Parquet writing options</param>
    public static void WriteParquetBatch(IEnumerable<NivaraFrame> frames, Stream stream, ParquetWriteOptions? options = null)
    {
        WriteParquetBatchAsync(frames, stream, options).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Writes an empty Parquet file with a dummy column
    /// </summary>
    private static async Task WriteEmptyParquetFile(Stream stream, CancellationToken cancellationToken = default)
    {
        // Parquet requires at least one field, so create a dummy field for empty frames
        var dummyField = new DataField<int>("_empty");
        var emptySchema = new ParquetSchema(dummyField);

        await using var emptyWriter = await Parquet.ParquetWriter.CreateAsync(emptySchema, stream);
        using var emptyRowGroup = emptyWriter.CreateRowGroup();
        await emptyRowGroup.WriteAsync<int>(dummyField, Array.Empty<int>(), null, null, cancellationToken);
    }

    /// <summary>
    /// Validates that a frame's schema is compatible with Parquet format
    /// </summary>
    private static void ValidateFrameSchema(NivaraFrame frame)
    {
        var unsupportedColumns = new List<string>();

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var columnName = frame.ColumnNames[i];
            var columnType = frame.Schema.GetColumnType(columnName);

            if (!TypeMapper.IsParquetSupported(columnType))
            {
                unsupportedColumns.Add($"{columnName} ({columnType.Name})");
            }
        }

        if (unsupportedColumns.Count > 0)
        {
            var supportedTypes = string.Join(", ", TypeMapper.GetSupportedTypes().Select(t => t.Name));
            throw new DataSchemaValidationException(
                $"Frame contains unsupported column types for Parquet: {string.Join(", ", unsupportedColumns)}. " +
                $"Supported types: {supportedTypes}")
            {
                ExpectedSchema = $"Columns with types: {supportedTypes}",
                ActualSchema = $"Columns with types: {string.Join(", ", unsupportedColumns)}"
            };
        }
    }

    /// <summary>
    /// Validates that multiple frames have compatible schemas
    /// </summary>
    private static void ValidateFrameSchemaCompatibility(List<NivaraFrame> frames)
    {
        if (frames.Count <= 1) return;

        var firstFrame = frames[0];
        for (int i = 1; i < frames.Count; i++)
        {
            var currentFrame = frames[i];

            if (!AreFramesSchemaCompatible(firstFrame, currentFrame))
            {
                throw new DataSchemaValidationException(
                    $"Frame {i} has incompatible schema with the first frame. All frames must have the same column names and types.")
                {
                    ExpectedSchema = GetFrameSchemaDescription(firstFrame),
                    ActualSchema = GetFrameSchemaDescription(currentFrame)
                };
            }
        }
    }

    /// <summary>
    /// Creates a Parquet DataField with explicit nullability based on actual column data
    /// </summary>
    private static DataField CreateParquetFieldWithNullability(string name, Type clrType, bool hasNulls)
    {
        ArgumentNullException.ThrowIfNull(name);
        ArgumentNullException.ThrowIfNull(clrType);

        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Field name cannot be empty or whitespace", nameof(name));

        // Handle nullable types
        var actualType = Nullable.GetUnderlyingType(clrType) ?? clrType;

        // For value types, use hasNulls to determine nullability
        // For reference types, they are inherently nullable
        var isNullable = hasNulls || !actualType.IsValueType;

        return TypeMapper.CreateParquetField(name, actualType, isNullable);
    }

    /// <summary>
    /// Builds the file-level metadata that preserves the original CLR type of extended-domain
    /// columns. Without it, a widened representation (e.g. <see cref="Half"/> as
    /// <see cref="float"/>) would read back as the widened type.
    /// </summary>
    private static Dictionary<string, string> BuildClrTypeMetadata(NivaraFrame frame)
    {
        var metadata = new Dictionary<string, string>();

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var columnName = frame.ColumnNames[i];
            var columnType = frame.Schema.GetColumnType(columnName);
            if (TypeMapper.IsExtendedDomainType(columnType))
            {
                var storedType = Nullable.GetUnderlyingType(columnType) ?? columnType;
                metadata[TypeMapper.GetClrTypeMetadataKey(columnName)] = storedType.FullName!;
            }
        }

        return metadata;
    }

    /// <summary>
    /// Checks if two frames have compatible schemas
    /// </summary>
    private static bool AreFramesSchemaCompatible(NivaraFrame frame1, NivaraFrame frame2)
    {
        if (frame1.ColumnCount != frame2.ColumnCount)
            return false;

        for (int i = 0; i < frame1.ColumnCount; i++)
        {
            if (!string.Equals(frame1.ColumnNames[i], frame2.ColumnNames[i], StringComparison.OrdinalIgnoreCase) ||
                frame1.Schema.GetColumnType(frame1.ColumnNames[i]) != frame2.Schema.GetColumnType(frame2.ColumnNames[i]))
            {
                return false;
            }
        }

        return true;
    }

    /// <summary>
    /// Gets a description of a frame's schema for error messages
    /// </summary>
    private static string GetFrameSchemaDescription(NivaraFrame frame)
    {
        var columns = new List<string>();
        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var columnName = frame.ColumnNames[i];
            var columnType = frame.Schema.GetColumnType(columnName);
            columns.Add($"{columnName}:{columnType.Name}");
        }
        return $"[{string.Join(", ", columns)}]";
    }

    /// <summary>
    /// Maps a <see cref="ParquetCompression"/> value to the Parquet.Net compression method
    /// </summary>
    private static Parquet.CompressionMethod MapCompression(ParquetCompression compression)
    {
        return compression switch
        {
            ParquetCompression.None => Parquet.CompressionMethod.None,
            ParquetCompression.Snappy => Parquet.CompressionMethod.Snappy,
            ParquetCompression.Gzip => Parquet.CompressionMethod.Gzip,
            ParquetCompression.Lzo => Parquet.CompressionMethod.Lzo,
            ParquetCompression.Brotli => Parquet.CompressionMethod.Brotli,
            ParquetCompression.LZ4 => Parquet.CompressionMethod.LZ4,
            ParquetCompression.Zstd => Parquet.CompressionMethod.Zstd,
            ParquetCompression.Lz4Raw => Parquet.CompressionMethod.Lz4Raw,
            _ => throw new ArgumentOutOfRangeException(nameof(compression), compression, "Unsupported Parquet compression method")
        };
    }

    /// <summary>
    /// Creates a sliced copy of an array for a single row group
    /// </summary>
    private static Array SliceArray(Array source, int start, int count)
    {
        var elementType = source.GetType().GetElementType()!;
        var slice = Array.CreateInstance(elementType, count);
        if (count > 0)
            Array.Copy(source, start, slice, 0, count);
        return slice;
    }

    /// <summary>
    /// Converts a NivaraFrame to Parquet format using the Parquet.Net API
    /// </summary>
    private static async Task ConvertNivaraFrameToParquet(NivaraFrame frame, Stream stream, ParquetWriteOptions options, CancellationToken cancellationToken)
    {
        // Create Parquet schema
        var fields = new List<DataField>();

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var columnName = frame.ColumnNames[i];
            var columnType = frame.Schema.GetColumnType(columnName);
            var column = frame.GetColumn(columnName);

            // Check if the column actually has nulls to determine nullability
            var hasNulls = column.HasNulls;
            var field = CreateParquetFieldWithNullability(columnName, columnType, hasNulls);
            fields.Add(field);
        }

        var schema = new ParquetSchema(fields.ToArray());

        // Create Parquet writer with the configured compression
        var parquetOptions = new Parquet.ParquetOptions
        {
            CompressionMethod = MapCompression(options.Compression)
        };

        if (options.DictionaryEncoding)
        {
            foreach (var field in fields)
            {
                var elementType = Nullable.GetUnderlyingType(field.ClrType) ?? field.ClrType;
                if (TypeMapper.IsStringType(elementType))
                    parquetOptions.ColumnEncodingHints[field.Path.ToString()!] = Parquet.EncodingHint.Dictionary;
            }
        }

        await using var parquetWriter = await Parquet.ParquetWriter.CreateAsync(schema, stream, parquetOptions);

        // Preserve the original CLR type of extended-domain columns so a round-trip can
        // restore the typed column (e.g. Half is stored as float on disk). Gated by
        // WriteMetadata so callers can opt out of the metadata attachment.
        if (options.WriteMetadata)
        {
            var clrTypeMetadata = BuildClrTypeMetadata(frame);
            if (clrTypeMetadata.Count > 0)
                parquetWriter.CustomMetadata = clrTypeMetadata;
        }

        // Extract each column's data once, then slice per row group
        var columnData = new Array[frame.ColumnCount];
        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var columnName = frame.ColumnNames[i];
            var columnType = frame.Schema.GetColumnType(columnName);
            columnData[i] = ExtractColumnDataArray(frame, columnName, columnType);
        }

        var rowGroupSize = Math.Max(1, options.RowGroupSize);
        var rowGroupCount = Math.Max(1, (frame.RowCount + rowGroupSize - 1) / rowGroupSize);

        for (int rg = 0; rg < rowGroupCount; rg++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            using var rowGroupWriter = parquetWriter.CreateRowGroup();

            var start = rg * rowGroupSize;
            var count = Math.Min(rowGroupSize, Math.Max(0, frame.RowCount - start));

            for (int i = 0; i < frame.ColumnCount; i++)
            {
                var columnName = frame.ColumnNames[i];
                var field = fields[i];

                try
                {
                    var slice = SliceArray(columnData[i], start, count);
                    await WriteParquetColumnAsync(rowGroupWriter, field, slice, cancellationToken);
                }
                catch (Exception ex)
                {
                    throw new DataCorruptionException($"Failed to write column '{columnName}': {ex.Message}", ex)
                    {
                        AffectedColumns = new[] { columnName },
                        AffectedRowRange = new Range(start, start + count)
                    };
                }
            }
        }
    }

    private static Task WriteParquetColumnAsync(Parquet.ParquetRowGroupWriter rowGroupWriter, DataField field, Array columnData, CancellationToken cancellationToken)
    {
        var elementType = Nullable.GetUnderlyingType(field.ClrType) ?? field.ClrType;

        if (TypeMapper.IsStringType(elementType))
            return rowGroupWriter.WriteAsync(field, (string[])columnData, null);

        // Dispatch on the DataField element type rather than the array runtime type:
        // .NET 10 treats same-width signed/unsigned primitive arrays (long[]/ulong[],
        // int[]/uint[], short[]/ushort[], byte[]/sbyte[]) as type-equivalent in pattern
        // matching, so a runtime-type switch would pick the wrong WriteAsync<T> arm.
        return elementType switch
        {
            Type t when t == typeof(bool) => WriteParquetColumnTypedAsync<bool>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(byte) => WriteParquetColumnTypedAsync<byte>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(sbyte) => WriteParquetColumnTypedAsync<sbyte>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(short) => WriteParquetColumnTypedAsync<short>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(ushort) => WriteParquetColumnTypedAsync<ushort>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(int) => WriteParquetColumnTypedAsync<int>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(uint) => WriteParquetColumnTypedAsync<uint>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(long) => WriteParquetColumnTypedAsync<long>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(ulong) => WriteParquetColumnTypedAsync<ulong>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(float) => WriteParquetColumnTypedAsync<float>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(double) => WriteParquetColumnTypedAsync<double>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(decimal) => WriteParquetColumnTypedAsync<decimal>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(DateTime) => WriteParquetColumnTypedAsync<DateTime>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(DateOnly) => WriteParquetColumnTypedAsync<DateOnly>(rowGroupWriter, field, columnData, cancellationToken),
            Type t when t == typeof(Guid) => WriteParquetColumnTypedAsync<Guid>(rowGroupWriter, field, columnData, cancellationToken),
            _ => throw new UnsupportedTypeException(elementType, TypeMapper.GetTypeSuggestions(elementType))
        };
    }

    private static Task WriteParquetColumnTypedAsync<T>(Parquet.ParquetRowGroupWriter rowGroupWriter, DataField field, Array columnData, CancellationToken cancellationToken)
        where T : struct
    {
        if (field.IsNullable)
            return rowGroupWriter.WriteAsync<T>(field, (T?[])columnData, null, null, cancellationToken);

        return rowGroupWriter.WriteAsync<T>(field, (T[])columnData, null, null, cancellationToken);
    }

    /// <summary>
    /// Extracts column data from a NivaraFrame as an Array for Parquet writing
    /// </summary>
    private static Array ExtractColumnDataArray(NivaraFrame frame, string columnName, Type columnType)
    {
        // Handle nullable types by extracting the underlying type
        var actualType = Nullable.GetUnderlyingType(columnType) ?? columnType;
        var column = frame.GetColumn(columnName);

        return actualType switch
        {
            Type t when t == typeof(bool) => ExtractColumnDataArrayTyped<bool>(frame, columnName, column.HasNulls),
            Type t when t == typeof(int) => ExtractColumnDataArrayTyped<int>(frame, columnName, column.HasNulls),
            Type t when t == typeof(long) => ExtractColumnDataArrayTyped<long>(frame, columnName, column.HasNulls),
            Type t when t == typeof(float) => ExtractColumnDataArrayTyped<float>(frame, columnName, column.HasNulls),
            Type t when t == typeof(double) => ExtractColumnDataArrayTyped<double>(frame, columnName, column.HasNulls),
            Type t when t == typeof(DateTime) => ExtractColumnDataArrayTyped<DateTime>(frame, columnName, column.HasNulls),
            Type t when t == typeof(byte) => ExtractColumnDataArrayTyped<byte>(frame, columnName, column.HasNulls),
            Type t when t == typeof(short) => ExtractColumnDataArrayTyped<short>(frame, columnName, column.HasNulls),
            Type t when t == typeof(uint) => ExtractColumnDataArrayTyped<uint>(frame, columnName, column.HasNulls),
            Type t when t == typeof(ulong) => ExtractColumnDataArrayTyped<ulong>(frame, columnName, column.HasNulls),
            Type t when t == typeof(ushort) => ExtractColumnDataArrayTyped<ushort>(frame, columnName, column.HasNulls),
            Type t when t == typeof(sbyte) => ExtractColumnDataArrayTyped<sbyte>(frame, columnName, column.HasNulls),
            Type t when t == typeof(decimal) => ExtractColumnDataArrayTyped<decimal>(frame, columnName, column.HasNulls),
            Type t when t == typeof(DateOnly) => ExtractColumnDataArrayTyped<DateOnly>(frame, columnName, column.HasNulls),
            Type t when t == typeof(Guid) => ExtractColumnDataArrayTyped<Guid>(frame, columnName, column.HasNulls),
            // Extended-domain types use a lossless widened on-disk representation
            Type t when t == typeof(TimeOnly) => ExtractConvertedColumnDataArray<TimeOnly, long>(frame, columnName, static v => v.Ticks * 100L),
            Type t when t == typeof(Half) => ExtractConvertedColumnDataArray<Half, float>(frame, columnName, static v => (float)v),
            Type t when t == typeof(nint) => ExtractConvertedColumnDataArray<nint, long>(frame, columnName, static v => v),
            Type t when t == typeof(nuint) => ExtractConvertedColumnDataArray<nuint, ulong>(frame, columnName, static v => v),
            Type t when t == typeof(char) => ExtractConvertedColumnDataArray<char, ushort>(frame, columnName, static v => v),
            Type t when t == typeof(DateTimeOffset) => ExtractConvertedColumnDataArray<DateTimeOffset, DateTime>(frame, columnName, static v => v.UtcDateTime),
            Type t when t == typeof(TimeSpan) => ExtractConvertedColumnDataArray<TimeSpan, long>(frame, columnName, static v => v.Ticks),
            Type t when t == typeof(string) => ExtractStringColumnDataArray(frame, columnName),
            _ => throw new UnsupportedTypeException(actualType, TypeMapper.GetTypeSuggestions(actualType))
        };
    }

    /// <summary>
    /// Extracts a column into its on-disk (widened) representation for Parquet writing,
    /// preserving null positions. Used by the extended CLR domain types.
    /// </summary>
    private static Array ExtractConvertedColumnDataArray<TSource, TTarget>(
        NivaraFrame frame, string columnName, Func<TSource, TTarget> convert)
        where TSource : struct
        where TTarget : struct
    {
        var column = frame.GetColumn<TSource>(columnName);
        if (!column.HasNulls)
            return CopyConverted(column, convert);

        var values = new TTarget?[column.Length];
        var offset = 0;
        ForEachStorage(column, storage =>
        {
            var data = storage.Data.Span;
            var mask = storage.NullMask;
            for (int i = 0; i < data.Length; i++)
                values[offset + i] = mask.Length > 0 && mask[i] ? null : convert(data[i]);
            offset += data.Length;
        });
        return values;
    }

    /// <summary>
    /// Extracts typed column data from a NivaraFrame as an array for Parquet writing.
    /// Copies each chunk span. Does not materialise a chunked column.
    /// </summary>
    private static Array ExtractColumnDataArrayTyped<T>(NivaraFrame frame, string columnName, bool hasNulls) where T : struct
    {
        var column = frame.GetColumn<T>(columnName);
        if (!hasNulls)
            return CopyValues(column);

        var values = new T?[column.Length];
        var offset = 0;
        ForEachStorage(column, storage =>
        {
            var data = storage.Data.Span;
            var mask = storage.NullMask;
            if (mask.Length == 0)
            {
                for (int i = 0; i < data.Length; i++)
                    values[offset + i] = data[i];
            }
            else
            {
                for (int i = 0; i < data.Length; i++)
                    values[offset + i] = mask[i] ? null : data[i];
            }

            offset += data.Length;
        });
        return values;
    }

    /// <summary>
    /// Extracts string column data from a NivaraFrame as a string array.
    /// A null stays null, not empty string. Does not materialise a chunked column.
    /// </summary>
    private static Array ExtractStringColumnDataArray(NivaraFrame frame, string columnName)
    {
        var column = frame.GetColumn<string>(columnName);
        var values = new string[column.Length];
        var offset = 0;
        ForEachStorage(column, storage =>
        {
            var data = storage.Data.Span;
            var mask = storage.NullMask;
            if (mask.Length == 0)
                data.CopyTo(values.AsSpan(offset, data.Length));
            else
            {
                for (int i = 0; i < data.Length; i++)
                    values[offset + i] = mask[i] ? null! : data[i];
            }

            offset += data.Length;
        });
        return values;
    }

    static T[] CopyValues<T>(NivaraColumn<T> column)
    {
        var values = new T[column.Length];
        var offset = 0;
        ForEachStorage(column, storage =>
        {
            var data = storage.Data.Span;
            data.CopyTo(values.AsSpan(offset, data.Length));
            offset += data.Length;
        });
        return values;
    }

    static TTarget[] CopyConverted<TSource, TTarget>(NivaraColumn<TSource> column, Func<TSource, TTarget> convert)
        where TSource : struct
        where TTarget : struct
    {
        var values = new TTarget[column.Length];
        var offset = 0;
        ForEachStorage(column, storage =>
        {
            var data = storage.Data.Span;
            for (int i = 0; i < data.Length; i++)
                values[offset + i] = convert(data[i]);
            offset += data.Length;
        });
        return values;
    }

    static void ForEachStorage<T>(NivaraColumn<T> column, Action<ColumnStorage<T>> visit)
    {
        if (column.Storage is ChunkedColumn<T> chunked)
        {
            foreach (var chunk in chunked.ChunkStorages)
                visit(chunk);
            return;
        }

        if (column.Storage is ColumnStorage<T> flat)
        {
            visit(flat);
            return;
        }

        throw new InvalidOperationException(
            $"Cannot extract column storage of runtime type {column.Storage.GetType().Name}.");
    }

    /// <summary>
    /// Concatenates multiple NivaraFrames into a single frame, preserving each frame's column storage as a chunk.
    /// </summary>
    internal static NivaraFrame ConcatenateFrames(List<NivaraFrame> frames)
    {
        if (frames.Count == 0)
            throw new ArgumentException("Cannot concatenate empty frame list");

        if (frames.Count == 1)
            return frames[0];

        var firstFrame = frames[0];
        var concatenatedColumns = new List<(string Name, IColumn Column)>();

        for (int columnIndex = 0; columnIndex < firstFrame.ColumnCount; columnIndex++)
        {
            var columnName = firstFrame.ColumnNames[columnIndex];
            var parts = new List<IColumn>(frames.Count);
            foreach (var frame in frames)
                parts.Add(frame.GetColumn(columnName));

            concatenatedColumns.Add((columnName, ColumnFilterHelper.ConcatenatePreservingChunks(parts)));
        }

        return new NivaraFrame(concatenatedColumns);
    }
}

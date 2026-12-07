using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace Nivara.IO;

internal static class NivaraNvzWriter
{
    internal static void Write(NivaraFrame frame, string filePath, NivaraWriteOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        options ??= new NivaraWriteOptions();
        options.Validate();

        try
        {
            using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
            Write(frame, stream, options, filePath);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw NvzFormat.WriteError(filePath, ex.Message, ex);
        }
    }

    internal static async Task WriteAsync(NivaraFrame frame, string filePath, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        options ??= new NivaraWriteOptions();
        options.Validate();

        try
        {
            using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 4096, FileOptions.Asynchronous);
            await WriteAsync(frame, stream, options, filePath, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw NvzFormat.WriteError(filePath, ex.Message, ex);
        }
    }

    internal static void Write(NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null, string? source = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        options ??= new NivaraWriteOptions();
        options.Validate();

        try
        {
            var (manifest, payload) = Build(frame, options, source);
            WriteEnvelope(stream, manifest, payload);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw NvzFormat.WriteError(source, ex.Message, ex);
        }
    }

    internal static async Task WriteAsync(NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null, string? source = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        options ??= new NivaraWriteOptions();
        options.Validate();
        cancellationToken.ThrowIfCancellationRequested();

        try
        {
            var (manifest, payload) = Build(frame, options, source);
            await WriteEnvelopeAsync(stream, manifest, payload, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw NvzFormat.WriteError(source, ex.Message, ex);
        }
    }

    static (NvzManifest Manifest, byte[] Payload) Build(NivaraFrame frame, NivaraWriteOptions options, string? source)
    {
        var columns = new List<NvzColumnDef>(frame.ColumnCount);
        var columnInfos = new List<(string Name, IColumn Column, NvzTypeInfo Type)>(frame.ColumnCount);

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var name = frame.ColumnNames[i];
            var column = frame.GetColumn(name);
            var clrType = frame.Schema.GetColumnType(name);
            var typeInfo = NvzFormat.GetTypeInfo(clrType);
            ValidateColumnType(column, typeInfo, name, source);

            columns.Add(new NvzColumnDef
            {
                Name = name,
                TypeCode = typeInfo.TypeCode,
                Nullable = column.HasNulls || !clrType.IsValueType || Nullable.GetUnderlyingType(clrType) != null
            });
            columnInfos.Add((name, column, typeInfo));
        }

        var rowGroups = new List<NvzRowGroupDef>();
        using var payload = new MemoryStream();
        var rowCount = frame.RowCount;
        var rgRows = options.RowGroupRows;

        if (rowCount == 0)
        {
            rowGroups.Add(BuildRowGroup(columnInfos, 0, 0, options, payload, source));
        }
        else
        {
            for (int start = 0; start < rowCount; start += rgRows)
            {
                var len = Math.Min(rgRows, rowCount - start);
                rowGroups.Add(BuildRowGroup(columnInfos, start, len, options, payload, source));
            }
        }

        var manifest = new NvzManifest
        {
            Format = NvzFormat.FormatName,
            Kind = NvzFormat.FrameKind,
            Version = NvzFormat.CurrentVersion,
            RowCount = (ulong)rowCount,
            Columns = columns,
            RowGroups = rowGroups
        };

        NvzFormat.ValidateEnvelope(manifest, source);
        return (manifest, payload.ToArray());
    }

    static NvzRowGroupDef BuildRowGroup(
        List<(string Name, IColumn Column, NvzTypeInfo Type)> columns,
        int start,
        int length,
        NivaraWriteOptions options,
        MemoryStream payload,
        string? source)
    {
        var dict = new Dictionary<string, NvzRowGroupColumnDef>(StringComparer.Ordinal);
        foreach (var (name, column, type) in columns)
        {
            dict[name] = BuildColumnBlock(column, type, start, length, options, payload, source, name);
        }

        return new NvzRowGroupDef
        {
            RowCount = (ulong)length,
            Columns = dict
        };
    }

    static NvzRowGroupColumnDef BuildColumnBlock(
        IColumn column,
        NvzTypeInfo type,
        int start,
        int length,
        NivaraWriteOptions options,
        MemoryStream payload,
        string? source,
        string columnName)
    {
        var nullMask = GetNullMask(column, start, length);
        byte[]? validity = NvzValidity.PackValidityOrNull(nullMask, length, column.HasNulls);

        NvzBlockRef? validityRef = null;
        if (validity is not null)
            validityRef = WriteBlock(payload, validity, "validity", options);

        NvzBlockRef? offsetsRef = null;
        byte[] valueBytes;
        string valueEncoding = type.TypeCode;

        if (type.IsString)
        {
            (valueBytes, var offsetsBytes, var offsetsEncoding) = EncodeStringColumn(column, start, length, nullMask);
            offsetsRef = WriteBlock(payload, offsetsBytes, offsetsEncoding, options);
            valueEncoding = "utf8";
        }
        else
        {
            valueBytes = EncodeFixedWidthColumn(column, type, start, length, nullMask, source, columnName);
        }

        var valueRef = WriteBlock(payload, valueBytes, valueEncoding, options);

        return new NvzRowGroupColumnDef
        {
            ValueBlock = valueRef,
            ValidityBlock = validityRef,
            OffsetsBlock = offsetsRef,
            ValueCount = (ulong)length
        };
    }

    static ReadOnlySpan<bool> GetNullMask(IColumn column, int start, int length)
    {
        if (!column.HasNulls)
            return ReadOnlySpan<bool>.Empty;

        var mask = new bool[length];
        var any = false;
        for (int i = 0; i < length; i++)
        {
            if (column.IsNull(start + i))
            {
                mask[i] = true;
                any = true;
            }
        }

        return any ? mask : ReadOnlySpan<bool>.Empty;
    }

    static NvzBlockRef WriteBlock(MemoryStream payload, byte[] raw, string encoding, NivaraWriteOptions options)
    {
        var compression = options.Compression;
        var stored = NvzFormat.Compress(raw, compression, options.CompressionLevel);
        var offset = (ulong)payload.Position;
        payload.Write(stored, 0, stored.Length);
        var checksum = options.ChecksumOnWrite ? Crc32C.ComputeHex(stored) : string.Empty;
        return new NvzBlockRef
        {
            Offset = offset,
            Length = (ulong)stored.Length,
            Encoding = encoding,
            Compression = NvzFormat.ToCompressionString(compression),
            Checksum = checksum
        };
    }

    static void ValidateColumnType(IColumn column, NvzTypeInfo type, string name, string? source)
    {
        if (column.ElementType != type.ClrType)
        {
            // Allow non-nullable column whose CLR type matches exactly; nullability is represented by mask.
            var actual = Nullable.GetUnderlyingType(column.ElementType) ?? column.ElementType;
            if (actual != type.ClrType)
                throw new UnsupportedTypeException(column.ElementType, $"Column '{name}' CLR type '{column.ElementType.Name}' does not match .nvz typeCode '{type.TypeCode}'.");
        }
    }

    static void WriteEnvelope(Stream stream, NvzManifest manifest, byte[] payload)
    {
        // Magic: "NIVARA"
        stream.Write(Encoding.ASCII.GetBytes("NIVARA"));
        var manifestBytes = JsonSerializer.SerializeToUtf8Bytes(manifest, NvzFormat.ManifestJsonOptions);
        NvzFormat.WriteUInt64LE(stream, (ulong)manifestBytes.Length);
        stream.Write(manifestBytes, 0, manifestBytes.Length);
        stream.Write(payload, 0, payload.Length);
    }

    static async Task WriteEnvelopeAsync(Stream stream, NvzManifest manifest, byte[] payload, CancellationToken cancellationToken)
    {
        // Magic: "NIVARA"
        await stream.WriteAsync(Encoding.ASCII.GetBytes("NIVARA"), cancellationToken).ConfigureAwait(false);
        var manifestBytes = JsonSerializer.SerializeToUtf8Bytes(manifest, NvzFormat.ManifestJsonOptions);
        var lenBuf = new byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)manifestBytes.Length);
        await stream.WriteAsync(lenBuf, cancellationToken).ConfigureAwait(false);
        await stream.WriteAsync(manifestBytes, cancellationToken).ConfigureAwait(false);
        await stream.WriteAsync(payload, cancellationToken).ConfigureAwait(false);
    }

    static byte[] EncodeFixedWidthColumn(IColumn column, NvzTypeInfo type, int start, int length, ReadOnlySpan<bool> nullMask, string? source, string columnName)
    {
        var buffer = new byte[checked(length * type.FixedSize)];
        switch (type.TypeCode)
        {
            case "bool":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : (((NivaraColumn<bool>)column)[start + i] ? (byte)1 : (byte)0);
                break;
            case "int8":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : unchecked((byte)((NivaraColumn<sbyte>)column)[start + i]);
                break;
            case "uint8":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : ((NivaraColumn<byte>)column)[start + i];
                break;
            case "int16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (short)0 : ((NivaraColumn<short>)column)[start + i]);
                break;
            case "uint16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (ushort)0 : ((NivaraColumn<ushort>)column)[start + i]);
                break;
            case "int32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0 : ((NivaraColumn<int>)column)[start + i]);
                break;
            case "uint32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0u : ((NivaraColumn<uint>)column)[start + i]);
                break;
            case "int64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt64LittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0L : ((NivaraColumn<long>)column)[start + i]);
                break;
            case "uint64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt64LittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0UL : ((NivaraColumn<ulong>)column)[start + i]);
                break;
            case "float16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteHalfLittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (Half)0 : ((NivaraColumn<Half>)column)[start + i]);
                break;
            case "float32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteSingleLittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0f : ((NivaraColumn<float>)column)[start + i]);
                break;
            case "float64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteDoubleLittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0d : ((NivaraColumn<double>)column)[start + i]);
                break;
            case "decimal128":
                for (int i = 0; i < length; i++) WriteDecimal(buffer.AsSpan(i * 16, 16), IsNull(nullMask, i) ? default : ((NivaraColumn<decimal>)column)[start + i]);
                break;
            case "datetime64utc":
                for (int i = 0; i < length; i++)
                {
                    long ticks = 0;
                    if (!IsNull(nullMask, i))
                    {
                        var dt = ((NivaraColumn<DateTime>)column)[start + i];
                        if (dt.Kind != DateTimeKind.Utc)
                            throw new NivaraIOException($"Column '{columnName}' contains DateTime with Kind={dt.Kind} at row {start + i}. .nvz requires UTC DateTime values.", source, "Nvz.Write");
                        ticks = dt.Ticks;
                    }
                    BinaryPrimitives.WriteInt64LittleEndian(buffer.AsSpan(i * 8, 8), ticks);
                }
                break;
            case "datetimeoffset":
                for (int i = 0; i < length; i++)
                {
                    long ticks = 0;
                    short offsetMinutes = 0;
                    if (!IsNull(nullMask, i))
                    {
                        var dto = ((NivaraColumn<DateTimeOffset>)column)[start + i];
                        ticks = dto.UtcTicks;
                        offsetMinutes = checked((short)dto.Offset.TotalMinutes);
                    }
                    BinaryPrimitives.WriteInt64LittleEndian(buffer.AsSpan(i * 10, 8), ticks);
                    BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(i * 10 + 8, 2), offsetMinutes);
                }
                break;
            case "duration64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt64LittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0L : ((NivaraColumn<TimeSpan>)column)[start + i].Ticks);
                break;
            case "guid":
                for (int i = 0; i < length; i++)
                {
                    if (!IsNull(nullMask, i))
                        ((NivaraColumn<Guid>)column)[start + i].TryWriteBytes(buffer.AsSpan(i * 16, 16));
                    // zero-filled when null (buffer already zero)
                }
                break;
            case "char16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (ushort)0 : ((NivaraColumn<char>)column)[start + i]);
                break;
            default:
                throw new UnsupportedTypeException(type.ClrType, $"TypeCode '{type.TypeCode}' is not supported for .nvz fixed-width encoding.");
        }

        return buffer;
    }

    static (byte[] ValueBytes, byte[] OffsetsBytes, string OffsetsEncoding) EncodeStringColumn(IColumn column, int start, int length, ReadOnlySpan<bool> nullMask)
    {
        var typed = (NivaraColumn<string>)column;
        var values = new byte[length][];
        long total = 0;
        for (int i = 0; i < length; i++)
        {
            if (IsNull(nullMask, i))
            {
                values[i] = [];
                continue;
            }

            var s = typed[start + i] ?? string.Empty;
            var bytes = Encoding.UTF8.GetBytes(s);
            values[i] = bytes;
            total += bytes.Length;
        }

        using var valueStream = new MemoryStream(total <= int.MaxValue ? (int)total : 0);
        for (int i = 0; i < length; i++)
            valueStream.Write(values[i], 0, values[i].Length);

        if (total < uint.MaxValue)
        {
            var offsets = new byte[(length + 1) * 4];
            uint offset = 0;
            for (int i = 0; i < length; i++)
            {
                BinaryPrimitives.WriteUInt32LittleEndian(offsets.AsSpan(i * 4, 4), offset);
                offset = checked(offset + (uint)values[i].Length);
            }
            BinaryPrimitives.WriteUInt32LittleEndian(offsets.AsSpan(length * 4, 4), offset);
            return (valueStream.ToArray(), offsets, "offsets_u32");
        }
        else
        {
            var offsets = new byte[(length + 1) * 8];
            ulong offset = 0;
            for (int i = 0; i < length; i++)
            {
                BinaryPrimitives.WriteUInt64LittleEndian(offsets.AsSpan(i * 8, 8), offset);
                offset = checked(offset + (ulong)values[i].Length);
            }
            BinaryPrimitives.WriteUInt64LittleEndian(offsets.AsSpan(length * 8, 8), offset);
            return (valueStream.ToArray(), offsets, "offsets_u64");
        }
    }

    static void WriteDecimal(Span<byte> destination, decimal value)
    {
        var bits = decimal.GetBits(value);
        BinaryPrimitives.WriteInt32LittleEndian(destination.Slice(0, 4), bits[0]);
        BinaryPrimitives.WriteInt32LittleEndian(destination.Slice(4, 4), bits[1]);
        BinaryPrimitives.WriteInt32LittleEndian(destination.Slice(8, 4), bits[2]);
        BinaryPrimitives.WriteInt32LittleEndian(destination.Slice(12, 4), bits[3]);
    }

    static bool IsNull(ReadOnlySpan<bool> nullMask, int index) => !nullMask.IsEmpty && nullMask[index];
}

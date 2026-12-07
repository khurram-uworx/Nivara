using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Nivara.Query;

namespace Nivara.IO;

/// <summary>
/// Reads Nivara <c>.nvz</c> frame files.
/// </summary>
public static class NivaraNvzReader
{
    internal static NivaraFrame Read(string filePath, NivaraReadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        options ??= new NivaraReadOptions();
        options.Validate();

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            return Read(stream, options, filePath);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (FileNotFoundException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz file '{filePath}': {ex.Message}", filePath, "Nvz.Read", ex);
        }
    }

    internal static async Task<NivaraFrame> ReadAsync(string filePath, NivaraReadOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        options ??= new NivaraReadOptions();
        options.Validate();

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous | FileOptions.SequentialScan);
            return await ReadAsync(stream, options, filePath, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (FileNotFoundException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .nvz file '{filePath}': {ex.Message}", filePath, "Nvz.Read", ex);
        }
    }

    internal static NivaraFrame Read(Stream stream, NivaraReadOptions? options = null, string? source = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        options ??= new NivaraReadOptions();
        options.Validate();

        var prepared = PrepareForRead(stream, options, source);
        var (manifest, payloadStart, buffered) = prepared;
        var selected = ResolveSelectedColumns(manifest, options, source);

        var resultColumns = selected.ToDictionary(c => c.Name!, _ => (IColumn?)null, StringComparer.Ordinal);
        var chunksByColumn = selected.ToDictionary(c => c.Name!, _ => new List<IColumn>(), StringComparer.Ordinal);

        foreach (var rowGroup in manifest.RowGroups!)
        {
            foreach (var colDef in selected)
            {
                var name = colDef.Name!;
                var rgCol = rowGroup.Columns![name];
                var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, source, name);
                var decoded = ReadColumnBlock(buffered, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, source, name);
                chunksByColumn[name].Add(decoded);
            }
        }

        return AssembleFrame(selected, chunksByColumn, (int)manifest.RowCount);
    }

    internal static async Task<NivaraFrame> ReadAsync(Stream stream, NivaraReadOptions? options = null, string? source = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        options ??= new NivaraReadOptions();
        options.Validate();
        cancellationToken.ThrowIfCancellationRequested();

        var prepared = await PrepareForReadAsync(stream, options, source, cancellationToken).ConfigureAwait(false);
        var (manifest, payloadStart, buffered) = prepared;
        var selected = ResolveSelectedColumns(manifest, options, source);

        var chunksByColumn = selected.ToDictionary(c => c.Name!, _ => new List<IColumn>(), StringComparer.Ordinal);
        foreach (var rowGroup in manifest.RowGroups!)
        {
            cancellationToken.ThrowIfCancellationRequested();
            foreach (var colDef in selected)
            {
                var name = colDef.Name!;
                var rgCol = rowGroup.Columns![name];
                var typeInfo = NvzFormat.GetTypeInfo(colDef.TypeCode!, source, name);
                var decoded = await ReadColumnBlockAsync(buffered, payloadStart, rgCol, typeInfo, (int)rowGroup.RowCount, options.VerifyChecksums, source, name, cancellationToken).ConfigureAwait(false);
                chunksByColumn[name].Add(decoded);
            }
        }

        return AssembleFrame(selected, chunksByColumn, (int)manifest.RowCount);
    }

    /// <summary>
    /// Scans a <c>.nvz</c> file as a lazy query frame. Schema is validated early; row groups are read on demand.
    /// </summary>
    /// <param name="filePath">The file path to scan.</param>
    /// <param name="options">Optional read options.</param>
    /// <returns>A lazy query frame backed by the <c>.nvz</c> file.</returns>
    public static QueryFrame ScanAsQueryFrame(string filePath, NivaraReadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        options ??= new NivaraReadOptions();
        options.Validate();

        if (!File.Exists(filePath))
            throw new FileNotFoundException($"NVR file not found: {filePath}", filePath);

        // Validate schema/manifest early (fail-fast) before returning lazy source.
        var manifest = ReadManifestFromFile(filePath);
        NvzFormat.ValidateEnvelope(manifest, filePath);
        var selected = ResolveSelectedColumns(manifest, options, filePath);
        var schema = BuildSchema(selected);

        var source = new NvzLazySource(filePath, manifest, selected, schema, options);
        return new QueryFrame(source);
    }

    internal static NvzManifest ReadManifestFromFile(string filePath)
    {
        using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        return ReadManifest(stream, filePath);
    }

    internal static NvzManifest ReadManifest(Stream stream, string? source)
    {
        // Magic: "NIVARA"
        var magic = new byte[6];
        NvzFormat.ReadExactly(stream, magic, source, "magic");
        if (magic[0] != (byte)'N' || magic[1] != (byte)'I' || magic[2] != (byte)'V' || magic[3] != (byte)'A' || magic[4] != (byte)'R' || magic[5] != (byte)'A')
            throw NvzFormat.Corrupt(source, "Invalid .nvz magic (expected 'NIVARA').");

        var headerLength = NvzFormat.ReadUInt64LE(stream, source, "manifest header length");
        if (headerLength > int.MaxValue)
            throw NvzFormat.Corrupt(source, $"Manifest header length {headerLength} exceeds supported range.");

        var manifestBytes = new byte[(int)headerLength];
        NvzFormat.ReadExactly(stream, manifestBytes, source, "manifest");
        try
        {
            var manifest = JsonSerializer.Deserialize<NvzManifest>(manifestBytes, NvzFormat.ManifestJsonOptions);
            if (manifest is null)
                throw NvzFormat.Corrupt(source, "Manifest JSON is null.");
            return manifest;
        }
        catch (JsonException ex)
        {
            throw NvzFormat.Corrupt(source, $"Manifest JSON is invalid: {ex.Message}", ex);
        }
    }

    internal static async Task<NvzManifest> ReadManifestAsync(Stream stream, string? source, CancellationToken cancellationToken)
    {
        // Magic: "NIVARA"
        var magic = new byte[6];
        await NvzFormat.ReadExactlyAsync(stream, magic, source, "magic", cancellationToken).ConfigureAwait(false);
        if (magic[0] != (byte)'N' || magic[1] != (byte)'I' || magic[2] != (byte)'V' || magic[3] != (byte)'A' || magic[4] != (byte)'R' || magic[5] != (byte)'A')
            throw NvzFormat.Corrupt(source, "Invalid .nvz magic (expected 'NIVARA').");

        var headerLenBuf = new byte[8];
        await NvzFormat.ReadExactlyAsync(stream, headerLenBuf, source, "manifest header length", cancellationToken).ConfigureAwait(false);
        var headerLength = BinaryPrimitives.ReadUInt64LittleEndian(headerLenBuf);
        if (headerLength > int.MaxValue)
            throw NvzFormat.Corrupt(source, $"Manifest header length {headerLength} exceeds supported range.");

        var manifestBytes = new byte[(int)headerLength];
        await NvzFormat.ReadExactlyAsync(stream, manifestBytes, source, "manifest", cancellationToken).ConfigureAwait(false);
        try
        {
            var manifest = JsonSerializer.Deserialize<NvzManifest>(manifestBytes, NvzFormat.ManifestJsonOptions);
            if (manifest is null)
                throw NvzFormat.Corrupt(source, "Manifest JSON is null.");
            return manifest;
        }
        catch (JsonException ex)
        {
            throw NvzFormat.Corrupt(source, $"Manifest JSON is invalid: {ex.Message}", ex);
        }
    }

    internal static List<NvzColumnDef> ResolveSelectedColumns(NvzManifest manifest, NivaraReadOptions options, string? source)
    {
        NvzFormat.ValidateEnvelope(manifest, source);
        if (options.SelectedColumns is null)
            return manifest.Columns!.ToList();

        var byName = manifest.Columns!.ToDictionary(c => c.Name!, StringComparer.Ordinal);
        var selected = new List<NvzColumnDef>(options.SelectedColumns.Count);
        foreach (var name in options.SelectedColumns)
        {
            if (!byName.TryGetValue(name, out var def))
                throw NvzFormat.Corrupt(source, $"Selected column '{name}' was not found in .nvz manifest.");
            selected.Add(def);
        }

        return selected;
    }

    internal static Schema BuildSchema(List<NvzColumnDef> columns)
    {
        var defs = new List<(string Name, Type Type)>(columns.Count);
        foreach (var col in columns)
        {
            var type = NvzFormat.GetTypeInfo(col.TypeCode!);
            var clrType = col.Nullable ? MakeNullable(type.ClrType) : type.ClrType;
            defs.Add((col.Name!, clrType));
        }
        return new Schema(defs);
    }

    static Type MakeNullable(Type t)
    {
        if (!t.IsValueType)
            return t;
        return typeof(Nullable<>).MakeGenericType(t);
    }

    static (NvzManifest Manifest, long PayloadStart, Stream Stream) PrepareForRead(Stream stream, NivaraReadOptions options, string? source)
    {
        if (stream.CanSeek)
        {
            var manifest = ReadManifest(stream, source);
            var payloadStart = stream.Position;
            return (manifest, payloadStart, stream);
        }

        // Non-seekable stream: buffer fully.
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        var buffered = new MemoryStream(ms.ToArray(), writable: false);
        var m = ReadManifest(buffered, source);
        return (m, buffered.Position, buffered);
    }

    static async Task<(NvzManifest Manifest, long PayloadStart, Stream Stream)> PrepareForReadAsync(Stream stream, NivaraReadOptions options, string? source, CancellationToken cancellationToken)
    {
        if (stream.CanSeek)
        {
            var manifest = await ReadManifestAsync(stream, source, cancellationToken).ConfigureAwait(false);
            var payloadStart = stream.Position;
            return (manifest, payloadStart, stream);
        }

        using var ms = new MemoryStream();
        await stream.CopyToAsync(ms, cancellationToken).ConfigureAwait(false);
        var buffered = new MemoryStream(ms.ToArray(), writable: false);
        var m = await ReadManifestAsync(buffered, source, cancellationToken).ConfigureAwait(false);
        return (m, buffered.Position, buffered);
    }

    internal static IColumn ReadColumnBlock(Stream stream, long payloadStart, NvzRowGroupColumnDef entry, NvzTypeInfo typeInfo, int rowCount, bool verifyChecksums, string? source, string columnName)
    {
        ValidateEntry(entry, typeInfo, rowCount, source, columnName);

        byte[]? validityBytes = null;
        if (entry.ValidityBlock is not null)
            validityBytes = NvzFormat.ReadBlock(stream, payloadStart, entry.ValidityBlock, verifyChecksums, source, $"column '{columnName}' validity block");

        var nullMask = NvzValidity.UnpackToNullMaskOrNull(validityBytes, rowCount, source, $"column '{columnName}'");

        if (typeInfo.IsString)
            return ReadStringColumn(stream, payloadStart, entry, rowCount, verifyChecksums, source, columnName, nullMask);

        var valueBytes = NvzFormat.ReadBlock(stream, payloadStart, entry.ValueBlock!, verifyChecksums, source, $"column '{columnName}' value block");
        return DecodeFixedWidthColumn(valueBytes, typeInfo, rowCount, nullMask, source, columnName);
    }

    internal static async Task<IColumn> ReadColumnBlockAsync(Stream stream, long payloadStart, NvzRowGroupColumnDef entry, NvzTypeInfo typeInfo, int rowCount, bool verifyChecksums, string? source, string columnName, CancellationToken cancellationToken)
    {
        ValidateEntry(entry, typeInfo, rowCount, source, columnName);

        byte[]? validityBytes = null;
        if (entry.ValidityBlock is not null)
            validityBytes = await NvzFormat.ReadBlockAsync(stream, payloadStart, entry.ValidityBlock, verifyChecksums, source, $"column '{columnName}' validity block", cancellationToken).ConfigureAwait(false);

        var nullMask = NvzValidity.UnpackToNullMaskOrNull(validityBytes, rowCount, source, $"column '{columnName}'");

        if (typeInfo.IsString)
            return await ReadStringColumnAsync(stream, payloadStart, entry, rowCount, verifyChecksums, source, columnName, nullMask, cancellationToken).ConfigureAwait(false);

        var valueBytes = await NvzFormat.ReadBlockAsync(stream, payloadStart, entry.ValueBlock!, verifyChecksums, source, $"column '{columnName}' value block", cancellationToken).ConfigureAwait(false);
        return DecodeFixedWidthColumn(valueBytes, typeInfo, rowCount, nullMask, source, columnName);
    }

    static void ValidateEntry(NvzRowGroupColumnDef entry, NvzTypeInfo typeInfo, int rowCount, string? source, string columnName)
    {
        if (entry.ValueBlock is null)
            throw NvzFormat.Corrupt(source, $"Column '{columnName}' is missing valueBlock.");
        if (entry.ValueCount != (ulong)rowCount)
            throw NvzFormat.Corrupt(source, $"Column '{columnName}' valueCount {entry.ValueCount} does not match row group rowCount {rowCount}.");

        if (typeInfo.IsString)
        {
            if (entry.OffsetsBlock is null)
                throw NvzFormat.Corrupt(source, $"String column '{columnName}' is missing offsetsBlock.");
        }
    }

    static IColumn ReadStringColumn(Stream stream, long payloadStart, NvzRowGroupColumnDef entry, int rowCount, bool verifyChecksums, string? source, string columnName, bool[]? nullMask)
    {
        var offsetsBytes = NvzFormat.ReadBlock(stream, payloadStart, entry.OffsetsBlock!, verifyChecksums, source, $"column '{columnName}' offsets block");
        var valueBytes = NvzFormat.ReadBlock(stream, payloadStart, entry.ValueBlock!, verifyChecksums, source, $"column '{columnName}' value block");
        return DecodeStringColumn(offsetsBytes, valueBytes, entry.OffsetsBlock!, rowCount, source, columnName, nullMask);
    }

    static async Task<IColumn> ReadStringColumnAsync(Stream stream, long payloadStart, NvzRowGroupColumnDef entry, int rowCount, bool verifyChecksums, string? source, string columnName, bool[]? nullMask, CancellationToken cancellationToken)
    {
        var offsetsBytes = await NvzFormat.ReadBlockAsync(stream, payloadStart, entry.OffsetsBlock!, verifyChecksums, source, $"column '{columnName}' offsets block", cancellationToken).ConfigureAwait(false);
        var valueBytes = await NvzFormat.ReadBlockAsync(stream, payloadStart, entry.ValueBlock!, verifyChecksums, source, $"column '{columnName}' value block", cancellationToken).ConfigureAwait(false);
        return DecodeStringColumn(offsetsBytes, valueBytes, entry.OffsetsBlock!, rowCount, source, columnName, nullMask);
    }

    static IColumn DecodeStringColumn(byte[] offsetsBytes, byte[] valueBytes, NvzBlockRef offsetsRef, int rowCount, string? source, string columnName, bool[]? nullMask)
    {
        var encoding = offsetsRef.Encoding ?? "offsets_u32";
        var values = new string[rowCount];
        if (encoding == "offsets_u32")
        {
            var expected = checked((rowCount + 1) * 4);
            if (offsetsBytes.Length < expected)
                throw NvzFormat.Corrupt(source, $"String column '{columnName}' offsets block is too small.");

            uint prev = BinaryPrimitives.ReadUInt32LittleEndian(offsetsBytes.AsSpan(0, 4));
            if (prev != 0)
                throw NvzFormat.Corrupt(source, $"String column '{columnName}' offsets must start at 0.");

            for (int i = 0; i < rowCount; i++)
            {
                var start = BinaryPrimitives.ReadUInt32LittleEndian(offsetsBytes.AsSpan(i * 4, 4));
                var end = BinaryPrimitives.ReadUInt32LittleEndian(offsetsBytes.AsSpan((i + 1) * 4, 4));
                ValidateStringOffsets(start, end, (uint)valueBytes.Length, source, columnName, i, nullMask);
                var len = checked((int)(end - start));
                values[i] = (nullMask is not null && nullMask[i]) ? string.Empty : Encoding.UTF8.GetString(valueBytes, (int)start, len);
            }
        }
        else if (encoding == "offsets_u64")
        {
            var expected = checked((rowCount + 1) * 8);
            if (offsetsBytes.Length < expected)
                throw NvzFormat.Corrupt(source, $"String column '{columnName}' offsets block is too small.");

            ulong prev = BinaryPrimitives.ReadUInt64LittleEndian(offsetsBytes.AsSpan(0, 8));
            if (prev != 0)
                throw NvzFormat.Corrupt(source, $"String column '{columnName}' offsets must start at 0.");

            for (int i = 0; i < rowCount; i++)
            {
                var start = BinaryPrimitives.ReadUInt64LittleEndian(offsetsBytes.AsSpan(i * 8, 8));
                var end = BinaryPrimitives.ReadUInt64LittleEndian(offsetsBytes.AsSpan((i + 1) * 8, 8));
                ValidateStringOffsets64(start, end, (ulong)valueBytes.Length, source, columnName, i, nullMask);
                var len = checked((int)(end - start));
                values[i] = (nullMask is not null && nullMask[i]) ? string.Empty : Encoding.UTF8.GetString(valueBytes, checked((int)start), len);
            }
        }
        else
        {
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' has unsupported offsets encoding '{encoding}'.");
        }

        if (nullMask is null)
            return NivaraColumn<string>.Create(values);

        return NivaraColumn<string>.CreateFromOwnedArrays(values, nullMask);
    }

    static void ValidateStringOffsets(uint start, uint end, uint valueLength, string? source, string columnName, int row, bool[]? nullMask)
    {
        if (end < start)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' has non-monotonic offsets at row {row}.");
        if (end > valueLength)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' offset exceeds value block length at row {row}.");
        if (nullMask is not null && nullMask[row] && start != end)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' has null row {row} with non-zero length.");
    }

    static void ValidateStringOffsets64(ulong start, ulong end, ulong valueLength, string? source, string columnName, int row, bool[]? nullMask)
    {
        if (end < start)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' has non-monotonic offsets at row {row}.");
        if (end > valueLength)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' offset exceeds value block length at row {row}.");
        if (nullMask is not null && nullMask[row] && start != end)
            throw NvzFormat.Corrupt(source, $"String column '{columnName}' has null row {row} with non-zero length.");
    }

    static IColumn DecodeFixedWidthColumn(byte[] valueBytes, NvzTypeInfo typeInfo, int rowCount, bool[]? nullMask, string? source, string columnName)
    {
        var expected = checked(rowCount * typeInfo.FixedSize);
        if (valueBytes.Length < expected)
            throw NvzFormat.Corrupt(source, $"Column '{columnName}' value block is too small. Expected at least {expected} bytes but was {valueBytes.Length}.");

        switch (typeInfo.TypeCode)
        {
            case "bool": return MakeColumn<bool>(rowCount, nullMask, i => valueBytes[i] != 0);
            case "int8": return MakeColumn<sbyte>(rowCount, nullMask, i => unchecked((sbyte)valueBytes[i]));
            case "uint8": return MakeColumn<byte>(rowCount, nullMask, i => valueBytes[i]);
            case "int16": return MakeColumn<short>(rowCount, nullMask, i => BinaryPrimitives.ReadInt16LittleEndian(valueBytes.AsSpan(i * 2, 2)));
            case "uint16": return MakeColumn<ushort>(rowCount, nullMask, i => BinaryPrimitives.ReadUInt16LittleEndian(valueBytes.AsSpan(i * 2, 2)));
            case "int32": return MakeColumn<int>(rowCount, nullMask, i => BinaryPrimitives.ReadInt32LittleEndian(valueBytes.AsSpan(i * 4, 4)));
            case "uint32": return MakeColumn<uint>(rowCount, nullMask, i => BinaryPrimitives.ReadUInt32LittleEndian(valueBytes.AsSpan(i * 4, 4)));
            case "int64": return MakeColumn<long>(rowCount, nullMask, i => BinaryPrimitives.ReadInt64LittleEndian(valueBytes.AsSpan(i * 8, 8)));
            case "uint64": return MakeColumn<ulong>(rowCount, nullMask, i => BinaryPrimitives.ReadUInt64LittleEndian(valueBytes.AsSpan(i * 8, 8)));
            case "float16": return MakeColumn<Half>(rowCount, nullMask, i => BinaryPrimitives.ReadHalfLittleEndian(valueBytes.AsSpan(i * 2, 2)));
            case "float32": return MakeColumn<float>(rowCount, nullMask, i => BinaryPrimitives.ReadSingleLittleEndian(valueBytes.AsSpan(i * 4, 4)));
            case "float64": return MakeColumn<double>(rowCount, nullMask, i => BinaryPrimitives.ReadDoubleLittleEndian(valueBytes.AsSpan(i * 8, 8)));
            case "decimal128": return MakeColumn<decimal>(rowCount, nullMask, i => ReadDecimal(valueBytes.AsSpan(i * 16, 16)));
            case "datetime64utc": return MakeColumn<DateTime>(rowCount, nullMask, i => DateTime.SpecifyKind(new DateTime(BinaryPrimitives.ReadInt64LittleEndian(valueBytes.AsSpan(i * 8, 8))), DateTimeKind.Utc));
            case "datetimeoffset": return MakeColumn<DateTimeOffset>(rowCount, nullMask, i => ReadDateTimeOffset(valueBytes.AsSpan(i * 10, 10)));
            case "duration64": return MakeColumn<TimeSpan>(rowCount, nullMask, i => new TimeSpan(BinaryPrimitives.ReadInt64LittleEndian(valueBytes.AsSpan(i * 8, 8))));
            case "guid": return MakeColumn<Guid>(rowCount, nullMask, i => new Guid(valueBytes.AsSpan(i * 16, 16)));
            case "char16": return MakeColumn<char>(rowCount, nullMask, i => (char)BinaryPrimitives.ReadUInt16LittleEndian(valueBytes.AsSpan(i * 2, 2)));
            default:
                throw new UnsupportedTypeException(typeInfo.ClrType, $"TypeCode '{typeInfo.TypeCode}' is not supported for .nvz decoding.");
        }
    }

    static IColumn MakeColumn<T>(int rowCount, bool[]? nullMask, Func<int, T> getter)
    {
        var values = new T[rowCount];
        for (int i = 0; i < rowCount; i++)
            values[i] = getter(i);

        if (nullMask is null)
            return NivaraColumn<T>.Create(values);

        return NivaraColumn<T>.CreateFromOwnedArrays(values, nullMask);
    }

    static decimal ReadDecimal(ReadOnlySpan<byte> bytes)
    {
        var bits = new int[4];
        bits[0] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(0, 4));
        bits[1] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(4, 4));
        bits[2] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(8, 4));
        bits[3] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(12, 4));
        return new decimal(bits);
    }

    static DateTimeOffset ReadDateTimeOffset(ReadOnlySpan<byte> bytes)
    {
        var ticks = BinaryPrimitives.ReadInt64LittleEndian(bytes.Slice(0, 8));
        var offsetMinutes = BinaryPrimitives.ReadInt16LittleEndian(bytes.Slice(8, 2));
        var offset = TimeSpan.FromMinutes(offsetMinutes);
        return new DateTimeOffset(ticks, TimeSpan.Zero).ToOffset(offset);
    }

    internal static NivaraFrame AssembleFrame(List<NvzColumnDef> selected, Dictionary<string, List<IColumn>> chunksByColumn, int rowCount)
    {
        var columns = new List<(string Name, IColumn Column)>(selected.Count);
        foreach (var colDef in selected)
        {
            var name = colDef.Name!;
            var chunks = chunksByColumn[name];
            IColumn column;
            if (chunks.Count == 0)
            {
                column = CreateEmptyColumn(colDef);
            }
            else if (chunks.Count == 1)
            {
                column = chunks[0];
            }
            else
            {
                // Concatenate by building frame-per-chunk then using Concat-like logic? Easier: materialize sequentially.
                column = ConcatenateChunks(colDef, chunks);
            }
            columns.Add((name, column));
        }

        // Build frame
        var named = columns.ToArray();
        return NivaraFrame.Create(named);
    }

    internal static IColumn ConcatenateChunks(NvzColumnDef colDef, List<IColumn> chunks)
    {
        var type = NivaraNvzReaderTypeHelper.GetClrType(colDef);
        return NivaraNvzReaderTypeHelper.Concat(type, chunks, colDef.Nullable);
    }

    static IColumn CreateEmptyColumn(NvzColumnDef colDef)
    {
        var type = NivaraNvzReaderTypeHelper.GetClrType(colDef);
        return NivaraNvzReaderTypeHelper.CreateEmpty(type);
    }
}

internal static class NivaraNvzReaderTypeHelper
{
    internal static Type GetClrType(NvzColumnDef colDef)
    {
        var info = NvzFormat.GetTypeInfo(colDef.TypeCode!);
        return info.ClrType;
    }

    internal static IColumn CreateEmpty(Type type)
    {
        if (type == typeof(bool)) return NivaraColumn<bool>.Create(Array.Empty<bool>());
        if (type == typeof(sbyte)) return NivaraColumn<sbyte>.Create(Array.Empty<sbyte>());
        if (type == typeof(byte)) return NivaraColumn<byte>.Create(Array.Empty<byte>());
        if (type == typeof(short)) return NivaraColumn<short>.Create(Array.Empty<short>());
        if (type == typeof(ushort)) return NivaraColumn<ushort>.Create(Array.Empty<ushort>());
        if (type == typeof(int)) return NivaraColumn<int>.Create(Array.Empty<int>());
        if (type == typeof(uint)) return NivaraColumn<uint>.Create(Array.Empty<uint>());
        if (type == typeof(long)) return NivaraColumn<long>.Create(Array.Empty<long>());
        if (type == typeof(ulong)) return NivaraColumn<ulong>.Create(Array.Empty<ulong>());
        if (type == typeof(Half)) return NivaraColumn<Half>.Create(Array.Empty<Half>());
        if (type == typeof(float)) return NivaraColumn<float>.Create(Array.Empty<float>());
        if (type == typeof(double)) return NivaraColumn<double>.Create(Array.Empty<double>());
        if (type == typeof(decimal)) return NivaraColumn<decimal>.Create(Array.Empty<decimal>());
        if (type == typeof(DateTime)) return NivaraColumn<DateTime>.Create(Array.Empty<DateTime>());
        if (type == typeof(DateTimeOffset)) return NivaraColumn<DateTimeOffset>.Create(Array.Empty<DateTimeOffset>());
        if (type == typeof(TimeSpan)) return NivaraColumn<TimeSpan>.Create(Array.Empty<TimeSpan>());
        if (type == typeof(Guid)) return NivaraColumn<Guid>.Create(Array.Empty<Guid>());
        if (type == typeof(char)) return NivaraColumn<char>.Create(Array.Empty<char>());
        if (type == typeof(string)) return NivaraColumn<string>.Create(Array.Empty<string>());
        throw new UnsupportedTypeException(type);
    }

    internal static IColumn Concat(Type type, List<IColumn> chunks, bool nullable)
    {
        if (type == typeof(bool)) return ConcatT<bool>(chunks);
        if (type == typeof(sbyte)) return ConcatT<sbyte>(chunks);
        if (type == typeof(byte)) return ConcatT<byte>(chunks);
        if (type == typeof(short)) return ConcatT<short>(chunks);
        if (type == typeof(ushort)) return ConcatT<ushort>(chunks);
        if (type == typeof(int)) return ConcatT<int>(chunks);
        if (type == typeof(uint)) return ConcatT<uint>(chunks);
        if (type == typeof(long)) return ConcatT<long>(chunks);
        if (type == typeof(ulong)) return ConcatT<ulong>(chunks);
        if (type == typeof(Half)) return ConcatT<Half>(chunks);
        if (type == typeof(float)) return ConcatT<float>(chunks);
        if (type == typeof(double)) return ConcatT<double>(chunks);
        if (type == typeof(decimal)) return ConcatT<decimal>(chunks);
        if (type == typeof(DateTime)) return ConcatT<DateTime>(chunks);
        if (type == typeof(DateTimeOffset)) return ConcatT<DateTimeOffset>(chunks);
        if (type == typeof(TimeSpan)) return ConcatT<TimeSpan>(chunks);
        if (type == typeof(Guid)) return ConcatT<Guid>(chunks);
        if (type == typeof(char)) return ConcatT<char>(chunks);
        if (type == typeof(string)) return ConcatString(chunks);
        throw new UnsupportedTypeException(type);
    }

    static IColumn ConcatT<T>(List<IColumn> chunks)
    {
        var total = 0;
        for (int i = 0; i < chunks.Count; i++) total += chunks[i].Length;
        var values = new T[total];
        bool[]? mask = null;
        var offset = 0;
        for (int c = 0; c < chunks.Count; c++)
        {
            var col = (NivaraColumn<T>)chunks[c];
            for (int i = 0; i < col.Length; i++)
            {
                if (col.IsNull(i))
                {
                    mask ??= new bool[total];
                    mask[offset + i] = true;
                    values[offset + i] = default!;
                }
                else
                {
                    values[offset + i] = col[i];
                }
            }
            offset += col.Length;
        }

        return mask is null ? NivaraColumn<T>.Create(values) : NivaraColumn<T>.CreateFromOwnedArrays(values, mask);
    }

    static IColumn ConcatString(List<IColumn> chunks)
    {
        var total = 0;
        for (int i = 0; i < chunks.Count; i++) total += chunks[i].Length;
        var values = new string[total];
        bool[]? mask = null;
        var offset = 0;
        for (int c = 0; c < chunks.Count; c++)
        {
            var col = (NivaraColumn<string>)chunks[c];
            for (int i = 0; i < col.Length; i++)
            {
                if (col.IsNull(i))
                {
                    mask ??= new bool[total];
                    mask[offset + i] = true;
                    values[offset + i] = string.Empty;
                }
                else
                {
                    values[offset + i] = col[i];
                }
            }
            offset += col.Length;
        }

        return mask is null ? NivaraColumn<string>.Create(values) : NivaraColumn<string>.CreateFromOwnedArrays(values, mask);
    }
}

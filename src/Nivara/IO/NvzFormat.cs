using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.IO;

internal static class NvzFormat
{
    internal const string FormatName = "nivara";
    internal const string FrameKind = "frame";
    internal const int CurrentVersion = 1;
    internal const int DefaultRowGroupRows = 10_000;

    internal static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false
    };

    internal static void ValidateEnvelope(NvzManifest manifest, string? source)
    {
        if (!string.Equals(manifest.Format, FormatName, StringComparison.Ordinal))
            throw Corrupt(source, $"Unsupported format '{manifest.Format}'. Expected '{FormatName}'.");

        if (!string.Equals(manifest.Kind, FrameKind, StringComparison.Ordinal))
            throw Corrupt(source, $"Unsupported kind '{manifest.Kind}'. Expected '{FrameKind}'.");

        if (manifest.Version != CurrentVersion)
            throw Corrupt(source, $"Unsupported {FormatName}/{FrameKind} version {manifest.Version}. Supported version is {CurrentVersion}.");

        if (manifest.Columns is null)
            throw Corrupt(source, "Manifest is missing required field 'columns'.");

        if (manifest.RowGroups is null)
            throw Corrupt(source, "Manifest is missing required field 'rowGroups'.");

        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < manifest.Columns.Count; i++)
        {
            var col = manifest.Columns[i] ?? throw Corrupt(source, $"Column definition at index {i} is null.");
            if (string.IsNullOrWhiteSpace(col.Name))
                throw Corrupt(source, $"Column definition at index {i} has a missing or empty name.");
            if (!seen.Add(col.Name))
                throw Corrupt(source, $"Duplicate column name '{col.Name}' in manifest.");
            if (string.IsNullOrWhiteSpace(col.TypeCode))
                throw Corrupt(source, $"Column '{col.Name}' is missing typeCode.");
            _ = GetTypeInfo(col.TypeCode, source, col.Name);
        }

        ulong totalRows = 0;
        for (int g = 0; g < manifest.RowGroups.Count; g++)
        {
            var rg = manifest.RowGroups[g] ?? throw Corrupt(source, $"Row group {g} is null.");
            totalRows += rg.RowCount;
            if (rg.Columns is null)
                throw Corrupt(source, $"Row group {g} is missing columns.");

            foreach (var col in manifest.Columns)
            {
                if (!rg.Columns.TryGetValue(col.Name ?? string.Empty, out var entry) || entry is null)
                    throw Corrupt(source, $"Row group {g} is missing column entry for '{col.Name}'.");
            }
        }

        if (totalRows != manifest.RowCount)
            throw Corrupt(source, $"Manifest rowCount {manifest.RowCount} does not match row-group total {totalRows}.");
    }

    internal static NivaraIOException Corrupt(string? source, string reason, Exception? inner = null)
    {
        var message = $"Invalid .nvz file: {reason}";
        if (inner is null)
            return new NivaraIOException(message, source, "Nvz.Read");

        return new NivaraIOException(message, source, "Nvz.Read", inner);
    }

    internal static NivaraIOException WriteError(string? source, string reason, Exception? inner = null)
    {
        if (inner is null)
            return new NivaraIOException($".nvz write failed: {reason}", source, "Nvz.Write");

        return new NivaraIOException($".nvz write failed: {reason}", source, "Nvz.Write", inner);
    }

    internal static NvzTypeInfo GetTypeInfo(string typeCode, string? source = null, string? columnName = null)
    {
        if (TypeByCode.TryGetValue(typeCode, out var info))
            return info;

        var where = columnName is null ? string.Empty : $" for column '{columnName}'";
        throw Corrupt(source, $"Unsupported typeCode '{typeCode}'{where}.");
    }

    internal static NvzTypeInfo GetTypeInfo(Type clrType)
    {
        var t = Nullable.GetUnderlyingType(clrType) ?? clrType;
        if (TypeByClr.TryGetValue(t, out var info))
            return info;

        throw new UnsupportedTypeException(t, $"Supported .nvz scalar types are: {string.Join(", ", TypeByCode.Keys)}");
    }

    internal static string ToCompressionString(NvzCompression compression) => compression switch
    {
        NvzCompression.None => "none",
        NvzCompression.Brotli => "brotli",
        _ => throw new ArgumentOutOfRangeException(nameof(compression), compression, "Unsupported compression.")
    };

    internal static NvzCompression ParseCompression(string? value, string? source, string context)
    {
        return value switch
        {
            "none" => NvzCompression.None,
            "brotli" => NvzCompression.Brotli,
            _ => throw Corrupt(source, $"Unsupported compression '{value}' in {context}.")
        };
    }


    internal static readonly Dictionary<string, NvzTypeInfo> TypeByCode = new(StringComparer.Ordinal)
    {
        ["bool"] = new("bool", typeof(bool), 1),
        ["int8"] = new("int8", typeof(sbyte), 1),
        ["uint8"] = new("uint8", typeof(byte), 1),
        ["int16"] = new("int16", typeof(short), 2),
        ["uint16"] = new("uint16", typeof(ushort), 2),
        ["int32"] = new("int32", typeof(int), 4),
        ["uint32"] = new("uint32", typeof(uint), 4),
        ["int64"] = new("int64", typeof(long), 8),
        ["uint64"] = new("uint64", typeof(ulong), 8),
        ["float16"] = new("float16", typeof(Half), 2),
        ["float32"] = new("float32", typeof(float), 4),
        ["float64"] = new("float64", typeof(double), 8),
        ["decimal128"] = new("decimal128", typeof(decimal), 16),
        ["datetime64utc"] = new("datetime64utc", typeof(DateTime), 8),
        ["datetimeoffset"] = new("datetimeoffset", typeof(DateTimeOffset), 10),
        ["duration64"] = new("duration64", typeof(TimeSpan), 8),
        ["guid"] = new("guid", typeof(Guid), 16),
        ["char16"] = new("char16", typeof(char), 2),
        ["string_utf8"] = new("string_utf8", typeof(string), -1),
    };

    internal static readonly Dictionary<Type, NvzTypeInfo> TypeByClr = TypeByCode.Values.ToDictionary(v => v.ClrType);

    internal static byte[] Compress(ReadOnlySpan<byte> data, NvzCompression compression, CompressionLevel level)
    {
        switch (compression)
        {
            case NvzCompression.None:
                return data.ToArray();
            case NvzCompression.Brotli:
                {
                    using var ms = new MemoryStream();
                    using (var brotli = new BrotliStream(ms, level, leaveOpen: true))
                    {
                        brotli.Write(data);
                    }
                    return ms.ToArray();
                }
            default:
                throw new ArgumentOutOfRangeException(nameof(compression), compression, "Unsupported compression.");
        }
    }

    internal static byte[] Decompress(ReadOnlySpan<byte> stored, NvzCompression compression, int expectedMaxLengthHint, string? source, string context)
    {
        try
        {
            switch (compression)
            {
                case NvzCompression.None:
                    return stored.ToArray();
                case NvzCompression.Brotli:
                    {
                        using var input = new MemoryStream(stored.ToArray());
                        using var brotli = new BrotliStream(input, CompressionMode.Decompress, leaveOpen: false);
                        using var output = expectedMaxLengthHint > 0 ? new MemoryStream(expectedMaxLengthHint) : new MemoryStream();
                        brotli.CopyTo(output);
                        return output.ToArray();
                    }
                default:
                    throw Corrupt(source, $"Unsupported compression '{compression}' in {context}.");
            }
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw Corrupt(source, $"Failed to decompress {context}: {ex.Message}", ex);
        }
    }

    internal static void WriteUInt64LE(Stream stream, ulong value)
    {
        Span<byte> buf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(buf, value);
        stream.Write(buf);
    }

    internal static ulong ReadUInt64LE(Stream stream, string? source, string context)
    {
        Span<byte> buf = stackalloc byte[8];
        ReadExactly(stream, buf, source, context);
        return BinaryPrimitives.ReadUInt64LittleEndian(buf);
    }

    internal static void ReadExactly(Stream stream, Span<byte> buffer, string? source, string context)
    {
        try
        {
            stream.ReadExactly(buffer);
        }
        catch (EndOfStreamException ex)
        {
            throw Corrupt(source, $"Unexpected end of stream while reading {context}.", ex);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read {context}: {ex.Message}", source, "Nvz.Read", ex);
        }
    }

    internal static async Task ReadExactlyAsync(Stream stream, Memory<byte> buffer, string? source, string context, CancellationToken cancellationToken)
    {
        try
        {
            await stream.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
        }
        catch (EndOfStreamException ex)
        {
            throw Corrupt(source, $"Unexpected end of stream while reading {context}.", ex);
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
            throw new NivaraIOException($"Failed to read {context}: {ex.Message}", source, "Nvz.Read", ex);
        }
    }

    internal static void ValidateBlockRef(NvzBlockRef blockRef, string? source, string context)
    {
        if (blockRef.Length > long.MaxValue || blockRef.Offset > long.MaxValue)
            throw Corrupt(source, $"{context} has an offset/length that exceeds supported range.");
    }

    internal static byte[] ReadBlock(Stream stream, long payloadStart, NvzBlockRef blockRef, bool verifyChecksum, string? source, string context)
    {
        ValidateBlockRef(blockRef, source, context);
        var offset = checked(payloadStart + (long)blockRef.Offset);
        if (stream.CanSeek)
            stream.Seek(offset, SeekOrigin.Begin);

        var len = checked((int)blockRef.Length);
        var stored = new byte[len];
        ReadExactly(stream, stored, source, context);

        if (verifyChecksum)
        {
            var actual = Crc32C.ComputeHex(stored);
            if (!string.Equals(actual, blockRef.Checksum, StringComparison.Ordinal))
                throw Corrupt(source, $"Checksum mismatch for {context}. Expected '{blockRef.Checksum}', actual '{actual}'.");
        }

        var compression = ParseCompression(blockRef.Compression, source, context);
        return Decompress(stored, compression, expectedMaxLengthHint: 0, source, context);
    }

    internal static async Task<byte[]> ReadBlockAsync(Stream stream, long payloadStart, NvzBlockRef blockRef, bool verifyChecksum, string? source, string context, CancellationToken cancellationToken)
    {
        ValidateBlockRef(blockRef, source, context);
        var offset = checked(payloadStart + (long)blockRef.Offset);
        if (stream.CanSeek)
            stream.Seek(offset, SeekOrigin.Begin);

        var len = checked((int)blockRef.Length);
        var stored = new byte[len];
        await ReadExactlyAsync(stream, stored, source, context, cancellationToken).ConfigureAwait(false);

        if (verifyChecksum)
        {
            var actual = Crc32C.ComputeHex(stored);
            if (!string.Equals(actual, blockRef.Checksum, StringComparison.Ordinal))
                throw Corrupt(source, $"Checksum mismatch for {context}. Expected '{blockRef.Checksum}', actual '{actual}'.");
        }

        var compression = ParseCompression(blockRef.Compression, source, context);
        return Decompress(stored, compression, expectedMaxLengthHint: 0, source, context);
    }
}

internal sealed class NvzTypeInfo(string typeCode, Type clrType, int fixedSize)
{
    public string TypeCode { get; } = typeCode;
    public Type ClrType { get; } = clrType;
    public int FixedSize { get; } = fixedSize;
    public bool IsString => ClrType == typeof(string);
}

internal sealed class NvzManifest
{
    [JsonPropertyName("format")]
    public string? Format { get; set; }

    [JsonPropertyName("kind")]
    public string? Kind { get; set; }

    [JsonPropertyName("version")]
    public int Version { get; set; }

    [JsonPropertyName("createdBy")]
    public string? CreatedBy { get; set; }

    [JsonPropertyName("rowCount")]
    public ulong RowCount { get; set; }

    [JsonPropertyName("columns")]
    public List<NvzColumnDef>? Columns { get; set; }

    [JsonPropertyName("rowGroups")]
    public List<NvzRowGroupDef>? RowGroups { get; set; }
}

internal sealed class NvzColumnDef
{
    [JsonPropertyName("name")]
    public string? Name { get; set; }

    [JsonPropertyName("typeCode")]
    public string? TypeCode { get; set; }

    [JsonPropertyName("nullable")]
    public bool Nullable { get; set; }
}

internal sealed class NvzRowGroupDef
{
    [JsonPropertyName("rowCount")]
    public ulong RowCount { get; set; }

    [JsonPropertyName("columns")]
    public Dictionary<string, NvzRowGroupColumnDef>? Columns { get; set; }
}

internal sealed class NvzRowGroupColumnDef
{
    [JsonPropertyName("valueBlock")]
    public NvzBlockRef? ValueBlock { get; set; }

    [JsonPropertyName("validityBlock")]
    public NvzBlockRef? ValidityBlock { get; set; }

    [JsonPropertyName("offsetsBlock")]
    public NvzBlockRef? OffsetsBlock { get; set; }

    [JsonPropertyName("valueCount")]
    public ulong ValueCount { get; set; }
}

internal sealed class NvzBlockRef
{
    [JsonPropertyName("offset")]
    public ulong Offset { get; set; }

    [JsonPropertyName("length")]
    public ulong Length { get; set; }

    [JsonPropertyName("encoding")]
    public string? Encoding { get; set; }

    [JsonPropertyName("compression")]
    public string? Compression { get; set; }

    [JsonPropertyName("checksum")]
    public string? Checksum { get; set; }
}

internal static class Crc32C
{
    // Castagnoli polynomial, reflected form.
    private const uint Polynomial = 0x82F63B78u;
    private static readonly uint[] Table = CreateTable();

    private static uint[] CreateTable()
    {
        var table = new uint[256];
        for (uint i = 0; i < table.Length; i++)
        {
            uint crc = i;
            for (int j = 0; j < 8; j++)
                crc = (crc & 1) != 0 ? (crc >> 1) ^ Polynomial : (crc >> 1);
            table[i] = crc;
        }
        return table;
    }

    internal static uint Compute(ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        for (int i = 0; i < data.Length; i++)
            crc = Table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
        return ~crc;
    }

    internal static string ComputeHex(ReadOnlySpan<byte> data) => Compute(data).ToString("x8");
}

internal static class NvzValidity
{
    internal static int GetBitmapLength(int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        return length == 0 ? 0 : ((length - 1) >> 3) + 1;
    }

    // Packs Nivara null mask (true = null) to .nvz validity (1 = valid, 0 = null), LSB-first.
    internal static byte[]? PackValidityOrNull(ReadOnlySpan<bool> nullMask, int length, bool hasNulls)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        if (!hasNulls)
            return null;

        if (!nullMask.IsEmpty && nullMask.Length != length)
            throw new ArgumentException($"Null mask length {nullMask.Length} does not match slot count {length}.", nameof(nullMask));

        if (nullMask.IsEmpty)
            return null;

        var hasAnyNull = false;
        for (int i = 0; i < length; i++)
        {
            if (nullMask[i])
            {
                hasAnyNull = true;
                break;
            }
        }

        if (!hasAnyNull)
            return null;

        var packed = new byte[GetBitmapLength(length)];
        int fullBytes = length >> 3;
        for (int b = 0; b < fullBytes; b++)
        {
            int i = b << 3;
            packed[b] = (byte)(
                (nullMask[i] ? 0 : 1) |
                (nullMask[i + 1] ? 0 : 2) |
                (nullMask[i + 2] ? 0 : 4) |
                (nullMask[i + 3] ? 0 : 8) |
                (nullMask[i + 4] ? 0 : 16) |
                (nullMask[i + 5] ? 0 : 32) |
                (nullMask[i + 6] ? 0 : 64) |
                (nullMask[i + 7] ? 0 : 128));
        }

        for (int i = fullBytes << 3; i < length; i++)
        {
            if (!nullMask[i])
                packed[i >> 3] |= (byte)(1 << (i & 7));
        }

        return packed;
    }

    // Unpacks .nvz validity (1 = valid, 0 = null) to Nivara null mask (true = null).
    internal static bool[]? UnpackToNullMaskOrNull(byte[]? validityBitmap, int length, string? source, string context)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        if (validityBitmap is null)
            return null;

        int required = GetBitmapLength(length);
        if (validityBitmap.Length < required)
            throw NvzFormat.Corrupt(source, $"Validity bitmap for {context} must be at least {required} bytes for {length} values but was {validityBitmap.Length}.");

        var mask = new bool[length];
        var hasAnyNull = false;
        for (int i = 0; i < length; i++)
        {
            var isValid = (validityBitmap[i >> 3] & (1 << (i & 7))) != 0;
            if (!isValid)
            {
                mask[i] = true;
                hasAnyNull = true;
            }
        }

        // Absent validity means all valid; an all-valid bitmap is also accepted but canonical writer never emits it.
        return hasAnyNull ? mask : null;
    }
}

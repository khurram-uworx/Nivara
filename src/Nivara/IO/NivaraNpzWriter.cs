using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;

namespace Nivara.IO;

internal static class NivaraNpzWriter
{
    internal static void Write(NivaraFrame frame, string filePath)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        try
        {
            using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
            Write(frame, stream, filePath);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to write .npz file '{filePath}': {ex.Message}", filePath, "Npz.Write", ex);
        }
    }

    internal static async Task WriteAsync(NivaraFrame frame, string filePath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        try
        {
            using var stream = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None, 4096, FileOptions.Asynchronous);
            await WriteAsync(frame, stream, filePath, cancellationToken).ConfigureAwait(false);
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
            throw new NivaraIOException($"Failed to write .npz file '{filePath}': {ex.Message}", filePath, "Npz.Write", ex);
        }
    }

    internal static void Write(NivaraFrame frame, Stream stream, string? source = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        try
        {
            using var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true);
            WriteToArchive(frame, archive, source);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to write .npz data: {ex.Message}", source, "Npz.Write", ex);
        }
    }

    internal static async Task WriteAsync(NivaraFrame frame, Stream stream, string? source = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        cancellationToken.ThrowIfCancellationRequested();

        try
        {
            using var archive = new ZipArchive(stream, ZipArchiveMode.Create, leaveOpen: true);
            await WriteToArchiveAsync(frame, archive, source, cancellationToken).ConfigureAwait(false);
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
            throw new NivaraIOException($"Failed to write .npz data: {ex.Message}", source, "Npz.Write", ex);
        }
    }

    static void WriteToArchive(NivaraFrame frame, ZipArchive archive, string? source)
    {
        var manifest = BuildManifest(frame, source);

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var name = frame.ColumnNames[i];
            var column = frame.GetColumn(name);
            var clrType = frame.Schema.GetColumnType(name);
            var typeInfo = NpzFormat.GetTypeInfo(clrType);
            var def = manifest.Columns![i];

            var values = EncodeColumn(column, typeInfo, frame.RowCount, out var nullMask);
            WriteEntry(archive, def.NpyEntry!, typeInfo.Descr, [frame.RowCount], values);

            if (nullMask is not null)
            {
                var maskBytes = EncodeNullMask(nullMask);
                WriteEntry(archive, def.NullMaskEntry!, "|b1", [frame.RowCount], maskBytes);
            }
        }

        WriteManifest(archive, manifest);
    }

    static async Task WriteToArchiveAsync(NivaraFrame frame, ZipArchive archive, string? source, CancellationToken cancellationToken)
    {
        var manifest = BuildManifest(frame, source);

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var name = frame.ColumnNames[i];
            var column = frame.GetColumn(name);
            var clrType = frame.Schema.GetColumnType(name);
            var typeInfo = NpzFormat.GetTypeInfo(clrType);
            var def = manifest.Columns![i];

            var values = EncodeColumn(column, typeInfo, frame.RowCount, out var nullMask);
            await WriteEntryAsync(archive, def.NpyEntry!, typeInfo.Descr, [frame.RowCount], values, cancellationToken).ConfigureAwait(false);

            if (nullMask is not null)
            {
                var maskBytes = EncodeNullMask(nullMask);
                await WriteEntryAsync(archive, def.NullMaskEntry!, "|b1", [frame.RowCount], maskBytes, cancellationToken).ConfigureAwait(false);
            }
        }

        await WriteManifestAsync(archive, manifest, cancellationToken).ConfigureAwait(false);
    }

    static NpzManifest BuildManifest(NivaraFrame frame, string? source)
    {
        var columns = new List<NpzColumnDef>(frame.ColumnCount);
        var seen = new HashSet<string>(StringComparer.Ordinal);

        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var name = frame.ColumnNames[i];
            if (!seen.Add(name))
                throw new NivaraIOException($"Cannot write .npz: duplicate column name '{name}'.", source, "Npz.Write");

            var column = frame.GetColumn(name);
            var clrType = frame.Schema.GetColumnType(name);
            var typeInfo = NpzFormat.GetTypeInfo(clrType);
            ValidateColumnType(column, typeInfo, name);

            var nullable = column.HasNulls || !clrType.IsValueType || Nullable.GetUnderlyingType(clrType) != null;
            columns.Add(new NpzColumnDef
            {
                Name = name,
                TypeCode = typeInfo.TypeCode,
                Nullable = nullable,
                NpyEntry = NpzFormat.ColumnEntryName(name),
                NullMaskEntry = null // set during write when nulls present
            });
        }

        // Precompute null-mask entry names (we need to know before manifest write; manifest written last but we can set names now).
        for (int i = 0; i < frame.ColumnCount; i++)
        {
            var name = frame.ColumnNames[i];
            var column = frame.GetColumn(name);
            if (column.HasNulls)
                columns[i].NullMaskEntry = NpzFormat.NullMaskEntryName(name);
        }

        var manifest = new NpzManifest
        {
            Format = NpzFormat.FormatName,
            Version = NpzFormat.CurrentVersion,
            NullMaskSemantic = NpzFormat.NullMaskSemantic,
            Columns = columns
        };
        NpzFormat.ValidateManifest(manifest, source);
        return manifest;
    }

    static void ValidateColumnType(IColumn column, NpzTypeInfo type, string name)
    {
        var actual = Nullable.GetUnderlyingType(column.ElementType) ?? column.ElementType;
        if (actual != type.ClrType)
            throw new UnsupportedTypeException(column.ElementType, $"Column '{name}' CLR type '{column.ElementType.Name}' does not match .npz typeCode '{type.TypeCode}'.");
    }

    static byte[] EncodeColumn(IColumn column, NpzTypeInfo type, int length, out bool[]? nullMask)
    {
        nullMask = GetNullMask(column, length);
        var buffer = new byte[checked(length * type.Size)];
        switch (type.TypeCode)
        {
            case "bool":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : (((NivaraColumn<bool>)column)[i] ? (byte)1 : (byte)0);
                break;
            case "int8":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : unchecked((byte)((NivaraColumn<sbyte>)column)[i]);
                break;
            case "uint8":
                for (int i = 0; i < length; i++) buffer[i] = IsNull(nullMask, i) ? (byte)0 : ((NivaraColumn<byte>)column)[i];
                break;
            case "int16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (short)0 : ((NivaraColumn<short>)column)[i]);
                break;
            case "uint16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (ushort)0 : ((NivaraColumn<ushort>)column)[i]);
                break;
            case "int32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt32LittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0 : ((NivaraColumn<int>)column)[i]);
                break;
            case "uint32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0u : ((NivaraColumn<uint>)column)[i]);
                break;
            case "int64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteInt64LittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0L : ((NivaraColumn<long>)column)[i]);
                break;
            case "uint64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteUInt64LittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0UL : ((NivaraColumn<ulong>)column)[i]);
                break;
            case "float16":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteHalfLittleEndian(buffer.AsSpan(i * 2, 2), IsNull(nullMask, i) ? (Half)0 : ((NivaraColumn<Half>)column)[i]);
                break;
            case "float32":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteSingleLittleEndian(buffer.AsSpan(i * 4, 4), IsNull(nullMask, i) ? 0f : ((NivaraColumn<float>)column)[i]);
                break;
            case "float64":
                for (int i = 0; i < length; i++) BinaryPrimitives.WriteDoubleLittleEndian(buffer.AsSpan(i * 8, 8), IsNull(nullMask, i) ? 0d : ((NivaraColumn<double>)column)[i]);
                break;
            default:
                throw new UnsupportedTypeException(type.ClrType, $"TypeCode '{type.TypeCode}' is not supported for .npz encoding.");
        }
        return buffer;
    }

    static bool[]? GetNullMask(IColumn column, int length)
    {
        if (!column.HasNulls)
            return null;

        var mask = new bool[length];
        var any = false;
        for (int i = 0; i < length; i++)
        {
            if (column.IsNull(i))
            {
                mask[i] = true;
                any = true;
            }
        }

        return any ? mask : null;
    }

    static byte[] EncodeNullMask(bool[] nullMask)
    {
        var bytes = new byte[nullMask.Length];
        for (int i = 0; i < nullMask.Length; i++)
            bytes[i] = nullMask[i] ? (byte)1 : (byte)0;
        return bytes;
    }

    static void WriteEntry(ZipArchive archive, string entryName, string descr, int[] shape, byte[] payload)
    {
        var entry = archive.CreateEntry(entryName, CompressionLevel.Optimal);
        using var entryStream = entry.Open();
        NpyFormat.WriteArray(entryStream, descr, shape, payload);
    }

    static async Task WriteEntryAsync(ZipArchive archive, string entryName, string descr, int[] shape, byte[] payload, CancellationToken cancellationToken)
    {
        var entry = archive.CreateEntry(entryName, CompressionLevel.Optimal);
        using var entryStream = entry.Open();
        await NpyFormat.WriteArrayAsync(entryStream, descr, shape, payload, cancellationToken).ConfigureAwait(false);
    }

    static void WriteManifest(ZipArchive archive, NpzManifest manifest)
    {
        var entry = archive.CreateEntry(NpzFormat.ManifestEntryName, CompressionLevel.Optimal);
        using var entryStream = entry.Open();
        JsonSerializer.Serialize(entryStream, manifest, NpzFormat.ManifestJsonOptions);
    }

    static async Task WriteManifestAsync(ZipArchive archive, NpzManifest manifest, CancellationToken cancellationToken)
    {
        var entry = archive.CreateEntry(NpzFormat.ManifestEntryName, CompressionLevel.Optimal);
        using var entryStream = entry.Open();
        await JsonSerializer.SerializeAsync(entryStream, manifest, NpzFormat.ManifestJsonOptions, cancellationToken).ConfigureAwait(false);
    }

    static bool IsNull(bool[]? nullMask, int index) => nullMask is not null && nullMask[index];
}

using System.Buffers.Binary;
using System.IO.Compression;
using System.Text.Json;

namespace Nivara.IO;

internal static class NivaraNpzReader
{
    internal static NivaraFrame Read(string filePath)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
            return Read(stream, filePath);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (FileNotFoundException)
        {
            throw;
        }
        catch (Exception ex) when (ex is InvalidDataException or FormatException)
        {
            throw new DataCorruptionException($"Invalid .npz file '{filePath}': {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .npz file '{filePath}': {ex.Message}", filePath, "Npz.Read", ex);
        }
    }

    internal static async Task<NivaraFrame> ReadAsync(string filePath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        try
        {
            using var stream = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous | FileOptions.SequentialScan);
            return await ReadAsync(stream, filePath, cancellationToken).ConfigureAwait(false);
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
        catch (Exception ex) when (ex is InvalidDataException or FormatException)
        {
            throw new DataCorruptionException($"Invalid .npz file '{filePath}': {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .npz file '{filePath}': {ex.Message}", filePath, "Npz.Read", ex);
        }
    }

    internal static NivaraFrame Read(Stream stream, string? source = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        try
        {
            using var archive = new ZipArchive(stream, ZipArchiveMode.Read, leaveOpen: true);
            return ReadFromArchive(archive, source);
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex) when (ex is InvalidDataException or FormatException)
        {
            throw new DataCorruptionException($"Invalid .npz data: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .npz data: {ex.Message}", source, "Npz.Read", ex);
        }
    }

    internal static async Task<NivaraFrame> ReadAsync(Stream stream, string? source = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        cancellationToken.ThrowIfCancellationRequested();

        try
        {
            using var archive = new ZipArchive(stream, ZipArchiveMode.Read, leaveOpen: true);
            return await ReadFromArchiveAsync(archive, source, cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (Exception ex) when (ex is InvalidDataException or FormatException)
        {
            throw new DataCorruptionException($"Invalid .npz data: {ex.Message}", ex);
        }
        catch (Exception ex)
        {
            throw new NivaraIOException($"Failed to read .npz data: {ex.Message}", source, "Npz.Read", ex);
        }
    }

    static NivaraFrame ReadFromArchive(ZipArchive archive, string? source)
    {
        var manifest = ReadManifest(archive, source);
        NpzFormat.ValidateManifest(manifest, source);

        var columns = new List<(string Name, IColumn Column)>(manifest.Columns!.Count);
        foreach (var colDef in manifest.Columns!)
        {
            var name = colDef.Name!;
            var typeInfo = NpzFormat.GetTypeInfoByCode(colDef.TypeCode!, source, name);
            var (values, rowCount) = ReadColumnValues(archive, colDef, typeInfo, source);
            var nullMask = ReadNullMask(archive, colDef, rowCount, source);
            var column = BuildColumn(typeInfo, values, nullMask, rowCount, source, name);
            columns.Add((name, column));
        }

        ValidateConsistentRowCount(columns, source);
        return NivaraFrame.Create(columns.ToArray());
    }

    static async Task<NivaraFrame> ReadFromArchiveAsync(ZipArchive archive, string? source, CancellationToken cancellationToken)
    {
        var manifest = await ReadManifestAsync(archive, source, cancellationToken).ConfigureAwait(false);
        NpzFormat.ValidateManifest(manifest, source);

        var columns = new List<(string Name, IColumn Column)>(manifest.Columns!.Count);
        foreach (var colDef in manifest.Columns!)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var name = colDef.Name!;
            var typeInfo = NpzFormat.GetTypeInfoByCode(colDef.TypeCode!, source, name);
            var (values, rowCount) = await ReadColumnValuesAsync(archive, colDef, typeInfo, source, cancellationToken).ConfigureAwait(false);
            var nullMask = await ReadNullMaskAsync(archive, colDef, rowCount, source, cancellationToken).ConfigureAwait(false);
            var column = BuildColumn(typeInfo, values, nullMask, rowCount, source, name);
            columns.Add((name, column));
        }

        ValidateConsistentRowCount(columns, source);
        return NivaraFrame.Create(columns.ToArray());
    }

    static NpzManifest ReadManifest(ZipArchive archive, string? source)
    {
        var entry = archive.GetEntry(NpzFormat.ManifestEntryName)
            ?? throw NpyFormat.Corrupt(source, $"Missing required manifest entry '{NpzFormat.ManifestEntryName}'.");

        using var stream = entry.Open();
        try
        {
            var manifest = JsonSerializer.Deserialize<NpzManifest>(stream, NpzFormat.ManifestJsonOptions);
            if (manifest is null)
                throw NpyFormat.Corrupt(source, "NPZ manifest JSON is null.");
            return manifest;
        }
        catch (JsonException ex)
        {
            throw NpyFormat.Corrupt(source, $"NPZ manifest JSON is invalid: {ex.Message}", ex);
        }
    }

    static async Task<NpzManifest> ReadManifestAsync(ZipArchive archive, string? source, CancellationToken cancellationToken)
    {
        var entry = archive.GetEntry(NpzFormat.ManifestEntryName)
            ?? throw NpyFormat.Corrupt(source, $"Missing required manifest entry '{NpzFormat.ManifestEntryName}'.");

        using var stream = entry.Open();
        try
        {
            var manifest = await JsonSerializer.DeserializeAsync<NpzManifest>(stream, NpzFormat.ManifestJsonOptions, cancellationToken).ConfigureAwait(false);
            if (manifest is null)
                throw NpyFormat.Corrupt(source, "NPZ manifest JSON is null.");
            return manifest;
        }
        catch (JsonException ex)
        {
            throw NpyFormat.Corrupt(source, $"NPZ manifest JSON is invalid: {ex.Message}", ex);
        }
    }

    static (byte[] Bytes, int RowCount) ReadColumnValues(ZipArchive archive, NpzColumnDef colDef, NpzTypeInfo typeInfo, string? source)
    {
        var entry = archive.GetEntry(colDef.NpyEntry!)
            ?? throw NpyFormat.Corrupt(source, $"Missing NPY entry '{colDef.NpyEntry}' for column '{colDef.Name}'.");

        using var stream = entry.Open();
        var header = NpyFormat.ReadHeader(stream, source, $"Column '{colDef.Name}' ({colDef.NpyEntry})");
        ValidateDataHeader(header, typeInfo, source, $"Column '{colDef.Name}'");
        var rowCount = GetRowCount(header, source, $"Column '{colDef.Name}'");
        var expectedBytes = checked(rowCount * typeInfo.Size);
        var bytes = ReadExactlyBytes(stream, expectedBytes, source, $"column '{colDef.Name}' data");
        return (bytes, rowCount);
    }

    static async Task<(byte[] Bytes, int RowCount)> ReadColumnValuesAsync(ZipArchive archive, NpzColumnDef colDef, NpzTypeInfo typeInfo, string? source, CancellationToken cancellationToken)
    {
        var entry = archive.GetEntry(colDef.NpyEntry!)
            ?? throw NpyFormat.Corrupt(source, $"Missing NPY entry '{colDef.NpyEntry}' for column '{colDef.Name}'.");

        using var stream = entry.Open();
        var header = await NpyFormat.ReadHeaderAsync(stream, source, $"Column '{colDef.Name}' ({colDef.NpyEntry})", cancellationToken).ConfigureAwait(false);
        ValidateDataHeader(header, typeInfo, source, $"Column '{colDef.Name}'");
        var rowCount = GetRowCount(header, source, $"Column '{colDef.Name}'");
        var expectedBytes = checked(rowCount * typeInfo.Size);
        var bytes = await ReadExactlyBytesAsync(stream, expectedBytes, source, $"column '{colDef.Name}' data", cancellationToken).ConfigureAwait(false);
        return (bytes, rowCount);
    }

    static bool[]? ReadNullMask(ZipArchive archive, NpzColumnDef colDef, int rowCount, string? source)
    {
        if (string.IsNullOrEmpty(colDef.NullMaskEntry))
            return null;

        var entry = archive.GetEntry(colDef.NullMaskEntry)
            ?? throw NpyFormat.Corrupt(source, $"Missing null-mask entry '{colDef.NullMaskEntry}' for column '{colDef.Name}'.");

        using var stream = entry.Open();
        var header = NpyFormat.ReadHeader(stream, source, $"Null mask '{colDef.NullMaskEntry}' for column '{colDef.Name}'");
        ValidateMaskHeader(header, source, colDef.Name!);
        var maskRowCount = GetRowCount(header, source, $"Null mask for column '{colDef.Name}'");
        if (maskRowCount != rowCount)
            throw NpyFormat.Corrupt(source, $"Null mask for column '{colDef.Name}' has length {maskRowCount} but column has {rowCount} values.");

        var bytes = ReadExactlyBytes(stream, rowCount, source, $"null mask for column '{colDef.Name}'");
        var mask = new bool[rowCount];
        var any = false;
        for (int i = 0; i < rowCount; i++)
        {
            if (bytes[i] != 0)
            {
                mask[i] = true;
                any = true;
            }
        }

        // Absent mask is the canonical "no nulls" representation; but tolerate explicit all-false mask on read.
        return any ? mask : null;
    }

    static async Task<bool[]?> ReadNullMaskAsync(ZipArchive archive, NpzColumnDef colDef, int rowCount, string? source, CancellationToken cancellationToken)
    {
        if (string.IsNullOrEmpty(colDef.NullMaskEntry))
            return null;

        var entry = archive.GetEntry(colDef.NullMaskEntry)
            ?? throw NpyFormat.Corrupt(source, $"Missing null-mask entry '{colDef.NullMaskEntry}' for column '{colDef.Name}'.");

        using var stream = entry.Open();
        var header = await NpyFormat.ReadHeaderAsync(stream, source, $"Null mask '{colDef.NullMaskEntry}' for column '{colDef.Name}'", cancellationToken).ConfigureAwait(false);
        ValidateMaskHeader(header, source, colDef.Name!);
        var maskRowCount = GetRowCount(header, source, $"Null mask for column '{colDef.Name}'");
        if (maskRowCount != rowCount)
            throw NpyFormat.Corrupt(source, $"Null mask for column '{colDef.Name}' has length {maskRowCount} but column has {rowCount} values.");

        var bytes = await ReadExactlyBytesAsync(stream, rowCount, source, $"null mask for column '{colDef.Name}'", cancellationToken).ConfigureAwait(false);
        var mask = new bool[rowCount];
        var any = false;
        for (int i = 0; i < rowCount; i++)
        {
            if (bytes[i] != 0)
            {
                mask[i] = true;
                any = true;
            }
        }

        return any ? mask : null;
    }

    static void ValidateDataHeader(NpyFormat.NpyHeader header, NpzTypeInfo expectedType, string? source, string context)
    {
        if (header.FortranOrder)
            throw NpyFormat.Corrupt(source, $"{context} is Fortran-ordered, which is unsupported. Only C-contiguous (fortran_order=False) arrays are supported.");

        if (header.Shape.Length != 1)
            throw NpyFormat.Corrupt(source, $"{context} has shape ({string.Join(", ", header.Shape)}); only 1D arrays are supported for NPZ frame columns.");

        var actual = NpzFormat.GetTypeInfoByDescr(header.Descr, source, context);
        if (actual.TypeCode != expectedType.TypeCode)
            throw NpyFormat.Corrupt(source, $"{context} dtype '{header.Descr}' does not match manifest typeCode '{expectedType.TypeCode}' (expected '{expectedType.Descr}').");
    }

    static void ValidateMaskHeader(NpyFormat.NpyHeader header, string? source, string columnName)
    {
        if (header.FortranOrder)
            throw NpyFormat.Corrupt(source, $"Null mask for column '{columnName}' is Fortran-ordered, which is unsupported.");

        if (header.Shape.Length != 1)
            throw NpyFormat.Corrupt(source, $"Null mask for column '{columnName}' must be a 1D array.");

        // Accept bool/uint8/int8 masks.
        if (header.Descr is not ("|b1" or "|u1" or "|i1"))
            throw NpyFormat.Corrupt(source, $"Null mask for column '{columnName}' has unsupported dtype '{header.Descr}'. Expected '|b1', '|u1', or '|i1'.");
    }

    static int GetRowCount(NpyFormat.NpyHeader header, string? source, string context)
    {
        if (header.Shape.Length != 1)
            throw NpyFormat.Corrupt(source, $"{context} must be 1D.");
        return header.Shape[0];
    }

    static byte[] ReadExactlyBytes(Stream stream, int expectedBytes, string? source, string context)
    {
        var bytes = new byte[expectedBytes];
        try
        {
            stream.ReadExactly(bytes);
        }
        catch (EndOfStreamException ex)
        {
            throw NpyFormat.Corrupt(source, $"Unexpected end of stream while reading {context}. Expected {expectedBytes} bytes.", ex);
        }

        // Ensure there is no trailing garbage (best-effort: if stream supports it).
        var extra = stream.ReadByte();
        if (extra != -1)
            throw NpyFormat.Corrupt(source, $"{context} has trailing bytes beyond the declared shape.");

        return bytes;
    }

    static async Task<byte[]> ReadExactlyBytesAsync(Stream stream, int expectedBytes, string? source, string context, CancellationToken cancellationToken)
    {
        var bytes = new byte[expectedBytes];
        try
        {
            await stream.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
        }
        catch (EndOfStreamException ex)
        {
            throw NpyFormat.Corrupt(source, $"Unexpected end of stream while reading {context}. Expected {expectedBytes} bytes.", ex);
        }

        var extraBuf = new byte[1];
        var read = await stream.ReadAsync(extraBuf.AsMemory(0, 1), cancellationToken).ConfigureAwait(false);
        if (read != 0)
            throw NpyFormat.Corrupt(source, $"{context} has trailing bytes beyond the declared shape.");

        return bytes;
    }

    static IColumn BuildColumn(NpzTypeInfo typeInfo, byte[] valueBytes, bool[]? nullMask, int rowCount, string? source, string columnName)
    {
        var expected = checked(rowCount * typeInfo.Size);
        if (valueBytes.Length != expected)
            throw NpyFormat.Corrupt(source, $"Column '{columnName}' data length {valueBytes.Length} does not match expected {expected} bytes.");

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
            default:
                throw new UnsupportedTypeException(typeInfo.ClrType, $"TypeCode '{typeInfo.TypeCode}' is not supported for .npz decoding.");
        }
    }

    static IColumn MakeColumn<T>(int rowCount, bool[]? nullMask, Func<int, T> getter)
    {
        var values = new T[rowCount];
        for (int i = 0; i < rowCount; i++)
            values[i] = getter(i);

        return nullMask is null
            ? NivaraColumn<T>.Create(values)
            : NivaraColumn<T>.CreateFromOwnedArrays(values, nullMask);
    }

    static void ValidateConsistentRowCount(List<(string Name, IColumn Column)> columns, string? source)
    {
        if (columns.Count == 0)
            return;

        var expected = columns[0].Column.Length;
        for (int i = 1; i < columns.Count; i++)
        {
            if (columns[i].Column.Length != expected)
                throw NpyFormat.Corrupt(source, $"Column '{columns[i].Name}' length {columns[i].Column.Length} does not match expected row count {expected}.");
        }
    }
}

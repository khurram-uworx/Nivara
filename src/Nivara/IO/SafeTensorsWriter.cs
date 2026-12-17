using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;

namespace Nivara.IO;

/// <summary>
/// Writes SafeTensors tensor bundles.
/// </summary>
/// <remarks>
/// Tensor entries are written in ordinal-sorted name order (<see cref="StringComparer.Ordinal"/>)
/// so file layout is deterministic regardless of input dictionary enumeration order.
/// </remarks>
public static class SafeTensorsWriter
{
    /// <summary>
    /// Writes F32 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (float[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "F32", ToBytesF32, metadata: null);

    /// <summary>
    /// Writes F32 tensors and header metadata to a safetensors file.
    /// </summary>
    /// <remarks>
    /// Tensors are written in ordinal-sorted name order and metadata keys in ordinal-sorted key order
    /// for deterministic output. Metadata values are written as JSON strings.
    /// </remarks>
    public static void Write(
        string path,
        IDictionary<string, (float[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        WriteCore(path, tensors, "F32", ToBytesF32, metadata);
    }

    /// <summary>
    /// Writes I32 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (int[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "I32", ToBytesI32, metadata: null);

    /// <summary>
    /// Writes I32 tensors and header metadata to a safetensors file.
    /// </summary>
    /// <remarks>
    /// Tensors are written in ordinal-sorted name order and metadata keys in ordinal-sorted key order
    /// for deterministic output. Metadata values are written as JSON strings.
    /// </remarks>
    public static void Write(
        string path,
        IDictionary<string, (int[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        WriteCore(path, tensors, "I32", ToBytesI32, metadata);
    }

    /// <summary>
    /// Writes I64 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (long[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "I64", ToBytesI64, metadata: null);

    /// <summary>
    /// Writes I64 tensors and header metadata to a safetensors file.
    /// </summary>
    /// <remarks>
    /// Tensors are written in ordinal-sorted name order and metadata keys in ordinal-sorted key order
    /// for deterministic output. Metadata values are written as JSON strings.
    /// </remarks>
    public static void Write(
        string path,
        IDictionary<string, (long[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        WriteCore(path, tensors, "I64", ToBytesI64, metadata);
    }

    /// <summary>
    /// Writes F16 (Half) tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (Half[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "F16", ToBytesF16, metadata: null);

    /// <summary>
    /// Writes F16 (Half) tensors and header metadata to a safetensors file.
    /// </summary>
    /// <remarks>
    /// Tensors are written in ordinal-sorted name order and metadata keys in ordinal-sorted key order
    /// for deterministic output. Metadata values are written as JSON strings.
    /// </remarks>
    public static void Write(
        string path,
        IDictionary<string, (Half[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        WriteCore(path, tensors, "F16", ToBytesF16, metadata);
    }

    /// <summary>
    /// Writes BF16 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "BF16", ToBytesBF16, metadata: null);

    /// <summary>
    /// Writes BF16 tensors and header metadata to a safetensors file.
    /// </summary>
    /// <remarks>
    /// Tensors are written in ordinal-sorted name order and metadata keys in ordinal-sorted key order
    /// for deterministic output. Metadata values are written as JSON strings.
    /// </remarks>
    public static void Write(
        string path,
        IDictionary<string, (BFloat16[] Data, int[] Shape)> tensors,
        IReadOnlyDictionary<string, string> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        WriteCore(path, tensors, "BF16", ToBytesBF16, metadata);
    }

    static void WriteCore<TData>(
        string path,
        IDictionary<string, (TData[] Data, int[] Shape)> tensors,
        string dtype,
        Func<TData[], byte[]> toBytes,
        IReadOnlyDictionary<string, string>? metadata)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(tensors);
        var metadataEntries = ValidateAndSortMetadata(metadata);

        var entries = new List<(string Name, string Dtype, int[] Shape, byte[] Bytes)>(tensors.Count);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var kvp in tensors)
        {
            ValidateName(kvp.Key);
            if (!seen.Add(kvp.Key))
                throw new ArgumentException($"Duplicate tensor name '{kvp.Key}'.", nameof(tensors));
            var shape = kvp.Value.Shape ?? throw new ArgumentException($"Tensor '{kvp.Key}' has null shape.");
            var data = kvp.Value.Data ?? throw new ArgumentException($"Tensor '{kvp.Key}' has null data.");
            int elementSize = DtypeByteSize(dtype);
            ValidateShape(kvp.Key, shape, data.Length, elementSize);
            var bytes = toBytes(data);
            entries.Add((kvp.Key, dtype, shape, bytes));
        }

        entries.Sort(static (left, right) => StringComparer.Ordinal.Compare(left.Name, right.Name));
        WriteInternal(path, entries, metadataEntries);
    }

    static KeyValuePair<string, string>[] ValidateAndSortMetadata(IReadOnlyDictionary<string, string>? metadata)
    {
        if (metadata is null || metadata.Count == 0)
            return [];

        var entries = new KeyValuePair<string, string>[metadata.Count];
        int index = 0;
        foreach (var kvp in metadata)
        {
            if (string.IsNullOrWhiteSpace(kvp.Key))
                throw new ArgumentException("Metadata key cannot be null or whitespace.", nameof(metadata));
            if (kvp.Value is null)
                throw new ArgumentException($"Metadata key '{kvp.Key}' has a null value.", nameof(metadata));
            entries[index++] = kvp;
        }

        Array.Sort(entries, static (left, right) => StringComparer.Ordinal.Compare(left.Key, right.Key));
        for (int i = 1; i < entries.Length; i++)
        {
            if (string.Equals(entries[i - 1].Key, entries[i].Key, StringComparison.Ordinal))
                throw new ArgumentException($"Metadata key '{entries[i].Key}' is duplicated.", nameof(metadata));
        }

        return entries;
    }

    static void ValidateName(string name)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Tensor name cannot be null or whitespace.");
        if (string.Equals(name, "__metadata__", StringComparison.Ordinal))
            throw new ArgumentException("Tensor name '__metadata__' is reserved for header metadata.");
    }

    static void ValidateShape(string name, int[] shape, int dataLength, int elementSize)
    {
        long count = 1;
        foreach (var d in shape)
        {
            if (d < 0) throw new ArgumentException($"Tensor '{name}' has negative dimension.");
            count *= d;
        }
        if (count != dataLength)
            throw new ArgumentException($"Tensor '{name}' shape product {count} does not match data length {dataLength}.");
    }

    static int DtypeByteSize(string dtype) => dtype switch
    {
        "F32" or "I32" => 4,
        "F16" or "BF16" => 2,
        "I64" => 8,
        _ => throw new NotSupportedException($"Unsupported dtype '{dtype}'.")
    };

    static byte[] ToBytesF32(float[] data)
    {
        var bytes = new byte[data.Length * 4];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        // On little-endian (usual), this is fine. On big-endian we'd need to swap, but .NET targets are little-endian in practice.
        return bytes;
    }

    static byte[] ToBytesI32(int[] data)
    {
        var bytes = new byte[data.Length * 4];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    static byte[] ToBytesI64(long[] data)
    {
        var bytes = new byte[data.Length * 8];
        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    static byte[] ToBytesF16(Half[] data)
    {
        var bytes = new byte[data.Length * 2];
        var src = MemoryMarshal.AsBytes(data.AsSpan());
        src.CopyTo(bytes);
        return bytes;
    }

    static byte[] ToBytesBF16(BFloat16[] data)
    {
        var bytes = new byte[data.Length * 2];
        var src = MemoryMarshal.AsBytes(data.AsSpan());
        src.CopyTo(bytes);
        return bytes;
    }

    static void WriteInternal(
        string path,
        List<(string Name, string Dtype, int[] Shape, byte[] Bytes)> entries,
        KeyValuePair<string, string>[] metadataEntries)
    {
        // Build header
        var headerDict = new Dictionary<string, object>();
        if (metadataEntries.Length > 0)
        {
            var metadata = new Dictionary<string, string>(metadataEntries.Length, StringComparer.Ordinal);
            foreach (var entry in metadataEntries)
                metadata[entry.Key] = entry.Value;
            headerDict["__metadata__"] = metadata;
        }

        int offset = 0;
        foreach (var e in entries)
        {
            var begin = offset;
            var end = offset + e.Bytes.Length;
            headerDict[e.Name] = new
            {
                dtype = e.Dtype,
                shape = e.Shape,
                data_offsets = new int[] { begin, end }
            };
            offset = end;
        }
        var headerJson = JsonSerializer.Serialize(headerDict);
        var headerBytes = Encoding.UTF8.GetBytes(headerJson);

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None);
        // header length (u64 LE)
        Span<byte> lenBuf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(lenBuf, (ulong)headerBytes.Length);
        fs.Write(lenBuf);
        fs.Write(headerBytes, 0, headerBytes.Length);
        foreach (var e in entries)
        {
            fs.Write(e.Bytes, 0, e.Bytes.Length);
        }
    }
}

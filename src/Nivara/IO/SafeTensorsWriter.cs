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
        => WriteCore(path, tensors, "F32", ToBytesF32);

    /// <summary>
    /// Writes I32 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (int[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "I32", ToBytesI32);

    /// <summary>
    /// Writes I64 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (long[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "I64", ToBytesI64);

    /// <summary>
    /// Writes F16 (Half) tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (Half[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "F16", ToBytesF16);

    /// <summary>
    /// Writes BF16 tensors to a safetensors file.
    /// </summary>
    /// <remarks>Tensors are written in ordinal-sorted name order for deterministic output.</remarks>
    public static void Write(string path, IDictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => WriteCore(path, tensors, "BF16", ToBytesBF16);

    static void WriteCore<TData>(string path, IDictionary<string, (TData[] Data, int[] Shape)> tensors, string dtype, Func<TData[], byte[]> toBytes)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(tensors);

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
        WriteInternal(path, entries);
    }

    static void ValidateName(string name)
    {
        if (string.IsNullOrWhiteSpace(name))
            throw new ArgumentException("Tensor name cannot be null or whitespace.");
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

    static void WriteInternal(string path, List<(string Name, string Dtype, int[] Shape, byte[] Bytes)> entries)
    {
        // Build header
        var headerDict = new Dictionary<string, object>();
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

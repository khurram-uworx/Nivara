using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace Nivara.IO;

/// <summary>
/// Writes SafeTensors tensor bundles.
/// </summary>
public static class SafeTensorsWriter
{
    /// <summary>
    /// Writes F32 tensors to a safetensors file.
    /// </summary>
    public static void Write(string path, IDictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(tensors);

        var entries = new List<(string Name, string Dtype, int[] Shape, byte[] Bytes)>(tensors.Count);
        foreach (var kvp in tensors)
        {
            ValidateName(kvp.Key);
            var shape = kvp.Value.Shape ?? throw new ArgumentException($"Tensor '{kvp.Key}' has null shape.");
            var data = kvp.Value.Data ?? throw new ArgumentException($"Tensor '{kvp.Key}' has null data.");
            ValidateShape(kvp.Key, shape, data.Length, 4);
            // Convert float[] to little-endian bytes
            var bytes = new byte[data.Length * 4];
            Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
            if (!BitConverter.IsLittleEndian)
            {
                // swap each float
                for (int i = 0; i < data.Length; i++)
                {
                    int off = i * 4;
                    Array.Reverse(bytes, off, 4);
                }
            }
            entries.Add((kvp.Key, "F32", shape, bytes));
        }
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
        // elementSize check is implicit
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

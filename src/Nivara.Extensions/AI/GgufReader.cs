using System.Buffers.Binary;
using System.Text;

namespace Nivara.AI;

internal static class GgufReader
{
    internal const uint GgufMagic = 0x46554747; // "GGUF" LE
    internal const uint GgufVersion3 = 3;
    internal const uint GgufVersion2 = 2;
    internal const uint DefaultAlignment = 32;

    public static GgufContainer ReadContainer(BinaryReader reader, string source)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentException.ThrowIfNullOrWhiteSpace(source);

        var magic = reader.ReadUInt32();
        if (magic != GgufMagic)
            throw new InvalidOperationException($"Not a GGUF file: '{source}' (bad magic 0x{magic:X8}).");

        var version = reader.ReadUInt32();
        if (version is not (GgufVersion2 or GgufVersion3))
            throw new NotSupportedException($"Unsupported GGUF version {version} in '{source}'. Only GGUF v2/v3 little-endian is supported.");

        var tensorCount = checked((long)reader.ReadUInt64());
        var kvCount = checked((long)reader.ReadUInt64());
        if (tensorCount < 0 || kvCount < 0)
            throw new InvalidOperationException($"Invalid GGUF header counts in '{source}'.");

        var metadata = new Dictionary<string, object?>(StringComparer.Ordinal);
        for (long i = 0; i < kvCount; i++)
        {
            var key = ReadGgufString(reader, source, $"metadata[{i}].key");
            var valueType = (GgufValueType)reader.ReadUInt32();
            metadata[key] = ReadMetadataValue(reader, valueType, source, key);
        }

        var infos = new List<GgufTensorInfo>((int)Math.Min(tensorCount, int.MaxValue));
        for (long i = 0; i < tensorCount; i++)
        {
            var name = ReadGgufString(reader, source, $"tensor[{i}].name");
            var nDims = reader.ReadUInt32();
            if (nDims == 0)
                throw new InvalidOperationException($"GGUF tensor '{name}' in '{source}' has invalid rank 0.");

            var dims = new ulong[nDims];
            for (uint d = 0; d < nDims; d++)
                dims[d] = reader.ReadUInt64();

            var type = (GgmlType)reader.ReadUInt32();
            var offset = reader.ReadUInt64();
            infos.Add(new GgufTensorInfo(name, dims, type, offset));
        }

        var alignment = GetAlignment(metadata);
        var dataStart = AlignUp((ulong)reader.BaseStream.Position, alignment);
        if ((ulong)reader.BaseStream.Length < dataStart)
            throw new InvalidOperationException($"GGUF file '{source}' is truncated before tensor data.");

        return new GgufContainer(version, metadata, infos, dataStart, alignment);
    }

    public static byte[] ReadTensorBytes(BinaryReader reader, GgufTensorInfo info, ulong dataStart, string source, long byteCount)
    {
        ArgumentNullException.ThrowIfNull(reader);
        ArgumentNullException.ThrowIfNull(info);
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "Tensor byte count must be non-negative.");

        ulong abs = checked(dataStart + info.Offset);
        if (abs + (ulong)byteCount > (ulong)reader.BaseStream.Length)
            throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' is truncated or out of bounds.");

        reader.BaseStream.Position = checked((long)abs);
        var bytes = reader.ReadBytes(checked((int)byteCount));
        if (bytes.Length != byteCount)
            throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' could not be fully read.");
        return bytes;
    }

    public static object? ReadMetadataValue(BinaryReader reader, GgufValueType valueType, string source, string key)
    {
        return valueType switch
        {
            GgufValueType.Uint8 => reader.ReadByte(),
            GgufValueType.Int8 => reader.ReadSByte(),
            GgufValueType.Uint16 => reader.ReadUInt16(),
            GgufValueType.Int16 => reader.ReadInt16(),
            GgufValueType.Uint32 => reader.ReadUInt32(),
            GgufValueType.Int32 => reader.ReadInt32(),
            GgufValueType.Float32 => reader.ReadSingle(),
            GgufValueType.Bool => ReadBool(reader, source, key),
            GgufValueType.String => ReadGgufString(reader, source, key),
            GgufValueType.Array => ReadArray(reader, source, key),
            GgufValueType.Uint64 => reader.ReadUInt64(),
            GgufValueType.Int64 => reader.ReadInt64(),
            GgufValueType.Float64 => reader.ReadDouble(),
            _ => throw new NotSupportedException($"GGUF metadata key '{key}' in '{source}' has unsupported value type {(uint)valueType}.")
        };
    }

    public static string ReadGgufString(BinaryReader reader, string source, string context)
    {
        var len = reader.ReadUInt64();
        if (len > int.MaxValue)
            throw new NotSupportedException($"GGUF string '{context}' in '{source}' is too large ({len} bytes).");
        var bytes = reader.ReadBytes(checked((int)len));
        if (bytes.Length != (int)len)
            throw new InvalidOperationException($"GGUF string '{context}' in '{source}' is truncated.");
        return Encoding.UTF8.GetString(bytes);
    }

    public static void WriteGgufString(BinaryWriter writer, string value)
    {
        var bytes = Encoding.UTF8.GetBytes(value);
        writer.Write((ulong)bytes.Length);
        writer.Write(bytes);
    }

    public static ulong GetAlignment(Dictionary<string, object?> metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (!metadata.TryGetValue("general.alignment", out var value) || value is null)
            return DefaultAlignment;

        ulong alignment = value switch
        {
            uint u => u,
            int i when i > 0 => (ulong)i,
            ulong ul => ul,
            long l when l > 0 => (ulong)l,
            _ => throw new InvalidOperationException("GGUF metadata 'general.alignment' has unsupported/invalid type.")
        };

        if (alignment == 0 || (alignment & (alignment - 1)) != 0)
            throw new InvalidOperationException($"GGUF metadata 'general.alignment' must be a power of two, got {alignment}.");

        return alignment;
    }

    public static ulong AlignUp(ulong offset, ulong alignment)
    {
        var rem = offset % alignment;
        return rem == 0 ? offset : checked(offset + (alignment - rem));
    }

    public static void WritePadding(BinaryWriter writer, long count)
    {
        if (count < 0)
            throw new InvalidOperationException("Negative GGUF padding.");
        for (long i = 0; i < count; i++)
            writer.Write((byte)0);
    }

    static bool ReadBool(BinaryReader reader, string source, string key)
    {
        var value = reader.ReadByte();
        return value switch
        {
            0 => false,
            1 => true,
            _ => throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has invalid bool value {value}.")
        };
    }

    static object ReadArray(BinaryReader reader, string source, string key)
    {
        var elementType = (GgufValueType)reader.ReadUInt32();
        var len = checked((long)reader.ReadUInt64());
        if (len < 0)
            throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has negative array length.");
        var values = new object?[len];
        for (long i = 0; i < len; i++)
            values[i] = ReadMetadataValue(reader, elementType, source, $"{key}[{i}]");
        return values;
    }
}

internal sealed record GgufContainer(
    uint Version,
    Dictionary<string, object?> Metadata,
    IReadOnlyList<GgufTensorInfo> TensorInfos,
    ulong DataStart,
    ulong Alignment);

internal enum GgufValueType : uint
{
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

internal enum GgmlType : uint
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    Q4_0_4_4 = 31,
    Q4_0_4_8 = 32,
    Q4_0_8_8 = 33,
    TQ1_0 = 34,
    TQ2_0 = 35,
    IQ4_NL_4_4 = 36,
    IQ4_NL_4_8 = 37,
    IQ4_NL_8_8 = 38,
}

internal sealed record GgufTensorInfo(string Name, ulong[] Dims, GgmlType Type, ulong Offset);

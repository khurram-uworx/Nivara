using System.Buffers.Binary;
using System.Runtime.InteropServices;

namespace Nivara.AI;

internal static class GgufTensorDecoder
{
    const int QkK = 256;
    const int KScaleSize = 12;

    public static (float[] Data, int[] Shape) Decode(GgufTensorInfo info, ReadOnlySpan<byte> bytes, string source)
    {
        ArgumentNullException.ThrowIfNull(info);
        long elementCount = checked((long)info.Dims.Aggregate(1UL, (a, b) => checked(a * b)));

        long expectedBytes = GetTensorByteLength(info, source);
        if (bytes.Length != expectedBytes)
            throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' has byte length {bytes.Length} but expected {expectedBytes} for type {info.Type} and dims [{string.Join(",", info.Dims)}].");

        float[] data = info.Type switch
        {
            GgmlType.F32 => ReadF32(bytes, elementCount),
            GgmlType.F16 => ReadF16(bytes, elementCount),
            GgmlType.BF16 => ReadBF16(bytes, elementCount),
            GgmlType.Q8_0 => DequantizeQ8_0(bytes, elementCount, source, info.Name),
            GgmlType.Q5_0 => DequantizeQ5_0(bytes, elementCount, source, info.Name),
            GgmlType.Q4_0 => DequantizeQ4_0(bytes, elementCount, source, info.Name),
            GgmlType.Q4_K => DequantizeQ4_K(bytes, elementCount, source, info.Name),
            GgmlType.Q6_K => DequantizeQ6_K(bytes, elementCount, source, info.Name),
            _ => throw new NotSupportedException($"GGUF tensor '{info.Name}' in '{source}' has unsupported type {info.Type} ({(uint)info.Type}). Supported types: F32, F16, BF16, Q8_0, Q5_0, Q4_0, Q4_K, Q6_K.")
        };

        return (data, ToLogicalShape(info));
    }

    public static int[] ToLogicalShape(GgufTensorInfo info)
    {
        // GGUF dims are [ne0, ne1, ...]. HF/loader expects [ne1, ne0] for 2D, [ne0] for 1D.
        if (info.Dims.Length == 1)
            return [checked((int)info.Dims[0])];
        if (info.Dims.Length == 2)
            return [checked((int)info.Dims[1]), checked((int)info.Dims[0])];

        var shape = new int[info.Dims.Length];
        for (int i = 0; i < info.Dims.Length; i++)
            shape[i] = checked((int)info.Dims[info.Dims.Length - 1 - i]);
        return shape;
    }

    public static long GetTensorByteLength(GgufTensorInfo info, string source)
    {
        if (info.Dims.Length == 0)
            throw new InvalidOperationException($"GGUF tensor '{info.Name}' in '{source}' has no dimensions.");

        long ne0 = checked((long)info.Dims[0]);
        long elementCount = 1;
        foreach (var d in info.Dims) elementCount = checked(elementCount * (long)d);

        var (blockElements, blockBytes) = info.Type switch
        {
            GgmlType.F32 => (1, 4),
            GgmlType.F16 => (1, 2),
            GgmlType.BF16 => (1, 2),
            GgmlType.Q8_0 => (32, 34),
            GgmlType.Q5_0 => (32, 22),
            GgmlType.Q4_0 => (32, 18),
            GgmlType.Q4_K => (256, 144),
            GgmlType.Q6_K => (256, 210),
            _ => throw new NotSupportedException($"GGUF tensor '{info.Name}' in '{source}' has unsupported type {info.Type} ({(uint)info.Type}). Supported types: F32, F16, BF16, Q8_0, Q5_0, Q4_0, Q4_K, Q6_K.")
        };

        if (ne0 % blockElements != 0)
            throw new NotSupportedException($"GGUF tensor '{info.Name}' in '{source}' has ne0={ne0}, which is not a multiple of block size {blockElements} for type {info.Type}.");

        return checked(elementCount / blockElements * blockBytes);
    }

    static void ValidateBlockBytes(ReadOnlySpan<byte> bytes, long elementCount, int blockElements, int blockBytes, string name, string source)
    {
        long expected = checked(elementCount / blockElements * blockBytes);
        if (elementCount % blockElements != 0 || bytes.Length != expected)
            throw new InvalidOperationException($"GGUF tensor '{name}' in '{source}' has invalid byte length {bytes.Length} for {elementCount} elements (type block {blockElements}/{blockBytes}).");
    }

    static float[] ReadF32(ReadOnlySpan<byte> bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 4) throw new InvalidOperationException("F32 tensor byte length mismatch.");
        var data = new float[elementCount];
        MemoryMarshal.Cast<byte, float>(bytes).CopyTo(data);
        if (!BitConverter.IsLittleEndian)
        {
            for (int i = 0; i < data.Length; i++)
                data[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(i * 4, 4)));
        }
        return data;
    }

    static float[] ReadF16(ReadOnlySpan<byte> bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 2) throw new InvalidOperationException("F16 tensor byte length mismatch.");
        var data = new float[elementCount];
        for (int i = 0; i < data.Length; i++)
            data[i] = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(i * 2, 2));
        return data;
    }

    static float[] ReadBF16(ReadOnlySpan<byte> bytes, long elementCount)
    {
        if (bytes.Length != elementCount * 2) throw new InvalidOperationException("BF16 tensor byte length mismatch.");
        var data = new float[elementCount];
        for (int i = 0; i < data.Length; i++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(i * 2, 2));
            data[i] = BitConverter.Int32BitsToSingle((int)bits << 16);
        }
        return data;
    }

    static float[] DequantizeQ8_0(ReadOnlySpan<byte> bytes, long elementCount, string source, string name)
    {
        const int blockElements = 32;
        const int blockBytes = 34;
        ValidateBlockBytes(bytes, elementCount, blockElements, blockBytes, name, source);
        var data = new float[elementCount];
        int blockCount = (int)(elementCount / blockElements);
        for (int b = 0; b < blockCount; b++)
        {
            int blockOffset = b * blockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(blockOffset, 2));
            int valueOffset = b * blockElements;
            for (int j = 0; j < blockElements; j++)
                data[valueOffset + j] = (sbyte)bytes[blockOffset + 2 + j] * d;
        }
        return data;
    }

    static float[] DequantizeQ4_0(ReadOnlySpan<byte> bytes, long elementCount, string source, string name)
    {
        const int blockElements = 32;
        const int blockBytes = 18;
        ValidateBlockBytes(bytes, elementCount, blockElements, blockBytes, name, source);
        var data = new float[elementCount];
        int blockCount = (int)(elementCount / blockElements);
        for (int b = 0; b < blockCount; b++)
        {
            int blockOffset = b * blockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(blockOffset, 2));
            int valueOffset = b * blockElements;
            for (int j = 0; j < blockElements / 2; j++)
            {
                int packed = bytes[blockOffset + 2 + j];
                data[valueOffset + j] = ((packed & 0x0F) - 8) * d;
                data[valueOffset + j + (blockElements / 2)] = ((packed >> 4) - 8) * d;
            }
        }
        return data;
    }

    static float[] DequantizeQ5_0(ReadOnlySpan<byte> bytes, long elementCount, string source, string name)
    {
        const int blockElements = 32;
        const int blockBytes = 22;
        ValidateBlockBytes(bytes, elementCount, blockElements, blockBytes, name, source);
        var data = new float[elementCount];
        int blockCount = (int)(elementCount / blockElements);
        for (int b = 0; b < blockCount; b++)
        {
            int blockOffset = b * blockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(blockOffset, 2));
            uint qh = BinaryPrimitives.ReadUInt32LittleEndian(bytes.Slice(blockOffset + 2, 4));
            int qsOffset = blockOffset + 6;
            int valueOffset = b * blockElements;
            for (int j = 0; j < blockElements / 2; j++)
            {
                byte packed = bytes[qsOffset + j];
                int lo = (packed & 0x0F) | (((int)((qh >> j) & 1)) << 4);
                int hi = (packed >> 4) | (((int)((qh >> (j + 16)) & 1)) << 4);
                data[valueOffset + j] = (lo - 16) * d;
                data[valueOffset + j + 16] = (hi - 16) * d;
            }
        }
        return data;
    }

    static float[] DequantizeQ4_K(ReadOnlySpan<byte> bytes, long elementCount, string source, string name)
    {
        const int blockBytes = 144;
        ValidateBlockBytes(bytes, elementCount, QkK, blockBytes, name, source);
        var data = new float[elementCount];
        int blockCount = (int)(elementCount / QkK);
        Span<int> scales = stackalloc int[8];
        Span<int> mins = stackalloc int[8];

        for (int b = 0; b < blockCount; b++)
        {
            int off = b * blockBytes;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(off, 2));
            float dmin = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(off + 2, 2));
            ReadQ4KScalesMins(bytes.Slice(off + 4, KScaleSize), scales, mins);
            int qsOffset = off + 4 + KScaleSize;
            int valueOffset = b * QkK;

            // ggml Q4_K layout (ref: gguf.quants.Q4_K.dequantize_blocks/get_scale_min):
            // qs is 128 bytes => 4 chunks of 32 bytes. Each chunk yields 2 subblocks (low nibbles, high nibbles),
            // for 8 subblocks total, 32 values each.
            for (int sb = 0; sb < 8; sb++)
            {
                float dl = d * scales[sb];
                float ml = dmin * mins[sb];
                int chunk = sb / 2;
                int hi = sb % 2;
                int qBase = qsOffset + chunk * 32;
                int outBase = valueOffset + sb * 32;
                for (int l = 0; l < 32; l++)
                {
                    int v = hi == 0 ? (bytes[qBase + l] & 0x0F) : (bytes[qBase + l] >> 4);
                    data[outBase + l] = dl * v - ml;
                }
            }
        }

        return data;
    }

    static void ReadQ4KScalesMins(ReadOnlySpan<byte> scalesBytes, Span<int> sc, Span<int> m)
    {
        // Ref: gguf.quants.Q4_K.get_scale_min
        for (int i = 0; i < 4; i++)
        {
            byte d = scalesBytes[i];
            byte mm = scalesBytes[i + 4];
            byte md = scalesBytes[i + 8];
            sc[i] = d & 0x3F;
            m[i] = mm & 0x3F;
            sc[i + 4] = (md & 0x0F) | ((d >> 2) & 0x30);
            m[i + 4] = (md >> 4) | ((mm >> 2) & 0x30);
        }
    }

    static float[] DequantizeQ6_K(ReadOnlySpan<byte> bytes, long elementCount, string source, string name)
    {
        const int blockBytes = 210;
        ValidateBlockBytes(bytes, elementCount, QkK, blockBytes, name, source);
        var data = new float[elementCount];
        int blockCount = (int)(elementCount / QkK);
        Span<int> q = stackalloc int[256];

        for (int b = 0; b < blockCount; b++)
        {
            int off = b * blockBytes;
            int qlOffset = off;
            int qhOffset = off + 128;
            int scOffset = off + 192;
            int dOffset = off + 208;
            float d = (float)BinaryPrimitives.ReadHalfLittleEndian(bytes.Slice(dOffset, 2));
            int valueOffset = b * QkK;
            q.Clear();

            // Ref: gguf.quants.Q6_K.dequantize_blocks (ggml/gguf-py layout)
            // ql: 128 bytes -> (2 chunks, 1, 64) >> [0,4] => (2,2,64) nibbles => (8,32)
            // qh:  64 bytes -> (2 chunks, 1, 32) >> [0,2,4,6] => (2,4,32) 2-bit => (8,32)
            // q = ql | (qh<<4), signed as int8-32, shape (8,32) then (16,16)
            // scales: 16 int8, d * scale per 16-value group.
            for (int chunk = 0; chunk < 2; chunk++)
            {
                for (int nibble = 0; nibble < 2; nibble++)
                {
                    int q8rowBase = (chunk * 2 + nibble) * 2;
                    int qlByteBase = qlOffset + chunk * 64;
                    int shift = nibble * 4;
                    for (int b64 = 0; b64 < 64; b64++)
                    {
                        int q8row = q8rowBase + (b64 / 32);
                        int q8col = b64 % 32;
                        int qlVal = (bytes[qlByteBase + b64] >> shift) & 0x0F;
                        q[q8row * 32 + q8col] = qlVal;
                    }
                }

                for (int sh = 0; sh < 4; sh++)
                {
                    int q8row = chunk * 4 + sh;
                    int qhByteBase = qhOffset + chunk * 32;
                    int shift = sh * 2;
                    for (int b32 = 0; b32 < 32; b32++)
                    {
                        int qhVal = (bytes[qhByteBase + b32] >> shift) & 0x03;
                        q[q8row * 32 + b32] |= (qhVal << 4);
                    }
                }
            }

            // q is (8,32) row-major; reshape to (16,16) then apply per-16 scale.
            for (int g = 0; g < 16; g++)
            {
                float dl = d * (sbyte)bytes[scOffset + g];
                int outBase = valueOffset + g * 16;
                int qBase = g * 16;
                for (int l = 0; l < 16; l++)
                {
                    int qi = qBase + l;
                    int q8row = qi / 32;
                    int q8col = qi % 32;
                    int v = q[q8row * 32 + q8col] - 32;
                    data[outBase + l] = dl * v;
                }
            }
        }

        return data;
    }
}

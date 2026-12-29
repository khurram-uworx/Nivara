using Microsoft.Win32.SafeHandles;
using Parquet;
using Parquet.Schema;
using Snappier;
using System.Buffers;
using System.Buffers.Binary;
using System.Text;

namespace Nivara.IO;

static class DictionaryColumnReader
{
    public readonly record struct Decoded(int[] Codes, string[] Names);

    public static bool TryReadStrings(SafeFileHandle file, long fileLength, ParquetRowGroupReader rowGroup, DataField field, int rowCount, out string[] values)
    {
        values = [];
        if (!TryRead(file, fileLength, rowGroup, field, rowCount, out var decoded))
            return false;

        var strings = new string[decoded.Codes.Length];
        var names = decoded.Names;
        for (int i = 0; i < strings.Length; i++)
            strings[i] = names[decoded.Codes[i]];

        values = strings;
        return true;
    }

    public static bool TryRead(SafeFileHandle file, long fileLength, ParquetRowGroupReader rowGroup, DataField field, int rowCount, out Decoded decoded)
    {
        decoded = default;
        if (field.MaxRepetitionLevel != 0)
            return false;

        var meta = rowGroup.GetMetadata(field)?.MetaData;
        if (meta is null || meta.Type != Parquet.Meta.Type.BYTE_ARRAY)
            return false;
        if (meta.Codec is not Parquet.Meta.CompressionCodec.SNAPPY and not Parquet.Meta.CompressionCodec.UNCOMPRESSED)
            return false;
        if (meta.DataPageOffset <= 0 || meta.TotalCompressedSize <= 0)
            return false;

        var encodings = meta.Encodings;
        if (encodings is null || (!encodings.Contains(Parquet.Meta.Encoding.PLAIN_DICTIONARY) && !encodings.Contains(Parquet.Meta.Encoding.RLE_DICTIONARY)))
            return false;

        long start = meta.DataPageOffset;
        if (meta.DictionaryPageOffset is long dictionaryOffset && dictionaryOffset > 0 && dictionaryOffset < start)
            start = dictionaryOffset;
        if (start >= fileLength)
            return false;

        long available = fileLength - start;
        long bytesToRead = Math.Min(available, meta.TotalCompressedSize + 4096);
        if (bytesToRead <= 0 || bytesToRead > int.MaxValue)
            return false;

        byte[] chunk = ArrayPool<byte>.Shared.Rent((int)bytesToRead);
        try
        {
            int read = 0;
            while (read < bytesToRead)
            {
                int n;
                try
                {
                    n = RandomAccess.Read(file, chunk.AsSpan(read, (int)bytesToRead - read), start + read);
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
                {
                    return false;
                }

                if (n <= 0)
                    break;
                read += n;
            }

            return DecodeChunk(chunk.AsSpan(0, read), meta.Codec == Parquet.Meta.CompressionCodec.SNAPPY, field.MaxDefinitionLevel, rowCount, out decoded);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(chunk);
        }
    }

    static bool DecodeChunk(ReadOnlySpan<byte> chunk, bool snappy, int maxDefinitionLevel, int rowCount, out Decoded decoded)
    {
        decoded = default;
        if (maxDefinitionLevel is not 0 and not 1)
            return false;

        string[]? names = null;
        int[]? codes = null;
        int written = 0;
        int pos = 0;

        while (written < rowCount)
        {
            if (!TryReadPageHeader(chunk, ref pos, out PageHeader header))
                return false;
            if (header.CompressedSize < 0 || header.UncompressedSize < 0 || pos + header.CompressedSize > chunk.Length)
                return false;

            ReadOnlySpan<byte> payload = chunk.Slice(pos, header.CompressedSize);
            pos += header.CompressedSize;

            switch (header.Type)
            {
                case 2:
                    if (names is not null || codes is not null || header.Dictionary is not { } dictionaryHeader)
                        return false;
                    if (dictionaryHeader.Encoding is not 0 and not 2)
                        return false;
                    if (!TryDecodeDictionary(payload, header.UncompressedSize, snappy, dictionaryHeader.NumValues, out names))
                        return false;
                    codes = new int[rowCount];
                    break;

                case 0:
                    if (names is null || codes is null || header.DataPage is not { } dataPage)
                        return false;
                    if (!TryDecodeDataPageV1(payload, header.UncompressedSize, snappy, maxDefinitionLevel, dataPage, names, codes, ref written))
                        return false;
                    break;

                case 3:
                    if (names is null || codes is null || header.DataPageV2 is not { } dataPageV2)
                        return false;
                    if (!TryDecodeDataPageV2(payload, header.UncompressedSize, header.CompressedSize, snappy, maxDefinitionLevel, dataPageV2, names, codes, ref written))
                        return false;
                    break;

                case 1:
                    break;

                default:
                    return false;
            }
        }

        if (names is null || codes is null || written != rowCount)
            return false;

        decoded = new Decoded(codes, names);
        return true;
    }

    static bool TryDecodeDictionary(ReadOnlySpan<byte> payload, int uncompressedSize, bool snappy, int count, out string[] names)
    {
        names = [];
        if (count <= 0 || uncompressedSize <= 0 || !TryUncompress(payload, uncompressedSize, snappy, out byte[]? rented))
            return false;

        try
        {
            ReadOnlySpan<byte> page = rented.AsSpan(0, uncompressedSize);
            var result = new string[count];
            int pos = 0;
            for (int i = 0; i < count; i++)
            {
                if (pos + 4 > page.Length)
                    return false;
                int length = BinaryPrimitives.ReadInt32LittleEndian(page.Slice(pos, 4));
                pos += 4;
                if (length < 0 || pos + length > page.Length)
                    return false;
                result[i] = Encoding.UTF8.GetString(page.Slice(pos, length));
                pos += length;
            }

            names = result;
            return true;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented!);
        }
    }

    static bool TryDecodeDataPageV1(ReadOnlySpan<byte> payload, int uncompressedSize, bool snappy, int maxDefinitionLevel, DataPageHeader dataPage, string[] names, int[] codes, ref int written)
    {
        if (dataPage.Encoding is not 2 and not 8)
            return false;
        if (dataPage.NumValues < 0 || written + dataPage.NumValues > codes.Length)
            return false;
        if (!TryUncompress(payload, uncompressedSize, snappy, out byte[]? rented))
            return false;

        try
        {
            ReadOnlySpan<byte> page = rented.AsSpan(0, uncompressedSize);
            int pos = 0;

            if (maxDefinitionLevel == 1)
            {
                if (dataPage.DefinitionLevelEncoding != 3)
                    return false;
                if (pos + 4 > page.Length)
                    return false;
                int levelLength = BinaryPrimitives.ReadInt32LittleEndian(page.Slice(pos, 4));
                pos += 4;
                if (levelLength < 0 || pos + levelLength > page.Length)
                    return false;

                ReadOnlySpan<byte> levels = page.Slice(pos, levelLength);
                pos += levelLength;
                if (!TryDecodeLevels(levels, dataPage.NumValues, maxDefinitionLevel))
                    return false;
            }

            if (dataPage.NumValues == 0)
                return true;

            if (!TryDecodeIndices(page[pos..], dataPage.NumValues, names.Length, codes.AsSpan(written, dataPage.NumValues)))
                return false;

            written += dataPage.NumValues;
            return true;
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(rented!);
        }
    }

    static bool TryDecodeDataPageV2(ReadOnlySpan<byte> payload, int uncompressedSize, int compressedSize, bool snappy, int maxDefinitionLevel, DataPageV2Header dataPage, string[] names, int[] codes, ref int written)
    {
        if (dataPage.Encoding is not 2 and not 8)
            return false;
        if (dataPage.NumNulls != 0 || dataPage.NumValues < 0 || written + dataPage.NumValues > codes.Length)
            return false;
        if (dataPage.RepetitionLevelsByteLength != 0 || dataPage.DefinitionLevelsByteLength < 0)
            return false;

        int levelBytes = dataPage.DefinitionLevelsByteLength;
        int valuesCompressedSize = compressedSize - levelBytes;
        int valuesUncompressedSize = uncompressedSize - levelBytes;
        if (levelBytes > payload.Length || valuesCompressedSize < 0 || valuesUncompressedSize < 0)
            return false;

        if (dataPage.NumValues == 0)
        {
            written += 0;
            return true;
        }

        ReadOnlySpan<byte> values = payload.Slice(levelBytes, valuesCompressedSize);
        byte[]? rented = null;
        try
        {
            if (dataPage.IsCompressed)
            {
                if (!TryUncompress(values, valuesUncompressedSize, snappy, out rented))
                    return false;
                values = rented.AsSpan(0, valuesUncompressedSize);
            }
            else if (values.Length != valuesUncompressedSize)
            {
                return false;
            }

            if (!TryDecodeIndices(values, dataPage.NumValues, names.Length, codes.AsSpan(written, dataPage.NumValues)))
                return false;

            written += dataPage.NumValues;
            return true;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<byte>.Shared.Return(rented);
        }
    }

    static bool TryDecodeLevels(ReadOnlySpan<byte> data, int count, int maxDefinitionLevel)
    {
        int bitWidth = maxDefinitionLevel <= 1 ? 1 : 32 - int.LeadingZeroCount(maxDefinitionLevel);
        int[] rented = ArrayPool<int>.Shared.Rent(count);
        try
        {
            if (!TryDecodeHybrid(data, bitWidth, count, rented.AsSpan(0, count), maxDefinitionLevel + 1))
                return false;
            for (int i = 0; i < count; i++)
            {
                if (rented[i] != maxDefinitionLevel)
                    return false;
            }

            return true;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(rented);
        }
    }

    static bool TryDecodeIndices(ReadOnlySpan<byte> data, int count, int dictionarySize, Span<int> output)
    {
        if (count == 0)
            return true;
        if (data.Length == 0 || dictionarySize <= 0)
            return false;

        int bitWidth = data[0];
        if (bitWidth < 0 || bitWidth > 32)
            return false;
        if (bitWidth == 0)
        {
            if (dictionarySize != 1)
                return false;
            output.Clear();
            return true;
        }

        return TryDecodeHybrid(data[1..], bitWidth, count, output, dictionarySize);
    }

    static bool TryDecodeHybrid(ReadOnlySpan<byte> data, int bitWidth, int count, Span<int> output, int maxExclusive)
    {
        if (maxExclusive <= 0)
            return false;

        int pos = 0;
        int produced = 0;
        int byteWidth = (bitWidth + 7) >> 3;

        while (produced < count)
        {
            if (!TryReadVarint(data, ref pos, out uint header))
                return false;

            if ((header & 1) == 0)
            {
                int run = (int)(header >> 1);
                if (run <= 0 || pos + byteWidth > data.Length)
                    return false;

                int value = 0;
                for (int i = 0; i < byteWidth; i++)
                    value |= data[pos + i] << (8 * i);
                pos += byteWidth;

                if ((uint)value >= (uint)maxExclusive)
                    return false;

                int take = Math.Min(run, count - produced);
                output.Slice(produced, take).Fill(value);
                produced += take;
            }
            else
            {
                int groups = (int)(header >> 1);
                if (groups <= 0)
                    return false;

                long runValues = (long)groups * 8;
                long bytesNeeded = (long)groups * bitWidth;
                if (bytesNeeded > data.Length - pos)
                    return false;

                ReadOnlySpan<byte> packed = data.Slice(pos, (int)bytesNeeded);
                pos += (int)bytesNeeded;

                int take = (int)Math.Min(runValues, count - produced);
                ulong buffer = 0;
                int bits = 0;
                int packedPos = 0;
                ulong mask = bitWidth == 32 ? uint.MaxValue : (1UL << bitWidth) - 1;
                for (int i = 0; i < take; i++)
                {
                    while (bits < bitWidth)
                    {
                        buffer |= (ulong)packed[packedPos++] << bits;
                        bits += 8;
                    }

                    int value = (int)(buffer & mask);
                    buffer >>= bitWidth;
                    bits -= bitWidth;
                    if ((uint)value >= (uint)maxExclusive)
                        return false;
                    output[produced + i] = value;
                }

                produced += take;
            }
        }

        return true;
    }

    static bool TryUncompress(ReadOnlySpan<byte> payload, int uncompressedSize, bool snappy, out byte[]? rented)
    {
        rented = null;
        if (uncompressedSize < 0)
            return false;
        if (!snappy)
        {
            if (payload.Length != uncompressedSize)
                return false;
            rented = ArrayPool<byte>.Shared.Rent(Math.Max(1, uncompressedSize));
            payload.CopyTo(rented);
            return true;
        }

        byte[] buffer = ArrayPool<byte>.Shared.Rent(Math.Max(1, uncompressedSize));
        bool ok = false;
        try
        {
            if (Snappy.GetUncompressedLength(payload) == uncompressedSize &&
                Snappy.TryDecompress(payload, buffer.AsSpan(0, uncompressedSize), out int written) &&
                written == uncompressedSize)
            {
                ok = true;
            }
        }
        catch (Exception ex) when (ex is ArgumentException or InvalidOperationException or IndexOutOfRangeException or OverflowException)
        {
            ok = false;
        }

        if (!ok && payload.Length == uncompressedSize)
        {
            payload.CopyTo(buffer);
            ok = true;
        }

        if (!ok)
        {
            ArrayPool<byte>.Shared.Return(buffer);
            return false;
        }

        rented = buffer;
        return true;
    }

    static bool TryReadPageHeader(ReadOnlySpan<byte> data, ref int pos, out PageHeader header)
    {
        header = default;
        var reader = new CompactReader(data, pos);
        int lastFieldId = 0;
        int type = -1;
        int uncompressedSize = 0;
        int compressedSize = 0;
        DataPageHeader? dataPage = null;
        DictionaryPageHeader? dictionary = null;
        DataPageV2Header? dataPageV2 = null;

        while (true)
        {
            if (!reader.TryReadByte(out byte field))
                return false;
            if (field == 0)
                break;

            int compactType = field & 0x0F;
            int delta = field >> 4;
            int fieldId;
            if (delta == 0)
            {
                if (!reader.TryReadZigZag(out fieldId))
                    return false;
            }
            else
            {
                fieldId = lastFieldId + delta;
            }

            lastFieldId = fieldId;
            switch (fieldId)
            {
                case 1 when compactType == 5:
                    if (!reader.TryReadZigZag(out type))
                        return false;
                    break;
                case 2 when compactType == 5:
                    if (!reader.TryReadZigZag(out uncompressedSize))
                        return false;
                    break;
                case 3 when compactType == 5:
                    if (!reader.TryReadZigZag(out compressedSize))
                        return false;
                    break;
                case 5 when compactType == 12:
                    if (!TryReadDataPageHeader(ref reader, out dataPage))
                        return false;
                    break;
                case 7 when compactType == 12:
                    if (!TryReadDictionaryPageHeader(ref reader, out dictionary))
                        return false;
                    break;
                case 8 when compactType == 12:
                    if (!TryReadDataPageV2Header(ref reader, out dataPageV2))
                        return false;
                    break;
                default:
                    if (!reader.Skip(compactType, 0))
                        return false;
                    break;
            }
        }

        pos = reader.Position;
        if (type < 0 || uncompressedSize < 0 || compressedSize < 0)
            return false;

        header = new PageHeader(type, uncompressedSize, compressedSize, dataPage, dictionary, dataPageV2);
        return true;
    }

    static bool TryReadDataPageHeader(ref CompactReader reader, out DataPageHeader? header)
    {
        header = null;
        int numValues = -1, encoding = -1, definitionEncoding = -1, repetitionEncoding = -1;
        int lastFieldId = 0;

        while (true)
        {
            if (!reader.TryReadByte(out byte field))
                return false;
            if (field == 0)
                break;
            int compactType = field & 0x0F;
            int delta = field >> 4;
            int fieldId;
            if (delta == 0)
            {
                if (!reader.TryReadZigZag(out fieldId))
                    return false;
            }
            else
            {
                fieldId = lastFieldId + delta;
            }

            lastFieldId = fieldId;
            switch (fieldId)
            {
                case 1 when compactType == 5:
                    if (!reader.TryReadZigZag(out numValues))
                        return false;
                    break;
                case 2 when compactType == 5:
                    if (!reader.TryReadZigZag(out encoding))
                        return false;
                    break;
                case 3 when compactType == 5:
                    if (!reader.TryReadZigZag(out definitionEncoding))
                        return false;
                    break;
                case 4 when compactType == 5:
                    if (!reader.TryReadZigZag(out repetitionEncoding))
                        return false;
                    break;
                default:
                    if (!reader.Skip(compactType, 0))
                        return false;
                    break;
            }
        }

        if (numValues < 0 || encoding < 0)
            return false;
        header = new DataPageHeader(numValues, encoding, definitionEncoding, repetitionEncoding);
        return true;
    }

    static bool TryReadDictionaryPageHeader(ref CompactReader reader, out DictionaryPageHeader? header)
    {
        header = null;
        int numValues = -1, encoding = -1;
        int lastFieldId = 0;

        while (true)
        {
            if (!reader.TryReadByte(out byte field))
                return false;
            if (field == 0)
                break;
            int compactType = field & 0x0F;
            int delta = field >> 4;
            int fieldId;
            if (delta == 0)
            {
                if (!reader.TryReadZigZag(out fieldId))
                    return false;
            }
            else
            {
                fieldId = lastFieldId + delta;
            }

            lastFieldId = fieldId;
            switch (fieldId)
            {
                case 1 when compactType == 5:
                    if (!reader.TryReadZigZag(out numValues))
                        return false;
                    break;
                case 2 when compactType == 5:
                    if (!reader.TryReadZigZag(out encoding))
                        return false;
                    break;
                default:
                    if (!reader.Skip(compactType, 0))
                        return false;
                    break;
            }
        }

        if (numValues < 0 || encoding < 0)
            return false;
        header = new DictionaryPageHeader(numValues, encoding);
        return true;
    }

    static bool TryReadDataPageV2Header(ref CompactReader reader, out DataPageV2Header? header)
    {
        header = null;
        int numValues = -1, numNulls = 0, numRows = 0, encoding = -1, defBytes = 0, repBytes = 0;
        bool isCompressed = true;
        int lastFieldId = 0;

        while (true)
        {
            if (!reader.TryReadByte(out byte field))
                return false;
            if (field == 0)
                break;
            int compactType = field & 0x0F;
            int delta = field >> 4;
            int fieldId;
            if (delta == 0)
            {
                if (!reader.TryReadZigZag(out fieldId))
                    return false;
            }
            else
            {
                fieldId = lastFieldId + delta;
            }

            lastFieldId = fieldId;
            switch (fieldId)
            {
                case 1 when compactType == 5:
                    if (!reader.TryReadZigZag(out numValues))
                        return false;
                    break;
                case 2 when compactType == 5:
                    if (!reader.TryReadZigZag(out numNulls))
                        return false;
                    break;
                case 3 when compactType == 5:
                    if (!reader.TryReadZigZag(out numRows))
                        return false;
                    break;
                case 4 when compactType == 5:
                    if (!reader.TryReadZigZag(out encoding))
                        return false;
                    break;
                case 5 when compactType == 5:
                    if (!reader.TryReadZigZag(out defBytes))
                        return false;
                    break;
                case 6 when compactType == 5:
                    if (!reader.TryReadZigZag(out repBytes))
                        return false;
                    break;
                case 7 when compactType is 1 or 2:
                    isCompressed = compactType == 1;
                    break;
                default:
                    if (!reader.Skip(compactType, 0))
                        return false;
                    break;
            }
        }

        if (numValues < 0 || encoding < 0)
            return false;
        header = new DataPageV2Header(numValues, numNulls, numRows, encoding, defBytes, repBytes, isCompressed);
        return true;
    }

    static bool TryReadVarint(ReadOnlySpan<byte> data, ref int pos, out uint value)
    {
        value = 0;
        int shift = 0;
        while (shift < 35)
        {
            if (pos >= data.Length)
                return false;
            byte b = data[pos++];
            value |= (uint)(b & 0x7F) << shift;
            if ((b & 0x80) == 0)
                return true;
            shift += 7;
        }

        return false;
    }

    readonly record struct PageHeader(int Type, int UncompressedSize, int CompressedSize, DataPageHeader? DataPage, DictionaryPageHeader? Dictionary, DataPageV2Header? DataPageV2);

    internal sealed class DictionaryColumnFile : IDisposable
    {
        private readonly SafeFileHandle handle;
        private readonly long length;

        private DictionaryColumnFile(SafeFileHandle handle, long length)
        {
            this.handle = handle;
            this.length = length;
        }

        public static DictionaryColumnFile? TryOpen(string filePath)
        {
            SafeFileHandle? handle = null;
            try
            {
                handle = File.OpenHandle(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
                return new DictionaryColumnFile(handle, RandomAccess.GetLength(handle));
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
            {
                handle?.Dispose();
                return null;
            }
        }

        public bool TryReadStrings(ParquetRowGroupReader rowGroup, DataField field, int rowCount, out string[] values)
            => DictionaryColumnReader.TryReadStrings(handle, length, rowGroup, field, rowCount, out values);

        public void Dispose() => handle.Dispose();
    }

    readonly record struct DataPageHeader(int NumValues, int Encoding, int DefinitionLevelEncoding, int RepetitionLevelEncoding);

    readonly record struct DictionaryPageHeader(int NumValues, int Encoding);

    readonly record struct DataPageV2Header(int NumValues, int NumNulls, int NumRows, int Encoding, int DefinitionLevelsByteLength, int RepetitionLevelsByteLength, bool IsCompressed);

    ref struct CompactReader
    {
        readonly ReadOnlySpan<byte> data;
        int pos;

        public CompactReader(ReadOnlySpan<byte> data, int pos)
        {
            this.data = data;
            this.pos = pos;
        }

        public int Position => pos;

        public bool TryReadByte(out byte value)
        {
            if (pos >= data.Length)
            {
                value = 0;
                return false;
            }

            value = data[pos++];
            return true;
        }

        public bool TryReadVarint(out uint value)
        {
            value = 0;
            int shift = 0;
            while (shift < 35)
            {
                if (!TryReadByte(out byte b))
                    return false;
                value |= (uint)(b & 0x7F) << shift;
                if ((b & 0x80) == 0)
                    return true;
                shift += 7;
            }

            return false;
        }

        public bool TryReadZigZag(out int value)
        {
            if (!TryReadVarint(out uint raw))
            {
                value = 0;
                return false;
            }

            value = (int)(raw >> 1) ^ -(int)(raw & 1);
            return true;
        }

        public bool Skip(int compactType, int depth)
        {
            if (depth > 8)
                return false;

            switch (compactType)
            {
                case 1:
                case 2:
                    return true;
                case 3:
                    return TryReadByte(out _);
                case 4:
                case 5:
                case 6:
                    return TryReadVarint(out _);
                case 7:
                    if (pos + 8 > data.Length)
                        return false;
                    pos += 8;
                    return true;
                case 8:
                    if (!TryReadVarint(out uint length) || length > (uint)(data.Length - pos))
                        return false;
                    pos += (int)length;
                    return true;
                case 9:
                case 10:
                    {
                        if (!TryReadByte(out byte header))
                            return false;
                        int size = header >> 4;
                        int elementType = header & 0x0F;
                        if (size == 15)
                        {
                            if (!TryReadVarint(out uint extended))
                                return false;
                            size = (int)extended;
                        }

                        for (int i = 0; i < size; i++)
                        {
                            if (!Skip(elementType, depth + 1))
                                return false;
                        }

                        return true;
                    }
                case 11:
                    {
                        if (!TryReadVarint(out uint count))
                            return false;
                        if (count == 0)
                            return true;
                        if (!TryReadByte(out byte types))
                            return false;
                        int keyType = types >> 4;
                        int valueType = types & 0x0F;
                        for (uint i = 0; i < count; i++)
                        {
                            if (!Skip(keyType, depth + 1) || !Skip(valueType, depth + 1))
                                return false;
                        }

                        return true;
                    }
                case 12:
                    {
                        while (true)
                        {
                            if (!TryReadByte(out byte field))
                                return false;
                            if (field == 0)
                                return true;
                            int nestedType = field & 0x0F;
                            int delta = field >> 4;
                            if (delta == 0 && !TryReadZigZag(out _))
                                return false;

                            if (!Skip(nestedType, depth + 1))
                                return false;
                        }
                    }
                default:
                    return false;
            }
        }
    }
}

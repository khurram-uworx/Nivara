using System.Buffers.Binary;
using System.Text;

namespace Nivara.IO;

internal static class NpyFormat
{
    internal static ReadOnlySpan<byte> Magic => [0x93, (byte)'N', (byte)'U', (byte)'M', (byte)'P', (byte)'Y'];

    internal readonly record struct NpyHeader(string Descr, bool FortranOrder, int[] Shape);

    internal static NpyHeader ReadHeader(Stream stream, string? source, string context)
    {
        Span<byte> prefix = stackalloc byte[10];
        NvzFormat.ReadExactly(stream, prefix, source, $"{context} npy header");

        for (int i = 0; i < 6; i++)
        {
            if (prefix[i] != Magic[i])
                throw Corrupt(source, $"{context} has invalid NPY magic.");
        }

        byte major = prefix[6];
        byte minor = prefix[7];
        int headerLen;
        if (major == 1)
        {
            headerLen = BinaryPrimitives.ReadUInt16LittleEndian(prefix.Slice(8, 2));
        }
        else if (major == 2)
        {
            Span<byte> len4 = stackalloc byte[4];
            // v2 stores a 4-byte little-endian header length at offset 8.
            // We already consumed 2 bytes of it in prefix[8..9]; read the remaining 2.
            len4[0] = prefix[8];
            len4[1] = prefix[9];
            Span<byte> extra = stackalloc byte[2];
            NvzFormat.ReadExactly(stream, extra, source, $"{context} npy v2 header length");
            len4[2] = extra[0];
            len4[3] = extra[1];
            uint hl = BinaryPrimitives.ReadUInt32LittleEndian(len4);
            if (hl > int.MaxValue)
                throw Corrupt(source, $"{context} npy header length is too large.");
            headerLen = (int)hl;
        }
        else
        {
            throw Corrupt(source, $"{context} has unsupported NPY version {major}.{minor}. Supported versions are 1.0 and 2.0.");
        }

        if (headerLen <= 0)
            throw Corrupt(source, $"{context} has invalid NPY header length {headerLen}.");

        var headerBytes = new byte[headerLen];
        NvzFormat.ReadExactly(stream, headerBytes, source, $"{context} npy header dict");
        var headerText = Encoding.ASCII.GetString(headerBytes);
        return ParseHeader(headerText, source, context);
    }

    internal static async Task<NpyHeader> ReadHeaderAsync(Stream stream, string? source, string context, CancellationToken cancellationToken)
    {
        var prefix = new byte[10];
        await NvzFormat.ReadExactlyAsync(stream, prefix, source, $"{context} npy header", cancellationToken).ConfigureAwait(false);

        for (int i = 0; i < 6; i++)
        {
            if (prefix[i] != Magic[i])
                throw Corrupt(source, $"{context} has invalid NPY magic.");
        }

        byte major = prefix[6];
        byte minor = prefix[7];
        int headerLen;
        if (major == 1)
        {
            headerLen = BinaryPrimitives.ReadUInt16LittleEndian(prefix.AsSpan(8, 2));
        }
        else if (major == 2)
        {
            var extra = new byte[2];
            await NvzFormat.ReadExactlyAsync(stream, extra, source, $"{context} npy v2 header length", cancellationToken).ConfigureAwait(false);
            Span<byte> len4 = stackalloc byte[4];
            len4[0] = prefix[8];
            len4[1] = prefix[9];
            len4[2] = extra[0];
            len4[3] = extra[1];
            uint hl = BinaryPrimitives.ReadUInt32LittleEndian(len4);
            if (hl > int.MaxValue)
                throw Corrupt(source, $"{context} npy header length is too large.");
            headerLen = (int)hl;
        }
        else
        {
            throw Corrupt(source, $"{context} has unsupported NPY version {major}.{minor}. Supported versions are 1.0 and 2.0.");
        }

        if (headerLen <= 0)
            throw Corrupt(source, $"{context} has invalid NPY header length {headerLen}.");

        var headerBytes = new byte[headerLen];
        await NvzFormat.ReadExactlyAsync(stream, headerBytes, source, $"{context} npy header dict", cancellationToken).ConfigureAwait(false);
        var headerText = Encoding.ASCII.GetString(headerBytes);
        return ParseHeader(headerText, source, context);
    }

    internal static void WriteHeader(Stream stream, string descr, int[] shape)
    {
        // Build canonical Python dict literal. NPY requires total (prefix + header) to be 64-byte aligned.
        var shapeStr = FormatShape(shape);
        var dict = $"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shapeStr}, }}";
        // v1.0 preamble: 10 bytes (6 magic + 1+1 version + 2 header len).
        var preamble = 10;
        var unpaddedLen = dict.Length + 1; // + '\n'
        var total = preamble + unpaddedLen;
        var padding = (64 - (total % 64)) % 64;
        var headerLen = unpaddedLen + padding;
        if (headerLen > ushort.MaxValue)
        {
            // v2.0 preamble: 12 bytes (6 magic + 1+1 version + 4 header len)
            preamble = 12;
            total = preamble + unpaddedLen;
            padding = (64 - (total % 64)) % 64;
            headerLen = unpaddedLen + padding;
            Span<byte> prefix2 = stackalloc byte[12];
            Magic.CopyTo(prefix2);
            prefix2[6] = 2;
            prefix2[7] = 0;
            BinaryPrimitives.WriteUInt32LittleEndian(prefix2.Slice(8, 4), (uint)headerLen);
            stream.Write(prefix2);
        }
        else
        {
            Span<byte> prefix1 = stackalloc byte[10];
            Magic.CopyTo(prefix1);
            prefix1[6] = 1;
            prefix1[7] = 0;
            BinaryPrimitives.WriteUInt16LittleEndian(prefix1.Slice(8, 2), (ushort)headerLen);
            stream.Write(prefix1);
        }

        var headerBytes = Encoding.ASCII.GetBytes(dict + new string(' ', padding) + "\n");
        stream.Write(headerBytes);
    }

    internal static void WriteArray(Stream stream, string descr, int[] shape, ReadOnlySpan<byte> payload)
    {
        WriteHeader(stream, descr, shape);
        stream.Write(payload);
    }

    internal static async Task WriteArrayAsync(Stream stream, string descr, int[] shape, ReadOnlyMemory<byte> payload, CancellationToken cancellationToken)
    {
        // Header is small; write synchronously to the stream then write payload async.
        WriteHeader(stream, descr, shape);
        await stream.WriteAsync(payload, cancellationToken).ConfigureAwait(false);
    }

    internal static string FormatShape(int[] shape)
    {
        if (shape.Length == 0)
            return "()";
        if (shape.Length == 1)
            return $"({shape[0]},)";
        var sb = new StringBuilder();
        sb.Append('(');
        for (int i = 0; i < shape.Length; i++)
        {
            if (i > 0) sb.Append(", ");
            sb.Append(shape[i]);
        }
        sb.Append(')');
        return sb.ToString();
    }

    internal static NpyHeader ParseHeader(string header, string? source, string context)
    {
        // Minimal Python-dict-literal parser for NPY header. Strict and bounded.
        var descr = ExtractStringValue(header, "descr", source, context);
        var fortran = ExtractBoolValue(header, "fortran_order", source, context);
        var shape = ExtractShape(header, source, context);
        return new NpyHeader(descr, fortran, shape);
    }

    static string ExtractStringValue(string header, string key, string? source, string context)
    {
        var idx = header.IndexOf(key, StringComparison.Ordinal);
        if (idx < 0)
            throw Corrupt(source, $"{context} npy header is missing '{key}'.");

        var colon = header.IndexOf(':', idx + key.Length);
        if (colon < 0)
            throw Corrupt(source, $"{context} npy header has malformed '{key}'.");

        var i = colon + 1;
        while (i < header.Length && char.IsWhiteSpace(header[i])) i++;
        if (i >= header.Length)
            throw Corrupt(source, $"{context} npy header has malformed '{key}'.");

        char quote = header[i];
        if (quote != '\'' && quote != '"')
            throw Corrupt(source, $"{context} npy header has unsupported '{key}' value.");

        var end = header.IndexOf(quote, i + 1);
        if (end < 0)
            throw Corrupt(source, $"{context} npy header has unterminated '{key}' string.");
        return header.Substring(i + 1, end - (i + 1));
    }

    static bool ExtractBoolValue(string header, string key, string? source, string context)
    {
        var idx = header.IndexOf(key, StringComparison.Ordinal);
        if (idx < 0)
            throw Corrupt(source, $"{context} npy header is missing '{key}'.");

        var colon = header.IndexOf(':', idx + key.Length);
        if (colon < 0)
            throw Corrupt(source, $"{context} npy header has malformed '{key}'.");

        var rest = header.AsSpan(colon + 1).TrimStart();
        if (rest.StartsWith("True", StringComparison.Ordinal))
            return true;
        if (rest.StartsWith("False", StringComparison.Ordinal))
            return false;
        throw Corrupt(source, $"{context} npy header has unsupported '{key}' value (expected True/False).");
    }

    static int[] ExtractShape(string header, string? source, string context)
    {
        var idx = header.IndexOf("shape", StringComparison.Ordinal);
        if (idx < 0)
            throw Corrupt(source, $"{context} npy header is missing 'shape'.");

        var colon = header.IndexOf(':', idx + "shape".Length);
        if (colon < 0)
            throw Corrupt(source, $"{context} npy header has malformed 'shape'.");

        var open = header.IndexOf('(', colon + 1);
        if (open < 0)
            throw Corrupt(source, $"{context} npy header has malformed 'shape' tuple.");

        var close = header.IndexOf(')', open + 1);
        if (close < 0)
            throw Corrupt(source, $"{context} npy header has unterminated 'shape' tuple.");

        var inner = header.Substring(open + 1, close - (open + 1)).Trim();
        if (string.IsNullOrEmpty(inner))
            return Array.Empty<int>();

        // Split by commas, ignore trailing empty from (n,)
        var parts = inner.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (parts.Length == 0)
            return Array.Empty<int>();

        var shape = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++)
        {
            if (!int.TryParse(parts[i], out var dim) || dim < 0)
                throw Corrupt(source, $"{context} npy header has invalid shape dimension '{parts[i]}'.");
            shape[i] = dim;
        }
        return shape;
    }

    internal static DataCorruptionException Corrupt(string? source, string reason, Exception? inner = null)
    {
        var message = source is null
            ? $"Invalid .npz/.npy data: {reason}"
            : $"Invalid .npz/.npy data ({source}): {reason}";

        if (inner is null)
            return new DataCorruptionException(message);

        return new DataCorruptionException(message, inner);
    }
}

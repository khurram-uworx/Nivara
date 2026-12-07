using Nivara.IO;
using System.Buffers.Binary;
using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.AutoDiff.Serialization;

internal static class NivaraArtifactFormat
{
    internal const string FormatName = "nivara";
    internal const string KindCheckpoint = "checkpoint";
    internal const string KindLoraAdapter = "lora_adapter";
    internal const string KindMergedModel = "merged_model";
    internal const int CurrentVersion = 1;

    internal static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        WriteIndented = false
    };

    internal static void WriteEnvelope(Stream stream, object manifest, ReadOnlySpan<byte> payload)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(manifest);

        var manifestBytes = JsonSerializer.SerializeToUtf8Bytes(manifest, manifest.GetType(), ManifestJsonOptions);
        WriteUInt64LE(stream, (ulong)manifestBytes.Length);
        stream.Write(manifestBytes);
        stream.Write(payload);
    }

    internal static (T Manifest, long PayloadStart, byte[] Payload) ReadEnvelope<T>(Stream stream, string? source, string context)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(stream);

        var headerLength = ReadUInt64LE(stream, source, $"{context} header length");
        if (headerLength > int.MaxValue)
            throw Corrupt(source, $"{context} manifest header is too large ({headerLength} bytes).");

        var manifestLength = checked((int)headerLength);
        var manifestBytes = new byte[manifestLength];
        ReadExactly(stream, manifestBytes, source, $"{context} manifest");

        T? manifest;
        try
        {
            manifest = JsonSerializer.Deserialize<T>(manifestBytes, ManifestJsonOptions);
        }
        catch (JsonException ex)
        {
            throw Corrupt(source, $"Failed to parse {context} manifest JSON: {ex.Message}", ex);
        }

        if (manifest is null)
            throw Corrupt(source, $"{context} manifest JSON was empty.");

        long payloadStart = checked(8L + manifestLength);
        byte[] payload;
        if (stream.CanSeek)
        {
            var remaining = checked((int)(stream.Length - stream.Position));
            payload = new byte[remaining];
            ReadExactly(stream, payload, source, $"{context} payload");
        }
        else
        {
            using var ms = new MemoryStream();
            stream.CopyTo(ms);
            payload = ms.ToArray();
        }

        return (manifest, payloadStart, payload);
    }

    internal static byte[] Compress(ReadOnlySpan<byte> data, string compression, CompressionLevel level)
    {
        return compression switch
        {
            "none" => data.ToArray(),
            "brotli" => CompressBrotli(data, level),
            _ => throw new ArgumentOutOfRangeException(nameof(compression), compression, "Unsupported compression.")
        };
    }

    static byte[] CompressBrotli(ReadOnlySpan<byte> data, CompressionLevel level)
    {
        using var ms = new MemoryStream();
        using (var brotli = new BrotliStream(ms, level, leaveOpen: true))
        {
            brotli.Write(data);
        }

        return ms.ToArray();
    }

    internal static byte[] Decompress(ReadOnlySpan<byte> stored, string? compression, string? source, string context)
    {
        try
        {
            return compression switch
            {
                "none" => stored.ToArray(),
                "brotli" => DecompressBrotli(stored),
                _ => throw Corrupt(source, $"Unsupported compression '{compression}' in {context}.")
            };
        }
        catch (NivaraIOException)
        {
            throw;
        }
        catch (InvalidOperationException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw Corrupt(source, $"Failed to decompress {context}: {ex.Message}", ex);
        }
    }

    static byte[] DecompressBrotli(ReadOnlySpan<byte> stored)
    {
        using var input = new MemoryStream(stored.ToArray());
        using var brotli = new BrotliStream(input, CompressionMode.Decompress, leaveOpen: false);
        using var output = new MemoryStream();
        brotli.CopyTo(output);
        return output.ToArray();
    }

    internal static ArtifactBlockRef CreateBlock(ReadOnlySpan<byte> uncompressed, string encoding, string compression, CompressionLevel level, ulong offset)
    {
        var stored = Compress(uncompressed, compression, level);
        return new ArtifactBlockRef
        {
            Offset = offset,
            Length = (ulong)stored.Length,
            Encoding = encoding,
            Compression = compression,
            Checksum = Crc32C.ComputeHex(stored),
            StoredBytes = stored
        };
    }

    internal static byte[] ReadBlock(ReadOnlySpan<byte> payload, ArtifactBlockRef blockRef, bool verifyChecksum, string? source, string context)
    {
        ArgumentNullException.ThrowIfNull(blockRef);

        if (blockRef.Length > int.MaxValue || blockRef.Offset > int.MaxValue)
            throw Corrupt(source, $"{context} has an offset/length that exceeds supported range.");

        var offset = checked((int)blockRef.Offset);
        var length = checked((int)blockRef.Length);
        var end = checked(offset + length);
        if (offset < 0 || end > payload.Length)
            throw Corrupt(source, $"{context} block range [{offset}..{end}) is outside payload (length {payload.Length}).");

        var stored = payload.Slice(offset, length);
        if (verifyChecksum)
        {
            var expected = blockRef.Checksum ?? string.Empty;
            var actual = Crc32C.ComputeHex(stored);
            if (!string.Equals(actual, expected, StringComparison.Ordinal))
                throw Corrupt(source, $"Checksum mismatch for {context}. Expected '{expected}', actual '{actual}'.");
        }

        return Decompress(stored, blockRef.Compression, source, context);
    }

    internal static void ValidateCommonEnvelope(string? format, string? kind, int version, string expectedKind, string? source)
    {
        if (string.IsNullOrWhiteSpace(format))
            throw Corrupt(source, $"Artifact format is missing. Expected '{FormatName}'.");

        if (!string.Equals(format, FormatName, StringComparison.Ordinal))
            throw Corrupt(source, $"Unsupported artifact format '{format}'. Expected '{FormatName}'.");

        if (string.IsNullOrWhiteSpace(kind))
            throw Corrupt(source, $"Artifact kind is missing. Expected '{expectedKind}'.");

        if (!string.Equals(kind, expectedKind, StringComparison.Ordinal))
            throw Corrupt(source, $"Unsupported artifact kind '{kind}'. Expected '{expectedKind}'.");

        if (version != CurrentVersion)
            throw Corrupt(source, $"Unsupported {FormatName}/{expectedKind} version {version}. Supported version is {CurrentVersion}.");
    }

    internal static string ToDTypeName<T>() where T : struct => typeof(T).Name;

    internal static bool IsSupportedDType(string? dtype) => NormalizeDType(dtype) is not null;

    internal static string? NormalizeDType(string? dtype) => dtype switch
    {
        "Single" or "float32" => "float32",
        "Double" or "float64" => "float64",
        "Half" or "float16" => "float16",
        "BFloat16" or "bfloat16" => "bfloat16",
        _ => null
    };

    internal static int GetElementSize(string dtype, string? source, string context)
    {
        return NormalizeDType(dtype) switch
        {
            "float32" => sizeof(float),
            "float64" => sizeof(double),
            "float16" => 2,
            "bfloat16" => 2,
            _ => throw Corrupt(source, $"Unsupported dtype '{dtype}' for {context}. Supported dtypes: float32, float64, float16, bfloat16.")
        };
    }

    internal static int GetElementCount(string name, int[]? shape, string? source)
    {
        if (shape is null || shape.Length == 0)
            throw Corrupt(source, $"'{name}' shape metadata is missing or empty.");

        int length = 1;
        foreach (var d in shape)
        {
            if (d <= 0)
                throw Corrupt(source, $"'{name}' has invalid shape dimension {d}; all dimensions must be positive.");

            checked { length *= d; }
        }

        return length;
    }

    internal static void ValidateDType(string name, string? actual, string expected, string kind, string? source)
    {
        if (string.IsNullOrWhiteSpace(actual))
            throw Corrupt(source, $"{kind} '{name}' is missing dtype metadata.");
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
            throw Corrupt(source, $"{kind} '{name}' has dtype '{actual}' but expected '{expected}'.");
    }

    internal static void ValidateStoredBlockLength(string name, string dtype, int[]? shape, ArtifactBlockRef? block, string? source)
    {
        ArgumentNullException.ThrowIfNull(block);
        var count = GetElementCount(name, shape, source);
        var expectedBytes = checked((ulong)count * (ulong)GetElementSize(dtype, source, name));
        if (block.Compression == "none" && block.Length != expectedBytes)
            throw Corrupt(source, $"'{name}' block length {block.Length} does not match expected {expectedBytes} bytes for dtype '{dtype}' and shape [{string.Join(", ", shape ?? [])}].");
    }

    internal static InvalidOperationException Corrupt(string? source, string reason, Exception? inner = null)
    {
        var prefix = string.IsNullOrWhiteSpace(source) ? "Invalid Nivara artifact" : $"Invalid Nivara artifact '{source}'";
        var message = $"{prefix}: {reason}";
        return inner is null ? new InvalidOperationException(message) : new InvalidOperationException(message, inner);
    }

    static void WriteUInt64LE(Stream stream, ulong value)
    {
        Span<byte> buf = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(buf, value);
        stream.Write(buf);
    }

    static ulong ReadUInt64LE(Stream stream, string? source, string context)
    {
        Span<byte> buf = stackalloc byte[8];
        ReadExactly(stream, buf, source, context);
        return BinaryPrimitives.ReadUInt64LittleEndian(buf);
    }

    static void ReadExactly(Stream stream, Span<byte> buffer, string? source, string context)
    {
        try
        {
            stream.ReadExactly(buffer);
        }
        catch (EndOfStreamException ex)
        {
            throw Corrupt(source, $"Unexpected end of stream while reading {context}.", ex);
        }
        catch (InvalidOperationException)
        {
            throw;
        }
        catch (Exception ex)
        {
            throw Corrupt(source, $"Failed to read {context}: {ex.Message}", ex);
        }
    }

    internal static byte[] SerializeTensorValues<T>(T[] data) where T : struct
    {
        return MemoryMarshal.AsBytes(data.AsSpan()).ToArray();
    }

    internal static T[] DeserializeTensorValues<T>(byte[] bytes, int expectedLength, string context, string? source) where T : struct
    {
        var expectedBytes = checked(expectedLength * Unsafe.SizeOf<T>());
        if (bytes.Length != expectedBytes)
            throw Corrupt(source, $"Binary data size mismatch for {context}: expected {expectedBytes} bytes ({expectedLength} x {Unsafe.SizeOf<T>()}), got {bytes.Length} bytes.");

        return MemoryMarshal.Cast<byte, T>(bytes).ToArray();
    }
}

internal sealed class ArtifactBlockRef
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

    [JsonIgnore]
    public byte[] StoredBytes { get; set; } = [];
}

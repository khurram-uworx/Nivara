using Nivara.IO;

namespace Nivara.AI;

/// <summary>
/// Thin helper for model loaders over <see cref="SafeTensorsReader"/>.
/// </summary>
public static class SafeTensorsLoader
{
    /// <summary>
    /// Loads a safetensors file into F32 tensors.
    /// </summary>
    public static Dictionary<string, (float[] Data, int[] Shape)> Read(string path)
        => SafeTensorsReader.Read(path);

    /// <summary>Loads F32 tensors from an in-memory safetensors buffer.</summary>
    public static Dictionary<string, (float[] Data, int[] Shape)> Read(byte[] bytes)
        => SafeTensorsReader.Read(bytes);

    /// <summary>
    /// Returns the on-disk safetensors dtype of every tensor, keyed by tensor name.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ReadDtypes(string path)
        => SafeTensorsReader.ReadDtypes(path);

    /// <summary>
    /// Returns the on-disk dtype of every tensor in an in-memory safetensors buffer.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ReadDtypes(byte[] bytes)
        => SafeTensorsReader.ReadDtypes(bytes);

    /// <summary>
    /// Returns the safetensors header <c>__metadata__</c> entries. Only the header is parsed; no
    /// tensor data is materialised. Files without <c>__metadata__</c> return an empty dictionary.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ReadMetadata(string path)
        => SafeTensorsReader.ReadMetadata(path);

    /// <summary>
    /// Returns the safetensors header <c>__metadata__</c> entries from an in-memory buffer.
    /// Files without <c>__metadata__</c> return an empty dictionary.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ReadMetadata(byte[] bytes)
        => SafeTensorsReader.ReadMetadata(bytes);

    /// <summary>
    /// Loads a safetensors file as <typeparamref name="T"/> tensors.
    /// </summary>
    public static Dictionary<string, (T[] Data, int[] Shape)> Read<T>(string path)
        where T : struct, System.Numerics.IFloatingPointIeee754<T>
        => SafeTensorsReader.Read<T>(path);

    /// <summary>
    /// Loads <typeparamref name="T"/> tensors from an in-memory safetensors buffer.
    /// </summary>
    public static Dictionary<string, (T[] Data, int[] Shape)> Read<T>(byte[] bytes)
        where T : struct, System.Numerics.IFloatingPointIeee754<T>
        => SafeTensorsReader.Read<T>(bytes);

    /// <summary>
    /// Widens raw BF16 bit patterns to float32.
    /// </summary>
    public static void WidenBf16ToF32(System.ReadOnlySpan<ushort> source, System.Span<float> destination)
        => SafeTensorsReader.WidenBf16ToF32(source, destination);
}

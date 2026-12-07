namespace Nivara.IO;

/// <summary>
/// Extension and factory methods for NumPy <c>.npz</c> frame I/O (interop).
/// </summary>
/// <remarks>
/// <para>
/// NPZ is an interop format (ZIP of <c>.npy</c> entries), not a canonical Nivara persistence format.
/// Nivara null semantics are preserved via a documented null-mask sidecar convention and manifest metadata.
/// </para>
/// <para>
/// Supported in v1: numeric 1D frame columns (bool, int8/uint8, int16/uint16, int32/uint32, int64/uint64,
/// float16, float32, float64). Unsupported or lossy cases (strings, non-numeric types, big-endian dtypes,
/// Fortran-ordered arrays, non-1D arrays, complex/object dtypes) fail with clear errors.
/// </para>
/// </remarks>
public static class NivaraFrameNpzExtensions
{
    /// <summary>
    /// Saves the frame to a NumPy <c>.npz</c> file.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="filePath">The destination file path.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a column type is not supported for NPZ interop.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    public static void SaveNpz(this NivaraFrame frame, string filePath)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        NivaraNpzWriter.Write(frame, filePath);
    }

    /// <summary>
    /// Saves the frame to a NumPy <c>.npz</c> file asynchronously.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="filePath">The destination file path.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task representing the asynchronous write operation.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a column type is not supported for NPZ interop.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task SaveNpzAsync(this NivaraFrame frame, string filePath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNpzWriter.WriteAsync(frame, filePath, cancellationToken);
    }

    /// <summary>
    /// Saves the frame to a NumPy <c>.npz</c> stream.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="stream">The destination stream.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not writable.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a column type is not supported for NPZ interop.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    public static void SaveNpzToStream(this NivaraFrame frame, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        NivaraNpzWriter.Write(frame, stream);
    }

    /// <summary>
    /// Saves the frame to a NumPy <c>.npz</c> stream asynchronously.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="stream">The destination stream.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task representing the asynchronous write operation.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not writable.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a column type is not supported for NPZ interop.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task SaveNpzToStreamAsync(this NivaraFrame frame, Stream stream, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        return NivaraNpzWriter.WriteAsync(frame, stream, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// Loads a frame from a NumPy <c>.npz</c> file.
    /// </summary>
    /// <param name="filePath">The file path to read.</param>
    /// <returns>The loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="DataCorruptionException">Thrown when the NPZ/NPY data is invalid or corrupted.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a dtype/type is unsupported.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    public static NivaraFrame LoadNpz(string filePath)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNpzReader.Read(filePath);
    }

    /// <summary>
    /// Loads a frame from a NumPy <c>.npz</c> file asynchronously.
    /// </summary>
    /// <param name="filePath">The file path to read.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task containing the loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="DataCorruptionException">Thrown when the NPZ/NPY data is invalid or corrupted.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a dtype/type is unsupported.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task<NivaraFrame> LoadNpzAsync(string filePath, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNpzReader.ReadAsync(filePath, cancellationToken);
    }

    /// <summary>
    /// Loads a frame from a NumPy <c>.npz</c> stream.
    /// </summary>
    /// <param name="stream">The stream to read.</param>
    /// <returns>The loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not readable.</exception>
    /// <exception cref="DataCorruptionException">Thrown when the NPZ/NPY data is invalid or corrupted.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a dtype/type is unsupported.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    public static NivaraFrame LoadNpzFromStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        return NivaraNpzReader.Read(stream);
    }

    /// <summary>
    /// Loads a frame from a NumPy <c>.npz</c> stream asynchronously.
    /// </summary>
    /// <param name="stream">The stream to read.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task containing the loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not readable.</exception>
    /// <exception cref="DataCorruptionException">Thrown when the NPZ/NPY data is invalid or corrupted.</exception>
    /// <exception cref="UnsupportedTypeException">Thrown when a dtype/type is unsupported.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task<NivaraFrame> LoadNpzFromStreamAsync(Stream stream, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        return NivaraNpzReader.ReadAsync(stream, cancellationToken: cancellationToken);
    }
}

using Nivara.Query;

namespace Nivara.IO;

/// <summary>
/// Extension and factory methods for Nivara <c>.nvz</c> frame I/O.
/// </summary>
public static class NivaraFrameNvzExtensions
{
    /// <summary>
    /// Saves the frame to a Nivara <c>.nvz</c> file.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="filePath">The destination file path.</param>
    /// <param name="options">Optional write options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    public static void SaveNivara(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        NivaraNvzWriter.Write(frame, filePath, options);
    }

    /// <summary>
    /// Saves the frame to a Nivara <c>.nvz</c> file asynchronously.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="filePath">The destination file path.</param>
    /// <param name="options">Optional write options.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task representing the asynchronous write operation.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task SaveNivaraAsync(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNvzWriter.WriteAsync(frame, filePath, options, cancellationToken);
    }

    /// <summary>
    /// Saves the frame to a Nivara <c>.nvz</c> stream.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="stream">The destination stream.</param>
    /// <param name="options">Optional write options.</param>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not writable.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    public static void SaveNivaraToStream(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        NivaraNvzWriter.Write(frame, stream, options);
    }

    /// <summary>
    /// Saves the frame to a Nivara <c>.nvz</c> stream asynchronously.
    /// </summary>
    /// <param name="frame">The frame to save.</param>
    /// <param name="stream">The destination stream.</param>
    /// <param name="options">Optional write options.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task representing the asynchronous write operation.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="frame"/> or <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not writable.</exception>
    /// <exception cref="NivaraIOException">Thrown when writing fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task SaveNivaraToStreamAsync(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        return NivaraNvzWriter.WriteAsync(frame, stream, options, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// Loads a frame from a Nivara <c>.nvz</c> file.
    /// </summary>
    /// <param name="filePath">The file path to read.</param>
    /// <param name="options">Optional read options.</param>
    /// <returns>The loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    public static NivaraFrame LoadNivara(string filePath, NivaraReadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNvzReader.Read(filePath, options);
    }

    /// <summary>
    /// Loads a frame from a Nivara <c>.nvz</c> file asynchronously.
    /// </summary>
    /// <param name="filePath">The file path to read.</param>
    /// <param name="options">Optional read options.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task containing the loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task<NivaraFrame> LoadNivaraAsync(string filePath, NivaraReadOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(filePath);
        if (string.IsNullOrWhiteSpace(filePath))
            throw new ArgumentException("File path cannot be empty or whitespace.", nameof(filePath));

        return NivaraNvzReader.ReadAsync(filePath, options, cancellationToken);
    }

    /// <summary>
    /// Loads a frame from a Nivara <c>.nvz</c> stream.
    /// </summary>
    /// <param name="stream">The stream to read.</param>
    /// <param name="options">Optional read options.</param>
    /// <returns>The loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not readable.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    public static NivaraFrame LoadNivaraFromStream(Stream stream, NivaraReadOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        return NivaraNvzReader.Read(stream, options);
    }

    /// <summary>
    /// Loads a frame from a Nivara <c>.nvz</c> stream asynchronously.
    /// </summary>
    /// <param name="stream">The stream to read.</param>
    /// <param name="options">Optional read options.</param>
    /// <param name="cancellationToken">Token to cancel the operation.</param>
    /// <returns>A task containing the loaded frame.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="stream"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="stream"/> is not readable.</exception>
    /// <exception cref="NivaraIOException">Thrown when reading fails.</exception>
    /// <exception cref="OperationCanceledException">Thrown when the operation is cancelled.</exception>
    public static Task<NivaraFrame> LoadNivaraFromStreamAsync(Stream stream, NivaraReadOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        return NivaraNvzReader.ReadAsync(stream, options, cancellationToken: cancellationToken);
    }

    /// <summary>
    /// Scans a Nivara <c>.nvz</c> file as a lazy query frame.
    /// </summary>
    /// <remarks>
    /// Schema is validated early. Row groups and selected columns are read on demand.
    /// Scan errors include source/path and operation context.
    /// </remarks>
    /// <param name="filePath">The file path to scan.</param>
    /// <param name="options">Optional read options.</param>
    /// <returns>A lazy query frame backed by the <c>.nvz</c> file.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="filePath"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="filePath"/> is empty or whitespace.</exception>
    /// <exception cref="FileNotFoundException">Thrown when the file does not exist.</exception>
    /// <exception cref="NivaraIOException">Thrown when manifest/schema validation fails.</exception>
    public static QueryFrame ScanNivaraAsQueryFrame(string filePath, NivaraReadOptions? options = null)
    {
        return NivaraNvzReader.ScanAsQueryFrame(filePath, options);
    }
}

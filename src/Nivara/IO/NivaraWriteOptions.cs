namespace Nivara.IO;

/// <summary>
/// Specifies compression options for <c>.nvz</c> frame blocks.
/// </summary>
public enum NvzCompression
{
    /// <summary>
    /// No compression. Useful for debugging and future mmap-friendly payloads.
    /// </summary>
    None = 0,

    /// <summary>
    /// Brotli compression (BCL <see cref="System.IO.Compression.BrotliStream"/>).
    /// </summary>
    Brotli = 1
}

/// <summary>
/// Configuration options for writing Nivara <c>.nvz</c> frame files.
/// </summary>
public sealed class NivaraWriteOptions
{
    /// <summary>
    /// Gets or sets the per-block compression mode. Default is <see cref="NvzCompression.Brotli"/>.
    /// </summary>
    public NvzCompression Compression { get; set; } = NvzCompression.Brotli;

    /// <summary>
    /// Gets or sets the compression level used when <see cref="Compression"/> is not <see cref="NvzCompression.None"/>.
    /// Default is <see cref="System.IO.Compression.CompressionLevel.SmallestSize"/>.
    /// </summary>
    public System.IO.Compression.CompressionLevel CompressionLevel { get; set; } = System.IO.Compression.CompressionLevel.SmallestSize;

    int rowGroupRows = 10_000;

    /// <summary>
    /// Gets or sets the maximum number of rows per row group. Default is 10,000.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the value is less than 1.</exception>
    public int RowGroupRows
    {
        get => rowGroupRows;
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            rowGroupRows = value;
        }
    }

    /// <summary>
    /// Gets or sets a value indicating whether CRC32C checksums are written for stored blocks.
    /// Default is <see langword="true"/>.
    /// </summary>
    public bool ChecksumOnWrite { get; set; } = true;

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(RowGroupRows, 1);

        if (!Enum.IsDefined(Compression))
            throw new ArgumentOutOfRangeException(nameof(Compression), Compression, "Compression must be a defined NvzCompression value.");
    }
}

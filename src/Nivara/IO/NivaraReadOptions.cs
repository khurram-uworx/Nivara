namespace Nivara.IO;

/// <summary>
/// Configuration options for reading Nivara <c>.nvz</c> frame files.
/// </summary>
public sealed class NivaraReadOptions
{
    /// <summary>
    /// Gets or sets a value indicating whether CRC32C checksums are verified before blocks are used.
    /// Default is <see langword="true"/>.
    /// </summary>
    public bool VerifyChecksums { get; set; } = true;

    /// <summary>
    /// Gets or sets the optional set of column names to read. When <see langword="null"/>, all columns are read.
    /// </summary>
    public IReadOnlyList<string>? SelectedColumns { get; set; }

    internal void Validate()
    {
        if (SelectedColumns is null)
            return;

        var seen = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < SelectedColumns.Count; i++)
        {
            var name = SelectedColumns[i];
            if (string.IsNullOrWhiteSpace(name))
                throw new ArgumentException("Selected column names cannot be null or whitespace.", nameof(SelectedColumns));

            if (!seen.Add(name))
                throw new ArgumentException($"Selected column '{name}' is duplicated.", nameof(SelectedColumns));
        }
    }
}

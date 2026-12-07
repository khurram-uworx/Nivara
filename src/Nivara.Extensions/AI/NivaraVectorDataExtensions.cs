using Microsoft.Extensions.VectorData;

namespace Nivara.AI;

/// <summary>
/// Controls how a null embedding row is handled when upserting an embedding frame into a
/// <see cref="VectorStoreCollection{TKey, TRecord}"/>.
/// </summary>
public enum NullEmbeddingRowPolicy
{
    /// <summary>
    /// Skip rows whose embedding is null. A null embedding represents a missing vector and must not be
    /// silently coerced to a zero vector.
    /// </summary>
    Skip = 0,

    /// <summary>
    /// Throw when a row's embedding is null.
    /// </summary>
    Throw = 1
}

/// <summary>
/// Maps Nivara embedding-frame rows to <see cref="Microsoft.Extensions.VectorData"/> record collections.
/// This is an integration adapter (not a persistence format): the caller owns the MEVD-attributed record
/// shape, while the adapter owns frame traversal, embedding-dimension validation, and null-row policy.
/// </summary>
public static class NivaraVectorDataExtensions
{
    /// <summary>
    /// Upserts rows from an embedding frame into a vector store collection.
    /// </summary>
    /// <typeparam name="TKey">The record key type.</typeparam>
    /// <typeparam name="TRecord">The record type.</typeparam>
    /// <param name="collection">The target vector store collection.</param>
    /// <param name="frame">Frame holding the embedding column.</param>
    /// <param name="recordFactory">
    /// Creates the record to upsert for a row index. Called only for rows that will be upserted.
    /// The factory is responsible for mapping the frame row (key, metadata, vector) to the caller's record type.
    /// </param>
    /// <param name="embeddingColumnName">Name of the <c>float[]</c> embedding column.</param>
    /// <param name="dimension">
    /// Expected embedding dimension. Inferred from the first non-null embedding when omitted.
    /// Required when the column contains no non-null embedding.
    /// </param>
    /// <param name="nullRowPolicy">
    /// How to handle rows whose embedding is null. The default <see cref="NullEmbeddingRowPolicy.Skip"/>
    /// omits missing embeddings instead of silently upserting a zero vector.
    /// </param>
    /// <param name="cancellationToken">Cancels the upsert operation.</param>
    /// <returns>The number of rows upserted.</returns>
    /// <exception cref="ArgumentNullException">Thrown when <paramref name="collection"/>, <paramref name="frame"/>, or <paramref name="recordFactory"/> is null.</exception>
    /// <exception cref="ArgumentException">Thrown when <paramref name="embeddingColumnName"/> is empty or whitespace.</exception>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when <paramref name="dimension"/> is not positive or <paramref name="nullRowPolicy"/> is undefined.</exception>
    /// <exception cref="InvalidOperationException">
    /// Thrown when the embedding dimension cannot be inferred, a row is null and <paramref name="nullRowPolicy"/>
    /// is <see cref="NullEmbeddingRowPolicy.Throw"/>, or a non-null embedding has an unexpected length.
    /// </exception>
    public static async Task<int> UpsertEmbeddingFrameAsync<TKey, TRecord>(
        this VectorStoreCollection<TKey, TRecord> collection,
        NivaraFrame frame,
        Func<int, TRecord> recordFactory,
        string embeddingColumnName = "Embedding",
        int? dimension = null,
        NullEmbeddingRowPolicy nullRowPolicy = NullEmbeddingRowPolicy.Skip,
        CancellationToken cancellationToken = default)
        where TKey : notnull
        where TRecord : class
    {
        ArgumentNullException.ThrowIfNull(collection);
        ArgumentNullException.ThrowIfNull(frame);
        ArgumentNullException.ThrowIfNull(recordFactory);
        ArgumentException.ThrowIfNullOrWhiteSpace(embeddingColumnName);

        if (!Enum.IsDefined(nullRowPolicy))
            throw new ArgumentOutOfRangeException(nameof(nullRowPolicy), nullRowPolicy, "Null embedding row policy is not defined.");

        var column = frame.GetColumn<float[]>(embeddingColumnName);
        var resolvedDimension = ResolveDimension(column, dimension, embeddingColumnName);

        for (var row = 0; row < column.Length; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (column.IsNull(row))
            {
                if (nullRowPolicy == NullEmbeddingRowPolicy.Throw)
                {
                    throw new InvalidOperationException(
                        $"Row {row} of column '{embeddingColumnName}' holds a null embedding. "
                        + $"Set '{nameof(nullRowPolicy)}' to {nameof(NullEmbeddingRowPolicy.Skip)} to omit null rows, "
                        + "or filter/repair the frame before upserting.");
                }

                continue;
            }

            var vector = column[row];
            if (vector.Length != resolvedDimension)
            {
                throw new InvalidOperationException(
                    $"Row {row} of column '{embeddingColumnName}' has {vector.Length} dimensions, "
                    + $"but the embedding dimension is {resolvedDimension}. Embeddings in one column must share a dimension.");
            }
        }

        var upserted = 0;
        for (var row = 0; row < column.Length; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();

            if (column.IsNull(row))
                continue;

            var record = recordFactory(row);
            if (record is null)
            {
                throw new InvalidOperationException(
                    $"The '{nameof(recordFactory)}' returned null for row {row}. A null record cannot be upserted.");
            }

            await collection.UpsertAsync(record, cancellationToken).ConfigureAwait(false);
            upserted++;
        }

        return upserted;
    }

    static int ResolveDimension(NivaraColumn<float[]> column, int? dimension, string embeddingColumnName)
    {
        if (dimension is { } explicitDimension)
        {
            if (explicitDimension <= 0)
                throw new ArgumentOutOfRangeException(nameof(dimension), explicitDimension, "Embedding dimension must be positive.");

            var inferred = TryResolveDimension(column, embeddingColumnName);
            if (inferred is { } actual && actual != explicitDimension)
            {
                throw new InvalidOperationException(
                    $"Column '{embeddingColumnName}' contains embeddings with dimension {actual}, but {explicitDimension} was specified.");
            }

            return explicitDimension;
        }

        return TryResolveDimension(column, embeddingColumnName)
            ?? throw new InvalidOperationException(
                $"Column '{embeddingColumnName}' holds no non-null embedding, so the dimension cannot be inferred. "
                + "Pass 'dimension' explicitly.");
    }

    static int? TryResolveDimension(NivaraColumn<float[]> column, string embeddingColumnName)
    {
        for (var row = 0; row < column.Length; row++)
        {
            if (column.IsNull(row))
                continue;

            var vector = column[row];
            if (vector.Length == 0)
            {
                throw new InvalidOperationException(
                    $"Row {row} of column '{embeddingColumnName}' holds an empty embedding, so the dimension cannot be inferred. "
                    + "Pass 'dimension' explicitly.");
            }

            return vector.Length;
        }

        return null;
    }
}

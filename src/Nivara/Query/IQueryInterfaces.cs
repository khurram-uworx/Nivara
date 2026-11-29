using System.Runtime.CompilerServices;

namespace Nivara.Query;

/// <summary>
/// Represents a typed query operation that is bound to a specific <see cref="QueryPlan"/>.
/// </summary>
/// <typeparam name="T">The result type produced by the operation.</typeparam>
internal interface IQueryOperation<T>
{
    /// <summary>
    /// Gets the query plan associated with this operation.
    /// </summary>
    QueryPlan Plan { get; }
}

/// <summary>
/// Represents a query operation that can transform schemas and execute against columnar input.
/// </summary>
internal interface IQueryOperation
{
    /// <summary>
    /// Gets the operation type identifier.
    /// </summary>
    string OperationType { get; }

    /// <summary>
    /// Transforms the input schema to the schema produced by this operation.
    /// </summary>
    /// <param name="inputSchema">The input schema.</param>
    /// <returns>The transformed schema.</returns>
    Schema TransformSchema(Schema inputSchema);

    /// <summary>
    /// Executes the operation against the provided input columns.
    /// </summary>
    /// <param name="input">The input columns keyed by column name.</param>
    /// <returns>The output columns keyed by column name.</returns>
    IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input);

    /// <summary>
    /// Executes the operation asynchronously against the provided input columns.
    /// </summary>
    /// <param name="input">The input columns keyed by column name.</param>
    /// <param name="ct">Cancellation token for the operation.</param>
    /// <returns>A task that produces the output columns keyed by column name.</returns>
    ValueTask<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(
        IReadOnlyDictionary<string, IColumn> input,
        CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        return new(Execute(input));
    }
}

/// <summary>
/// Represents a data source that can be queried by the Nivara query engine.
/// </summary>
internal interface IQuerySource : IDisposable
{
    /// <summary>
    /// Gets the schema exposed by this source.
    /// </summary>
    Schema Schema { get; }

    /// <summary>
    /// Gets a value indicating whether the source is lazily evaluated.
    /// </summary>
    bool IsLazy { get; }

    /// <summary>
    /// Executes the source and returns all columns.
    /// </summary>
    /// <returns>The source columns keyed by column name.</returns>
    IReadOnlyDictionary<string, IColumn> Execute();

    /// <summary>
    /// Default implementation is a synchronous fallback: it runs <see cref="Execute"/> on the
    /// calling thread and wraps the result in <see cref="Task.FromResult{TResult}(TResult)"/>.
    /// It observes the token only at entry. Implementations with genuine async I/O should
    /// override this method.
    /// </summary>
    /// <param name="cancellationToken">Cancellation token for the operation.</param>
    /// <returns>A task that produces the source columns keyed by column name.</returns>
    Task<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try { return Task.FromResult(Execute()); }
        catch (Exception ex) { return Task.FromException<IReadOnlyDictionary<string, IColumn>>(ex); }
    }

    /// <summary>
    /// Gets a value indicating whether this source supports chunked reading.
    /// </summary>
    bool CanReadInChunks => false;

    /// <summary>
    /// Gets the estimated row count, if known.
    /// </summary>
    int? EstimatedRowCount => null;

    /// <summary>
    /// Reads a chunk of data from the source.
    /// </summary>
    /// <param name="chunkIndex">The zero-based chunk index.</param>
    /// <param name="chunkSize">The maximum number of rows in the chunk.</param>
    /// <returns>The chunk columns keyed by column name.</returns>
    /// <exception cref="NotSupportedException">The source does not support chunked reading.</exception>
    IReadOnlyDictionary<string, IColumn> ReadChunk(
        int chunkIndex, int chunkSize)
        => throw new NotSupportedException("This source does not support chunked reading.");

    /// <summary>
    /// Reads a chunk of data from the source asynchronously.
    /// </summary>
    /// <param name="chunkIndex">The zero-based chunk index.</param>
    /// <param name="chunkSize">The maximum number of rows in the chunk.</param>
    /// <param name="cancellationToken">Cancellation token for the operation.</param>
    /// <returns>A task that produces the chunk columns keyed by column name.</returns>
    /// <exception cref="NotSupportedException">The source does not support chunked reading.</exception>
    ValueTask<IReadOnlyDictionary<string, IColumn>> ReadChunkAsync(
        int chunkIndex, int chunkSize, CancellationToken cancellationToken = default)
        => throw new NotSupportedException("This source does not support chunked reading.");

    /// <summary>
    /// Enumerates the source as an asynchronous sequence of chunks.
    /// </summary>
    /// <param name="chunkSize">The maximum number of rows in each chunk.</param>
    /// <param name="cancellationToken">Cancellation token for the enumeration.</param>
    /// <returns>An asynchronous sequence of chunk columns keyed by column name.</returns>
    /// <exception cref="NotSupportedException">The source does not support chunked reading.</exception>
    async IAsyncEnumerable<IReadOnlyDictionary<string, IColumn>> ToAsyncEnumerable(
        int chunkSize, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (!CanReadInChunks)
            throw new NotSupportedException("This source does not support chunked reading.");

        // Chunk-capable sources return an empty chunk at EOF, so termination does not depend on
        // EstimatedRowCount (a deliberate heuristic for some sources, e.g. CSV) and never drops data.
        for (int chunkIndex = 0; ; chunkIndex++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var chunk = await ReadChunkAsync(chunkIndex, chunkSize, cancellationToken).ConfigureAwait(false);
            if (chunk == null || chunk.Count == 0 || chunk.Values.All(c => c.Length == 0))
                yield break;
            yield return chunk;
        }
    }
}

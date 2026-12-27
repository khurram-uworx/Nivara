namespace Nivara.Query;

/// <summary>
/// A chunked source whose chunk count is known, so an empty chunk is a skip
/// rather than end-of-file. Parquet row groups are the caller that needs this:
/// a statistics skip returns an empty dictionary, and a later group may still match.
/// </summary>
internal interface ICountedChunkSource
{
    int ChunkCount { get; }

    IReadOnlyDictionary<string, IColumn> CreateEmptyColumns();
}

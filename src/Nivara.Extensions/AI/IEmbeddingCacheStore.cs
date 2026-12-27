namespace Nivara.AI;

/// <summary>
/// Stores embeddings for one <see cref="RequestEmbeddingCache"/>.
/// A caller can adapt another cache by implementing this and passing it to
/// <see cref="RequestEmbeddingCacheBuilder.Use"/>. The cache does not dispose a caller-supplied store.
/// </summary>
/// <remarks>
/// Keys are opaque equality values, not strings. Compare them with <see cref="object.Equals(object?)"/>
/// and <see cref="object.GetHashCode"/>. Do not concatenate a profile tag and the text.
/// </remarks>
public interface IEmbeddingCacheStore
{
    /// <summary>Tries to get the embedding stored for <paramref name="key"/>.</summary>
    /// <param name="key">Opaque key. Not a concatenated string.</param>
    /// <param name="value">The stored embedding when this method returns <see langword="true"/>.</param>
    /// <returns><see langword="true"/> when <paramref name="key"/> is present.</returns>
    bool TryGetValue(object key, out ReadOnlyMemory<float> value);

    /// <summary>Stores <paramref name="value"/> for <paramref name="key"/>, replacing any previous value.</summary>
    /// <param name="key">Opaque key. Not a concatenated string.</param>
    /// <param name="value">Embedding to store. Not copied by <see cref="RequestEmbeddingCache"/>.</param>
    void Set(object key, ReadOnlyMemory<float> value);
}

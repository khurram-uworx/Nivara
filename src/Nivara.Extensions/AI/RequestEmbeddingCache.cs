namespace Nivara.AI;

/// <summary>
/// Request-scoped memo of text embeddings for one <see cref="EmbeddingProfile"/>.
/// The caller creates it, uses it, and disposes it when the request ends.
/// Disposal is the lifetime: there is no expiration and no size limit.
/// </summary>
/// <remarks>
/// The default constructor owns a memory store. <see cref="RequestEmbeddingCacheBuilder"/> selects that store
/// with <see cref="RequestEmbeddingCacheBuilderExtensions.UseMemory"/> or adapts another
/// <see cref="IEmbeddingCacheStore"/> with <see cref="RequestEmbeddingCacheBuilder.Use"/>.
/// This is not the application's shared cache. <see cref="VdmDecisionClient"/> creates one per call that has a choice head,
/// seeds the state vector, and disposes it when that call returns. A call with no head does not allocate a cache.
/// A hit returns the stored <see cref="ReadOnlyMemory{T}"/>. The cache does not copy that buffer.
/// </remarks>
public sealed class RequestEmbeddingCache : IDisposable
{
    readonly EmbeddingProfile profile;
    readonly IEmbeddingCacheStore store;
    readonly bool ownsStore;
    bool disposed;

    /// <summary>Creates a cache bound to one embedding profile, using an owned memory store.</summary>
    /// <param name="profile">Profile whose tag is part of every key.</param>
    public RequestEmbeddingCache(EmbeddingProfile profile)
        : this(profile, new MemoryEmbeddingCacheStore(), ownsStore: true)
    {
    }

    internal RequestEmbeddingCache(EmbeddingProfile profile, IEmbeddingCacheStore store, bool ownsStore)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentNullException.ThrowIfNull(store);
        if (ownsStore && store is not IDisposable)
            throw new ArgumentException("An owned store must be disposable.", nameof(store));

        this.profile = profile;
        this.store = store;
        this.ownsStore = ownsStore;
    }

    /// <summary>
    /// Returns the stored embedding for <paramref name="text"/>, or calls <paramref name="embed"/> and stores the result.
    /// </summary>
    /// <param name="text">Text to look up. Compared ordinally and not trimmed. Null throws.</param>
    /// <param name="embed">Called only on a miss, with the caller's token. A throw or cancellation is not stored.</param>
    /// <param name="cancellationToken">Passed to <paramref name="embed"/> on a miss. A hit does not observe it.</param>
    /// <returns>The stored or newly embedded vector.</returns>
    public ValueTask<ReadOnlyMemory<float>> GetOrEmbedAsync(
        string text,
        Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        ArgumentNullException.ThrowIfNull(embed);
        ObjectDisposedException.ThrowIf(disposed, this);

        var key = new Key(profile.Tag, text);
        if (store.TryGetValue(key, out ReadOnlyMemory<float> hit))
            return new ValueTask<ReadOnlyMemory<float>>(hit);

        return EmbedAndStoreAsync(key, text, embed, cancellationToken);
    }

    /// <summary>Stores an embedding the caller already paid for.</summary>
    /// <param name="text">Text to associate with <paramref name="vector"/>. Compared ordinally and not trimmed. Null throws.</param>
    /// <param name="vector">Vector to return on a later lookup of <paramref name="text"/>. Not copied.</param>
    public void Set(string text, ReadOnlyMemory<float> vector)
    {
        ArgumentNullException.ThrowIfNull(text);
        ObjectDisposedException.ThrowIf(disposed, this);
        store.Set(new Key(profile.Tag, text), vector);
    }

    /// <summary>Disposes an owned store. Later calls throw <see cref="ObjectDisposedException"/>.</summary>
    public void Dispose()
    {
        if (disposed)
            return;

        disposed = true;
        if (ownsStore)
            ((IDisposable)store).Dispose();
    }

    async ValueTask<ReadOnlyMemory<float>> EmbedAndStoreAsync(
        Key key,
        string text,
        Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed,
        CancellationToken cancellationToken)
    {
        ReadOnlyMemory<float> vector = await embed(text, cancellationToken).ConfigureAwait(false);
        ObjectDisposedException.ThrowIf(disposed, this);
        store.Set(key, vector);
        return vector;
    }

    internal readonly struct Key : IEquatable<Key>
    {
        public Key(string tag, string text)
        {
            Tag = tag;
            Text = text;
        }

        public string Tag { get; }

        public string Text { get; }

        public bool Equals(Key other) =>
            string.Equals(Tag, other.Tag, StringComparison.Ordinal)
            && string.Equals(Text, other.Text, StringComparison.Ordinal);

        public override bool Equals(object? obj) => obj is Key other && Equals(other);

        public override int GetHashCode() =>
            HashCode.Combine(
                StringComparer.Ordinal.GetHashCode(Tag),
                StringComparer.Ordinal.GetHashCode(Text));
    }
}

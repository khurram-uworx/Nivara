namespace Nivara.AI;

/// <summary>
/// Configures a <see cref="RequestEmbeddingCache"/> and builds it.
/// <see cref="Use"/>, <see cref="RequestEmbeddingCacheBuilderExtensions.UseMemory"/>, and
/// <see cref="RequestEmbeddingCacheBuilderExtensions.UseDictionary"/> return this builder so calls can chain.
/// The last choice wins. This does not register a service. A shared cache is a shared cache; the built cache dies when the caller disposes it.
/// </summary>
public sealed class RequestEmbeddingCacheBuilder
{
    readonly EmbeddingProfile profile;
    IEmbeddingCacheStore? store;
    Func<IEmbeddingCacheStore>? createOwned;

    /// <summary>Creates a builder for one embedding profile.</summary>
    /// <param name="profile">Profile whose tag is part of every key.</param>
    public RequestEmbeddingCacheBuilder(EmbeddingProfile profile)
    {
        ArgumentNullException.ThrowIfNull(profile);
        this.profile = profile;
    }

    /// <summary>
    /// Uses a caller-supplied store. The built cache does not dispose <paramref name="store"/>.
    /// </summary>
    /// <param name="store">Store that keeps embeddings for this profile. Keys are opaque equality values.</param>
    /// <returns>This builder.</returns>
    public RequestEmbeddingCacheBuilder Use(IEmbeddingCacheStore store)
    {
        ArgumentNullException.ThrowIfNull(store);
        this.store = store;
        createOwned = null;
        return this;
    }

    /// <summary>Builds the cache from the selected store.</summary>
    /// <returns>A cache the caller disposes. An owned choice creates a new store on every call.</returns>
    /// <exception cref="InvalidOperationException">No <c>Use*</c> choice was called.</exception>
    public RequestEmbeddingCache Build()
    {
        if (createOwned is not null)
            return new RequestEmbeddingCache(profile, createOwned(), ownsStore: true);

        if (store is not null)
            return new RequestEmbeddingCache(profile, store, ownsStore: false);

        throw new InvalidOperationException("Call UseMemory, UseDictionary, or Use before Build.");
    }

    internal RequestEmbeddingCacheBuilder UseOwned(Func<IEmbeddingCacheStore> create)
    {
        ArgumentNullException.ThrowIfNull(create);
        createOwned = create;
        store = null;
        return this;
    }
}

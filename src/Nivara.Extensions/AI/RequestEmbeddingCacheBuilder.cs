using Microsoft.Extensions.Caching.Memory;

namespace Nivara.AI;

/// <summary>
/// Configures a <see cref="RequestEmbeddingCache"/> and builds it.
/// <see cref="Use"/> and <see cref="RequestEmbeddingCacheBuilderExtensions.UseMemory"/> return this builder so calls can chain.
/// This does not register a service. A shared cache is a shared cache; the built cache dies when the caller disposes it.
/// </summary>
public sealed class RequestEmbeddingCacheBuilder
{
    readonly EmbeddingProfile profile;
    IEmbeddingCacheStore? store;
    MemoryCacheOptions? memoryOptions;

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
        memoryOptions = null;
        return this;
    }

    /// <summary>Builds the cache from the selected store.</summary>
    /// <returns>A cache the caller disposes.</returns>
    /// <exception cref="InvalidOperationException">Neither <see cref="Use"/> nor <see cref="RequestEmbeddingCacheBuilderExtensions.UseMemory"/> was called.</exception>
    public RequestEmbeddingCache Build()
    {
        if (memoryOptions is not null)
            return new RequestEmbeddingCache(profile, new MemoryEmbeddingCacheStore(memoryOptions), ownsStore: true);

        if (store is not null)
            return new RequestEmbeddingCache(profile, store, ownsStore: false);

        throw new InvalidOperationException("Call UseMemory or Use before Build.");
    }

    internal RequestEmbeddingCacheBuilder UseMemory(MemoryCacheOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        memoryOptions = options;
        store = null;
        return this;
    }
}

using Microsoft.Extensions.Caching.Memory;

namespace Nivara.AI;

sealed class MemoryEmbeddingCacheStore : IEmbeddingCacheStore, IDisposable
{
    readonly MemoryCache cache;

    public MemoryEmbeddingCacheStore()
        : this(new MemoryCacheOptions())
    {
    }

    public MemoryEmbeddingCacheStore(MemoryCacheOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.SizeLimit is not null)
            throw new ArgumentException(
                "SizeLimit is not used. Disposal is the lifetime, and a size limit requires every entry to set a size.",
                nameof(options));

        cache = new MemoryCache(options);
    }

    public bool TryGetValue(object key, out ReadOnlyMemory<float> value)
    {
        ArgumentNullException.ThrowIfNull(key);
        return cache.TryGetValue(key, out value);
    }

    public void Set(object key, ReadOnlyMemory<float> value)
    {
        ArgumentNullException.ThrowIfNull(key);
        cache.Set(key, value);
    }

    public void Dispose() => cache.Dispose();
}

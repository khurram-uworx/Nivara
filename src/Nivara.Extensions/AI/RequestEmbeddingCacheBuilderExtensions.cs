using Microsoft.Extensions.Caching.Memory;

namespace Nivara.AI;

/// <summary>
/// Built-in <see cref="RequestEmbeddingCacheBuilder"/> choices.
/// Another assembly can add its own <c>Use*</c> extension without changing the builder.
/// </summary>
public static class RequestEmbeddingCacheBuilderExtensions
{
    /// <summary>
    /// Uses an owned <see cref="MemoryCache"/> with no expiration and no size limit.
    /// Disposal of the built cache is the lifetime.
    /// </summary>
    /// <param name="builder">Builder to configure.</param>
    /// <param name="configure">
    /// Optional configuration of the owned cache. A size limit is rejected because every entry would then need a size.
    /// </param>
    /// <returns>The same builder.</returns>
    public static RequestEmbeddingCacheBuilder UseMemory(
        this RequestEmbeddingCacheBuilder builder,
        Action<MemoryCacheOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(builder);
        var options = new MemoryCacheOptions();
        configure?.Invoke(options);
        if (options.SizeLimit is not null)
            throw new ArgumentException(
                "SizeLimit is not used. Disposal is the lifetime, and a size limit requires every entry to set a size.",
                nameof(configure));

        return builder.UseOwned(() => new MemoryEmbeddingCacheStore(options));
    }

    /// <summary>
    /// Uses an owned dictionary with no expiration and no size limit.
    /// Disposal of the built cache is the lifetime. Each <see cref="RequestEmbeddingCacheBuilder.Build"/> creates a new dictionary.
    /// </summary>
    /// <param name="builder">Builder to configure.</param>
    /// <returns>The same builder.</returns>
    public static RequestEmbeddingCacheBuilder UseDictionary(this RequestEmbeddingCacheBuilder builder)
    {
        ArgumentNullException.ThrowIfNull(builder);
        return builder.UseOwned(() => new DictionaryEmbeddingCacheStore());
    }
}

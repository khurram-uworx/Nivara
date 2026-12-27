using Microsoft.Extensions.AI;

namespace Nivara.AI;

/// <summary>
/// Nivara registrations that override the MEAI embedding generator DI would otherwise supply.
/// Use this for special behavior. A normal image or video embedder belongs in DI as
/// <see cref="IEmbeddingGenerator{TInput, TEmbedding}"/>.
/// </summary>
public sealed class VdmEmbeddingOverrides
{
    readonly Dictionary<Type, Func<AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>>> byType = [];
    readonly Dictionary<MediaKey, Func<AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>>> byMedia = new(MediaKeyComparer.Instance);

    /// <summary>
    /// Registers a generator that wins over DI for every <typeparamref name="TInput"/>.
    /// </summary>
    /// <typeparam name="TInput">The content type this generator embeds.</typeparam>
    /// <param name="generator">The generator. It is not disposed by the client.</param>
    /// <returns>This instance.</returns>
    public VdmEmbeddingOverrides Use<TInput>(IEmbeddingGenerator<TInput, Embedding<float>> generator)
        where TInput : AIContent
    {
        ArgumentNullException.ThrowIfNull(generator);
        byType[typeof(TInput)] = (content, cancellationToken) => Embed(generator, (TInput)content, cancellationToken);
        return this;
    }

    /// <summary>
    /// Registers a generator that wins over DI for one media type of <typeparamref name="TInput"/>.
    /// <paramref name="mediaType"/> may be a full type such as <c>image/png</c> or a top-level type such as <c>video</c>.
    /// </summary>
    /// <typeparam name="TInput">The content type this generator embeds.</typeparam>
    /// <param name="mediaType">The media type or top-level type this registration overrides.</param>
    /// <param name="generator">The generator. It is not disposed by the client.</param>
    /// <returns>This instance.</returns>
    public VdmEmbeddingOverrides Use<TInput>(string mediaType, IEmbeddingGenerator<TInput, Embedding<float>> generator)
        where TInput : AIContent
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(mediaType);
        ArgumentNullException.ThrowIfNull(generator);
        byMedia[new MediaKey(typeof(TInput), mediaType)] = (content, cancellationToken) => Embed(generator, (TInput)content, cancellationToken);
        return this;
    }

    internal bool TryGet(
        AIContent content,
        out Func<AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed)
    {
        string? mediaType = VdmContentEmbedder.MediaTypeOf(content);
        string? topLevel = VdmContentEmbedder.TopLevelMediaType(mediaType);
        for (var type = content.GetType(); type is not null && typeof(AIContent).IsAssignableFrom(type); type = type.BaseType)
        {
            if (mediaType is not null && byMedia.TryGetValue(new MediaKey(type, mediaType), out var mediaEmbed))
            {
                embed = mediaEmbed;
                return true;
            }

            if (topLevel is not null
                && !string.Equals(topLevel, mediaType, StringComparison.OrdinalIgnoreCase)
                && byMedia.TryGetValue(new MediaKey(type, topLevel), out var topEmbed))
            {
                embed = topEmbed;
                return true;
            }

            if (byType.TryGetValue(type, out var typeEmbed))
            {
                embed = typeEmbed;
                return true;
            }
        }

        embed = null!;
        return false;
    }

    static async ValueTask<ReadOnlyMemory<float>> Embed<TInput>(
        IEmbeddingGenerator<TInput, Embedding<float>> generator,
        TInput content,
        CancellationToken cancellationToken)
        where TInput : AIContent
    {
        var embedding = await generator.GenerateAsync(content, cancellationToken: cancellationToken).ConfigureAwait(false);
        return embedding.Vector;
    }

    readonly record struct MediaKey(Type Type, string MediaType);

    sealed class MediaKeyComparer : IEqualityComparer<MediaKey>
    {
        internal static readonly MediaKeyComparer Instance = new();

        public bool Equals(MediaKey x, MediaKey y)
            => x.Type == y.Type && string.Equals(x.MediaType, y.MediaType, StringComparison.OrdinalIgnoreCase);

        public int GetHashCode(MediaKey obj)
            => HashCode.Combine(obj.Type, StringComparer.OrdinalIgnoreCase.GetHashCode(obj.MediaType));
    }
}

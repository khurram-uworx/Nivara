using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;
using System.Collections.Concurrent;
using System.Reflection;

namespace Nivara.AI;

sealed class VdmContentEmbedder(IServiceProvider? services, VdmEmbeddingOverrides? overrides)
{
    static readonly ConcurrentDictionary<Type, Func<object, AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>>> Invokers = new();

    public bool CanEmbed(AIContent content) => TryResolve(content, out _);

    public ValueTask<ReadOnlyMemory<float>> EmbedAsync(AIContent content, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(content);
        if (!TryResolve(content, out var embed))
            throw VdmDecisionMapping.UnsupportedContent(content, "VdmChoiceContext.EmbedContentAsync", null, null, null);

        return embed(content, cancellationToken);
    }

    bool TryResolve(AIContent content, out Func<AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed)
    {
        if (overrides is not null && overrides.TryGet(content, out embed))
            return true;

        if (services is not IServiceProvider provider)
        {
            embed = null!;
            return false;
        }

        string? mediaType = MediaTypeOf(content);
        string? topLevel = TopLevelMediaType(mediaType);
        for (var type = content.GetType(); type is not null && typeof(AIContent).IsAssignableFrom(type); type = type.BaseType)
        {
            var serviceType = typeof(IEmbeddingGenerator<,>).MakeGenericType(type, typeof(Embedding<float>));
            var generator = ResolveService(provider, serviceType, mediaType, topLevel);
            if (generator is null)
                continue;

            var invoke = Invokers.GetOrAdd(type, static closed =>
            {
                var method = typeof(VdmContentEmbedder).GetMethod(nameof(EmbedTyped), BindingFlags.NonPublic | BindingFlags.Static)!;
                return method.MakeGenericMethod(closed).CreateDelegate<Func<object, AIContent, CancellationToken, ValueTask<ReadOnlyMemory<float>>>>();
            });
            embed = (item, cancellationToken) => invoke(generator, item, cancellationToken);
            return true;
        }

        embed = null!;
        return false;
    }

    static object? ResolveService(IServiceProvider provider, Type serviceType, string? mediaType, string? topLevel)
    {
        if (provider is IKeyedServiceProvider keyed)
        {
            if (mediaType is not null)
            {
                var exact = keyed.GetKeyedService(serviceType, mediaType);
                if (exact is not null)
                    return exact;
            }

            if (topLevel is not null && !string.Equals(topLevel, mediaType, StringComparison.OrdinalIgnoreCase))
            {
                var broad = keyed.GetKeyedService(serviceType, topLevel);
                if (broad is not null)
                    return broad;
            }
        }

        return provider.GetService(serviceType);
    }

    internal static string? MediaTypeOf(AIContent content) => content switch
    {
        DataContent data => data.MediaType,
        UriContent uri => uri.MediaType,
        HostedFileContent file => file.MediaType,
        _ => null,
    };

    internal static string? TopLevelMediaType(string? mediaType)
    {
        if (string.IsNullOrWhiteSpace(mediaType))
            return null;

        int slash = mediaType.IndexOf('/');
        return slash <= 0 ? mediaType : mediaType[..slash];
    }

    static async ValueTask<ReadOnlyMemory<float>> EmbedTyped<TInput>(object generator, AIContent content, CancellationToken cancellationToken)
        where TInput : AIContent
    {
        var typed = (IEmbeddingGenerator<TInput, Embedding<float>>)generator;
        var embedding = await typed.GenerateAsync((TInput)content, cancellationToken: cancellationToken).ConfigureAwait(false);
        return embedding.Vector;
    }
}

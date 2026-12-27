using System.Collections.Concurrent;

namespace Nivara.AI;

sealed class DictionaryEmbeddingCacheStore : IEmbeddingCacheStore, IDisposable
{
    readonly ConcurrentDictionary<object, ReadOnlyMemory<float>> entries = new();

    public bool TryGetValue(object key, out ReadOnlyMemory<float> value)
    {
        ArgumentNullException.ThrowIfNull(key);
        return entries.TryGetValue(key, out value);
    }

    public void Set(object key, ReadOnlyMemory<float> value)
    {
        ArgumentNullException.ThrowIfNull(key);
        entries[key] = value;
    }

    public void Dispose() => entries.Clear();
}

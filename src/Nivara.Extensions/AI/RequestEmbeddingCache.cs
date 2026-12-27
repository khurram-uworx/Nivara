using System.Collections.Concurrent;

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
    readonly ConcurrentDictionary<Key, Flight> flights = new();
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
    /// <param name="embed">Called only on a miss. A throw or cancellation is not stored.</param>
    /// <param name="cancellationToken">
    /// Cancels this caller. The token passed to <paramref name="embed"/> is cancelled when every caller
    /// waiting on this text has cancelled. A hit does not observe it.
    /// </param>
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

        return JoinOrStartAsync(key, text, embed, cancellationToken);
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
        foreach (var flight in flights.Values)
            flight.CancelEmbed();
        if (ownsStore)
            ((IDisposable)store).Dispose();
    }

    async ValueTask<ReadOnlyMemory<float>> JoinOrStartAsync(
        Key key,
        string text,
        Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var candidate = new Flight();
        var flight = flights.GetOrAdd(key, candidate);
        bool owner = ReferenceEquals(flight, candidate);
        if (!owner)
            candidate.Dispose();

        flight.Attach();
        if (cancellationToken.IsCancellationRequested)
        {
            Abandon(key, flight);
            throw new OperationCanceledException(cancellationToken);
        }

        using var registration = cancellationToken.Register(() => Abandon(key, flight));
        if (owner)
            _ = RunAsync(key, text, embed, flight);

        try
        {
            return await flight.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw new OperationCanceledException(cancellationToken);
        }
    }

    async Task RunAsync(
        Key key,
        string text,
        Func<string, CancellationToken, ValueTask<ReadOnlyMemory<float>>> embed,
        Flight flight)
    {
        await Task.Yield();
        try
        {
            ReadOnlyMemory<float> vector = await embed(text, flight.EmbedToken).ConfigureAwait(false);
            ObjectDisposedException.ThrowIf(disposed, this);
            store.Set(key, vector);
            flight.Succeed(vector);
        }
        catch (Exception ex)
        {
            flight.Fail(ex);
        }
        finally
        {
            flights.TryRemove(new KeyValuePair<Key, Flight>(key, flight));
        }
    }

    void Abandon(Key key, Flight flight)
    {
        if (!flight.Detach())
            return;

        flight.CancelEmbed();
        flights.TryRemove(new KeyValuePair<Key, Flight>(key, flight));
    }

    sealed class Flight : IDisposable
    {
        readonly TaskCompletionSource<ReadOnlyMemory<float>> completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
        readonly CancellationTokenSource embedCts = new();
        int waiters;

        public Task<ReadOnlyMemory<float>> Task => completion.Task;

        public CancellationToken EmbedToken => embedCts.Token;

        public void Attach() => Interlocked.Increment(ref waiters);

        public bool Detach() => Interlocked.Decrement(ref waiters) == 0;

        public void CancelEmbed()
        {
            try
            {
                embedCts.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
        }

        public void Succeed(ReadOnlyMemory<float> vector) => completion.TrySetResult(vector);

        public void Fail(Exception exception) => completion.TrySetException(exception);

        public void Dispose() => embedCts.Dispose();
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

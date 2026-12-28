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

    /// <summary>
    /// Returns embeddings for <paramref name="texts"/> in input order.
    /// Unique misses are embedded in one call. Hits and texts already in flight are not included.
    /// </summary>
    /// <param name="texts">Texts to look up. Compared ordinally and not trimmed. A null list or item throws.</param>
    /// <param name="embed">Called with the unique misses. A throw, cancellation, or short result is not stored.</param>
    /// <param name="cancellationToken">
    /// Cancels this caller. The token passed to <paramref name="embed"/> is cancelled when every waiter
    /// on each missed text has cancelled.
    /// </param>
    /// <returns>One vector per input text, including duplicates.</returns>
    public async ValueTask<IReadOnlyList<ReadOnlyMemory<float>>> GetOrEmbedManyAsync(
        IReadOnlyList<string> texts,
        Func<IReadOnlyList<string>, CancellationToken, ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>> embed,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(texts);
        ArgumentNullException.ThrowIfNull(embed);
        ObjectDisposedException.ThrowIf(disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        if (texts.Count == 0)
            return [];

        var results = new ReadOnlyMemory<float>[texts.Count];
        var owned = new List<Pending>(texts.Count);
        var joined = new List<Pending>(texts.Count);
        for (int i = 0; i < texts.Count; i++)
        {
            string text = texts[i] ?? throw new ArgumentNullException(nameof(texts));
            var key = new Key(profile.Tag, text);
            if (store.TryGetValue(key, out ReadOnlyMemory<float> hit))
            {
                results[i] = hit;
                continue;
            }

            int prior = IndexOfText(owned, text);
            if (prior >= 0)
            {
                owned[prior].Flight.Attach();
                joined.Add(new Pending(i, key, owned[prior].Flight, text));
                continue;
            }

            var candidate = new Flight();
            var flight = flights.GetOrAdd(key, candidate);
            bool owner = ReferenceEquals(flight, candidate);
            if (!owner)
                candidate.Dispose();
            flight.Attach();
            var pending = new Pending(i, key, flight, text);
            if (owner)
                owned.Add(pending);
            else
                joined.Add(pending);
        }

        if (cancellationToken.IsCancellationRequested)
        {
            AbandonMany(owned);
            AbandonMany(joined);
            throw new OperationCanceledException(cancellationToken);
        }

        var registration = cancellationToken.Register(() =>
        {
            AbandonMany(owned);
            AbandonMany(joined);
        });
        if (owned.Count > 0)
            _ = RunBatchAsync(owned, embed);

        try
        {
            foreach (var pending in owned)
                results[pending.Index] = await AwaitUnlessCompleted(pending.Flight.Task.WaitAsync(cancellationToken)).ConfigureAwait(false);
            foreach (var pending in joined)
                results[pending.Index] = await AwaitUnlessCompleted(pending.Flight.Task.WaitAsync(cancellationToken)).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw new OperationCanceledException(cancellationToken);
        }
        finally
        {
            // Dispose waits for a running callback. This method can resume inside that callback
            // when the wait is already completed, which deadlocks on Linux and not on Windows.
            registration.Unregister();
        }

        return results;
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

        var registration = cancellationToken.Register(() => Abandon(key, flight));
        if (owner)
            _ = RunAsync(key, text, embed, flight);

        try
        {
            return await AwaitUnlessCompleted(flight.Task.WaitAsync(cancellationToken)).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw new OperationCanceledException(cancellationToken);
        }
        finally
        {
            registration.Unregister();
        }
    }

    static async ValueTask<T> AwaitUnlessCompleted<T>(Task<T> task)
    {
        // An already-completed task continues an await on the current stack. Cancellation
        // callbacks run on the cancelling thread, so that continuation would Dispose the
        // registration before Cancel returns. Linux hits that window; Windows usually does not.
        if (task.IsCompleted)
            return task.GetAwaiter().GetResult();

        return await task.ConfigureAwait(false);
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
            if (flight.EmbedToken.IsCancellationRequested)
                throw new OperationCanceledException(flight.EmbedToken);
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

    async Task RunBatchAsync(
        List<Pending> owned,
        Func<IReadOnlyList<string>, CancellationToken, ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>> embed)
    {
        await Task.Yield();
        var batchCts = new CancellationTokenSource();
        var cancelLock = new object();
        Task? batchCancel = null;
        var batchDisposed = false;
        int remaining = owned.Count;
        foreach (var pending in owned)
        {
            pending.Flight.WhenLastWaiter(() =>
            {
                if (Interlocked.Decrement(ref remaining) != 0)
                    return;

                lock (cancelLock)
                {
                    if (batchDisposed)
                        return;

                    try
                    {
                        batchCancel = batchCts.CancelAsync();
                    }
                    catch (ObjectDisposedException)
                    {
                    }
                }
            });
        }

        try
        {
            var misses = new string[owned.Count];
            for (int i = 0; i < owned.Count; i++)
                misses[i] = owned[i].Text;
            IReadOnlyList<ReadOnlyMemory<float>> vectors = await embed(misses, batchCts.Token).ConfigureAwait(false);
            if (vectors is null || vectors.Count != owned.Count)
                throw new InvalidOperationException("Embedding batch returned a different number of vectors than texts.");

            ObjectDisposedException.ThrowIf(disposed, this);
            if (batchCts.IsCancellationRequested)
                throw new OperationCanceledException(batchCts.Token);
            for (int i = 0; i < owned.Count; i++)
            {
                store.Set(owned[i].Key, vectors[i]);
                owned[i].Flight.Succeed(vectors[i]);
            }
        }
        catch (Exception ex)
        {
            foreach (var pending in owned)
                pending.Flight.Fail(ex);
        }
        finally
        {
            foreach (var pending in owned)
                flights.TryRemove(new KeyValuePair<Key, Flight>(pending.Key, pending.Flight));

            Task? pendingCancel;
            lock (cancelLock)
            {
                batchDisposed = true;
                pendingCancel = batchCancel;
            }

            if (pendingCancel != null)
            {
                try
                {
                    await pendingCancel.ConfigureAwait(false);
                }
                catch (Exception)
                {
                    // The embed already observed the cancelled token. A callback fault must not
                    // replace that outcome, and the source must not be disposed while callbacks run.
                }
            }

            batchCts.Dispose();
        }
    }

    static void CancelWithoutReentry(CancellationTokenSource source)
    {
        // Called from a caller's cancellation callback. Cancel() runs embed callbacks on that
        // stack, and the continuation disposes the same registration. Cancel() is not reentrant,
        // so the caller deadlocks. CancelAsync marks the token cancelled before returning;
        // callbacks run on the thread pool.
        try
        {
            var pending = source.CancelAsync();
            if (!pending.IsCompletedSuccessfully)
                _ = Observe(pending);
        }
        catch (ObjectDisposedException)
        {
        }

        static async Task Observe(Task pending)
        {
            try
            {
                await pending.ConfigureAwait(false);
            }
            catch (Exception)
            {
            }
        }
    }

    static int IndexOfText(List<Pending> pending, string text)
    {
        for (int i = 0; i < pending.Count; i++)
        {
            if (string.Equals(pending[i].Text, text, StringComparison.Ordinal))
                return i;
        }

        return -1;
    }

    void AbandonMany(List<Pending> pending)
    {
        foreach (var item in pending)
            Abandon(item.Key, item.Flight);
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
        Action? lastWaiter;
        int waiters;
        int lastWaiterSignaled;

        public Task<ReadOnlyMemory<float>> Task => completion.Task;

        public CancellationToken EmbedToken => embedCts.Token;

        public void Attach() => Interlocked.Increment(ref waiters);

        public void WhenLastWaiter(Action callback)
        {
            lastWaiter = callback;
            if (Volatile.Read(ref waiters) == 0)
                SignalLastWaiter();
        }

        public bool Detach()
        {
            if (Interlocked.Decrement(ref waiters) != 0)
                return false;

            SignalLastWaiter();
            return true;
        }

        void SignalLastWaiter()
        {
            if (Interlocked.Exchange(ref lastWaiterSignaled, 1) == 0)
                lastWaiter?.Invoke();
        }

        public void CancelEmbed() => CancelWithoutReentry(embedCts);

        public void Succeed(ReadOnlyMemory<float> vector) => completion.TrySetResult(vector);

        public void Fail(Exception exception) => completion.TrySetException(exception);

        public void Dispose() => embedCts.Dispose();
    }

    readonly struct Pending(int index, Key key, Flight flight, string text)
    {
        public int Index { get; } = index;

        public Key Key { get; } = key;

        public Flight Flight { get; } = flight;

        public string Text { get; } = text;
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

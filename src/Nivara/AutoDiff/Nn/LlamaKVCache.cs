using System.Numerics;

namespace Nivara.AutoDiff.Nn;

/// <summary>
/// Holds the per-layer key/value caches for cached inference on
/// <see cref="LlamaForCausalLM{TModel, TWeight}"/>. Each layer stores the RoPE'd keys and values (per-KV-head,
/// row-major) of every generated position. Buffers grow on demand and are reused across steps.
/// Call <see cref="Reset"/> before starting a new generation sequence.
/// </summary>
public sealed class LlamaKVCache<T> : IDisposable where T : struct, IFloatingPointIeee754<T>
{
    internal readonly T[][] keys;
    internal readonly T[][] values;
    readonly int maxCapacity;
    int capacity;
    bool disposed;

    /// <summary>Creates a fresh cache sized for <paramref name="numLayers"/> layers.</summary>
    public LlamaKVCache(int numLayers, int kvWidth, int initialCapacity = 16, int maxCapacity = 0)
    {
        if (numLayers <= 0) throw new ArgumentOutOfRangeException(nameof(numLayers));
        if (kvWidth <= 0) throw new ArgumentOutOfRangeException(nameof(kvWidth));
        if (initialCapacity < 1) throw new ArgumentOutOfRangeException(nameof(initialCapacity));
        if (maxCapacity < 0) throw new ArgumentOutOfRangeException(nameof(maxCapacity));
        if (maxCapacity > 0 && maxCapacity < initialCapacity)
            throw new ArgumentOutOfRangeException(nameof(maxCapacity), "Maximum capacity must be at least the initial capacity.");

        keys = new T[numLayers][];
        values = new T[numLayers][];

        if (maxCapacity > 0)
        {
            this.maxCapacity = maxCapacity;
            capacity = maxCapacity;
            initialCapacity = maxCapacity;
        }
        else
        {
            this.maxCapacity = 0;
            capacity = initialCapacity;
        }

        for (int i = 0; i < numLayers; i++)
        {
            keys[i] = new T[capacity * kvWidth];
            values[i] = new T[capacity * kvWidth];
        }
        KvWidth = kvWidth;
    }

    /// <summary>Gets the per-KV-head width of each cached row.</summary>
    public int KvWidth { get; }

    /// <summary>Gets the current capacity in cached positions.</summary>
    public int Capacity => capacity;

    /// <summary>Gets the configured maximum capacity, or 0 when growth is dynamic.</summary>
    public int MaxCapacity => maxCapacity;

    /// <summary>Returns the buffers to their initial size and clears the position counter.</summary>
    public void Reset()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        capacity = keys[0].Length / KvWidth;
        for (int i = 0; i < keys.Length; i++)
        {
            Array.Clear(keys[i]);
            Array.Clear(values[i]);
        }
    }

    internal void Ensure(int neededLength)
    {
        if (neededLength <= capacity) return;
        if (maxCapacity > 0)
            throw new ArgumentOutOfRangeException(nameof(neededLength),
                $"Requested length {neededLength} exceeds the cache maximum capacity of {maxCapacity}.");

        int newCap = Math.Max(capacity * 2, neededLength);
        for (int i = 0; i < keys.Length; i++)
        {
            var newK = new T[newCap * KvWidth];
            var newV = new T[newCap * KvWidth];
            Array.Copy(keys[i], newK, capacity * KvWidth);
            Array.Copy(values[i], newV, capacity * KvWidth);
            keys[i] = newK;
            values[i] = newV;
        }
        capacity = newCap;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (disposed) return;
        Array.Clear(keys);   // drop references so the pooled buffers can be collected
        Array.Clear(values);
        disposed = true;
    }
}

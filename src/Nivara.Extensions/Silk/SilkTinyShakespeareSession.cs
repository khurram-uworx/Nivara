using System.Numerics;

namespace Nivara.Silk;

/// <summary>
/// Session-owning public entrypoint for TinyShakespeare Silk/OpenCL inference.
/// Creates and owns a <see cref="SilkRuntime"/> for the lifetime of the session.
/// This surface is intentionally minimal and F32-only: the TinyShakespeare runner does not
/// implement quantization, flash-decode, queue/decode profiling, LoRA adapter loading, or
/// argmax convenience APIs. See docs/SILK-PARITY.md for intentional exceptions.
/// </summary>
public sealed class SilkTinyShakespeareSession : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkTinyShakespeareGpuRunner runner;

    bool disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkTinyShakespeareSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    public SilkTinyShakespeareSession(TinyShakespeareConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        runtime = new SilkRuntime();
        try { runner = new SilkTinyShakespeareGpuRunner(runtime, config, tensors); }
        catch { runtime.Dispose(); throw; }
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkTinyShakespeareSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    public SilkTinyShakespeareSession(TinyShakespeareConfig config, Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
    {
        runtime = new SilkRuntime();
        try
        {
            var floatTensors = new Dictionary<string, (float[] Data, int[] Shape)>(tensors.Count, StringComparer.Ordinal);
            foreach (var (key, value) in tensors)
            {
                var data = new float[value.Data.Length];
                for (int i = 0; i < data.Length; i++) data[i] = (float)value.Data[i];
                floatTensors[key] = (data, value.Shape);
            }

            runner = new SilkTinyShakespeareGpuRunner(runtime, config, floatTensors);
        }
        catch { runtime.Dispose(); throw; }
    }

    /// <summary>
    /// Opens a TinyShakespeare Silk session that owns its runtime.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <returns>The result.</returns>
    public static SilkTinyShakespeareSession Open(TinyShakespeareConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => new(config, tensors);

    /// <summary>
    /// Opens a TinyShakespeare Silk session that owns its runtime.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <returns>The result.</returns>
    public static SilkTinyShakespeareSession Open(TinyShakespeareConfig config, Dictionary<string, (BFloat16[] Data, int[] Shape)> tensors)
        => new(config, tensors);

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>
    /// Executes forward prefill.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] ForwardPrefill(int[] tokenIds) => runner.ForwardPrefill(tokenIds);

    /// <summary>
    /// Executes forward cached.
    /// </summary>
    /// <param name="tokenId">The token id.</param>
    /// <param name="position">The position.</param>
    /// <returns>The result.</returns>
    public float[] ForwardCached(int tokenId, int position) => runner.ForwardCached(tokenId, position);

    /// <summary>
    /// Executes reset cache.
    /// </summary>
    public void ResetCache() => runner.ResetCache();

    /// <summary>Gets cached length.</summary>
    public int CachedLength => runner.CachedLength;

    /// <summary>
    /// Releases resources used by this instance.
    /// </summary>
    public void Dispose()
    {
        if (disposed) return;
        disposed = true;
        runner.Dispose();
        runtime.Dispose();
    }
}

namespace Nivara.Silk;

/// <summary>
/// Represents silk tiny shakespeare session.
/// </summary>
public sealed class SilkTinyShakespeareSession : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkTinyShakespeareGpuRunner runner;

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
    /// Executes open.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <returns>The result.</returns>
    public static SilkTinyShakespeareSession Open(TinyShakespeareConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors)
        => new SilkTinyShakespeareSession(config, tensors);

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
    public void Dispose() { runner.Dispose(); runtime.Dispose(); }
}

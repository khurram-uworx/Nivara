namespace Nivara.Silk;

/// <summary>
/// Inference session for a NivaraGpt model on Silk/OpenCL (F32).
/// Native to NivaraGptModel architecture (learned pos emb, RMSNorm/LayerNorm-no-affine, tied/untied head).
/// </summary>
public sealed class SilkNivaraGptSession : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkNivaraGptGpuRunner runner;

    SilkNivaraGptSession(SilkRuntime runtime, SilkNivaraGptGpuRunner runner)
    {
        this.runtime = runtime;
        this.runner = runner;
    }

    /// <summary>Opens a Silk/OpenCL session for a NivaraGpt model.</summary>
    public static SilkNivaraGptSession Open(
        NivaraGptConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);

        var runtime = new SilkRuntime();
        try
        {
            var runner = new SilkNivaraGptGpuRunner(runtime, config, weights);
            return new SilkNivaraGptSession(runtime, runner);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    /// <summary>Gets the selected device name.</summary>
    public string DeviceName => runner.DeviceName;
    /// <summary>Gets the selected device description.</summary>
    public string DeviceDescription => runner.DeviceDescription;

    /// <summary>Runs prefill for the full prompt and returns logits for the last token.</summary>
    public float[] ForwardPrefill(ReadOnlySpan<int> tokenIds) => runner.ForwardPrefill(tokenIds.ToArray());
    /// <summary>Runs one cached decode step and returns logits.</summary>
    public float[] ForwardCached(int tokenId, int position) => runner.ForwardCached(tokenId, position);
    /// <summary>Resets the KV cache.</summary>
    public void ResetCache() => runner.ResetCache();
    /// <summary>Gets the cached token length.</summary>
    public int CachedLength => runner.CachedLength;

    /// <inheritdoc />
    public void Dispose()
    {
        runner.Dispose();
        runtime.Dispose();
    }
}

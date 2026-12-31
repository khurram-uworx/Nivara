namespace Nivara.Silk;

/// <summary>
/// Represents silk qwen session.
/// </summary>
public sealed class SilkQwenSession : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkQwenGpuRunner runner;

    bool disposed;

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="quantization">The quantization.</param>
    public SilkQwenSession(QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, bool enableQueueProfiling = false, SilkWeightQuantization quantization = SilkWeightQuantization.None)
        : this(config, tensors, enableQueueProfiling, quantization, SilkFlashDecodeMode.Off, 256)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenSession"/> class from a GGUF file with native quantized weight storage.
    /// </summary>
    /// <remarks>Stores supported GGUF tensor types on device via the raw GGUF path (native quantized buffers for Q4_K/Q5_0/Q6_K/Q8_0 projections and dequantized F32 where required). Unsupported tensor types fail loudly during decode/load.</remarks>
    public SilkQwenSession(QwenSilkConfig config, string ggufPath, SilkWeightQuantization quantization, bool enableQueueProfiling = false, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (quantization != SilkWeightQuantization.GgufRawQuantized)
            throw new NotSupportedException($"GGUF raw path requires {nameof(SilkWeightQuantization.GgufRawQuantized)} quantization mode. Got '{quantization}'.");

        this.runtime = new SilkRuntime(enableQueueProfiling: enableQueueProfiling);
        this.runner = SilkQwenGpuRunner.FromGguf(runtime, config, ggufPath, flashDecodeMode, flashDecodeKvChunkSize);
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="quantization">The quantization.</param>
    /// <param name="flashDecodeMode">Flash-decode mode.</param>
    /// <param name="flashDecodeKvChunkSize">Flash-decode kv chunk size.</param>
    public SilkQwenSession(QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, bool enableQueueProfiling, SilkWeightQuantization quantization, SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize = 256)
    {
        runtime = new SilkRuntime(enableQueueProfiling: enableQueueProfiling);
        try { runner = new SilkQwenGpuRunner(runtime, config, tensors, quantization, flashDecodeMode, flashDecodeKvChunkSize); }
        catch { runtime.Dispose(); throw; }
    }


    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="quantization">The quantization.</param>
    public SilkQwenSession(QwenSilkConfig config, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, bool enableQueueProfiling = false, SilkWeightQuantization quantization = SilkWeightQuantization.None)
        : this(config, tensors, enableQueueProfiling, quantization, SilkFlashDecodeMode.Off, 256)
    {
    }

    /// <summary>
    /// Initializes a new instance of the <see cref="SilkQwenSession"/> class.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="quantization">The quantization.</param>
    /// <param name="flashDecodeMode">Flash-decode mode.</param>
    /// <param name="flashDecodeKvChunkSize">Flash-decode kv chunk size.</param>
    public SilkQwenSession(QwenSilkConfig config, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, bool enableQueueProfiling, SilkWeightQuantization quantization, SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize = 256)
    {
        runtime = new SilkRuntime(enableQueueProfiling: enableQueueProfiling);
        try
        {
            var floatTensors = new Dictionary<string, (float[] Data, int[] Shape)>(tensors.Count, StringComparer.Ordinal);
            foreach (var (key, value) in tensors)
            {
                var data = new float[value.Data.Length];
                for (int i = 0; i < data.Length; i++) data[i] = (float)value.Data[i];
                floatTensors[key] = (data, value.Shape);
            }
            runner = new SilkQwenGpuRunner(runtime, config, floatTensors, quantization, flashDecodeMode, flashDecodeKvChunkSize);
        }
        catch { runtime.Dispose(); throw; }
    }


    /// <summary>
    /// Executes open.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <returns>The result.</returns>
    public static SilkQwenSession Open(QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, bool enableQueueProfiling = false)
        => new SilkQwenSession(config, tensors, enableQueueProfiling, SilkWeightQuantization.None, SilkFlashDecodeMode.Off, 256);

    /// <summary>
    /// Executes open.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="flashDecodeMode">Flash-decode mode (#1497).</param>
    /// <param name="flashDecodeKvChunkSize">Flash-decode kv chunk size (#1497).</param>
    /// <returns>The result.</returns>
    public static SilkQwenSession Open(QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, bool enableQueueProfiling, SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize = 256)
        => new SilkQwenSession(config, tensors, enableQueueProfiling, SilkWeightQuantization.None, flashDecodeMode, flashDecodeKvChunkSize);

    /// <summary>
    /// Executes open.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <returns>The result.</returns>
    public static SilkQwenSession Open(QwenSilkConfig config, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, bool enableQueueProfiling = false)
        => new SilkQwenSession(config, tensors, enableQueueProfiling, SilkWeightQuantization.None, SilkFlashDecodeMode.Off, 256);

    /// <summary>
    /// Executes open.
    /// </summary>
    /// <param name="config">The config.</param>
    /// <param name="tensors">The tensors.</param>
    /// <param name="enableQueueProfiling">The enable queue profiling.</param>
    /// <param name="flashDecodeMode">Flash-decode mode (#1497).</param>
    /// <param name="flashDecodeKvChunkSize">Flash-decode kv chunk size (#1497).</param>
    /// <returns>The result.</returns>
    public static SilkQwenSession Open(QwenSilkConfig config, Dictionary<string, (System.Numerics.BFloat16[] Data, int[] Shape)> tensors, bool enableQueueProfiling, SilkFlashDecodeMode flashDecodeMode, int flashDecodeKvChunkSize = 256)
        => new SilkQwenSession(config, tensors, enableQueueProfiling, SilkWeightQuantization.None, flashDecodeMode, flashDecodeKvChunkSize);

    /// <summary>
    /// Opens a Qwen Silk session backed by a GGUF model using the raw GGUF weight path.
    /// </summary>
    /// <remarks>
    /// Stores supported decoder-recognized GGUF tensor types via the Silk raw GGUF path. Native quantized projection tensors are kept on device
    /// for decode GEMV and prefill GEMM kernels when the type is natively supported (Q4_K/Q5_0/Q6_K/Q8_0 as present); other supported GGUF types
    /// are dequantized to F32 for execution. Unsupported tensor types fail loudly.
    /// </remarks>
    public static SilkQwenSession OpenGguf(QwenSilkConfig config, string ggufPath, bool enableQueueProfiling = false, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
        => new(config, ggufPath, SilkWeightQuantization.GgufRawQuantized, enableQueueProfiling, flashDecodeMode, flashDecodeKvChunkSize);

    /// <summary>
    /// Opens a Qwen Silk session backed by native GGUF Q4_K_M weights.
    /// </summary>
    /// <remarks>
    /// Compatibility wrapper for <see cref="OpenGguf"/>. The GGUF raw path supports decoder-supported tensor types, not only Q4_K.
    /// </remarks>
    public static SilkQwenSession OpenGgufQ4K(QwenSilkConfig config, string ggufPath, bool enableQueueProfiling = false, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
        => OpenGguf(config, ggufPath, enableQueueProfiling, flashDecodeMode, flashDecodeKvChunkSize);

    /// <summary>Gets device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <inheritdoc cref="SilkRuntime.DeviceDescription"/>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>Gets whether GGUF quantized weights are active (native quantized GEMM/GEMV kernels for supported types, with dequantized F32 copies retained as bounded fallback for unsupported types).</summary>
    public bool UsesF32PrefillFallback => runner.UsesF32PrefillFallback;

    /// <summary>Enables per-phase cached-decode profiling on the underlying runner.</summary>
    public bool ProfilingEnabled
    {
        get => runner.ProfilingEnabled;
        set => runner.ProfilingEnabled = value;
    }

    /// <summary>Whether the underlying <see cref="SilkRuntime"/> command queue was created with
    /// <c>CL_QUEUE_PROFILING_ENABLE</c> (diagnostic mode, opt-in at construction).</summary>
    public bool QueueProfilingEnabled => runtime.QueueProfilingEnabled;

    /// <summary>Whether the session's runtime has subgroup kernels available. Exposed so tests can
    /// verify the GGUF constructor forwards <c>enableQueueProfiling</c> by name and does not clobber
    /// <c>enableSubgroups</c> with a positional argument.</summary>
    internal bool SupportsSubgroups => runtime.SupportsSubgroups;

    /// <summary>Clears accumulated cached-decode profiling counters.</summary>
    public void ResetDecodeProfile() => runner.ResetDecodeProfile();

    /// <summary>Returns the accumulated cached-decode profiling snapshot.</summary>
    public SilkDecodeProfile GetDecodeProfile() => runner.GetDecodeProfile();

    internal string GetQkvDispatchSummary() => runner.GetQkvDispatchSummary();

    internal string GetMlpDispatchSummary() => runner.GetMlpDispatchSummary();

    /// <summary>
    /// Runs the forward pass.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] Forward(int[] tokenIds) => runner.Forward(tokenIds);
    /// <summary>
    /// Executes forward last logits.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] ForwardLastLogits(int[] tokenIds) => runner.ForwardLastLogits(tokenIds);
    /// <summary>
    /// Executes forward last argmax.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public int ForwardLastArgmax(int[] tokenIds) => runner.ForwardLastArgmax(tokenIds);
    /// <summary>
    /// Executes forward argmax.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public int ForwardArgmax(int[] tokenIds) => runner.ForwardArgmax(tokenIds);
    /// <summary>
    /// Executes forward prefill.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public float[] ForwardPrefill(int[] tokenIds) => runner.ForwardPrefill(tokenIds);
    /// <summary>
    /// Executes forward prefill argmax.
    /// </summary>
    /// <param name="tokenIds">The token ids.</param>
    /// <returns>The result.</returns>
    public int ForwardPrefillArgmax(int[] tokenIds) => runner.ForwardPrefillArgmax(tokenIds);
    /// <summary>
    /// Executes forward cached.
    /// </summary>
    /// <param name="tokenId">The token id.</param>
    /// <param name="position">The position.</param>
    /// <returns>The result.</returns>
    public float[] ForwardCached(int tokenId, int position) => runner.ForwardCached(tokenId, position);
    /// <summary>
    /// Executes forward cached argmax.
    /// </summary>
    /// <param name="tokenId">The token id.</param>
    /// <param name="position">The position.</param>
    /// <returns>The result.</returns>
    public int ForwardCachedArgmax(int tokenId, int position) => runner.ForwardCachedArgmax(tokenId, position);
    /// <summary>
    /// Executes reset cache.
    /// </summary>
    public void ResetCache() => runner.ResetCache();
    /// <summary>
    /// Loads adapter bundle.
    /// </summary>
    /// <param name="adapterPath">The adapter path.</param>
    public void LoadAdapterBundle(string adapterPath) => runner.LoadAdapterBundle(adapterPath);

    /// <summary>
    /// Merges the currently loaded LoRA adapter into the base weights in place and releases LoRA buffers.
    /// </summary>
    public void MergeLoadedAdapter() => runner.MergeLoadedAdapter();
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

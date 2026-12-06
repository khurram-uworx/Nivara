using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// Owns the Silk.NET OpenCL runtime and the EmbeddingGemma-2 text encoder (text-only, 270M backbone).
/// Primary output is a pooled embedding vector (no full hidden-state download by default).
/// </summary>
public sealed class SilkEmbeddingGemma2Session : IDisposable
{
    readonly SilkRuntime runtime;
    readonly SilkEmbeddingGemma2TextRunner runner;
    readonly EmbeddingGemma2TextConfig config;

    /// <summary>Gets the loaded text config.</summary>
    public EmbeddingGemma2TextConfig Config => config;

    /// <summary>Gets the device name.</summary>
    public string DeviceName => runtime.DeviceName;

    /// <summary>Gets the device description.</summary>
    public string DeviceDescription => runtime.DeviceDescription;

    /// <summary>Gets the embedding dimension.</summary>
    public int EmbeddingDimension => config.EmbeddingDim;

    SilkEmbeddingGemma2Session(SilkRuntime runtime, SilkEmbeddingGemma2TextRunner runner, EmbeddingGemma2TextConfig config)
    {
        this.runtime = runtime;
        this.runner = runner;
        this.config = config;
    }

    /// <summary>Opens a text-only session from a model directory containing config.json and model.safetensors.</summary>
    public static SilkEmbeddingGemma2Session Open(string modelDir, int maxSeqLen = 512)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);

        var configPath = Path.Combine(modelDir, "config.json");
        var modelPath = Path.Combine(modelDir, "model.safetensors");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"EmbeddingGemma-2 config.json not found: {configPath}", configPath);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"EmbeddingGemma-2 model.safetensors not found: {modelPath}", modelPath);

        var config = EmbeddingGemma2TextConfig.FromJson(File.ReadAllText(configPath));
        var tensors = SafeTensorsLoader.Read(modelPath);

        var runtime = new SilkRuntime();
        try
        {
            var runner = new SilkEmbeddingGemma2TextRunner(runtime, config, tensors, maxSeqLen);
            return new SilkEmbeddingGemma2Session(runtime, runner, config);
        }
        catch
        {
            runtime.Dispose();
            throw;
        }
    }

    /// <summary>Embeds one tokenized input and returns a pooled vector (embeddingDim floats).</summary>
    public float[] Embed(int[] inputIds, float[] attentionMask, int seqLen)
        => runner.ForwardPooled(inputIds, attentionMask, 1, seqLen);

    /// <summary>Embeds a batch and returns pooled vectors (batch * embeddingDim floats).</summary>
    public float[] EmbedBatch(int[] inputIds, float[] attentionMask, int batch, int seqLen)
        => runner.ForwardPooled(inputIds, attentionMask, batch, seqLen);

    /// <summary>Disposes the runner and runtime.</summary>
    public void Dispose()
    {
        runner.Dispose();
        runtime.Dispose();
    }
}

using Nivara.AI;

namespace Nivara.Silk;

/// <summary>
/// EmbeddingGemma-2 text encoder session (text-only, 270M backbone) for the Silk/Nivara sample API.
/// Primary output is a pooled embedding vector (no full hidden-state download by default).
/// Forward math runs on Silk/OpenCL kernels (GEMM, RMSNorm, RoPE, attention, GELU-tanh, pooling glue)
/// with CPU reference parity validated by tests. Embedding lookup + embed scale and final L2 normalization
/// remain intentionally CPU-side; RoPE cos/sin tables are CPU-built once at init and cached on device.
/// </summary>
public sealed class SilkEmbeddingGemma2Session : IDisposable
{
    readonly SilkRuntime? runtime;
    readonly SilkEmbeddingGemma2TextRunner runner;
    readonly EmbeddingGemma2TextConfig config;
    readonly EmbeddingGemma2EmbeddingProfile profile;

    /// <summary>Gets the loaded text config.</summary>
    public EmbeddingGemma2TextConfig Config => config;

    /// <summary>Gets the pinned embedding profile.</summary>
    public EmbeddingGemma2EmbeddingProfile Profile => profile;

    /// <summary>Gets the device name.</summary>
    public string DeviceName => runtime?.DeviceName ?? "CPU (correctness-first reference path)";

    /// <summary>Gets the device description.</summary>
    public string DeviceDescription => runtime?.DeviceDescription ?? "CPU reference path (no OpenCL runtime)";

    /// <summary>Gets the embedding dimension.</summary>
    public int EmbeddingDimension => config.EmbeddingDim;

    SilkEmbeddingGemma2Session(SilkRuntime? runtime, SilkEmbeddingGemma2TextRunner runner, EmbeddingGemma2TextConfig config, EmbeddingGemma2EmbeddingProfile profile)
    {
        this.runtime = runtime;
        this.runner = runner;
        this.config = config;
        this.profile = profile;
    }

    /// <summary>Opens a text-only session from a model directory containing config.json and model.safetensors.</summary>
    public static SilkEmbeddingGemma2Session Open(string modelDir, int maxSeqLen = 512, string revision = "unknown")
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        ArgumentException.ThrowIfNullOrWhiteSpace(revision);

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
            var profile = EmbeddingGemma2EmbeddingProfile.SearchDocument(revision: revision, maxSequenceLength: maxSeqLen, backend: $"Silk/OpenCL ({runtime.DeviceName})");
            return new SilkEmbeddingGemma2Session(runtime, runner, config, profile);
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
        runtime?.Dispose();
    }
}

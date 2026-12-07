namespace Nivara.AI;

/// <summary>
/// CPU session for EmbeddingGemma-2 text embeddings (text-only 270M backbone).
/// Returns pooled 768-dim vectors (mean pool over non-pad tokens, L2 normalized).
/// </summary>
public sealed class EmbeddingGemma2CpuSession : IDisposable
{
    readonly EmbeddingGemma2CpuTextEncoder encoder;
    readonly EmbeddingGemma2Tokenizer tokenizer;
    readonly EmbeddingGemma2EmbeddingProfile profile;

    EmbeddingGemma2CpuSession(EmbeddingGemma2CpuTextEncoder encoder, EmbeddingGemma2Tokenizer tokenizer, EmbeddingGemma2EmbeddingProfile profile)
    {
        this.encoder = encoder;
        this.tokenizer = tokenizer;
        this.profile = profile;
    }

    /// <summary>Gets the embedding dimension.</summary>
    public int EmbeddingDimension => encoder.EmbeddingDimension;

    /// <summary>Gets the pinned profile.</summary>
    public EmbeddingGemma2EmbeddingProfile Profile => profile;

    /// <summary>Loads a CPU session from a model directory containing config.json, model.safetensors, tokenizer.model.</summary>
    public static EmbeddingGemma2CpuSession Open(string modelDir, int maxSeqLen = 512, string revision = "unknown")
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
        var encoder = new EmbeddingGemma2CpuTextEncoder(config, tensors, maxSeqLen);
        var tokenizer = EmbeddingGemma2Tokenizer.LoadFromDirectory(modelDir);
        var profile = EmbeddingGemma2EmbeddingProfile.SearchDocument(revision: revision, maxSequenceLength: maxSeqLen, backend: "CPU");
        return new EmbeddingGemma2CpuSession(encoder, tokenizer, profile);
    }

    /// <summary>Embeds one text (applies the profile prompt) and returns a pooled 768-dim vector.</summary>
    public float[] Embed(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        var formatted = profile.FormatPrompt(text);
        var (ids, mask, len) = tokenizer.EncodePadded(formatted, encoder.MaxSeqLen);
        return encoder.ForwardPooled(ids, mask, 1, len);
    }

    /// <summary>Embeds a batch of texts.</summary>
    public float[][] EmbedBatch(IReadOnlyList<string> texts)
    {
        ArgumentNullException.ThrowIfNull(texts);
        var result = new float[texts.Count][];
        for (int i = 0; i < texts.Count; i++)
            result[i] = Embed(texts[i]);
        return result;
    }

    /// <inheritdoc />
    public void Dispose() { }
}

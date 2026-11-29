using System.Text.Json;
using System.Text.Json.Serialization;

namespace Nivara.Silk;

/// <summary>
/// Canonical on-disk bundle for the multi-adapter LoRA SFT path shared by the CPU
/// reference trainer (<c>WorklogLoraSftTrainer</c>) and the Silk/iGPU trainer
/// (<see cref="SilkLlamaLoRATrainer"/>). Both producers serialize this exact shape so
/// adapters trained on either backend can be evaluated/reloaded by the other.
/// </summary>
/// <remarks>
/// Distinct from <c>Nivara.AutoDiff.Serialization.LoraAdapterSerializer</c>
/// (<c>nivara-lora-adapter-v1</c>), which serializes a single adapter against one
/// frozen base. This bundle carries one entry per (layer, target) projection.
/// </remarks>
public sealed class LoraSftAdapterBundle
{
    /// <summary>The format id constant.</summary>
    public const string FormatId = "nivara-lora-sft-adapters-v1";

    /// <summary>Gets or sets format.</summary>
    [JsonPropertyName("format")]
    public string Format { get; set; } = FormatId;

    /// <summary>Gets or sets base model id.</summary>
    [JsonPropertyName("baseModelId")]
    public string BaseModelId { get; set; } = "";

    /// <summary>Gets or sets template.</summary>
    [JsonPropertyName("template")]
    public string Template { get; set; } = "";

    /// <summary>Gets or sets rank.</summary>
    [JsonPropertyName("rank")]
    public int Rank { get; set; }

    /// <summary>Gets or sets alpha.</summary>
    [JsonPropertyName("alpha")]
    public float Alpha { get; set; }

    /// <summary>Gets or sets targets.</summary>
    [JsonPropertyName("targets")]
    public string Targets { get; set; } = "";

    /// <summary>Gets or sets trainable params.</summary>
    [JsonPropertyName("trainableParams")]
    public int TrainableParams { get; set; }

    /// <summary>Gets or sets adapters.</summary>
    [JsonPropertyName("adapters")]
    public LoraSftAdapterEntry[] Adapters { get; set; } = [];

    /// <summary>Gets serializer options.</summary>
    public static JsonSerializerOptions SerializerOptions { get; } = new()
    {
        WriteIndented = true,
    };

    /// <summary>
    /// Saves the data.
    /// </summary>
    /// <param name="path">The path.</param>
    /// <param name="bundle">The bundle.</param>
    public static void Save(string path, LoraSftAdapterBundle bundle)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(bundle);
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(bundle, SerializerOptions));
    }

    /// <summary>
    /// Loads the data.
    /// </summary>
    /// <param name="path">The path.</param>
    /// <returns>The result.</returns>
    public static LoraSftAdapterBundle Load(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        if (!File.Exists(path))
            throw new FileNotFoundException($"LoRA adapter bundle not found: {path}", path);

        var bundle = JsonSerializer.Deserialize<LoraSftAdapterBundle>(File.ReadAllText(path), SerializerOptions)
            ?? throw new InvalidOperationException("Failed to deserialize LoRA adapter bundle.");

        if (bundle.Format != FormatId)
            throw new InvalidOperationException(
                $"Unsupported LoRA adapter bundle format '{bundle.Format}'. Expected '{FormatId}'.");

        if (bundle.Rank <= 0)
            throw new InvalidOperationException($"Invalid adapter bundle rank {bundle.Rank}.");
        if (bundle.Adapters is null)
            throw new InvalidOperationException("Adapter bundle is missing the 'adapters' array.");

        return bundle;
    }

    /// <summary>
    /// Executes sha256.
    /// </summary>
    /// <param name="path">The path.</param>
    /// <returns>The result.</returns>
    public static byte[] Sha256(string path)
    {
        using var sha = System.Security.Cryptography.SHA256.Create();
        using var stream = File.OpenRead(path);
        return sha.ComputeHash(stream);
    }
}

/// <summary>
/// Represents lora sft adapter entry.
/// </summary>
public sealed class LoraSftAdapterEntry
{
    /// <summary>Gets or sets index.</summary>
    [JsonPropertyName("index")]
    public int Index { get; set; }

    /// <summary>Gets or sets layer.</summary>
    [JsonPropertyName("layer")]
    public int Layer { get; set; } = -1;

    /// <summary>Gets or sets target.</summary>
    [JsonPropertyName("target")]
    public string Target { get; set; } = "";

    /// <summary>Gets or sets a shape.</summary>
    [JsonPropertyName("aShape")]
    public int[] AShape { get; set; } = [];

    /// <summary>Gets or sets b shape.</summary>
    [JsonPropertyName("bShape")]
    public int[] BShape { get; set; } = [];

    /// <summary>Gets or sets a.</summary>
    [JsonPropertyName("a")]
    public string A { get; set; } = "";

    /// <summary>Gets or sets b.</summary>
    [JsonPropertyName("b")]
    public string B { get; set; } = "";
}

using System.Globalization;
using System.Text.Json;

namespace Nivara.AI;

/// <summary>
/// Configuration for the EmbeddingGemma-2 text encoder (Gemma4-family, text-only backbone).
/// Parsed from the <c>text_config</c> section of a Hugging Face <c>config.json</c>.
/// </summary>
public sealed record EmbeddingGemma2TextConfig
{
    /// <summary>Hidden width of the transformer blocks.</summary>
    public int HiddenSize { get; init; } = 512;

    /// <summary>Intermediate width of the gated MLP.</summary>
    public int IntermediateSize { get; init; } = 2048;

    /// <summary>Number of transformer layers.</summary>
    public int NumHiddenLayers { get; init; } = 24;

    /// <summary>Number of query attention heads.</summary>
    public int NumAttentionHeads { get; init; } = 4;

    /// <summary>Number of key/value heads for sliding-attention layers.</summary>
    public int NumKeyValueHeads { get; init; } = 2;

    /// <summary>Head dimension for sliding-attention layers.</summary>
    public int HeadDim { get; init; } = 256;

    /// <summary>Vocabulary size.</summary>
    public int VocabSize { get; init; } = 262144;

    /// <summary>Maximum position embeddings declared by the model.</summary>
    public int MaxPositionEmbeddings { get; init; } = 262144;

    /// <summary>RMSNorm epsilon.</summary>
    public float RmsNormEps { get; init; } = 1e-6f;

    /// <summary>RoPE theta for sliding-attention layers.</summary>
    public float SlidingRopeTheta { get; init; } = 10000f;

    /// <summary>RoPE theta for full-attention layers.</summary>
    public float FullRopeTheta { get; init; } = 1000000f;

    /// <summary>Sliding attention window size.</summary>
    public int SlidingWindow { get; init; } = 512;

    /// <summary>Output embedding dimension (projection target).</summary>
    public int EmbeddingDim { get; init; } = 768;

    /// <summary>Per-layer embedding input width used by PLE blocks.</summary>
    public int HiddenSizePerLayerInput { get; init; } = 512;

    /// <summary>BOS token id.</summary>
    public int BosTokenId { get; init; } = 2;

    /// <summary>EOS token id.</summary>
    public int EosTokenId { get; init; } = 1;

    /// <summary>PAD token id.</summary>
    public int PadTokenId { get; init; } = 0;

    /// <summary>Per-layer attention type (<c>sliding_attention</c> or <c>full_attention</c>).</summary>
    public string[] LayerTypes { get; init; } = BuildDefaultLayerTypes();

    /// <summary>Per-layer overrides for full-attention layers (keyed by layer index as string).</summary>
    public Dictionary<int, LayerOverride> PerLayerConfig { get; init; } = new()
    {
        [5] = new LayerOverride(512, 1),
        [11] = new LayerOverride(512, 1),
        [17] = new LayerOverride(512, 1),
        [23] = new LayerOverride(512, 1),
    };

    /// <summary>Gets the query projection width for a layer.</summary>
    public int QueryDim(int layerIndex) => NumAttentionHeads * HeadDimForLayer(layerIndex);

    /// <summary>Gets the key/value projection width for a layer.</summary>
    public int KvDim(int layerIndex) => KvHeadsForLayer(layerIndex) * HeadDimForLayer(layerIndex);

    /// <summary>Gets the head dimension for a layer.</summary>
    public int HeadDimForLayer(int layerIndex)
        => PerLayerConfig.TryGetValue(layerIndex, out var o) ? o.HeadDim : HeadDim;

    /// <summary>Gets the KV head count for a layer.</summary>
    public int KvHeadsForLayer(int layerIndex)
        => PerLayerConfig.TryGetValue(layerIndex, out var o) ? o.NumKeyValueHeads : NumKeyValueHeads;

    /// <summary>Gets whether the layer uses full attention.</summary>
    public bool IsFullAttention(int layerIndex)
        => layerIndex >= 0 && layerIndex < LayerTypes.Length
            && string.Equals(LayerTypes[layerIndex], "full_attention", StringComparison.OrdinalIgnoreCase);

    /// <summary>Gets the RoPE theta for a layer.</summary>
    public float RopeTheta(int layerIndex) => IsFullAttention(layerIndex) ? FullRopeTheta : SlidingRopeTheta;

    /// <summary>Loads config from a Hugging Face EmbeddingGemma-2 <c>config.json</c>.</summary>
    public static EmbeddingGemma2TextConfig FromJson(string json)
    {
        using var doc = JsonDocument.Parse(json);
        var root = doc.RootElement;
        var text = root.TryGetProperty("text_config", out var tc) ? tc : root;

        var layerTypes = ReadStringArray(text, "layer_types") ?? BuildDefaultLayerTypes();
        var perLayer = ReadPerLayerConfig(text);

        return new EmbeddingGemma2TextConfig
        {
            HiddenSize = ReadInt(text, "hidden_size", 512),
            IntermediateSize = ReadInt(text, "intermediate_size", 2048),
            NumHiddenLayers = ReadInt(text, "num_hidden_layers", 24),
            NumAttentionHeads = ReadInt(text, "num_attention_heads", 4),
            NumKeyValueHeads = ReadInt(text, "num_key_value_heads", 2),
            HeadDim = ReadInt(text, "head_dim", 256),
            VocabSize = ReadInt(text, "vocab_size", 262144),
            MaxPositionEmbeddings = ReadInt(text, "max_position_embeddings", 262144),
            RmsNormEps = ReadFloat(text, "rms_norm_eps", 1e-6f),
            SlidingRopeTheta = ReadRopeTheta(text, "sliding_attention", 10000f),
            FullRopeTheta = ReadRopeTheta(text, "full_attention", 1000000f),
            SlidingWindow = ReadInt(text, "sliding_window", 512),
            EmbeddingDim = ReadInt(text, "embedding_dim", 768),
            HiddenSizePerLayerInput = ReadInt(text, "hidden_size_per_layer_input", 128),
            BosTokenId = ReadInt(text, "bos_token_id", 2),
            EosTokenId = ReadInt(text, "eos_token_id", 1),
            PadTokenId = ReadInt(text, "pad_token_id", 0),
            LayerTypes = layerTypes,
            PerLayerConfig = perLayer.Count > 0 ? perLayer : new Dictionary<int, LayerOverride>
            {
                [5] = new LayerOverride(512, 1),
                [11] = new LayerOverride(512, 1),
                [17] = new LayerOverride(512, 1),
                [23] = new LayerOverride(512, 1),
            },
        };
    }

    static Dictionary<int, LayerOverride> ReadPerLayerConfig(JsonElement text)
    {
        var result = new Dictionary<int, LayerOverride>();
        if (!text.TryGetProperty("per_layer_config", out var plc) || plc.ValueKind != JsonValueKind.Object)
            return result;

        foreach (var prop in plc.EnumerateObject())
        {
            if (!int.TryParse(prop.Name, NumberStyles.Integer, CultureInfo.InvariantCulture, out var layerIndex))
                continue;

            var headDim = ReadInt(prop.Value, "head_dim", 256);
            var kvHeads = ReadInt(prop.Value, "num_key_value_heads", 1);
            result[layerIndex] = new LayerOverride(headDim, kvHeads);
        }

        return result;
    }

    static float ReadRopeTheta(JsonElement text, string key, float fallback)
    {
        if (text.TryGetProperty("rope_parameters", out var rp) &&
            rp.ValueKind == JsonValueKind.Object &&
            rp.TryGetProperty(key, out var section) &&
            section.ValueKind == JsonValueKind.Object)
        {
            return ReadFloat(section, "rope_theta", fallback);
        }

        return fallback;
    }

    static string[]? ReadStringArray(JsonElement element, string name)
    {
        if (!element.TryGetProperty(name, out var value) || value.ValueKind != JsonValueKind.Array)
            return null;

        var list = new List<string>();
        foreach (var item in value.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.String)
                list.Add(item.GetString() ?? string.Empty);
        }

        return list.Count == 0 ? null : list.ToArray();
    }

    static int ReadInt(JsonElement element, string name, int fallback)
    {
        if (element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out var i))
            return i;
        return fallback;
    }

    static float ReadFloat(JsonElement element, string name, float fallback)
    {
        if (element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetSingle(out var f))
            return f;
        return fallback;
    }

    static string[] BuildDefaultLayerTypes()
    {
        var types = new string[24];
        for (int i = 0; i < types.Length; i++)
            types[i] = (i + 1) % 6 == 0 ? "full_attention" : "sliding_attention";
        return types;
    }

    /// <summary>Per-layer attention override (full-attention layers use larger head dim / fewer KV heads).</summary>
    public sealed record LayerOverride(int HeadDim, int NumKeyValueHeads);
}

namespace Nivara.AI;

/// <summary>
/// GGUF qwen2 model config mapped from GGUF metadata. Shape-compatible with Qwen/Llama loader expectations.
/// </summary>
internal sealed record GgufLlamaModelConfig(
    int HiddenSize,
    int NumHiddenLayers,
    int NumAttentionHeads,
    int NumKeyValueHeads,
    int IntermediateSize,
    int VocabSize,
    int MaxPositionEmbeddings,
    float RmsNormEps,
    float RopeTheta,
    bool TieWordEmbeddings,
    bool AttentionBias,
    int BosTokenId,
    int EosTokenId,
    int PadTokenId);

/// <summary>
/// Reads a GGUF base model (qwen2 architecture, as used by Qwen2.5 GGUF artifacts) into
/// HF-style tensor names/shapes and config expected by <c>LlamaLoader</c>.
/// </summary>
internal static class GgufQwenModelReader
{
    public static (GgufLlamaModelConfig Config, Dictionary<string, (float[] Data, int[] Shape)> Tensors) Load(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF model file not found: {ggufPath}", ggufPath);

        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, ggufPath);

        var tensors = ReadAndMapTensors(reader, container, ggufPath);
        var config = BuildConfig(container, tensors, ggufPath);
        return (config, tensors);
    }

    internal static (GgufLlamaModelConfig Config, Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)> Tensors) LoadRawMapped(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF model file not found: {ggufPath}", ggufPath);

        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, ggufPath);

        var result = new Dictionary<string, (GgufTensorInfo Info, byte[] RawBytes, int[] Shape)>(StringComparer.Ordinal);
        var shapeOnly = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
        foreach (var info in container.TensorInfos)
        {
            string mappedName = MapTensorName(info.Name, ggufPath);
            long byteCount = GgufTensorDecoder.GetTensorByteLength(info, ggufPath);
            var bytes = GgufReader.ReadTensorBytes(reader, info, container.DataStart, ggufPath, byteCount);
            var shape = GgufTensorDecoder.ToLogicalShape(info);
            result[mappedName] = (info, bytes, shape);
            shapeOnly[mappedName] = (Array.Empty<float>(), shape);
        }

        var config = BuildConfig(container, shapeOnly, ggufPath);
        return (config, result);
    }

    internal static Dictionary<string, (float[] Data, int[] Shape)> ReadAndMapTensors(
        BinaryReader reader,
        GgufContainer container,
        string source)
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
        foreach (var info in container.TensorInfos)
        {
            string mappedName = MapTensorName(info.Name, source);
            long byteCount = GgufTensorDecoder.GetTensorByteLength(info, source);
            var bytes = GgufReader.ReadTensorBytes(reader, info, container.DataStart, source, byteCount);
            var decoded = GgufTensorDecoder.Decode(info, bytes, source);
            result[mappedName] = decoded;
        }
        return result;
    }

    internal static string MapTensorName(string ggufName, string source)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufName);

        if (string.Equals(ggufName, "token_embd.weight", StringComparison.Ordinal))
            return "model.embed_tokens.weight";
        if (string.Equals(ggufName, "output_norm.weight", StringComparison.Ordinal))
            return "model.norm.weight";
        if (string.Equals(ggufName, "output.weight", StringComparison.Ordinal))
            return "lm_head.weight";

        const string blkPrefix = "blk.";
        if (ggufName.StartsWith(blkPrefix, StringComparison.Ordinal))
        {
            int secondDot = ggufName.IndexOf('.', blkPrefix.Length);
            if (secondDot > blkPrefix.Length && int.TryParse(ggufName.AsSpan(blkPrefix.Length, secondDot - blkPrefix.Length), out int layer))
            {
                string rest = ggufName[(secondDot + 1)..];
                return rest switch
                {
                    "attn_norm.weight" => $"model.layers.{layer}.input_layernorm.weight",
                    "ffn_norm.weight" => $"model.layers.{layer}.post_attention_layernorm.weight",
                    "attn_q.weight" => $"model.layers.{layer}.self_attn.q_proj.weight",
                    "attn_k.weight" => $"model.layers.{layer}.self_attn.k_proj.weight",
                    "attn_v.weight" => $"model.layers.{layer}.self_attn.v_proj.weight",
                    "attn_output.weight" => $"model.layers.{layer}.self_attn.o_proj.weight",
                    "attn_q.bias" => $"model.layers.{layer}.self_attn.q_proj.bias",
                    "attn_k.bias" => $"model.layers.{layer}.self_attn.k_proj.bias",
                    "attn_v.bias" => $"model.layers.{layer}.self_attn.v_proj.bias",
                    "ffn_gate.weight" => $"model.layers.{layer}.mlp.gate_proj.weight",
                    "ffn_up.weight" => $"model.layers.{layer}.mlp.up_proj.weight",
                    "ffn_down.weight" => $"model.layers.{layer}.mlp.down_proj.weight",
                    _ => throw new NotSupportedException($"Unsupported GGUF tensor name '{ggufName}' in '{source}'. No mapping is defined for block tensor '{rest}'.")
                };
            }
        }

        throw new NotSupportedException($"Unsupported GGUF tensor name '{ggufName}' in '{source}'. No mapping is defined.");
    }

    internal static GgufLlamaModelConfig BuildConfig(
        GgufContainer container,
        Dictionary<string, (float[] Data, int[] Shape)> mappedTensors,
        string source)
    {
        string arch = GetMetadataString(container.Metadata, "general.architecture", source);
        if (!string.Equals(arch, "qwen2", StringComparison.Ordinal)
            && !string.Equals(arch, "llama", StringComparison.Ordinal)
            && !string.Equals(arch, "mistral", StringComparison.Ordinal))
            throw new NotSupportedException($"Unsupported GGUF architecture '{arch}' in '{source}'. Supported architectures: qwen2, llama, mistral.");

        int hiddenSize = GetMetadataInt(container.Metadata, $"{arch}.embedding_length", source);
        int numLayers = GetMetadataInt(container.Metadata, $"{arch}.block_count", source);
        int numHeads = GetMetadataInt(container.Metadata, $"{arch}.attention.head_count", source);
        int numKvHeads = GetMetadataInt(container.Metadata, $"{arch}.attention.head_count_kv", source);
        int intermediateSize = GetMetadataInt(container.Metadata, $"{arch}.feed_forward_length", source);
        int contextLength = GetMetadataInt(container.Metadata, $"{arch}.context_length", source);
        float rmsNormEps = GetMetadataFloat(container.Metadata, $"{arch}.attention.layer_norm_rms_epsilon", source);
        float ropeTheta = GetMetadataFloat(container.Metadata, $"{arch}.rope.freq_base", source);

        int vocabSize = GetMetadataIntOrDefault(container.Metadata, $"{arch}.vocab_size", defaultValue: 0);
        if (vocabSize <= 0 && mappedTensors.TryGetValue("model.embed_tokens.weight", out var embed))
            vocabSize = embed.Shape[0];
        if (vocabSize <= 0)
            throw new InvalidOperationException($"Could not determine vocab size from GGUF metadata or token_embd.weight in '{source}'.");

        bool hasOutputWeight = mappedTensors.ContainsKey("lm_head.weight");
        bool tieWordEmbeddings = !hasOutputWeight;
        bool attentionBias = mappedTensors.ContainsKey("model.layers.0.self_attn.q_proj.bias");

        int bos = GetMetadataIntOrDefault(container.Metadata, "tokenizer.ggml.bos_token_id", 1);
        int eos = GetMetadataIntOrDefault(container.Metadata, "tokenizer.ggml.eos_token_id", 2);
        int pad = GetMetadataIntOrDefault(container.Metadata, "tokenizer.ggml.padding_token_id", eos);

        return new GgufLlamaModelConfig(
            HiddenSize: hiddenSize,
            NumHiddenLayers: numLayers,
            NumAttentionHeads: numHeads,
            NumKeyValueHeads: numKvHeads,
            IntermediateSize: intermediateSize,
            VocabSize: vocabSize,
            MaxPositionEmbeddings: contextLength,
            RmsNormEps: rmsNormEps,
            RopeTheta: ropeTheta,
            TieWordEmbeddings: tieWordEmbeddings,
            AttentionBias: attentionBias,
            BosTokenId: bos,
            EosTokenId: eos,
            PadTokenId: pad);
    }

    static string GetMetadataString(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            throw new InvalidOperationException($"GGUF metadata key '{key}' is required in '{source}'.");
        return value.ToString() ?? throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' is not a string.");
    }

    static int GetMetadataInt(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            throw new InvalidOperationException($"GGUF metadata key '{key}' is required in '{source}'.");
        return ConvertToInt(value, key, source);
    }

    static int GetMetadataIntOrDefault(Dictionary<string, object?> metadata, string key, int defaultValue)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            return defaultValue;
        return value switch
        {
            int i => i,
            uint u => checked((int)u),
            long l => checked((int)l),
            ulong ul => checked((int)ul),
            short s => s,
            ushort us => us,
            byte b => b,
            sbyte sb => sb,
            float f => checked((int)f),
            double d => checked((int)d),
            _ => defaultValue
        };
    }

    static float GetMetadataFloat(Dictionary<string, object?> metadata, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            throw new InvalidOperationException($"GGUF metadata key '{key}' is required in '{source}'.");
        return value switch
        {
            float f => f,
            double d => (float)d,
            int i => i,
            uint u => u,
            long l => l,
            ulong ul => ul,
            _ => throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has unsupported numeric type '{value.GetType().Name}'.")
        };
    }

    static int ConvertToInt(object value, string key, string source)
    {
        return value switch
        {
            int i => i,
            uint u => checked((int)u),
            long l => checked((int)l),
            ulong ul => checked((int)ul),
            short s => s,
            ushort us => us,
            byte b => b,
            sbyte sb => sb,
            _ => throw new InvalidOperationException($"GGUF metadata key '{key}' in '{source}' has unsupported integer type '{value.GetType().Name}'.")
        };
    }
}

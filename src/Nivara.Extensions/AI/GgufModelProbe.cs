using System.Text.Json;

namespace Nivara.AI;

internal enum LocalModelSourceKind
{
    Gguf,
    HfDirectory
}

internal sealed record LocalLlamaModelSpec(
    LocalModelSourceKind SourceKind,
    string SourcePath,
    string Architecture,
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
    int PadTokenId,
    string TokenizerHint,
    IReadOnlyList<string> TensorNames,
    IReadOnlyList<string> DetectedCapabilities);

/// <summary>
/// Capability-gated probe for local Llama-family model sources (GGUF file or HF safetensors directory).
/// Accepts only models whose required features map to the existing Nivara Llama-family runtime baseline
/// (Llama/Qwen2-style tensor layout, RMSNorm, RoPE, GQA, SwiGLU MLP). Unsupported features fail loudly.
/// </summary>
internal static class GgufModelProbe
{
    static readonly HashSet<string> SupportedArchitectures = new(StringComparer.Ordinal)
    {
        "llama",
        "qwen2"
    };

    static readonly HashSet<string> SupportedGlobalTensorNames = new(StringComparer.Ordinal)
    {
        "token_embd.weight",
        "output_norm.weight",
        "output.weight"
    };

    static readonly HashSet<string> SupportedBlockTensorSuffixes = new(StringComparer.Ordinal)
    {
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q.bias",
        "attn_k.bias",
        "attn_v.bias",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight"
    };

    public static LocalLlamaModelSpec Probe(string modelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        if (File.Exists(modelPath))
        {
            if (modelPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
                return ProbeGguf(modelPath);

            throw new NotSupportedException(
                $"Unsupported model source '{modelPath}'. Expected a .gguf file or an HF model directory containing config.json and model.safetensors.");
        }

        if (Directory.Exists(modelPath))
            return ProbeHfDirectory(modelPath);

        throw new FileNotFoundException(
            $"Model source not found: '{modelPath}'. Expected a .gguf file or an HF model directory containing config.json and model.safetensors.",
            modelPath);
    }

    public static LocalLlamaModelSpec ProbeGguf(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF model file not found: {ggufPath}", ggufPath);

        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, ggufPath);

        var issues = new List<string>();
        string architecture = GetRequiredArchitecture(container.Metadata, ggufPath, issues);

        ValidateGgufMetadataCapabilities(container.Metadata, architecture, ggufPath, issues);
        ValidateTensorTypesAndNames(container.TensorInfos, ggufPath, issues);

        if (issues.Count > 0)
            throw new NotSupportedException(BuildFailureMessage("GGUF", ggufPath, issues));

        // Supported path: build normalized spec.
        var mappedNames = container.TensorInfos
            .Select(t => GgufQwenModelReader.MapTensorName(t.Name, ggufPath))
            .OrderBy(n => n, StringComparer.Ordinal)
            .ToArray();

        var shapeByMappedName = new Dictionary<string, int[]>(StringComparer.Ordinal);
        foreach (var info in container.TensorInfos)
        {
            var mapped = GgufQwenModelReader.MapTensorName(info.Name, ggufPath);
            shapeByMappedName[mapped] = GgufTensorDecoder.ToLogicalShape(info);
        }

        var config = GgufQwenModelReader.BuildConfig(container, ToShapeOnlyTensorMap(shapeByMappedName), ggufPath);
        string tokenizerHint = GetTokenizerHint(container.Metadata);

        return new LocalLlamaModelSpec(
            SourceKind: LocalModelSourceKind.Gguf,
            SourcePath: ggufPath,
            Architecture: architecture,
            HiddenSize: config.HiddenSize,
            NumHiddenLayers: config.NumHiddenLayers,
            NumAttentionHeads: config.NumAttentionHeads,
            NumKeyValueHeads: config.NumKeyValueHeads,
            IntermediateSize: config.IntermediateSize,
            VocabSize: config.VocabSize,
            MaxPositionEmbeddings: config.MaxPositionEmbeddings,
            RmsNormEps: config.RmsNormEps,
            RopeTheta: config.RopeTheta,
            TieWordEmbeddings: config.TieWordEmbeddings,
            AttentionBias: config.AttentionBias,
            BosTokenId: config.BosTokenId,
            EosTokenId: config.EosTokenId,
            PadTokenId: config.PadTokenId,
            TokenizerHint: tokenizerHint,
            TensorNames: mappedNames,
            DetectedCapabilities:
            [
                "llama-family-baseline",
                "rmsnorm",
                "rope",
                "gqa",
                "swiglu",
                config.AttentionBias ? "attention-bias" : "no-attention-bias",
                config.TieWordEmbeddings ? "tied-embeddings" : "separate-lm-head"
            ]);
    }

    public static LocalLlamaModelSpec ProbeHfDirectory(string modelDir)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDir);
        if (!Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"HF model directory not found: '{modelDir}'.");

        string configPath = Path.Combine(modelDir, "config.json");
        string modelPath = Path.Combine(modelDir, "model.safetensors");
        if (!File.Exists(configPath))
            throw new FileNotFoundException($"HF model directory '{modelDir}' is missing required file 'config.json'.", configPath);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"HF model directory '{modelDir}' is missing required file 'model.safetensors'.", modelPath);

        bool hasTokenizer = File.Exists(Path.Combine(modelDir, "tokenizer.json"))
            || (File.Exists(Path.Combine(modelDir, "vocab.json")) && File.Exists(Path.Combine(modelDir, "merges.txt")));
        if (!hasTokenizer)
        {
            throw new FileNotFoundException(
                $"HF model directory '{modelDir}' is missing tokenizer files. Expected 'tokenizer.json' or both 'vocab.json' and 'merges.txt'.");
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(configPath));
        var root = doc.RootElement;
        var issues = new List<string>();

        string architecture = GetHfArchitecture(root, configPath, issues);
        ValidateHfCapabilities(root, architecture, configPath, issues);
        if (issues.Count > 0)
            throw new NotSupportedException(BuildFailureMessage("HF", modelDir, issues));

        int hiddenSize = GetRequiredInt(root, "hidden_size", configPath);
        int numLayers = GetRequiredInt(root, "num_hidden_layers", configPath);
        int numHeads = GetRequiredInt(root, "num_attention_heads", configPath);
        int numKvHeads = GetRequiredInt(root, "num_key_value_heads", configPath);
        int intermediateSize = GetRequiredInt(root, "intermediate_size", configPath);
        int vocabSize = GetRequiredInt(root, "vocab_size", configPath);
        int maxPositions = GetRequiredInt(root, "max_position_embeddings", configPath);
        float rmsNormEps = GetRequiredFloat(root, "rms_norm_eps", configPath);
        float ropeTheta = GetOptionalFloat(root, "rope_theta", 10000f);
        bool tieWordEmbeddings = GetOptionalBool(root, "tie_word_embeddings", true);
        bool attentionBias = GetOptionalBool(root, "attention_bias", false);
        int bos = GetOptionalInt(root, "bos_token_id", 1);
        int eos = GetOptionalInt(root, "eos_token_id", 2);
        int pad = GetOptionalInt(root, "pad_token_id", eos);
        string tokenizerHint = File.Exists(Path.Combine(modelDir, "tokenizer.json")) ? "hf-tokenizer-json" : "hf-bpe-vocab-merges";

        return new LocalLlamaModelSpec(
            SourceKind: LocalModelSourceKind.HfDirectory,
            SourcePath: modelDir,
            Architecture: architecture,
            HiddenSize: hiddenSize,
            NumHiddenLayers: numLayers,
            NumAttentionHeads: numHeads,
            NumKeyValueHeads: numKvHeads,
            IntermediateSize: intermediateSize,
            VocabSize: vocabSize,
            MaxPositionEmbeddings: maxPositions,
            RmsNormEps: rmsNormEps,
            RopeTheta: ropeTheta,
            TieWordEmbeddings: tieWordEmbeddings,
            AttentionBias: attentionBias,
            BosTokenId: bos,
            EosTokenId: eos,
            PadTokenId: pad,
            TokenizerHint: tokenizerHint,
            TensorNames: Array.Empty<string>(),
            DetectedCapabilities:
            [
                "llama-family-baseline",
                "rmsnorm",
                "rope",
                "gqa",
                "swiglu",
                attentionBias ? "attention-bias" : "no-attention-bias",
                tieWordEmbeddings ? "tied-embeddings" : "separate-lm-head"
            ]);
    }

    static Dictionary<string, (float[] Data, int[] Shape)> ToShapeOnlyTensorMap(Dictionary<string, int[]> shapeByMappedName)
    {
        var result = new Dictionary<string, (float[] Data, int[] Shape)>(StringComparer.Ordinal);
        foreach (var kvp in shapeByMappedName)
            result[kvp.Key] = (Array.Empty<float>(), kvp.Value);
        return result;
    }

    static string GetRequiredArchitecture(Dictionary<string, object?> metadata, string source, List<string> issues)
    {
        if (!metadata.TryGetValue("general.architecture", out var value) || value is null)
        {
            issues.Add("missing required GGUF metadata field 'general.architecture'");
            return "<missing>";
        }

        string arch = value.ToString() ?? "<null>";
        if (!SupportedArchitectures.Contains(arch))
        {
            issues.Add($"unsupported GGUF architecture '{arch}' (supported baseline architectures for Llama-family mapping: llama, qwen2; unsupported features include non-Llama-family block semantics/attention layouts)");
        }

        return arch;
    }

    static void ValidateGgufMetadataCapabilities(Dictionary<string, object?> metadata, string architecture, string source, List<string> issues)
    {
        if (!SupportedArchitectures.Contains(architecture))
            return;

        string prefix = architecture;
        RequireMetadata(metadata, $"{prefix}.embedding_length", source, issues);
        RequireMetadata(metadata, $"{prefix}.block_count", source, issues);
        RequireMetadata(metadata, $"{prefix}.attention.head_count", source, issues);
        RequireMetadata(metadata, $"{prefix}.attention.head_count_kv", source, issues);
        RequireMetadata(metadata, $"{prefix}.feed_forward_length", source, issues);
        RequireMetadata(metadata, $"{prefix}.context_length", source, issues);
        RequireMetadata(metadata, $"{prefix}.attention.layer_norm_rms_epsilon", source, issues);
        RequireMetadata(metadata, $"{prefix}.rope.freq_base", source, issues);

        foreach (var key in metadata.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            string? capability = ClassifyUnsupportedMetadataKey(key);
            if (capability is not null)
                issues.Add($"unsupported GGUF metadata feature '{key}' ({capability})");
        }
    }

    static string? ClassifyUnsupportedMetadataKey(string key)
    {
        if (key.Contains("sliding_window", StringComparison.OrdinalIgnoreCase))
            return "sliding-window/alternating-attention is not supported by the Llama-family baseline";
        if (key.Contains("logit_softcap", StringComparison.OrdinalIgnoreCase) || key.Contains("logit_softcapping", StringComparison.OrdinalIgnoreCase))
            return "logit softcapping is not supported by the Llama-family baseline";
        if (key.Contains("expert", StringComparison.OrdinalIgnoreCase) || key.Contains("moe", StringComparison.OrdinalIgnoreCase))
            return "MoE/expert routing is not supported by the Llama-family baseline";
        if (key.Contains("vision", StringComparison.OrdinalIgnoreCase))
            return "vision/multimodal features are not supported by the Llama-family baseline";
        if (key.EndsWith(".attention.key_length_scale", StringComparison.OrdinalIgnoreCase))
            return "attention key-length scaling is not supported by the Llama-family baseline";
        if (key.Contains("rope_scaling", StringComparison.OrdinalIgnoreCase) || key.Contains("rope.scaling", StringComparison.OrdinalIgnoreCase))
            return "RoPE scaling variants are not supported by the Llama-family baseline";
        return null;
    }

    static void ValidateTensorTypesAndNames(IReadOnlyList<GgufTensorInfo> tensorInfos, string source, List<string> issues)
    {
        foreach (var tensor in tensorInfos)
        {
            try
            {
                _ = GgufTensorDecoder.GetTensorByteLength(tensor, source);
            }
            catch (NotSupportedException ex)
            {
                issues.Add($"unsupported GGUF tensor type for '{tensor.Name}' ({tensor.Type}, {(uint)tensor.Type}): {ex.Message}");
                continue;
            }

            if (IsSupportedTensorName(tensor.Name))
                continue;

            issues.Add($"unsupported GGUF tensor '{tensor.Name}' ({ClassifyUnsupportedTensorName(tensor.Name)})");
        }
    }

    static bool IsSupportedTensorName(string tensorName)
    {
        if (SupportedGlobalTensorNames.Contains(tensorName))
            return true;

        const string blkPrefix = "blk.";
        if (!tensorName.StartsWith(blkPrefix, StringComparison.Ordinal))
            return false;

        int secondDot = tensorName.IndexOf('.', blkPrefix.Length);
        if (secondDot <= blkPrefix.Length)
            return false;
        if (!int.TryParse(tensorName.AsSpan(blkPrefix.Length, secondDot - blkPrefix.Length), out _))
            return false;

        string rest = tensorName[(secondDot + 1)..];
        return SupportedBlockTensorSuffixes.Contains(rest);
    }

    static string ClassifyUnsupportedTensorName(string tensorName)
    {
        string name = tensorName.ToLowerInvariant();
        if (name.Contains("attn_q_norm", StringComparison.Ordinal) || name.Contains("attn_k_norm", StringComparison.Ordinal))
            return "q/k norm is not supported by the Llama-family baseline";
        if (name.Contains("attn_gate", StringComparison.Ordinal))
            return "attention gating is not supported by the Llama-family baseline";
        if (name.Contains("expert", StringComparison.Ordinal) || name.Contains("ffn_gate_inp", StringComparison.Ordinal))
            return "MoE/expert routing tensors are not supported by the Llama-family baseline";
        if (name.Contains("vision", StringComparison.Ordinal) || name.Contains("mm.", StringComparison.Ordinal))
            return "vision/multimodal tensors are not supported by the Llama-family baseline";
        if (name.Contains("sliding", StringComparison.Ordinal))
            return "sliding-window attention tensors are not supported by the Llama-family baseline";
        if (name.Contains("norm", StringComparison.Ordinal) && name.Contains("post", StringComparison.Ordinal))
            return "extra post-normalization tensors are not supported by the Llama-family baseline";
        return "tensor is not part of the supported Llama/Qwen2-family baseline mapping";
    }

    static void RequireMetadata(Dictionary<string, object?> metadata, string key, string source, List<string> issues)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            issues.Add($"missing required GGUF metadata field '{key}' in '{source}'");
    }

    static string GetTokenizerHint(Dictionary<string, object?> metadata)
    {
        if (metadata.TryGetValue("tokenizer.ggml.model", out var model) && model is not null)
            return $"gguf-tokenizer:{model}";
        if (metadata.TryGetValue("tokenizer.ggml.tokens", out _))
            return "gguf-tokenizer:embedded-tokens";
        return "gguf-tokenizer:unknown";
    }

    static string BuildFailureMessage(string kind, string source, List<string> issues)
    {
        var distinct = issues.Distinct(StringComparer.Ordinal).OrderBy(s => s, StringComparer.Ordinal).ToArray();
        return $"Unsupported {kind} model '{source}'. Capability gate failures: {string.Join(" | ", distinct)}";
    }

    static string GetHfArchitecture(JsonElement root, string source, List<string> issues)
    {
        string? modelType = root.TryGetProperty("model_type", out var modelTypeEl) && modelTypeEl.ValueKind == JsonValueKind.String
            ? modelTypeEl.GetString()
            : null;

        if (string.IsNullOrWhiteSpace(modelType))
        {
            issues.Add($"missing required HF config field 'model_type' in '{source}'");
            return "<missing>";
        }

        if (!SupportedArchitectures.Contains(modelType))
        {
            issues.Add($"unsupported HF model_type '{modelType}' in '{source}' (supported baseline architectures for Llama-family mapping: llama, qwen2)");
        }

        if (root.TryGetProperty("architectures", out var archs) && archs.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in archs.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.String)
                    continue;
                string? archName = item.GetString();
                if (string.IsNullOrWhiteSpace(archName))
                    continue;
                if (!archName.Contains("LlamaForCausalLM", StringComparison.Ordinal) && !archName.Contains("Qwen2ForCausalLM", StringComparison.Ordinal))
                    issues.Add($"unsupported HF architecture '{archName}' in '{source}' (supported baseline: LlamaForCausalLM/Qwen2ForCausalLM)");
            }
        }

        return modelType;
    }

    static void ValidateHfCapabilities(JsonElement root, string architecture, string source, List<string> issues)
    {
        if (!SupportedArchitectures.Contains(architecture))
            return;

        RequireHf(root, "hidden_size", source, issues);
        RequireHf(root, "num_hidden_layers", source, issues);
        RequireHf(root, "num_attention_heads", source, issues);
        RequireHf(root, "num_key_value_heads", source, issues);
        RequireHf(root, "intermediate_size", source, issues);
        RequireHf(root, "vocab_size", source, issues);
        RequireHf(root, "max_position_embeddings", source, issues);
        RequireHf(root, "rms_norm_eps", source, issues);

        foreach (var prop in root.EnumerateObject())
        {
            string? capability = ClassifyUnsupportedMetadataKey(prop.Name);
            if (capability is not null)
                issues.Add($"unsupported HF config feature '{prop.Name}' ({capability})");
        }

        if (root.TryGetProperty("model_type", out var mt) && mt.ValueKind == JsonValueKind.String)
        {
            string? mtValue = mt.GetString();
            if (string.Equals(mtValue, "qwen2", StringComparison.OrdinalIgnoreCase))
            {
                // qwen2 baseline is supported; no extra action.
            }
            else if (string.Equals(mtValue, "llama", StringComparison.OrdinalIgnoreCase))
            {
                // llama baseline is supported.
            }
        }
    }

    static void RequireHf(JsonElement root, string name, string source, List<string> issues)
    {
        if (!root.TryGetProperty(name, out _))
            issues.Add($"missing required HF config field '{name}' in '{source}'");
    }

    static int GetRequiredInt(JsonElement root, string name, string source)
    {
        if (!root.TryGetProperty(name, out var el))
            throw new InvalidOperationException($"HF config field '{name}' is required in '{source}'.");
        return el.ValueKind switch
        {
            JsonValueKind.Number when el.TryGetInt32(out int i) => i,
            _ => throw new InvalidOperationException($"HF config field '{name}' in '{source}' must be an integer.")
        };
    }

    static float GetRequiredFloat(JsonElement root, string name, string source)
    {
        if (!root.TryGetProperty(name, out var el))
            throw new InvalidOperationException($"HF config field '{name}' is required in '{source}'.");
        return el.ValueKind switch
        {
            JsonValueKind.Number => el.GetSingle(),
            _ => throw new InvalidOperationException($"HF config field '{name}' in '{source}' must be a number.")
        };
    }

    static int GetOptionalInt(JsonElement root, string name, int defaultValue)
        => root.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.Number && el.TryGetInt32(out int i) ? i : defaultValue;

    static float GetOptionalFloat(JsonElement root, string name, float defaultValue)
        => root.TryGetProperty(name, out var el) && el.ValueKind == JsonValueKind.Number ? el.GetSingle() : defaultValue;

    static bool GetOptionalBool(JsonElement root, string name, bool defaultValue)
        => root.TryGetProperty(name, out var el) && (el.ValueKind == JsonValueKind.True || el.ValueKind == JsonValueKind.False) ? el.GetBoolean() : defaultValue;
}

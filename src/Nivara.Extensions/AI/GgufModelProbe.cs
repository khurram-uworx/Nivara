using System.Text.Json;

namespace Nivara.AI;

/// <summary>Identifies the local model source kind accepted by <see cref="GgufModelProbe"/>.</summary>
public enum LocalModelSourceKind
{
    /// <summary>A GGUF model file.</summary>
    Gguf,
    /// <summary>A Hugging Face model directory containing config, weights, and tokenizer files.</summary>
    HfDirectory
}

/// <summary>Normalized local Llama-family model metadata produced by <see cref="GgufModelProbe"/>.</summary>
public sealed record LocalLlamaModelSpec(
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
    IReadOnlyList<string> DetectedCapabilities)
{
    /// <summary>Gets embedded GGUF tokenizer capability reported by the probe.</summary>
    public GgufEmbeddedTokenizerCapability EmbeddedTokenizer { get; init; } = GgufEmbeddedTokenizerCapability.Missing;

    /// <summary>Gets the uniform sliding-window size, or 0 when the model uses full-context attention.</summary>
    public int SlidingWindow { get; init; }
}

/// <summary>
/// Capability-gated probe for local Llama-family model sources (GGUF file or HF safetensors directory).
/// Accepts only models whose required features map to the existing Nivara Llama-family runtime baseline
/// (Llama/Qwen2-style tensor layout, RMSNorm, RoPE, GQA, SwiGLU MLP). Unsupported features fail loudly.
/// </summary>
public static class GgufModelProbe
{
    static readonly HashSet<string> SupportedArchitectures = new(StringComparer.Ordinal)
    {
        "llama",
        "qwen2",
        "mistral"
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

    /// <summary>Probes a local model source (GGUF file or HF directory) and returns a normalized spec when supported.</summary>
    /// <param name="modelPath">Path to a <c>.gguf</c> file or an HF model directory.</param>
    /// <returns>The normalized model spec for a supported Llama-family baseline model.</returns>
    /// <exception cref="NotSupportedException">The source uses unsupported architecture/features/tensor types.</exception>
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

    /// <summary>Probes a GGUF model file and returns a normalized spec when supported.</summary>
    /// <param name="ggufPath">Path to a <c>.gguf</c> model file.</param>
    /// <returns>The normalized model spec for a supported Llama-family baseline GGUF model.</returns>
    /// <exception cref="NotSupportedException">The GGUF model uses unsupported architecture/features/tensor types.</exception>
    public static LocalLlamaModelSpec ProbeGguf(string ggufPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF model file not found: {ggufPath}", ggufPath);

        using var stream = File.OpenRead(ggufPath);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: false);
        var container = GgufReader.ReadContainer(reader, ggufPath);
        return ProbeGguf(container, ggufPath);
    }

    internal static LocalLlamaModelSpec ProbeGguf(GgufContainer container, string ggufPath)
    {
        ArgumentNullException.ThrowIfNull(container);
        ArgumentException.ThrowIfNullOrWhiteSpace(ggufPath);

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
        var embeddedTokenizer = DetectEmbeddedTokenizerCapability(container.Metadata, ggufPath);
        int slidingWindow = GetOptionalSlidingWindow(container.Metadata, architecture);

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
                config.TieWordEmbeddings ? "tied-embeddings" : "separate-lm-head",
                slidingWindow > 0 ? $"sliding-window={slidingWindow}" : "full-attention",
                embeddedTokenizer.IsSupported ? "embedded-tokenizer-supported" : "embedded-tokenizer-unavailable"
            ])
        {
            EmbeddedTokenizer = embeddedTokenizer,
            SlidingWindow = slidingWindow
        };
    }

    /// <summary>Probes an HF safetensors model directory and returns a normalized spec when supported.</summary>
    /// <param name="modelDir">Path to an HF model directory.</param>
    /// <returns>The normalized model spec for a supported Llama-family baseline HF model.</returns>
    /// <exception cref="NotSupportedException">The HF model uses unsupported architecture/features/config fields.</exception>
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
        var tensorDtypes = SafeTensorsLoader.ReadDtypes(modelPath);
        var tensorNames = tensorDtypes.Keys.OrderBy(n => n, StringComparer.Ordinal).ToArray();
        ValidateHfTensorNames(tensorNames, configPath, issues);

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
        int slidingWindow = GetOptionalHfSlidingWindow(root);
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
            TensorNames: tensorNames,
            DetectedCapabilities:
            [
                "llama-family-baseline",
                "rmsnorm",
                "rope",
                "gqa",
                "swiglu",
                attentionBias ? "attention-bias" : "no-attention-bias",
                tieWordEmbeddings ? "tied-embeddings" : "separate-lm-head",
                slidingWindow > 0 ? $"sliding-window={slidingWindow}" : "full-attention"
            ])
        {
            EmbeddedTokenizer = new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.None,
                false,
                "HF directory uses tokenizer files; embedded GGUF tokenizer metadata is not applicable"),
            SlidingWindow = slidingWindow
        };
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

        ValidateGgufSlidingWindow(metadata, prefix, source, issues);

        foreach (var key in metadata.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            string? capability = ClassifyUnsupportedMetadataKey(key, prefix);
            if (capability is not null)
                issues.Add($"unsupported GGUF metadata feature '{key}' ({capability})");
        }
    }

    static void ValidateGgufSlidingWindow(Dictionary<string, object?> metadata, string architecturePrefix, string source, List<string> issues)
    {
        string slidingWindowKey = $"{architecturePrefix}.attention.sliding_window";
        bool hasSlidingWindow = metadata.TryGetValue(slidingWindowKey, out var slidingWindowValue) && slidingWindowValue is not null;
        bool hasAlternatingPattern = metadata.Keys.Any(k =>
            k.Contains("sliding_window_pattern", StringComparison.OrdinalIgnoreCase)
            || k.Contains("sliding_window_type", StringComparison.OrdinalIgnoreCase)
            || k.EndsWith(".attention.use_sliding_window", StringComparison.OrdinalIgnoreCase));

        if (hasAlternatingPattern)
        {
            foreach (var key in metadata.Keys.Where(k =>
                k.Contains("sliding_window_pattern", StringComparison.OrdinalIgnoreCase)
                || k.Contains("sliding_window_type", StringComparison.OrdinalIgnoreCase)
                || k.EndsWith(".attention.use_sliding_window", StringComparison.OrdinalIgnoreCase)).OrderBy(k => k, StringComparer.Ordinal))
            {
                issues.Add($"unsupported GGUF metadata feature '{key}' (alternating/global-sliding attention pattern is not supported by the Llama-family baseline)");
            }
        }

        if (!hasSlidingWindow)
            return;

        if (!TryConvertToInt(slidingWindowValue!, out int window))
        {
            issues.Add($"unsupported GGUF metadata feature '{slidingWindowKey}' in '{source}' (sliding window must be an integer value)");
            return;
        }

        if (window <= 0)
            issues.Add($"unsupported GGUF metadata feature '{slidingWindowKey}' (sliding window must be a positive integer; got {window})");
    }

    static int GetOptionalSlidingWindow(Dictionary<string, object?> metadata, string architecturePrefix)
    {
        string slidingWindowKey = $"{architecturePrefix}.attention.sliding_window";
        if (!metadata.TryGetValue(slidingWindowKey, out var value) || value is null)
            return 0;
        return ConvertToIntOrDefault(value, 0);
    }

    static int ConvertToIntOrDefault(object value, int defaultValue)
        => TryConvertToInt(value, out int result) ? result : defaultValue;

    static bool TryConvertToInt(object value, out int result)
    {
        switch (value)
        {
            case int i: result = i; return true;
            case uint u when u <= int.MaxValue: result = (int)u; return true;
            case long l when l >= int.MinValue && l <= int.MaxValue: result = (int)l; return true;
            case ulong ul when ul <= int.MaxValue: result = (int)ul; return true;
            case short s: result = s; return true;
            case ushort us: result = us; return true;
            case byte b: result = b; return true;
            case sbyte sb: result = sb; return true;
            default: result = default; return false;
        }
    }

    static string? ClassifyUnsupportedMetadataKey(string key, string architecturePrefix)
    {
        if (string.Equals(key, $"{architecturePrefix}.attention.sliding_window", StringComparison.OrdinalIgnoreCase))
            return null; // handled/validated explicitly
        if (key.Contains("sliding_window_pattern", StringComparison.OrdinalIgnoreCase)
            || key.Contains("sliding_window_type", StringComparison.OrdinalIgnoreCase)
            || key.EndsWith(".attention.use_sliding_window", StringComparison.OrdinalIgnoreCase))
            return null; // reported explicitly by ValidateGgufSlidingWindow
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

    internal static GgufEmbeddedTokenizerCapability DetectEmbeddedTokenizerCapability(Dictionary<string, object?> metadata, string source)
    {
        bool hasModel = metadata.TryGetValue("tokenizer.ggml.model", out var modelObj) && modelObj is not null;
        bool hasTokens = metadata.TryGetValue("tokenizer.ggml.tokens", out var tokensObj) && tokensObj is not null;
        bool hasMerges = metadata.TryGetValue("tokenizer.ggml.merges", out var mergesObj) && mergesObj is not null;
        bool hasScores = metadata.TryGetValue("tokenizer.ggml.scores", out _);

        if (!hasModel && !hasTokens)
            return GgufEmbeddedTokenizerCapability.Missing;

        string model = hasModel ? (modelObj?.ToString() ?? string.Empty) : string.Empty;
        string? pre = metadata.TryGetValue("tokenizer.ggml.pre", out var preObj) ? preObj?.ToString() : null;

        if (string.Equals(model, "llama", StringComparison.Ordinal))
        {
            return DetectLlamaEmbeddedTokenizerCapability(metadata, source, model, pre, hasTokens, tokensObj, hasMerges, mergesObj, hasScores);
        }

        if (!string.Equals(model, "gpt2", StringComparison.Ordinal))
        {
            string kindDesc = string.IsNullOrEmpty(model) ? "unknown" : model;
            string detail = hasScores && !hasMerges
                ? " (vocab+scores metadata detected; no merges)"
                : hasMerges ? " (BPE merges present but model kind is not supported)" : string.Empty;
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.None,
                false,
                $"unsupported embedded GGUF tokenizer model '{model}' in '{source}': {kindDesc} tokenizer metadata is not supported for Nivara chat{detail}. Supported embedded tokenizers: gpt2 BPE (tokens+merges+token_type+known pre) and llama/SentencePiece (tokens+scores+token_type, no merges).",
                model,
                pre);
        }

        // gpt2 BPE: require tokens, merges, token_type, and known pretokenizer.
        if (!hasTokens)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens is required for gpt2 BPE tokenizer.",
                model, pre);
        }
        if (tokensObj is not object?[] tokenArray || tokenArray.Length == 0)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"unsupported embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens must be a non-empty string array.",
                model, pre);
        }
        if (!hasMerges)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.merges is required for gpt2 BPE tokenizer.",
                model, pre);
        }
        if (mergesObj is not object?[] mergeArray || mergeArray.Length == 0)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"unsupported embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.merges must be a non-empty string array.",
                model, pre);
        }
        if (!metadata.TryGetValue("tokenizer.ggml.token_type", out var tokenTypeObj) || tokenTypeObj is not object?[] tokenTypeArray)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.token_type is required for gpt2 BPE tokenizer.",
                model, pre);
        }
        if (tokenTypeArray.Length != tokenArray.Length)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.token_type length ({tokenTypeArray.Length}) does not match tokenizer.ggml.tokens length ({tokenArray.Length}).",
                model, pre);
        }
        if (string.IsNullOrWhiteSpace(pre))
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.pre is required to select a safe pretokenizer for gpt2 BPE (no guessing).",
                model, pre);
        }
        if (!GgufTokenizerBuilder.IsSupportedGpt2Pre(pre))
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                $"unsupported embedded GGUF tokenizer pretokenizer '{pre}' in '{source}': no proven pretokenizer mapping for gpt2 BPE (no guessing). Supported pre values: {GgufTokenizerBuilder.SupportedGpt2PreValues}.",
                model, pre);
        }

        // Validate special token ids are present and in range.
        string? idIssue = ValidateTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.bos_token_id", source);
        idIssue ??= ValidateTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.eos_token_id", source);
        idIssue ??= ValidateOptionalTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.unknown_token_id", source);
        idIssue ??= ValidateOptionalTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.padding_token_id", source);
        if (idIssue is not null)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.Gpt2Bpe, false, idIssue, model, pre);
        }

        // Validate merge format lightly (must be "left right").
        for (int i = 0; i < mergeArray.Length; i++)
        {
            if (mergeArray[i] is not string merge || !IsValidMergeEntry(merge))
            {
                return new GgufEmbeddedTokenizerCapability(
                    GgufEmbeddedTokenizerKind.Gpt2Bpe, false,
                    $"invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.merges[{i}] is not a valid BPE merge entry.",
                    model, pre);
            }
        }

        return new GgufEmbeddedTokenizerCapability(
            GgufEmbeddedTokenizerKind.Gpt2Bpe,
            true,
            $"supported embedded gpt2 BPE tokenizer metadata (tokens={tokenArray.Length}, merges={mergeArray.Length}, pre={pre})",
            model,
            pre);
    }



    static GgufEmbeddedTokenizerCapability DetectLlamaEmbeddedTokenizerCapability(
        Dictionary<string, object?> metadata,
        string source,
        string model,
        string? pre,
        bool hasTokens,
        object? tokensObj,
        bool hasMerges,
        object? mergesObj,
        bool hasScores)
    {
        // Witness-driven: support llama/SentencePiece metadata shape (tokens+scores+token_type, no merges).
        // Mistral-7B-Instruct-v0.1 GGUF is the proven witness. Ambiguous cases fail loudly.
        if (hasMerges && mergesObj is object?[] mergeArray && mergeArray.Length > 0)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.None,
                false,
                $"unsupported embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.model='llama' with merges is ambiguous (BPE-vs-SentencePiece semantics cannot be proven from metadata alone). Provide --tokenizer <hf-dir> with a matching tokenizer.",
                model,
                pre);
        }

        if (!hasTokens)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens is required for llama/SentencePiece tokenizer.",
                model,
                pre);
        }
        if (tokensObj is not object?[] tokenArray || tokenArray.Length == 0)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"unsupported embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.tokens must be a non-empty string array.",
                model,
                pre);
        }
        if (!hasScores)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.scores is required for llama/SentencePiece tokenizer (cannot distinguish semantics without scores).",
                model,
                pre);
        }
        if (!metadata.TryGetValue("tokenizer.ggml.scores", out var scoresObj) || scoresObj is not object?[] scoreArray)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"unsupported embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.scores must be a numeric array.",
                model,
                pre);
        }
        if (scoreArray.Length != tokenArray.Length)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.scores length ({scoreArray.Length}) does not match tokenizer.ggml.tokens length ({tokenArray.Length}).",
                model,
                pre);
        }
        if (!metadata.TryGetValue("tokenizer.ggml.token_type", out var tokenTypeObj) || tokenTypeObj is not object?[] tokenTypeArray)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"missing embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.token_type is required for llama/SentencePiece tokenizer.",
                model,
                pre);
        }
        if (tokenTypeArray.Length != tokenArray.Length)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece,
                false,
                $"invalid embedded GGUF tokenizer metadata in '{source}': tokenizer.ggml.token_type length ({tokenTypeArray.Length}) does not match tokenizer.ggml.tokens length ({tokenArray.Length}).",
                model,
                pre);
        }

        string? idIssue = ValidateTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.bos_token_id", source);
        idIssue ??= ValidateTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.eos_token_id", source);
        idIssue ??= ValidateOptionalTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.unknown_token_id", source);
        idIssue ??= ValidateOptionalTokenizerId(metadata, tokenArray.Length, "tokenizer.ggml.padding_token_id", source);
        if (idIssue is not null)
        {
            return new GgufEmbeddedTokenizerCapability(
                GgufEmbeddedTokenizerKind.LlamaSentencePiece, false, idIssue, model, pre);
        }

        return new GgufEmbeddedTokenizerCapability(
            GgufEmbeddedTokenizerKind.LlamaSentencePiece,
            true,
            $"supported embedded llama/SentencePiece tokenizer metadata (tokens={tokenArray.Length}, scores={scoreArray.Length}, no merges)",
            model,
            pre);
    }

    static bool IsValidMergeEntry(string merge)
    {
        // GGUF BPE merges are typically "tokenA tokenB" separated by a single space.
        // Allow split on first space to be robust for tokens containing spaces in rare forms.
        int space = merge.IndexOf(' ');
        return space > 0 && space < merge.Length - 1;
    }

    static string? ValidateTokenizerId(Dictionary<string, object?> metadata, int tokenCount, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            return $"missing embedded GGUF tokenizer metadata in '{source}': {key} is required for gpt2 BPE tokenizer.";
        return ValidateTokenizerIdValue(value, tokenCount, key, source);
    }

    static string? ValidateOptionalTokenizerId(Dictionary<string, object?> metadata, int tokenCount, string key, string source)
    {
        if (!metadata.TryGetValue(key, out var value) || value is null)
            return null;
        return ValidateTokenizerIdValue(value, tokenCount, key, source);
    }

    static string? ValidateTokenizerIdValue(object value, int tokenCount, string key, string source)
    {
        long id;
        try
        {
            id = Convert.ToInt64(value, System.Globalization.CultureInfo.InvariantCulture);
        }
        catch (Exception ex) when (ex is FormatException or InvalidCastException or OverflowException)
        {
            return $"invalid embedded GGUF tokenizer metadata in '{source}': {key} must be an integer token id.";
        }
        if (id < 0 || id >= tokenCount)
            return $"invalid embedded GGUF tokenizer metadata in '{source}': {key}={id} is outside token range [0, {tokenCount}).";
        return null;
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
            issues.Add($"unsupported HF model_type '{modelType}' in '{source}' (supported baseline architectures for Llama-family mapping: llama, qwen2, mistral)");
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
                if (!archName.Contains("LlamaForCausalLM", StringComparison.Ordinal)
                    && !archName.Contains("Qwen2ForCausalLM", StringComparison.Ordinal)
                    && !archName.Contains("MistralForCausalLM", StringComparison.Ordinal))
                    issues.Add($"unsupported HF architecture '{archName}' in '{source}' (supported baseline: LlamaForCausalLM/Qwen2ForCausalLM/MistralForCausalLM)");
            }
        }

        return modelType;
    }

    static void ValidateHfTensorNames(IReadOnlyList<string> tensorNames, string source, List<string> issues)
    {
        foreach (var tensorName in tensorNames)
        {
            if (IsSupportedHfTensorName(tensorName))
                continue;

            issues.Add($"unsupported HF tensor '{tensorName}' in '{source}' ({ClassifyUnsupportedHfTensorName(tensorName)})");
        }
    }

    static bool IsSupportedHfTensorName(string tensorName)
    {
        if (string.Equals(tensorName, "model.embed_tokens.weight", StringComparison.Ordinal)
            || string.Equals(tensorName, "model.norm.weight", StringComparison.Ordinal)
            || string.Equals(tensorName, "lm_head.weight", StringComparison.Ordinal))
        {
            return true;
        }

        const string layerPrefix = "model.layers.";
        if (!tensorName.StartsWith(layerPrefix, StringComparison.Ordinal))
            return false;

        int secondDot = tensorName.IndexOf('.', layerPrefix.Length);
        if (secondDot <= layerPrefix.Length)
            return false;
        if (!int.TryParse(tensorName.AsSpan(layerPrefix.Length, secondDot - layerPrefix.Length), out _))
            return false;

        string rest = tensorName[(secondDot + 1)..];
        return rest is "input_layernorm.weight"
            or "post_attention_layernorm.weight"
            or "self_attn.q_proj.weight"
            or "self_attn.k_proj.weight"
            or "self_attn.v_proj.weight"
            or "self_attn.o_proj.weight"
            or "self_attn.q_proj.bias"
            or "self_attn.k_proj.bias"
            or "self_attn.v_proj.bias"
            or "mlp.gate_proj.weight"
            or "mlp.up_proj.weight"
            or "mlp.down_proj.weight";
    }

    static string ClassifyUnsupportedHfTensorName(string tensorName)
    {
        string name = tensorName.ToLowerInvariant();
        if (name.Contains("q_norm", StringComparison.Ordinal) || name.Contains("k_norm", StringComparison.Ordinal))
            return "q/k norm is not supported by the Llama-family baseline";
        if (name.Contains("attn_gate", StringComparison.Ordinal) || name.Contains("gate_proj.weight") && name.Contains("expert", StringComparison.Ordinal))
            return "attention/MoE gating is not supported by the Llama-family baseline";
        if (name.Contains("expert", StringComparison.Ordinal) || name.Contains("router", StringComparison.Ordinal) || name.Contains("moe", StringComparison.Ordinal))
            return "MoE/expert routing tensors are not supported by the Llama-family baseline";
        if (name.Contains("vision", StringComparison.Ordinal) || name.Contains("visual", StringComparison.Ordinal))
            return "vision/multimodal tensors are not supported by the Llama-family baseline";
        if (name.Contains("rotary_emb", StringComparison.Ordinal) || name.Contains("inv_freq", StringComparison.Ordinal))
            return "rotary embedding tensors are not part of the supported Llama/Qwen2-family baseline mapping";
        return "tensor is not part of the supported Llama/Qwen2-family baseline mapping";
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

        ValidateHfSlidingWindow(root, source, issues);

        foreach (var prop in root.EnumerateObject())
        {
            if (string.Equals(prop.Name, "use_sliding_window", StringComparison.OrdinalIgnoreCase)
                || string.Equals(prop.Name, "sliding_window", StringComparison.OrdinalIgnoreCase)
                || string.Equals(prop.Name, "max_window_layers", StringComparison.OrdinalIgnoreCase)
                || string.Equals(prop.Name, "sliding_window_pattern", StringComparison.OrdinalIgnoreCase))
            {
                continue; // handled by ValidateHfSlidingWindow
            }

            string? capability = ClassifyUnsupportedMetadataKey(prop.Name, architecture);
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

    static void ValidateHfSlidingWindow(JsonElement root, string source, List<string> issues)
    {
        bool hasUseSlidingWindow = root.TryGetProperty("use_sliding_window", out var usw)
            && usw.ValueKind is JsonValueKind.True or JsonValueKind.False;
        bool useSlidingWindow = hasUseSlidingWindow && usw.GetBoolean();
        bool slidingWindowExplicitlyDisabled = hasUseSlidingWindow && !useSlidingWindow;

        bool hasSlidingWindow = root.TryGetProperty("sliding_window", out var sw);
        bool hasPattern = root.TryGetProperty("sliding_window_pattern", out _);
        bool hasMaxWindowLayers = root.TryGetProperty("max_window_layers", out var maxWindowLayersEl);

        if (hasPattern)
        {
            issues.Add($"unsupported HF config feature 'sliding_window_pattern' in '{source}' (alternating/global-sliding attention pattern is not supported by the Llama-family baseline)");
        }

        if (slidingWindowExplicitlyDisabled)
            return; // explicit disable; metadata may still carry sliding_window/max_window_layers.

        if (useSlidingWindow)
        {
            if (!hasSlidingWindow || sw.ValueKind != JsonValueKind.Number || !sw.TryGetInt32(out int window) || window <= 0)
            {
                issues.Add($"unsupported HF config feature 'use_sliding_window' in '{source}' (active sliding window requires a positive integer 'sliding_window')");
                return;
            }

            // max_window_layers < num_hidden_layers means some layers remain global (alternating pattern).
            if (hasMaxWindowLayers && maxWindowLayersEl.ValueKind == JsonValueKind.Number && maxWindowLayersEl.TryGetInt32(out int maxWindowLayers))
            {
                int numLayers = root.TryGetProperty("num_hidden_layers", out var nl) && nl.ValueKind == JsonValueKind.Number && nl.TryGetInt32(out int n) ? n : int.MaxValue;
                if (maxWindowLayers < numLayers)
                {
                    issues.Add($"unsupported HF config feature 'max_window_layers' in '{source}' (alternating global/sliding attention pattern is not supported by the Llama-family baseline; max_window_layers={maxWindowLayers}, num_hidden_layers={numLayers})");
                }
            }

            return;
        }

        // No use_sliding_window flag: Mistral-style configs declare a uniform sliding_window only.
        if (hasSlidingWindow)
        {
            if (sw.ValueKind == JsonValueKind.Null)
                return;

            if (sw.ValueKind != JsonValueKind.Number || !sw.TryGetInt32(out int window) || window <= 0)
            {
                issues.Add($"unsupported HF config feature 'sliding_window' in '{source}' (sliding window must be a positive integer when present)");
                return;
            }

            if (hasMaxWindowLayers && maxWindowLayersEl.ValueKind == JsonValueKind.Number && maxWindowLayersEl.TryGetInt32(out int maxWindowLayers))
            {
                int numLayers = root.TryGetProperty("num_hidden_layers", out var nl) && nl.ValueKind == JsonValueKind.Number && nl.TryGetInt32(out int n) ? n : int.MaxValue;
                if (maxWindowLayers < numLayers)
                {
                    issues.Add($"unsupported HF config feature 'max_window_layers' in '{source}' (alternating global/sliding attention pattern is not supported by the Llama-family baseline; max_window_layers={maxWindowLayers}, num_hidden_layers={numLayers})");
                }
            }
        }
    }

    static int GetOptionalHfSlidingWindow(JsonElement root)
    {
        bool hasUseSlidingWindow = root.TryGetProperty("use_sliding_window", out var usw)
            && usw.ValueKind is JsonValueKind.True or JsonValueKind.False;
        bool slidingWindowExplicitlyDisabled = hasUseSlidingWindow && !usw.GetBoolean();
        if (slidingWindowExplicitlyDisabled)
            return 0;

        bool useSlidingWindow = hasUseSlidingWindow && usw.GetBoolean();
        if (root.TryGetProperty("sliding_window", out var sw) && sw.ValueKind == JsonValueKind.Number && sw.TryGetInt32(out int window) && window > 0)
        {
            // use_sliding_window absent (Mistral-style) or explicitly true => active uniform window.
            if (!hasUseSlidingWindow || useSlidingWindow)
                return window;
        }

        return 0;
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

using Nivara.AI;
using Nivara.AutoDiff.Nn;
using System.Numerics;

namespace Nivara.Samples;

/// <summary>Configuration for a SmolLM / Llama-family causal LM.</summary>
public sealed record LlamaConfig : LLamaConfigLike
{
    public int HiddenSize { get; init; } = 576;
    public int NumHiddenLayers { get; init; } = 30;
    public int NumAttentionHeads { get; init; } = 9;
    public int NumKeyValueHeads { get; init; } = 3;
    public int IntermediateSize { get; init; } = 1536;
    public int VocabSize { get; init; } = 49152;
    public int MaxPositionEmbeddings { get; init; } = 2048;
    public float RmsNormEps { get; init; } = 1e-5f;
    public float RopeTheta { get; init; } = 10000f;
    public bool TieWordEmbeddings { get; init; } = true;
    public bool AttentionBias { get; init; } = true;
    public int BosTokenId { get; init; } = 1;
    public int EosTokenId { get; init; } = 2;
    public int PadTokenId { get; init; } = 2;
    public string HiddenAct { get; init; } = "silu";
    public static LlamaConfig FromJson(string json)
    {
        var config = new LlamaConfig();
        var props = typeof(LlamaConfig).GetProperties();
        foreach (var prop in props)
        {
            var key = SnakeKey(prop.Name);
            var idx = json.IndexOf($"\"{key}\"", StringComparison.OrdinalIgnoreCase);
            if (idx < 0) continue;
            var colonIdx = json.IndexOf(':', idx);
            var endIdx = json.IndexOfAny([',', '}', ']'], colonIdx);
            var valStr = json.Substring(colonIdx + 1, endIdx - colonIdx - 1).Trim();
            if (prop.PropertyType == typeof(int) && int.TryParse(valStr, out int intVal))
                prop.SetValue(config, intVal);
            else if (prop.PropertyType == typeof(float) && float.TryParse(valStr, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out float floatVal))
                prop.SetValue(config, floatVal);
            else if (prop.PropertyType == typeof(bool) && bool.TryParse(valStr, out bool boolVal))
                prop.SetValue(config, boolVal);
            else if (prop.PropertyType == typeof(string))
                prop.SetValue(config, valStr.Trim('"'));
        }
        return config;
    }

    static string SnakeKey(string pascal)
    {
        if (pascal == "NumHiddenLayers") return "num_hidden_layers";
        if (pascal == "NumAttentionHeads") return "num_attention_heads";
        if (pascal == "NumKeyValueHeads") return "num_key_value_heads";
        if (pascal == "HiddenSize") return "hidden_size";
        if (pascal == "IntermediateSize") return "intermediate_size";
        if (pascal == "VocabSize") return "vocab_size";
        if (pascal == "MaxPositionEmbeddings") return "max_position_embeddings";
        if (pascal == "RmsNormEps") return "rms_norm_eps";
        if (pascal == "RopeTheta") return "rope_theta";
        if (pascal == "TieWordEmbeddings") return "tie_word_embeddings";
        if (pascal == "BosTokenId") return "bos_token_id";
        if (pascal == "EosTokenId") return "eos_token_id";
        if (pascal == "PadTokenId") return "pad_token_id";
        if (pascal == "HiddenAct") return "hidden_act";
        if (pascal == "AttentionBias") return "attention_bias";
        return pascal.ToLowerInvariant();
    }
}

/// <summary>/// Loads Llama/SmolLM safetensors (or a pre-read tensor dictionary) into a
/// <see cref="LlamaForCausalLM{TModel, TWeight}"/>. Key layout follows the HF Llama convention
/// (<c>model.embed_tokens.weight</c>, <c>model.layers.{i}.self_attn.{q,k,v,o}_proj.weight</c>,
/// <c>model.layers.{i}.mlp.{gate,up,down}_proj.weight</c>, <c>model.norm.weight</c>), and the
/// embedding weight is reused for the tied LM head.
/// </summary>
public static class LlamaLoader
{
    public static LlamaForCausalLM<TModel, TWeight> Load<TModel, TWeight>(
        LLamaConfigLike config,
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        // Qwen2-style checkpoints carry bias on the query/key/value projections; canonical
        // Llama/SmolLM do not. Honor an explicit config flag in addition to tensor presence so a
        // config that declares bias but ships tensors under alternate naming still loads, while
        // configs that declare no bias remain unaffected. Tensor presence keeps real checkpoints
        // authoritative.
        bool qkvBias = config.AttentionBias || tensors.ContainsKey("model.layers.0.self_attn.q_proj.bias");

        var model = new LlamaForCausalLM<TModel, TWeight>(
            config.VocabSize,
            config.HiddenSize,
            config.NumHiddenLayers,
            config.NumAttentionHeads,
            config.NumKeyValueHeads,
            config.IntermediateSize,
            config.RmsNormEps,
            config.MaxPositionEmbeddings,
            config.RopeTheta,
            config.TieWordEmbeddings,
            qkvBias,
            true);

        StateDictLoader.LoadEmbed(model.Embed, tensors, "model.embed_tokens.weight");
        StateDictLoader.LoadRMSNorm(model.finalNorm, tensors, "model.norm");

        for (int i = 0; i < model.layers.Length; i++)
        {
            var layer = model.layers[i];
            var p = $"model.layers.{i}";
            StateDictLoader.LoadRMSNorm(layer.InputNorm, tensors, $"{p}.input_layernorm");
            StateDictLoader.LoadRMSNorm(layer.PostNorm, tensors, $"{p}.post_attention_layernorm");
            StateDictLoader.LoadLinear(layer.Attention.QProj, tensors, $"{p}.self_attn.q_proj");
            StateDictLoader.LoadLinear(layer.Attention.KProj, tensors, $"{p}.self_attn.k_proj");
            StateDictLoader.LoadLinear(layer.Attention.VProj, tensors, $"{p}.self_attn.v_proj");
            StateDictLoader.LoadLinear(layer.Attention.OProj, tensors, $"{p}.self_attn.o_proj");
            StateDictLoader.LoadLinear(layer.GateProj, tensors, $"{p}.mlp.gate_proj");
            StateDictLoader.LoadLinear(layer.UpProj, tensors, $"{p}.mlp.up_proj");
            StateDictLoader.LoadLinear(layer.DownProj, tensors, $"{p}.mlp.down_proj");
        }

        if (!requiresGrad) model.Freeze();
        model.Eval();
        return model;
    }

    // -----------------------------------------------------------------------
    // Config + tokenizer loading helpers (shared by SmolLM and Qwen)
    // -----------------------------------------------------------------------

    /// <summary>
    /// Reads <c>config.json</c> from <paramref name="modelDir"/> and builds the matching
    /// <see cref="Gpt2BpeTokenizer"/>. Qwen checkpoints need their added tokens merged from
    /// <c>tokenizer.json</c>; SmolLM does not. When <paramref name="qwen"/> is null the
    /// choice is inferred from the directory name / config (rope theta, vocab size).
    /// </summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(
        string modelDir, bool? qwen = null)
    {
        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        bool isQwen = qwen ?? IsQwenModel(modelDir, config);

        string vocabPath = Path.Combine(modelDir, "vocab.json");
        string mergesPath = Path.Combine(modelDir, "merges.txt");
        if (isQwen)
        {
            var tokenizer = new Gpt2BpeTokenizer(
                vocabPath,
                mergesPath,
                tokenizerJsonPath: Path.Combine(modelDir, "tokenizer.json"));
            return (config, tokenizer);
        }
        var smolTokenizer = new Gpt2BpeTokenizer(vocabPath, mergesPath);
        return (config, smolTokenizer);
    }

    /// <summary>SmolLM-specific config + tokenizer loading (no added-token merge).</summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadSmolLMConfigAndTokenizer(string modelDir)
        => LoadConfigAndTokenizer(modelDir, false);

    /// <summary>Qwen-specific config + tokenizer loading (merges added tokens from tokenizer.json).</summary>
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadQwenConfigAndTokenizer(string modelDir)
        => LoadConfigAndTokenizer(modelDir, true);

    /// <summary>
    /// Loads a model directory into a <see cref="LlamaForCausalLM{TModel,TWeight}"/> together
    /// with its <see cref="LlamaConfig"/> and <see cref="Gpt2BpeTokenizer"/>. Reads
    /// <c>model.safetensors</c> from <paramref name="modelDir"/> as <typeparamref name="TWeight"/>.
    /// </summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var (config, tokenizer) = LoadConfigAndTokenizer(modelDir, qwen);
        var tensors = SafeTensorsLoader.Read<TWeight>(Path.Combine(modelDir, "model.safetensors"));
        var model = Load<TModel, TWeight>(config, tensors, requiresGrad);
        return (model, config, tokenizer);
    }

    /// <summary>Compat overload accepting pre-read tensors (avoids a second safetensors parse).</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(
            Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
            string modelDir,
            bool? qwen = null,
            bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var (config, tokenizer) = LoadConfigAndTokenizer(modelDir, qwen);
        var model = Load<TModel, TWeight>(config, tensors, requiresGrad);
        return (model, config, tokenizer);
    }

    /// <summary>SmolLM-specific model-directory loader.</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadSmolLM<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, false, requiresGrad);

    /// <summary>Qwen-specific model-directory loader.</summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadQwen<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, true, requiresGrad);

    /// <summary>
    /// Convenience overload: <c>Load(modelDir)</c> returns the model/config/tokenizer tuple.
    /// </summary>
    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    static bool IsQwenModel(string modelDir, LlamaConfig config)
    {
        var name = Path.GetFileName(modelDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))
            .ToLowerInvariant();
        if (name.Contains("qwen")) return true;
        if (config.RopeTheta >= 100000f) return true;
        if (config.VocabSize >= 100000) return true;
        return false;
    }
}

/// <summary>
/// Minimal structural view of <see cref="LlamaConfig"/> consumed by
/// <c>LlamaLoader.Load&lt;TModel, TWeight&gt;</c> to avoid a hard dependency between the
/// loader and the record.
/// </summary>
public interface LLamaConfigLike
{
    int VocabSize { get; }
    int HiddenSize { get; }
    int NumHiddenLayers { get; }
    int NumAttentionHeads { get; }
    int NumKeyValueHeads { get; }
    int IntermediateSize { get; }
    float RmsNormEps { get; }
    int MaxPositionEmbeddings { get; }
    float RopeTheta { get; }
    bool TieWordEmbeddings { get; }
    bool AttentionBias { get; }
}

/// <summary>
/// Alias for <see cref="LlamaLoader"/> for callers that expect a dedicated model-loader type.
/// </summary>
public static class LlamaModelLoader
{
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(string modelDir, bool? qwen = null)
        => LlamaLoader.LoadConfigAndTokenizer(modelDir, qwen);

    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadSmolLMConfigAndTokenizer(string modelDir)
        => LlamaLoader.LoadSmolLMConfigAndTokenizer(modelDir);

    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadQwenConfigAndTokenizer(string modelDir)
        => LlamaLoader.LoadQwenConfigAndTokenizer(modelDir);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadSmolLM<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadSmolLM<TModel, TWeight>(modelDir, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadQwen<TModel, TWeight>(string modelDir, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadQwen<TModel, TWeight>(modelDir, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.Load<TModel, TWeight>(modelDir, qwen, requiresGrad);
}

public static class CausalLmLoader
{
    public static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadConfigAndTokenizer(string modelDir, bool? qwen = null)
        => LlamaLoader.LoadConfigAndTokenizer(modelDir, qwen);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        LoadModel<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.LoadModel<TModel, TWeight>(modelDir, qwen, requiresGrad);

    public static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer)
        Load<TModel, TWeight>(string modelDir, bool? qwen = null, bool requiresGrad = true)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => LlamaLoader.Load<TModel, TWeight>(modelDir, qwen, requiresGrad);
}


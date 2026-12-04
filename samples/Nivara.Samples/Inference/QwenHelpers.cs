using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.Samples;
using Nivara.Silk;
using System.Numerics;

namespace Nivara.Samples.Inference;

/// <summary>
/// Narrow reusable Qwen/sample helpers promoted from NivaraInference so Nivara.Tests
/// can depend on Nivara.Samples instead of the CLI project.
/// </summary>
public static class QwenHelpers
{
    static uint rngState = 0x9E3779B9;

    static uint SyntheticRng()
    {
        uint x = rngState;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rngState = x;
        return x;
    }

    static void FillSynthetic(float[] data)
    {
        for (int i = 0; i < data.Length; i++)
            data[i] = (SyntheticRng() / (float)uint.MaxValue - 0.5f) * 0.1f;
    }

    static void AddSynthetic(Dictionary<string, (float[] Data, int[] Shape)> tensors, string name, params int[] shape)
    {
        int count = 1;
        foreach (var d in shape) count *= d;
        var data = new float[count];
        FillSynthetic(data);
        tensors[name] = (data, shape);
    }

    static void AddSynthetic<T>(Dictionary<string, (T[] Data, int[] Shape)> tensors, string name, params int[] shape)
        where T : struct, IFloatingPointIeee754<T>
    {
        int count = 1;
        foreach (var d in shape) count *= d;
        var data = new T[count];
        for (int i = 0; i < data.Length; i++)
            data[i] = T.CreateChecked((SyntheticRng() / (float)uint.MaxValue - 0.5f) * 0.1f);
        tensors[name] = (data, shape);
    }

    /// <summary>Fabricates the exact tensor keys <see cref="LlamaLoader.Load{TModel, TWeight}"/>
    /// expects. q/k/v biases are emitted only when <see cref="LlamaConfig.AttentionBias"/>
    /// is true (Qwen-style); SmolLM/Llama checkpoints have none.</summary>
    public static Dictionary<string, (float[] Data, int[] Shape)> SynthesizeTensors(LlamaConfig config)
        => SynthesizeTensors<float>(config);

    /// <summary>Generic variant: fabricates tensors directly in storage dtype <typeparamref name="T"/>,
    /// so no widened F32 pool is held alongside the storage map (MODEL-LOADING-HONESTY).</summary>
    public static Dictionary<string, (T[] Data, int[] Shape)> SynthesizeTensors<T>(LlamaConfig config)
        where T : struct, IFloatingPointIeee754<T>
    {
        var tensors = new Dictionary<string, (T[] Data, int[] Shape)>();
        int h = config.HiddenSize;
        int kvHidden = config.NumKeyValueHeads * (h / config.NumAttentionHeads);
        AddSynthetic<T>(tensors, "model.embed_tokens.weight", config.VocabSize, h);
        AddSynthetic<T>(tensors, "model.norm.weight", h);
        for (int i = 0; i < config.NumHiddenLayers; i++)
        {
            var p = $"model.layers.{i}";
            AddSynthetic<T>(tensors, $"{p}.input_layernorm.weight", h);
            AddSynthetic<T>(tensors, $"{p}.post_attention_layernorm.weight", h);
            AddSynthetic<T>(tensors, $"{p}.self_attn.q_proj.weight", h, h);
            AddSynthetic<T>(tensors, $"{p}.self_attn.k_proj.weight", kvHidden, h);
            AddSynthetic<T>(tensors, $"{p}.self_attn.v_proj.weight", kvHidden, h);
            if (config.AttentionBias)
            {
                AddSynthetic<T>(tensors, $"{p}.self_attn.q_proj.bias", h);
                AddSynthetic<T>(tensors, $"{p}.self_attn.k_proj.bias", kvHidden);
                AddSynthetic<T>(tensors, $"{p}.self_attn.v_proj.bias", kvHidden);
            }
            AddSynthetic<T>(tensors, $"{p}.self_attn.o_proj.weight", h, h);
            AddSynthetic<T>(tensors, $"{p}.mlp.gate_proj.weight", config.IntermediateSize, h);
            AddSynthetic<T>(tensors, $"{p}.mlp.up_proj.weight", config.IntermediateSize, h);
            AddSynthetic<T>(tensors, $"{p}.mlp.down_proj.weight", h, config.IntermediateSize);
        }
        return tensors;
    }

    static readonly int[] StopIds = [151645, 151643]; // <|im_end|>, <|endoftext|>

    static int[] BuildSequence(IReadOnlyList<int> promptIds, List<int> gen)
    {
        var seq = new int[promptIds.Count + gen.Count];
        for (int i = 0; i < promptIds.Count; i++) seq[i] = promptIds[i];
        for (int i = 0; i < gen.Count; i++) seq[promptIds.Count + i] = gen[i];
        return seq;
    }

    /// <summary>Silk (OpenCL) greedy decode counterpart of Qwen.Generate. Keeps the same
    /// stop-before-append semantics on Qwen stop ids. The CPU and Silk paths use identical sampling.</summary>
    public static List<int> GenerateSilk(
        SilkQwenSession session, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        => GenerateSilkTimed(session, config, promptIds, maxNewTokens, useKvCache).Ids;

    /// <summary>Like <see cref="GenerateSilk"/> but also returns prefill and decode wall-clock
    /// milliseconds so synthetic benchmarks can report comparable prefill/decode/total fields.</summary>
    public static (List<int> Ids, long PrefillMs, long DecodeMs) GenerateSilkTimed(
        SilkQwenSession session, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
    {
        session.ResetCache();
        var prefillSw = System.Diagnostics.Stopwatch.StartNew();
        int next = useKvCache
            ? session.ForwardPrefillArgmax(promptIds.ToArray())
            : session.ForwardLastArgmax(promptIds.ToArray());
        prefillSw.Stop();

        int position = promptIds.Count;
        var gen = new List<int>();
        var decodeSw = System.Diagnostics.Stopwatch.StartNew();
        for (int t = 0; t < maxNewTokens && gen.Count < config.MaxPositionEmbeddings; t++)
        {
            if (StopIds.Contains(next))
                break;
            gen.Add(next);
            next = useKvCache
                ? session.ForwardCachedArgmax(next, position++)
                : session.ForwardLastArgmax(BuildSequence(promptIds, gen));
        }
        decodeSw.Stop();
        return (gen, prefillSw.ElapsedMilliseconds, decodeSw.ElapsedMilliseconds);
    }

    /// <summary>Greedily decodes after the prompt. With a KV cache it pre-fills the prompt once
    /// then decodes one token at a time; without it each step re-runs the full prefix. Stops on a
    /// Qwen stop id BEFORE appending it — matching the Torch reference _greedy, so the returned ids
    /// exclude the eos token.</summary>
    public static List<int> Generate<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<TModel>(config.NumHiddenLayers, kvWidth);
        return GenerateCore(model, config, promptIds, maxNewTokens, useKvCache, cache, out _, out _);
    }

    public static List<int> GenerateCore<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens,
        bool useKvCache, LlamaKVCache<TModel> cache, out double prefillMs, out double decodeMs)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var prefillSw = System.Diagnostics.Stopwatch.StartNew();
        ReverseGradTensor<TModel> logits;
        if (useKvCache)
        {
            logits = model.ForwardPrefill(promptIds.ToArray(), cache);
        }
        else
        {
            logits = model.Forward(promptIds.ToArray());
        }
        prefillSw.Stop();
        prefillMs = prefillSw.Elapsed.TotalMilliseconds;

        int position = promptIds.Count;
        var gen = new List<int>();
        var decodeSw = System.Diagnostics.Stopwatch.StartNew();
        for (int t = 0; t < maxNewTokens && gen.Count < config.MaxPositionEmbeddings; t++)
        {
            int next = ArgMaxLastRow(logits, config.VocabSize);
            if (StopIds.Contains(next))
                break;
            gen.Add(next);
            logits = useKvCache
                ? model.ForwardCached(next, position++, cache)
                : model.Forward(BuildSequence(promptIds, gen));
        }
        decodeSw.Stop();
        decodeMs = decodeSw.Elapsed.TotalMilliseconds;
        return gen;
    }

    static int ArgMaxLastRow<TModel>(ReverseGradTensor<TModel> logits, int vocab)
        where TModel : struct, IFloatingPointIeee754<TModel>
    {
        logits.Data.TryGetSpan(out var span);
        int offset = span.Length - vocab;
        int best = 0;
        var bestVal = span[offset];
        for (int i = 1; i < vocab; i++)
        {
            var v = span[offset + i];
            if (v > bestVal) { bestVal = v; best = i; }
        }
        return best;
    }
}

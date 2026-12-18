using Microsoft.ML.Tokenizers;
using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Nn.Initializers;
using Nivara.AutoDiff.Optimizer;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Samples.Inference;
using Nivara.Silk;
using System.Numerics;
using System.Numerics.Tensors;
using System.Text;
using System.Text.Json;
using QwenChatTemplate = Nivara.Samples.Inference.QwenChatTemplate;
using QwenToolParser = Nivara.Samples.Inference.QwenToolParser;

namespace NivaraInference;

/// <summary>
/// Special-token ids for Qwen2.5 (verified against the checkpoint's tokenizer.json /
/// generation_config.json, issue #382 Phase 2): eos_token_id is the array [151645, 151643]
/// and generation must stop on either.
/// </summary>
static class QwenIds
{
    public const int EndOfText = 151643;   // <|endoftext|> (also the bos id)
    public const int ImStart = 151644;     // <|im_start|>
    public const int ImEnd = 151645;       // <|im_end|> (primary eos)
    public const int ToolCall = 151657;    // <tool_call>
    public const int ToolCallEnd = 151658; // </tool_call>

    /// <summary>Generation stop ids (from generation_config.json eos_token_id).</summary>
    public static readonly int[] StopIds = [ImEnd, EndOfText];
}

// QwenChatTemplate and QwenToolParser live in QwenTooling.cs (linked into Nivara.Samples;
// excluded from NivaraInference compile) so tests can use the tool loop without referencing
// the NivaraInference CLI project (issue #1625 / Wave 5).
/// <summary>
/// The <c>qwen</c> mode: native Qwen2.5 function calling (weather tool loop) + teacher
/// distillation into a tiny sentiment classifier. Inference-by-default (ADR-001/002): the
/// teacher runs outside <c>GradientUtils.Grad()</c>; the student trains inside it.
/// </summary>
public static class Qwen
{
    public static bool IsInt8Env() => Program.ResolvedQuantization == SilkWeightQuantization.Int8Block32;

    public static void MaybeQuantizeToInt8<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var quantization = Program.ResolvedQuantization;
        if (quantization == SilkWeightQuantization.None) return;
        QuantizationKnob.ValidateInferenceCpuQuantization(quantization);
        if (typeof(TModel) != typeof(float)) return;
        model.QuantizeWeightsToInt8();
    }

    static void ApplyCpuAdapter<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, string? adapterPath, string? mergeAdapterPath)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        if (string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath)) return;
        if (typeof(TModel) != typeof(float))
            throw new NotSupportedException("LoRA adapter loading requires float compute type (use --precision f32 or --precision native).");
        var floatModel = (LlamaForCausalLM<float, TWeight>)(object)model;
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
            var adapters = floatModel.AttachLora(artifact);
            Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
            Console.WriteLine("  Adapter applied.");
        }
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Merging LoRA adapter from {mergeAdapterPath}...");
            var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(mergeAdapterPath);
            var adapters = floatModel.AttachLora(artifact);
            Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
            floatModel.MergeAllAdapters();
            Console.WriteLine("  Adapter merged into base weights.");
        }
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> MaterializeMergedQwenBf16(
        LlamaConfig config,
        Dictionary<string, (BFloat16[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, CloneBf16TensorDict(baseTensors));
        var adapters = cpuModel.AttachLora(artifact);
        Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
        cpuModel.MergeAllAdapters();
        return cpuModel.ExportToTensorDict(baseTensors);
    }

    static Dictionary<string, (float[] Data, int[] Shape)> MaterializeMergedQwenF32(
        LlamaConfig config,
        Dictionary<string, (float[] Data, int[] Shape)> baseTensors,
        string adapterPath)
    {
        var artifact = Nivara.AI.LoraAdapterIO.LoadAuto(adapterPath);
        var cpuModel = LlamaLoader.Load<float, float>(config, CloneF32TensorDict(baseTensors));
        var adapters = cpuModel.AttachLora(artifact);
        Nivara.AI.LoraCpuApplier.Apply(adapters, artifact);
        cpuModel.MergeAllAdapters();
        return cpuModel.ExportToTensorDict(baseTensors);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> CloneBf16TensorDict(Dictionary<string, (BFloat16[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
            dst[key] = ((BFloat16[])value.Data.Clone(), (int[])value.Shape.Clone());
        return dst;
    }
    static Dictionary<string, (float[] Data, int[] Shape)> CloneF32TensorDict(Dictionary<string, (float[] Data, int[] Shape)> src)
    {
        var dst = new Dictionary<string, (float[] Data, int[] Shape)>(src.Count, StringComparer.Ordinal);
        foreach (var (key, value) in src)
            dst[key] = ((float[])value.Data.Clone(), (int[])value.Shape.Clone());
        return dst;
    }
    const int FeatureDim = 4096;
    const int MaxNewTokens = 160;
    /// <summary>Decode cap for the synthetic benchmark: with random weights the argmax never hits
    /// a stop id, so the full-forward path would otherwise run all 160 tokens while re-forwarding
    /// the prefix each step (~30 min). 32 tokens aligns with the SmolLM synthetic workload for
    /// apples-to-apples comparison while keeping the full-forward path practical.</summary>
    const int MaxNewTokensSynthetic = 32;
    /// <summary>Default plain (no-tools) prompt — fixed so the PyTorch fixture and NivaraInference
    /// stay byte-identical (like the pinned Paris weather tools prompt).</summary>
    const string PlainPrompt = "What is the capital of France?";
    const string WeatherToolName = "getWeather";
    const string WeatherToolDesc = "Gets the current weather for a city. Returns a short description like 'Sunny, 22\u00b0C'.";
    const string CityParamDesc = "The city name, e.g. 'Paris' or 'New York'";
    const string ClassifyToolName = "classify_sentiment";
    const string ClassifyToolDesc = "Classifies the sentiment of a movie review text as positive or negative.";

    static readonly string[] TrainSentences =
    [
        "A heartwarming story that left me smiling long after the credits.",
        "Dull script and wooden acting sink this movie completely.",
        "The director weaves a tense, brilliant thriller from the first scene.",
        "Slow, empty, and painfully boring from start to finish.",
        "Charming performances and beautiful visuals make this a delight.",
        "A messy plot with forgettable characters, hard to recommend.",
        "Clever writing and great chemistry between the leads, loved it.",
        "A disappointing sequel that never justifies its runtime.",
        "Inventive and fun, this film earns every ounce of its praise.",
        "Derivative, loud, and shallow, it wastes a talented cast.",
    ];

    // Gold labels for the 8 eval sentences (CompareSentences): rows 0,2,4,6 positive; 1,3,5,7 negative.
    static readonly int[] EvalGold = [1, 0, 1, 0, 1, 0, 1, 0];

    // ----------------------------------------------------------------------------------
    // Synthetic weights (--synthetic-weights): Qwen2.5-0.5B-shaped random tensors so the
    // benchmark runs without the ~2 GB checkpoint. Timing is shape-driven; the values are
    // deterministic pseudo-random near zero to keep activations finite.
    // ----------------------------------------------------------------------------------

    static readonly LlamaConfig QwenSyntheticConfig = new()
    {
        HiddenSize = 896,
        NumHiddenLayers = 24,
        NumAttentionHeads = 14,
        NumKeyValueHeads = 2,
        IntermediateSize = 4864,
        VocabSize = 151_936,
        MaxPositionEmbeddings = 32_768,
        RmsNormEps = 1e-6f,
        RopeTheta = 1_000_000f,
        TieWordEmbeddings = true,
        HiddenAct = "silu",
    };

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

    /// <summary>Fabricates the exact tensor keys <c>LlamaLoader.Load&lt;TModel, TWeight&gt;</c>
    /// expects. q/k/v biases are emitted only when <see cref="LlamaConfig.AttentionBias"/>
    /// is true (Qwen-style); SmolLM/Llama checkpoints have none.</summary>
    public static Dictionary<string, (float[] Data, int[] Shape)> SynthesizeTensors(LlamaConfig config)
        => QwenHelpers.SynthesizeTensors(config);

    /// <summary>Generic variant: fabricates tensors directly in storage dtype <typeparamref name="T"/>,
    /// so no widened F32 pool is held alongside the storage map (MODEL-LOADING-HONESTY).</summary>
    public static Dictionary<string, (T[] Data, int[] Shape)> SynthesizeTensors<T>(LlamaConfig config)
        where T : struct, IFloatingPointIeee754<T>
        => QwenHelpers.SynthesizeTensors<T>(config);    // ----------------------------------------------------------------------------------
    // Greedy generation (KV-cache prefill-then-decode, stop-before-append parity)
    // ----------------------------------------------------------------------------------

    /// <summary>Greedily decodes after the prompt. With a KV cache it pre-fills the prompt once
    /// then decodes one token at a time; without it each step re-runs the full prefix. Stops on a
    /// Qwen stop id BEFORE appending it — matching the Torch reference <c>_greedy</c>, so the
    /// returned ids exclude the eos token (tool turn = 19 non-eos ids).</summary>
    public static List<int> Generate<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => QwenHelpers.Generate(model, config, promptIds, maxNewTokens, useKvCache);

    /// <summary>Shared generate body with per-phase timing (seed/prefill vs decode) — the plan's
    /// split-timing driver. Pure benchmark-facility change; <c>Generate</c> keeps its exact
    /// public behavior.</summary>
    static List<int> GenerateCore<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens,
        bool useKvCache, LlamaKVCache<TModel> cache, out double prefillMs, out double decodeMs)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => QwenHelpers.GenerateCore(model, config, promptIds, maxNewTokens, useKvCache, cache, out prefillMs, out decodeMs);

    /// <summary>Silk (OpenCL) greedy decode counterpart of <c>Generate</c>. Keeps the same
    /// stop-before-append semantics on Qwen stop ids. The CPU and Silk paths use identical sampling.</summary>
    public static List<int> GenerateSilk(
        SilkQwenSession session, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        => QwenHelpers.GenerateSilk(session, config, promptIds, maxNewTokens, useKvCache);

    /// <summary>Like <see cref="GenerateSilk"/> but also returns prefill and decode wall-clock
    /// milliseconds so synthetic benchmarks can report comparable prefill/decode/total fields.</summary>
    public static (List<int> Ids, long PrefillMs, long DecodeMs) GenerateSilkTimed(
        SilkQwenSession session, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        => QwenHelpers.GenerateSilkTimed(session, config, promptIds, maxNewTokens, useKvCache);

    static int ArgMaxLastRowSilk(float[] logits, int vocab)
    {
        int offset = logits.Length - vocab;
        if (offset < 0) offset = 0;
        int best = 0;
        float bestVal = logits[offset];
        for (int i = 1; i < vocab; i++)
        {
            float v = logits[offset + i];
            if (v > bestVal) { bestVal = v; best = i; }
        }
        return best;
    }

    // ----------------------------------------------------------------------------------
    // Silk entry points
    // ----------------------------------------------------------------------------------

    public static int RunToolsSilk<T>(
        Dictionary<string, (T[] Data, int[] Shape)> tensors,
        string modelDir,
        bool useKvCache,
        string text,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        string? adapterPath = null,
        string? mergeAdapterPath = null)
        where T : struct, IFloatingPointIeee754<T>
    {
        string prec = typeof(T) == typeof(BFloat16) ? "BFloat16 storage / F32 compute" : "F32";
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: Native Function Calling (getWeather) -- Silk ===");
        Console.WriteLine($"Device: GPU (Silk)  Precision: {(Qwen.IsInt8Env() ? "INT8 block-32" : prec)}  KV cache: {(useKvCache ? "on" : "off")}  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        Console.WriteLine();

        Dictionary<string, (T[] Data, int[] Shape)> sessionTensors = tensors;
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            var (config, _) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
            Console.WriteLine($"Materializing merged adapter from {mergeAdapterPath} (CPU merge) for Silk...");
            if (typeof(T) == typeof(BFloat16))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenBf16(config, (Dictionary<string, (BFloat16[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else if (typeof(T) == typeof(float))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenF32(config, (Dictionary<string, (float[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else
                throw new NotSupportedException($"LoRA merge materialization for Silk is not supported for weight type {typeof(T).Name}.");
            Console.WriteLine("  Merged weights ready; loading into Silk session.");
        }

        var result = QwenToolLoop.RunWeatherToolLoopSilk(sessionTensors, modelDir, useKvCache, text, flashDecodeMode, flashDecodeKvChunkSize,
            string.IsNullOrWhiteSpace(mergeAdapterPath) ? adapterPath : null);

        Console.WriteLine($"User: {result.UserText}");
        Console.WriteLine($"Rendered prompt tokens: {result.PromptTokenCount}");
        Console.WriteLine($"Tool-call turn: {result.ToolTurnTokenCount} tokens in {result.ToolTurnMs / 1000.0:F1}s " +
                          $"({result.ToolTurnMs / Math.Max(1, result.ToolTurnTokenCount)} ms/token)");
        Console.WriteLine(result.ToolTurnText);
        Console.WriteLine();
        Console.WriteLine($"Parsed tool call: name={result.ToolName}, city={result.City}");
        Console.WriteLine();
        Console.WriteLine($"Tool result: {result.WeatherResult}");
        Console.WriteLine();
        Console.WriteLine($"Final answer turn: {result.FinalTurnTokenCount} tokens in {result.FinalTurnMs / 1000.0:F1}s");
        Console.WriteLine($"Assistant: {result.FinalAnswer}");
        Console.WriteLine();
        Console.WriteLine(result.Success
            ? "Final answer reflects the tool observation (likely semantic success)."
            : "Note: final answer did not mention the observed weather — inspect above.");
        Console.WriteLine();
        return result.Success ? 0 : 2;
    }

    public static int RunPlainSilk<T>(
        Dictionary<string, (T[] Data, int[] Shape)> tensors, string modelDir, string? userText,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        string? adapterPath = null,
        string? mergeAdapterPath = null)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: plain chat (no tools) -- Silk ===");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);

        var prompt = QwenChatTemplate.RenderPlain(userText ?? PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();
        Console.WriteLine($"Prompt ({promptIds.Count} tokens): {prompt.Replace("\\n", "\\\\n")}");

        Dictionary<string, (T[] Data, int[] Shape)> sessionTensors = tensors;
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Materializing merged adapter from {mergeAdapterPath} (CPU merge) for Silk...");
            if (typeof(T) == typeof(BFloat16))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenBf16(config, (Dictionary<string, (BFloat16[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else if (typeof(T) == typeof(float))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenF32(config, (Dictionary<string, (float[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else
                throw new NotSupportedException($"LoRA merge materialization for Silk is not supported for weight type {typeof(T).Name}.");
            Console.WriteLine("  Merged weights ready; loading into Silk session.");
        }

        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        using var session = new SilkQwenSession(ToSilkConfig(config), (dynamic)sessionTensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Model build: {buildSw.ElapsedMilliseconds} ms");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var ids = GenerateSilk(session, config, promptIds, MaxNewTokens, useKvCache: true);
        sw.Stop();
        Console.WriteLine();
        Console.WriteLine($"Assistant: {tokenizer.Decode(ids)}");
        Console.WriteLine($"{ids.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        return 0;
    }

    public static int RunBenchmarkSilk<T>(
        Dictionary<string, (T[] Data, int[] Shape)> tensors, string modelDir,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        string? adapterPath = null,
        string? mergeAdapterPath = null)
        where T : struct, IFloatingPointIeee754<T>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: KV-cache decode benchmark -- Silk ===");
        Console.WriteLine($"Prompt profile: plain (no tools, same prompt text as CPU --plain benchmark); compare only same-prompt/cap/protocol rows.  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
        var prompt = QwenChatTemplate.RenderPlain(PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();

        Dictionary<string, (T[] Data, int[] Shape)> sessionTensors = tensors;
        if (!string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Materializing merged adapter from {mergeAdapterPath} (CPU merge) for Silk...");
            if (typeof(T) == typeof(BFloat16))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenBf16(config, (Dictionary<string, (BFloat16[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else if (typeof(T) == typeof(float))
                sessionTensors = (Dictionary<string, (T[] Data, int[] Shape)>)(object)MaterializeMergedQwenF32(config, (Dictionary<string, (float[] Data, int[] Shape)>)(object)tensors, mergeAdapterPath);
            else
                throw new NotSupportedException($"LoRA merge materialization for Silk is not supported for weight type {typeof(T).Name}.");
            Console.WriteLine("  Merged weights ready; loading into Silk session.");
        }

        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        using var session = new SilkQwenSession(ToSilkConfig(config), (dynamic)sessionTensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        if (!string.IsNullOrWhiteSpace(adapterPath) && string.IsNullOrWhiteSpace(mergeAdapterPath))
        {
            Console.WriteLine($"Applying LoRA adapter from {adapterPath}...");
            session.LoadAdapterBundle(adapterPath);
            Console.WriteLine("  Adapter applied.");
        }
        buildSw.Stop();
        Console.WriteLine($"Device: session.DeviceDescription  Vocab: {config.VocabSize}");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine($"Prompt tokens: {promptIds.Count}; decode cap {MaxNewTokensSynthetic}; protocol: cached 3-run median");

        // Warmup.
        GenerateSilk(session, config, promptIds, 8, useKvCache: true);

        var runs = new long[3];
        for (int i = 0; i < 3; i++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var ids = GenerateSilk(session, config, promptIds, MaxNewTokensSynthetic, useKvCache: true);
            sw.Stop();
            runs[i] = sw.ElapsedMilliseconds;
            Console.WriteLine($"  run {i + 1}: {ids.Count} tokens in {sw.Elapsed.TotalSeconds:F2}s ({(ids.Count > 0 ? sw.ElapsedMilliseconds / ids.Count : 0)} ms/token)");
        }
        Array.Sort(runs);
        Console.WriteLine($"Median: {runs[1]} ms total ({(runs[1] > 0 ? MaxNewTokensSynthetic * 1000.0 / runs[1] : 0):F2} tok/s synthetic ceiling)");
        return 0;
    }

    public static int RunSyntheticBenchmarkSilk(bool plain = false, bool bf16 = false, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct (synthetic weights): KV-cache decode benchmark -- Silk ===");
        var config = QwenSyntheticConfig;
        string precisionName = IsInt8Env() ? "INT8 block-32 storage / F32 compute" : (bf16 ? "BFloat16 storage / F32 compute" : "F32");
        Console.WriteLine($"Precision: {precisionName}  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        SilkQwenSession session;
        if (bf16)
        {
            var tensors = SynthesizeTensors<System.Numerics.BFloat16>(config);
            session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        }
        else
        {
            var tensors = SynthesizeTensors(config);
            session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        }
        using (session)
        {
            buildSw.Stop();
            Console.WriteLine($"Device: session.DeviceDescription  Vocab: {config.VocabSize}");
            Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
            Console.WriteLine();

            var promptIds = new int[64];
            for (int i = 0; i < promptIds.Length; i++)
                promptIds[i] = (int)(SyntheticRng() % (uint)config.VocabSize);

            var warmup = GenerateSilkTimed(session, config, promptIds, MaxNewTokensSynthetic, useKvCache: true);
            long warmupMs = warmup.PrefillMs + warmup.DecodeMs;
            double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Ids.Count * 1000.0 / warmup.DecodeMs : 0;
            Console.WriteLine($"Warmup: {warmupMs} ms ({warmup.Ids.Count} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms, {warmupDecodeTokS:F2} tok/s)");

            var runs = new (long Ms, int Generated, long PrefillMs, long DecodeMs)[3];
            for (int i = 0; i < 3; i++)
            {
                var timing = GenerateSilkTimed(session, config, promptIds, MaxNewTokensSynthetic, useKvCache: true);
                long totalMs = timing.PrefillMs + timing.DecodeMs;
                runs[i] = (totalMs, timing.Ids.Count, timing.PrefillMs, timing.DecodeMs);
                double decodeTokS = timing.DecodeMs > 0 ? timing.Ids.Count * 1000.0 / timing.DecodeMs : 0;
                Console.WriteLine($"Run {i + 1}: {totalMs} ms ({timing.Ids.Count} tokens, " +
                                  $"{timing.Ids.Count * 1000.0 / Math.Max(1, totalMs):F2} tok/s, " +
                                  $"prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms, {decodeTokS:F2} tok/s)");
            }

            Array.Sort(runs, (a, b) => a.Ms.CompareTo(b.Ms));
            var median = runs[1];
            double medianDecodeTokS = median.DecodeMs > 0 ? median.Generated * 1000.0 / median.DecodeMs : 0;
            Console.WriteLine();
            Console.WriteLine($"Median: {median.Ms} ms ({median.Generated} tokens, " +
                              $"{median.Generated * 1000.0 / Math.Max(1, median.Ms):F2} tok/s, " +
                              $"prefill {median.PrefillMs} ms, decode {median.DecodeMs} ms, {medianDecodeTokS:F2} tok/s)");
            return 0;
        }
    }

    public static int RunSyntheticProfile<TModel, TWeight>(bool plain = false)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct (synthetic weights): decode profile ===");
        string syntheticPrecision = typeof(TWeight) == typeof(BFloat16)
            ? (typeof(TModel) == typeof(BFloat16) ? "BF16 (synthetic)" : "BF16 (native, widen-SIMD)")
            : "F32 (synthetic)";
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {syntheticPrecision}");
        Console.WriteLine("Note: kernel-dispatch profiling is Silk-only; reporting CPU decode timing.");
        var tensors = SynthesizeTensors<TWeight>(QwenSyntheticConfig);
        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        var model = LlamaLoader.Load<TModel, TWeight>(QwenSyntheticConfig, tensors);
        MaybeQuantizeToInt8(model);
        buildSw.Stop();
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        var promptIds = SyntheticPrompt();
        TimeGeneration(model, QwenSyntheticConfig, promptIds, MaxNewTokensSynthetic, useKvCache: true);
        var timing = TimeGeneration(model, QwenSyntheticConfig, promptIds, MaxNewTokensSynthetic, useKvCache: true);
        Console.WriteLine($"Profile run: {timing.Ms:F0} ms ({timing.Tokens} tokens, prefill {timing.PrefillMs:F0} ms, decode {timing.DecodeMsTok:F2} ms/token, {1000.0 / Math.Max(0.01, timing.DecodeMsTok):F2} tok/s)");
        Console.WriteLine("CPU dispatch profile: N/A (Silk-only)");
        return 0;
    }

    public static int RunSyntheticProfileSilk(bool plain = false, bool bf16 = false, SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off, int flashDecodeKvChunkSize = 256)
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct (synthetic weights): decode profile -- Silk ===");
        var config = QwenSyntheticConfig;
        string precisionName = IsInt8Env() ? "INT8 block-32 storage / F32 compute" : (bf16 ? "BFloat16 storage / F32 compute" : "F32");
        Console.WriteLine($"Precision: {precisionName}  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        SilkQwenSession session;
        if (bf16)
        {
            var tensors = SynthesizeTensors<System.Numerics.BFloat16>(config);
            session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        }
        else
        {
            var tensors = SynthesizeTensors(config);
            session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        }

        using (session)
        {
            buildSw.Stop();
            Console.WriteLine($"Device: session.DeviceDescription  Vocab: {config.VocabSize}");
            Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
            Console.WriteLine();

            var promptIds = SyntheticPrompt();
            var warmup = GenerateSilkTimed(session, config, promptIds, MaxNewTokensSynthetic, useKvCache: true);
            long warmupMs = warmup.PrefillMs + warmup.DecodeMs;
            double warmupDecodeTokS = warmup.DecodeMs > 0 ? warmup.Ids.Count * 1000.0 / warmup.DecodeMs : 0;
            Console.WriteLine($"Steady-state warmup (no per-phase sync): {warmupDecodeTokS:F2} tok/s, {1000.0 / Math.Max(0.001, warmupDecodeTokS):F2} ms/token decode, {warmupMs} ms total ({warmup.Ids.Count} tokens, prefill {warmup.PrefillMs} ms, decode {warmup.DecodeMs} ms)");

            session.ProfilingEnabled = true;
            session.ResetDecodeProfile();
            var timing = GenerateSilkTimed(session, config, promptIds, MaxNewTokensSynthetic, useKvCache: true);
            var profile = session.GetDecodeProfile();
            string qkvSummary = session.GetQkvDispatchSummary();
            session.ProfilingEnabled = false;

            long totalMs = timing.PrefillMs + timing.DecodeMs;
            double decodeTokS = timing.DecodeMs > 0 ? timing.Ids.Count * 1000.0 / timing.DecodeMs : 0;
            Console.WriteLine($"Profiled run (per-phase Finish sync, attribution only): {decodeTokS:F2} tok/s, {1000.0 / Math.Max(0.001, decodeTokS):F2} ms/token decode, {totalMs} ms total ({timing.Ids.Count} tokens, prefill {timing.PrefillMs} ms, decode {timing.DecodeMs} ms)");
            PrintSilkDecodeProfile(profile, qkvSummary);
            return 0;
        }
    }

    static int[] SyntheticPrompt()
    {
        var promptIds = new int[64];
        for (int i = 0; i < promptIds.Length; i++)
            promptIds[i] = (int)(SyntheticRng() % (uint)QwenSyntheticConfig.VocabSize);
        return promptIds;
    }

    static void PrintSilkDecodeProfile(Nivara.Silk.SilkDecodeProfile profile, string? qkvDispatchSummary = null, string? mlpDispatchSummary = null)
    {
        Console.WriteLine();
        Console.WriteLine("Decode profile (cached decode tokens only, per-phase Finish sync):");
        Console.WriteLine($"  Throughput: {profile.TokPerSec:F2} tok/s ({profile.MsPerToken:F2} ms/token, profiled)");
        Console.WriteLine($"  Tokens: {profile.TokenCount}");
        Console.WriteLine($"  Kernel dispatches: {profile.KernelDispatches} ({profile.DispatchesPerToken:F2}/token)");
        Console.WriteLine($"  Queue copies: {profile.QueueCopies}");
        Console.WriteLine($"  Total profiled: {profile.TotalMs:F2} ms");
        PrintProfilePhase("Embed", profile.EmbedMs, profile.TokenCount);
        PrintProfilePhase("QKV norm+proj", profile.QkvMs, profile.TokenCount);
        PrintProfilePhase("Rotary", profile.RotaryMs, profile.TokenCount);
        PrintProfilePhase("Cache copy", profile.CacheCopyMs, profile.TokenCount);
        PrintProfilePhase("Attention+O proj", profile.AttentionOProjMs, profile.TokenCount);
        PrintProfilePhase("  Attention", profile.AttentionMs, profile.TokenCount);
        PrintProfilePhase("  O proj", profile.OProjMs, profile.TokenCount);
        PrintProfilePhase("MLP", profile.MlpMs, profile.TokenCount);
        PrintProfilePhase("  Gate+up (SwiGLU)", profile.MlpGateUpMs, profile.TokenCount);
        PrintProfilePhase("  Down proj", profile.MlpDownMs, profile.TokenCount);
        PrintProfilePhase("Final norm+LM head", profile.FinalNormLmHeadMs, profile.TokenCount);
        PrintProfilePhase("Argmax", profile.ArgmaxMs, profile.TokenCount);
        if (!string.IsNullOrWhiteSpace(qkvDispatchSummary))
            Console.WriteLine($"  {qkvDispatchSummary}");
        if (!string.IsNullOrWhiteSpace(mlpDispatchSummary))
            Console.WriteLine($"  {mlpDispatchSummary}");
    }

    static void PrintProfilePhase(string name, double ms, int tokens)
    {
        double perToken = tokens > 0 ? ms / tokens : 0;
        Console.WriteLine($"  {name,-18} {ms,10:F2} ms  {perToken,8:F3} ms/token");
    }

    static Nivara.Silk.QwenSilkConfig ToSilkConfig(LlamaConfig config) => new()
    {
        HiddenSize = config.HiddenSize,
        NumHiddenLayers = config.NumHiddenLayers,
        NumAttentionHeads = config.NumAttentionHeads,
        NumKeyValueHeads = config.NumKeyValueHeads,
        IntermediateSize = config.IntermediateSize,
        VocabSize = config.VocabSize,
        MaxPositionEmbeddings = config.MaxPositionEmbeddings,
        RmsNormEps = config.RmsNormEps,
        RopeTheta = config.RopeTheta,
    };

    static int[] BuildSequence(IReadOnlyList<int> promptIds, List<int> gen)
    {
        var seq = new int[promptIds.Count + gen.Count];
        for (int i = 0; i < promptIds.Count; i++) seq[i] = promptIds[i];
        for (int i = 0; i < gen.Count; i++) seq[promptIds.Count + i] = gen[i];
        return seq;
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

    /// <summary>Last-row logits of the model over the full prefix (no cache), for numeric diffing
    /// against the Torch reference on the FIXED trajectory.</summary>
    static float[] ForwardLastLogits<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, IReadOnlyList<int> prefixIds, int vocab)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var logits = model.Forward(prefixIds.ToArray());
        logits.Data.TryGetSpan(out var span);
        int offset = span.Length - vocab;
        var result = new float[vocab];
        for (int i = 0; i < vocab; i++) result[i] = float.CreateChecked(span[offset + i]);
        return result;
    }

    // ----------------------------------------------------------------------------------
    // RunTools — native weather function calling + fixture diff
    // ----------------------------------------------------------------------------------

    public static int RunTools<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        string modelDir,
        bool useKvCache,
        string text,
        string? adapterPath = null,
        string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: Native Function Calling (getWeather) ===");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}  KV cache: {(useKvCache ? "on" : "off")}");
        Console.WriteLine();

        var (model, config, tokenizer) = LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);
        Console.WriteLine($"Config: hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, " +
                          $"heads={config.NumAttentionHeads}, kvHeads={config.NumKeyValueHeads}, vocab={config.VocabSize}");
        Console.WriteLine();

        string userText = string.IsNullOrWhiteSpace(text) ? "What's the weather in Paris?" : text;
        string toolJson = QwenChatTemplate.ToolJson(
            WeatherToolName, WeatherToolDesc,
            [("city", "string", CityParamDesc, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);

        // ---- Turn 1: assistant issues a <tool_call> ----
        string firstPrompt = QwenChatTemplate.RenderFirstTurn(systemMessage, userText);
        var firstPromptIds = tokenizer.Encode(firstPrompt).ToList();
        Console.WriteLine($"User: {userText}");
        Console.WriteLine($"Rendered prompt tokens: {firstPromptIds.Count}");

        if (File.Exists(Path.Combine(modelDir, "qwen_tool_prompt.txt"))
            && File.Exists(Path.Combine(modelDir, "qwen_tool_prompt_ids.bin"))
            && userText == "What's the weather in Paris?")
            CompareInt32Fixture(modelDir, "qwen_tool_prompt_ids.bin", firstPromptIds, "tool prompt ids");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var toolTurnIds = Generate(model, config, firstPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        string toolTurnText = tokenizer.Decode(toolTurnIds);
        Console.WriteLine($"Tool-call turn: {toolTurnIds.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s " +
                          $"({sw.ElapsedMilliseconds / Math.Max(1, toolTurnIds.Count)} ms/token)");
        Console.WriteLine(toolTurnText);
        Console.WriteLine();

        var parsed = QwenToolParser.TryParseToolCall(toolTurnText);
        string toolName = QwenToolParser.JsonString(parsed, "name") ?? WeatherToolName;
        string city = QwenToolParser.ArgumentString(parsed, "city") ?? "Paris";
        Console.WriteLine($"Parsed tool call: name={toolName}, city={city}");
        Console.WriteLine();

        string weatherResult = QwenToolLoop.GoGetWeather(city);
        Console.WriteLine($"Tool result: {weatherResult}");
        Console.WriteLine();

        // ---- Turn 2: feed the tool result back; assistant answers in natural language ----
        string finalPrompt = QwenChatTemplate.RenderToolLoop(systemMessage, userText, toolTurnText, weatherResult);
        var finalPromptIds = tokenizer.Encode(finalPrompt).ToList();

        if (File.Exists(Path.Combine(modelDir, "qwen_tool_final_prompt.txt"))
            && File.Exists(Path.Combine(modelDir, "qwen_tool_final_prompt_ids.bin"))
            && userText == "What's the weather in Paris?")
            CompareInt32Fixture(modelDir, "qwen_tool_final_prompt_ids.bin", finalPromptIds, "final prompt ids");

        sw.Restart();
        var finalTurnIds = Generate(model, config, finalPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        string finalAnswer = tokenizer.Decode(finalTurnIds);
        Console.WriteLine($"Final answer turn: {finalTurnIds.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        Console.WriteLine($"Assistant: {finalAnswer}");
        Console.WriteLine();

        // ---- Fixture diffs (silently skipped when the fixtures are absent) ----
        string fixtureDir = modelDir;
        string idsPath = Path.Combine(fixtureDir, "qwen_tool_ids_py.bin");
        if (File.Exists(idsPath))
            CompareGeneratedToolTurn(idsPath, toolTurnIds);

        string logitsPath = Path.Combine(fixtureDir, "qwen_tool_logits_py.bin");
        if (File.Exists(logitsPath) && File.Exists(idsPath) && userText == "What's the weather in Paris?")
        {
            var torchFinalTurn = ReadInt32Fixture(fixtureDir, "qwen_tool_ids_py.bin").Skip(19).ToArray();
            var fullIds = finalPromptIds.Concat(torchFinalTurn).ToArray();
            var csLogits = ForwardLastLogits(model, fullIds, config.VocabSize);
            CompareLogitsFixture(logitsPath, csLogits);
        }
        else if (File.Exists(logitsPath))
        {
            Console.WriteLine("Skipping logits diff: fixtures are pinned to the default Paris prompt.");
        }

        bool ok = finalAnswer.Contains("partly cloudy", StringComparison.OrdinalIgnoreCase);
        Console.WriteLine(ok
            ? "Final answer reflects the tool observation (likely semantic success)."
            : "Note: final answer did not mention the observed weather — inspect above.");
        Console.WriteLine();
        return ok ? 0 : 2;
    }


    // ----------------------------------------------------------------------------------
    // GGUF load (CPU path, #1814 / D2)
    // ----------------------------------------------------------------------------------

    static LlamaConfig ToLlamaConfig(Nivara.AI.GgufLlamaModelConfig gguf)
        => new()
        {
            HiddenSize = gguf.HiddenSize,
            NumHiddenLayers = gguf.NumHiddenLayers,
            NumAttentionHeads = gguf.NumAttentionHeads,
            NumKeyValueHeads = gguf.NumKeyValueHeads,
            IntermediateSize = gguf.IntermediateSize,
            VocabSize = gguf.VocabSize,
            MaxPositionEmbeddings = gguf.MaxPositionEmbeddings,
            RmsNormEps = gguf.RmsNormEps,
            RopeTheta = gguf.RopeTheta,
            TieWordEmbeddings = gguf.TieWordEmbeddings,
            AttentionBias = gguf.AttentionBias,
            BosTokenId = gguf.BosTokenId,
            EosTokenId = gguf.EosTokenId,
            PadTokenId = gguf.PadTokenId,
        };

    static (LlamaConfig Config, Gpt2BpeTokenizer Tokenizer, Dictionary<string, (float[] Data, int[] Shape)> Tensors) LoadGgufF32(string ggufPath, string modelDir)
    {
        if (string.IsNullOrWhiteSpace(ggufPath))
            throw new ArgumentException("GGUF path is required.", nameof(ggufPath));
        if (!File.Exists(ggufPath))
            throw new FileNotFoundException($"GGUF model file not found: {ggufPath}", ggufPath);
        if (string.IsNullOrWhiteSpace(modelDir) || !Directory.Exists(modelDir))
            throw new DirectoryNotFoundException($"Tokenizer/config directory not found: '{modelDir}'. GGUF load reuses the HF tokenizer/config dir (D2).");

        Console.WriteLine($"Loading GGUF weights from {Path.GetFileName(ggufPath)}...");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var (ggufConfig, tensors) = Nivara.AI.GgufQwenModelReader.Load(ggufPath);
        sw.Stop();
        Console.WriteLine($"  GGUF parse+decode: {sw.ElapsedMilliseconds} ms ({tensors.Count} tensors)");
        Console.WriteLine();

        var (_, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
        var config = ToLlamaConfig(ggufConfig);
        return (config, tokenizer, tensors);
    }

    static Dictionary<string, (BFloat16[] Data, int[] Shape)> NarrowF32ToBf16(Dictionary<string, (float[] Data, int[] Shape)> source)
    {
        var dst = new Dictionary<string, (BFloat16[] Data, int[] Shape)>(source.Count, StringComparer.Ordinal);
        foreach (var (key, value) in source)
        {
            var narrowed = new BFloat16[value.Data.Length];
            for (int i = 0; i < value.Data.Length; i++)
                narrowed[i] = (BFloat16)value.Data[i];
            dst[key] = (narrowed, (int[])value.Shape.Clone());
        }
        return dst;
    }

    static (LlamaForCausalLM<TModel, TWeight> Model, LlamaConfig Config, Gpt2BpeTokenizer Tokenizer) LoadModelFromGguf<TModel, TWeight>(string ggufPath, string modelDir)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var (config, tokenizer, f32) = LoadGgufF32(ggufPath, modelDir);

        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors;
        if (typeof(TWeight) == typeof(float))
            tensors = (Dictionary<string, (TWeight[] Data, int[] Shape)>)(object)f32;
        else if (typeof(TWeight) == typeof(BFloat16))
            tensors = (Dictionary<string, (TWeight[] Data, int[] Shape)>)(object)NarrowF32ToBf16(f32);
        else
            throw new NotSupportedException($"GGUF load does not support weight type {typeof(TWeight).Name}. Supported: float, BFloat16.");

        var model = LlamaLoader.Load<TModel, TWeight>(config, tensors, requiresGrad: false);
        return (model, config, tokenizer);
    }

    public static int RunToolsFromGguf<TModel, TWeight>(
        string ggufPath, string modelDir, bool useKvCache = true, string? userText = null,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: Native Function Calling (getWeather, GGUF) ===");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}  KV cache: {(useKvCache ? "on" : "off")}");
        Console.WriteLine();

        var (model, config, tokenizer) = LoadModelFromGguf<TModel, TWeight>(ggufPath, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);
        Console.WriteLine($"Config: hidden={config.HiddenSize}, layers={config.NumHiddenLayers}, heads={config.NumAttentionHeads}, kvHeads={config.NumKeyValueHeads}, vocab={config.VocabSize}");
        Console.WriteLine();

        string resolvedUserText = string.IsNullOrWhiteSpace(userText) ? "What's the weather in Paris?" : userText;
        string toolJson = QwenChatTemplate.ToolJson(
            WeatherToolName, WeatherToolDesc,
            [("city", "string", CityParamDesc, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);

        string firstPrompt = QwenChatTemplate.RenderFirstTurn(systemMessage, resolvedUserText);
        var firstPromptIds = tokenizer.Encode(firstPrompt).ToList();
        Console.WriteLine($"User: {resolvedUserText}");
        Console.WriteLine($"Rendered prompt tokens: {firstPromptIds.Count}");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var toolTurnIds = Generate(model, config, firstPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        string toolTurnText = tokenizer.Decode(toolTurnIds);
        Console.WriteLine($"Tool-call turn: {toolTurnIds.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s ({sw.ElapsedMilliseconds / Math.Max(1, toolTurnIds.Count)} ms/token)");
        Console.WriteLine(toolTurnText);
        Console.WriteLine();

        var parsed = QwenToolParser.TryParseToolCall(toolTurnText);
        string toolName = QwenToolParser.JsonString(parsed, "name") ?? WeatherToolName;
        string city = QwenToolParser.ArgumentString(parsed, "city") ?? "Paris";
        Console.WriteLine($"Parsed tool call: name={toolName}, city={city}");
        Console.WriteLine();

        string weatherResult = QwenToolLoop.GoGetWeather(city);
        Console.WriteLine($"Tool result: {weatherResult}");
        Console.WriteLine();

        string finalPrompt = QwenChatTemplate.RenderToolLoop(systemMessage, resolvedUserText, toolTurnText, weatherResult);
        var finalPromptIds = tokenizer.Encode(finalPrompt).ToList();

        sw.Restart();
        var finalTurnIds = Generate(model, config, finalPromptIds, MaxNewTokens, useKvCache);
        sw.Stop();
        string finalAnswer = tokenizer.Decode(finalTurnIds);
        Console.WriteLine($"Final answer turn: {finalTurnIds.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        Console.WriteLine($"Assistant: {finalAnswer}");
        Console.WriteLine();
        return 0;
    }

    public static int RunPlainFromGguf<TModel, TWeight>(
        string ggufPath, string modelDir, string? userText,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: plain chat (no tools, GGUF) ===");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LoadModelFromGguf<TModel, TWeight>(ggufPath, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        var prompt = QwenChatTemplate.RenderPlain(userText ?? PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();
        Console.WriteLine($"Prompt ({promptIds.Count} tokens): {prompt.Replace("\n", "\\n")}");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var ids = Generate(model, config, promptIds, MaxNewTokens, useKvCache: true);
        sw.Stop();
        Console.WriteLine();
        Console.WriteLine($"Assistant: {tokenizer.Decode(ids)}");
        Console.WriteLine($"{ids.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        return 0;
    }

    public static int RunPlainBenchmarkFromGguf<TModel, TWeight>(
        string ggufPath, string modelDir,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: plain-prompt KV-cache decode benchmark (GGUF) ===");
        Console.WriteLine("Prompt profile: plain (no tools, same prompt text as Silk benchmark); compare only same-prompt/cap/protocol rows.");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LoadModelFromGguf<TModel, TWeight>(ggufPath, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        var promptIds = tokenizer.Encode(QwenChatTemplate.RenderPlain(PlainPrompt));
        return NarrowWidenScope<TModel>(() => RunDecodeBenchmark(model, config, promptIds, MaxNewTokens, "the plain prompt"));
    }

    public static int RunBenchmarkFromGguf<TModel, TWeight>(
        string ggufPath, string modelDir,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: KV-cache decode benchmark (GGUF) ===");
        Console.WriteLine("Prompt profile: tool-call (tools turn); diagnostic/non-comparable to plain-prompt Silk benchmark.");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LoadModelFromGguf<TModel, TWeight>(ggufPath, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        string toolJson = QwenChatTemplate.ToolJson(
            WeatherToolName, WeatherToolDesc, [("city", "string", CityParamDesc, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);
        var promptIds = tokenizer.Encode(QwenChatTemplate.RenderFirstTurn(systemMessage, "What's the weather in Paris?"));

        return NarrowWidenScope<TModel>(() => RunDecodeBenchmark(model, config, promptIds, MaxNewTokens));
    }

    // ----------------------------------------------------------------------------------
    // RunBenchmark — KV-cache decode throughput
    // ----------------------------------------------------------------------------------

    /// <summary>Self-attesting CPU identity for before/after A/B claims: Windows exposes the
    /// CPU brand via PROCESSOR_IDENTIFIER; other platforms fall back to /proc/cpuinfo.</summary>
    static string CpuIdentity()
    {
        var env = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER");
        if (!string.IsNullOrWhiteSpace(env)) return env.Trim();
        try
        {
            if (File.Exists("/proc/cpuinfo"))
            {
                foreach (var line in File.ReadLines("/proc/cpuinfo"))
                {
                    if (line.StartsWith("model name", StringComparison.OrdinalIgnoreCase))
                        return line[(line.IndexOf(':') + 1)..].Trim();
                }
            }
        }
        catch
        {
            // Identity capture must never fail the benchmark.
        }
        return "unknown CPU";
    }

    public static int RunBenchmark<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string modelDir,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: KV-cache decode benchmark ===");
        Console.WriteLine("Prompt profile: tool-call (tools turn); diagnostic/non-comparable to plain-prompt Silk benchmark.");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        string toolJson = QwenChatTemplate.ToolJson(
            WeatherToolName, WeatherToolDesc, [("city", "string", CityParamDesc, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);
        var promptIds = tokenizer.Encode(QwenChatTemplate.RenderFirstTurn(systemMessage, "What's the weather in Paris?"));

        return NarrowWidenScope<TModel>(() => RunDecodeBenchmark(model, config, promptIds, MaxNewTokens));
    }

    /// <summary>KV-cache decode benchmark over the plain no-tools prompt (default: capital of
    /// France). Same cached-vs-full split as the tools benchmark; shares the batched prefill path
    /// so the #403 fused attention gates this surface too.</summary>
    public static int RunPlainBenchmark<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string modelDir,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: plain-prompt KV-cache decode benchmark ===");
        Console.WriteLine("Prompt profile: plain (no tools, same prompt text as Silk benchmark); compare only same-prompt/cap/protocol rows.");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        var promptIds = tokenizer.Encode(QwenChatTemplate.RenderPlain(PlainPrompt));
        return NarrowWidenScope<TModel>(() => RunDecodeBenchmark(model, config, promptIds, MaxNewTokens, "the plain prompt"));
    }

    /// <summary>Plain (no-tools) single-shot demo: renders the no-tools prompt, generates with the
    /// KV cache, prints the reply and timing. Returns 0 on success.</summary>
    public static int RunPlain<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, string modelDir, string? userText,
        string? adapterPath = null, string? mergeAdapterPath = null)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: plain chat (no tools) ===");
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {PrecisionLabel<TModel, TWeight>()}");
        var (model, config, tokenizer) = LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir);
        ApplyCpuAdapter(model, adapterPath, mergeAdapterPath);
        MaybeQuantizeToInt8(model);

        var prompt = QwenChatTemplate.RenderPlain(userText ?? PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();
        Console.WriteLine($"Prompt ({promptIds.Count} tokens): {prompt.Replace("\n", "\\n")}");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var ids = Generate(model, config, promptIds, MaxNewTokens, useKvCache: true);
        sw.Stop();
        Console.WriteLine();
        Console.WriteLine($"Assistant: {tokenizer.Decode(ids)}");
        Console.WriteLine($"{ids.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        return 0;
    }

    /// <summary>Decode benchmark over synthetic Qwen-shaped weights (Program.cs
    /// --synthetic-weights) — runs without the model file. Timing is shape-driven only;
    /// correctness is intentionally NOT exercised (random weights). For BF16 the identical float
    /// pool is narrowed once so the two precisions measure the same weight values. When
    /// <paramref name="plain"/> is set the same shapes are labeled as the plain-prompt surface
    /// (ids stay random — the synthetic benchmark measures the decode loop, not the prompt).</summary>
    public static int RunSyntheticBenchmark<TModel, TWeight>(bool plain = false)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct (synthetic weights): " +
            (plain ? "plain-prompt " : "") + "KV-cache decode benchmark ===");
        string syntheticPrecision = typeof(TWeight) == typeof(BFloat16)
            ? (typeof(TModel) == typeof(BFloat16) ? "BF16 (synthetic)" : "BF16 (native, widen-SIMD)")
            : "F32 (synthetic)";
        Console.WriteLine($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {syntheticPrecision}");
        var tensors = SynthesizeTensors<TWeight>(QwenSyntheticConfig);
        long mb = tensors.Values.Sum(t => (long)t.Data.Length) * System.Runtime.InteropServices.Marshal.SizeOf<TWeight>() / (1024 * 1024);
        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        var model = LlamaLoader.Load<TModel, TWeight>(QwenSyntheticConfig, tensors);
        MaybeQuantizeToInt8(model);
        buildSw.Stop();
        Console.WriteLine($"  Model build ({syntheticPrecision}): {buildSw.ElapsedMilliseconds} ms ({tensors.Count} tensors, {mb} MB storage pool)");
        Console.WriteLine();

        var promptIds = new int[64];
        for (int i = 0; i < promptIds.Length; i++)
            promptIds[i] = (int)(SyntheticRng() % (uint)QwenSyntheticConfig.VocabSize);
        return NarrowWidenScope<TModel>(() => RunDecodeBenchmark(model, QwenSyntheticConfig, promptIds, MaxNewTokensSynthetic, "the synthetic prompt"));
    }

    /// <summary>Shared decode-timing body: cached vs full forward, 3 runs each, median-of-3.
    /// <paramref name="scenario"/> names the prompt surface in the status line.</summary>
    static int RunDecodeBenchmark<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, string scenario = "the tool call turn")
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        Console.WriteLine($"Prompt tokens: {promptIds.Count}; decode cap {maxNewTokens}. Decoding {scenario} 3 times each path...");
        Console.WriteLine();

        TimeResult Cached() => TimeGeneration<TModel, TWeight>(model, config, promptIds, maxNewTokens, useKvCache: true);
        TimeResult Full() => TimeGeneration<TModel, TWeight>(model, config, promptIds, maxNewTokens, useKvCache: false);

        // Warmup.
        Cached();

        var cachedRuns = Enumerable.Range(0, 3).Select(_ => Cached()).ToArray();
        var fullRuns = Enumerable.Range(0, 3).Select(_ => Full()).ToArray();

        static (double AvgMsTok, double MedianMs, double MedianPrefillMs, double MedianDecodeMsTok, int Tokens) Summarize(TimeResult[] runs)
        {
            var s = runs.OrderBy(r => r.Ms).ToArray();
            return (runs.Average(r => r.MsPerTok), s[1].Ms, s[1].PrefillMs, s[1].DecodeMsTok, s[1].Tokens);
        }

        static double DecodeTokS(double msPerTok) => 1000.0 / Math.Max(0.01, msPerTok);

        var c = Summarize(cachedRuns);
        var f = Summarize(fullRuns);
        Console.WriteLine($"  KV cache:  median {c.MedianMs:F0} ms for {c.Tokens} tokens ({c.AvgMsTok:F1} ms/token, {1000.0 / Math.Max(0.1, c.AvgMsTok):F1} tok/s) | prefill {c.MedianPrefillMs:F0} ms, decode {c.MedianDecodeMsTok:F1} ms/token ({DecodeTokS(c.MedianDecodeMsTok):F2} tok/s)");
        Console.WriteLine($"  Full fwd:  median {f.MedianMs:F0} ms for {f.Tokens} tokens ({f.AvgMsTok:F1} ms/token, {1000.0 / Math.Max(0.1, f.AvgMsTok):F1} tok/s) | prefill {f.MedianPrefillMs:F0} ms, decode {f.MedianDecodeMsTok:F1} ms/token ({DecodeTokS(f.MedianDecodeMsTok):F2} tok/s)");
        if (f.AvgMsTok > 0)
            Console.WriteLine($"  Speedup:   {f.AvgMsTok / Math.Max(0.01, c.AvgMsTok):F1}x");
        Console.WriteLine();
        return 0;
    }

    struct TimeResult
    {
        public double Ms;
        public double MsPerTok;
        public double PrefillMs;
        public double DecodeMsTok;
        public int Tokens;
    }

    static TimeResult TimeGeneration<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, IReadOnlyList<int> promptIds, int maxNewTokens, bool useKvCache)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<TModel>(config.NumHiddenLayers, kvWidth);
        var ids = GenerateCore<TModel, TWeight>(model, config, promptIds, maxNewTokens, useKvCache, cache, out double prefillMs, out double decodeMs);
        sw.Stop();
        double totalMs = sw.Elapsed.TotalMilliseconds;
        return new TimeResult
        {
            Ms = totalMs,
            MsPerTok = totalMs / Math.Max(1, ids.Count),
            PrefillMs = prefillMs,
            DecodeMsTok = decodeMs / Math.Max(1, ids.Count),
            Tokens = ids.Count,
        };
    }

    static string PrecisionLabel<TModel, TWeight>()
        where TModel : struct
        where TWeight : struct
        => (typeof(TModel), typeof(TWeight)) switch
        {
            (var m, var w) when m == typeof(float) && w == typeof(BFloat16) => "BFloat16 storage / F32 compute (native)",
            (var m, var w) when m == typeof(BFloat16) && w == typeof(BFloat16) => "BF16",
            (var m, var w) when m == typeof(Half) && w == typeof(Half) => "F16",
            _ => typeof(TWeight) == typeof(BFloat16) ? "BF16 (native, widen-SIMD)" : "F32 (BF16-upcast)",
        };

    /// <summary>Narrow compute types (BFloat16/Half) only reach the widen-compute-narrow SIMD
    /// dots while <c>NivaraPrimitives.UseWidenSimd</c> is on; without it they fall to the
    /// ~26× slower scalar BCL dot. Enable for the whole measurement, restore afterwards.</summary>
    static int NarrowWidenScope<TModel>(Func<int> body)
        where TModel : struct
    {
        // Narrow types are auto-widened by default; no toggle needed.
        return body();
    }

    // ----------------------------------------------------------------------------------
    // RunDistill — teacher-annotated distillation into a tiny sentiment classifier
    // ----------------------------------------------------------------------------------

    public static int RunDistill<TModel, TWeight>(
        Dictionary<string, (TWeight[] Data, int[] Shape)> tensors,
        string modelDir,
        int teacherExamples,
        bool force,
        int seed)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        string precision = typeof(TModel) == typeof(float) && typeof(TWeight) == typeof(BFloat16)
            ? "BF16 storage / F32 compute (native)"
            : typeof(TModel) == typeof(BFloat16) ? "BFloat16" : "F32";
        PrintDistillHeader($"Device: CPU ({CpuIdentity()} · {Environment.ProcessorCount} logical processors)  Runtime: .NET {Environment.Version}  Precision: {precision} (teacher inference; student/baseline F32)");
        var (model, config, tokenizer) = LlamaLoader.LoadModel<TModel, TWeight>(tensors, modelDir);
        MaybeQuantizeToInt8(model);
        return RunDistillCore(config, modelDir, teacherExamples, force, seed,
            sentence => RunTeacherClassify(model, config, tokenizer, sentence));
    }

    /// <summary>Silk (OpenCL) teacher path: the same cache, resume, training and eval as
    /// <see cref="RunDistill"/>, with only the teacher generation swapped. One session serves every
    /// sentence — <see cref="GenerateSilk"/> resets the KV cache on entry.</summary>
    public static int RunDistillSilk<T>(
        Dictionary<string, (T[] Data, int[] Shape)> tensors,
        string modelDir,
        int teacherExamples,
        bool force,
        int seed,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
        where T : struct, IFloatingPointIeee754<T>
    {
        string prec = typeof(T) == typeof(BFloat16) ? "BFloat16 storage / F32 compute (native)" : "F32";
        PrintDistillHeader($"Device: GPU (Silk)  Precision: {(Qwen.IsInt8Env() ? "INT8 block-32" : prec)}  KV cache: on  FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})  (teacher inference; student/baseline F32)");

        var (config, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        using var session = new SilkQwenSession(ToSilkConfig(config), (dynamic)tensors, enableQueueProfiling: false, Program.ResolvedQuantization, flashDecodeMode, flashDecodeKvChunkSize, honorEnvQuantizationFallback: false);
        buildSw.Stop();
        Console.WriteLine($"Device: session.DeviceDescription");
        Console.WriteLine($"Model build: {buildSw.ElapsedMilliseconds} ms");
        Console.WriteLine();

        return RunDistillCore(config, modelDir, teacherExamples, force, seed,
            sentence => ParseClassification(tokenizer.Decode(
                GenerateSilk(session, config, BuildClassifyTurnIds(tokenizer, sentence), MaxNewTokens, useKvCache: true))));
    }

    static void PrintDistillHeader(string deviceLine)
    {
        Console.WriteLine("=== Qwen2.5-0.5B-Instruct: Teacher distillation into a tiny sentiment classifier ===");
        Console.WriteLine(deviceLine);
        Console.WriteLine();
    }

    static int RunDistillCore(
        LlamaConfig config, string modelDir, int teacherExamples, bool force, int seed,
        Func<string, string> classifyTeacher)
    {
        Console.WriteLine($"Teacher: {config.NumHiddenLayers} layers, hidden={config.HiddenSize}, vocab={config.VocabSize}");
        Console.WriteLine($"Student: hashed word+bigram BOW (FNV-1a, {FeatureDim}-d) -> Linear({FeatureDim}\u219264) -> ReLU -> Linear(64\u21922)");
        Console.WriteLine($"Train sentences: {TrainSentences.Length} (teacher-annotated, resumable cache)");
        Console.WriteLine();

        if (teacherExamples <= 0 || teacherExamples > TrainSentences.Length)
            teacherExamples = TrainSentences.Length;

        // ---- Teacher pass: classify each train sentence (cached, resumable) ----
        string cachePath = Path.Combine(modelDir, "qwen_distill_labels.json");
        var trainLabels = LoadOrRunTeacher(cachePath, TrainSentences, teacherExamples, force, classifyTeacher);
        PrintTrainLabels(TrainSentences, trainLabels);

        // ---- Build student features (hashed BOW) ----
        var trainFeatures = Array.ConvertAll(TrainSentences, HashSentenceFeatures);
        var featureData = new float[TrainSentences.Length * FeatureDim];
        for (int i = 0; i < TrainSentences.Length; i++)
            for (int d = 0; d < FeatureDim; d++)
                featureData[i * FeatureDim + d] = trainFeatures[i][d];
        var featuresTensor = ReverseGradTensor<float>.FromMatrix(featureData, TrainSentences.Length, FeatureDim, requiresGrad: false);

        var labelInts = Array.ConvertAll(trainLabels, l => l == "positive" ? 1 : 0);

        // ---- Train the student MLP (full-batch, inside Grad scope) ----
        Console.WriteLine("Training student MLP (full-batch, Adam 1e-3, 200 epochs)...");
        var init = new KaimingUniformInitializer<float>(seed);
        using var student = new SentimentMLP(init);
        using var optimizer = new Adam<float>(learningRate: 1e-3f);
        optimizer.AddParameterGroup(student.GetParameters().Values);
        var lossFn = new CrossEntropyLoss<float>();
        float lastLoss = 0f;
        for (int epoch = 0; epoch < 200; epoch++)
        {
            using var gradScope = GradientUtils.Grad();
            var logits = student.Forward(featuresTensor);
            var loss = lossFn.Forward(logits, labelInts);
            loss.Backward();
            optimizer.Step();
            optimizer.ZeroGrad();
            lastLoss = loss[0];
            if ((epoch + 1) % 50 == 0)
                Console.WriteLine($"   epoch {epoch + 1,3}: loss = {lastLoss:F4}");
        }
        Console.WriteLine($"   final epoch 200: loss = {lastLoss:F4}");
        Console.WriteLine();

        // ---- Linear-only baseline (4096 -> 2) ----
        Console.WriteLine("Training linear-only baseline (Linear 4096->2, Adam 1e-3, 200 epochs)...");
        using var baseline = new LinearBaseline(init);
        using var baselineOpt = new Adam<float>(learningRate: 1e-3f);
        baselineOpt.AddParameterGroup(baseline.GetParameters().Values);
        for (int epoch = 0; epoch < 200; epoch++)
        {
            using var gradScope = GradientUtils.Grad();
            var logits = baseline.Forward(featuresTensor);
            var loss = lossFn.Forward(logits, labelInts);
            loss.Backward();
            baselineOpt.Step();
            baselineOpt.ZeroGrad();
        }
        Console.WriteLine();

        // ---- Evaluate on the 8 CompareSentences ----
        Console.WriteLine("Evaluating on the 8 shared SST-2 eval sentences...");
        bool haveDistilBert = Directory.Exists(Path.Combine("samples", "data", "distilbert_sst"))
            && File.Exists(Path.Combine("samples", "data", "distilbert_sst", "model.safetensors"))
            && File.Exists(Path.Combine("samples", "data", "distilbert_sst", "config.json"));
        DistilBertForSequenceClassification<float>? sstModel = null;
        BertTokenizer? sstTokenizer = null;
        if (haveDistilBert)
        {
            var sstDir = Path.Combine("samples", "data", "distilbert_sst");
            var sstTensors = SafeTensorsLoader.Read(Path.Combine(sstDir, "model.safetensors"));
            sstModel = DistilBertSst.Load(sstTensors, sstDir);
            sstTokenizer = DistilBertSst.LoadTokenizer(sstDir);
            sstModel.Eval();
        }

        var evalSentences = DistilBertSst.CompareSentences;
        var evalTeacher = LoadOrRunTeacher(cachePath, evalSentences, evalSentences.Length, force, classifyTeacher);

        var studentRight = 0;
        var baselineRight = 0;
        var teacherRight = 0;
        var sstRight = 0;

        Console.WriteLine();
        Console.WriteLine($"  {"[i]",-4} {"Teacher",-8} {"Student",-8} {"Baseline",-9} {"DistilBERT SST2",-15} {"Gold",-5}");
        for (int i = 0; i < evalSentences.Length; i++)
        {
            var features = ReverseGradTensor<float>.FromMatrix(
                Array.ConvertAll(HashSentenceFeatures(evalSentences[i]), x => (float)x), 1, FeatureDim, requiresGrad: false);

            int teacher = evalTeacher[i] == "positive" ? 1 : 0;
            int studentPred = ArgMax(student.Forward(features));
            int baselinePred = ArgMax(baseline.Forward(features));
            int gold = EvalGold[i];

            string sstLabel = "n/a";
            if (sstModel != null && sstTokenizer != null)
            {
                var sstLogits = DistilBertSst.PredictLogits(sstModel, sstTokenizer, evalSentences[i], maxLen: 128);
                var sstArg = sstLogits.Data[1] > sstLogits.Data[0] ? 1 : 0;
                sstRight += sstArg == gold ? 1 : 0;
                sstLabel = sstArg == 1 ? "positive" : "negative";
            }

            if (teacher == gold) teacherRight++;
            if (studentPred == gold) studentRight++;
            if (baselinePred == gold) baselineRight++;

            Console.WriteLine($"  [{i,-2}] {LabelOf(evalTeacher[i]),-8} {LabelOfOf(studentPred),-8} {LabelOfOf(baselinePred),-9} {sstLabel,-15} {LabelOfOf(gold),-5}");
        }

        Console.WriteLine();
        Console.WriteLine("Accuracy on the 8 SST-2 eval sentences:");
        Console.WriteLine($"  Teacher       {teacherRight,2}/8  ({teacherRight / 8.0:P0})");
        Console.WriteLine($"  Student MLP   {studentRight,2}/8  ({studentRight / 8.0:P0})");
        Console.WriteLine($"  Linear base   {baselineRight,2}/8  ({baselineRight / 8.0:P0})");
        if (sstModel != null)
            Console.WriteLine($"  DistilBERT    {sstRight,2}/8  ({sstRight / 8.0:P0})   [loaded from samples/data/distilbert_sst]");
        else
            Console.WriteLine("  DistilBERT    n/a   [distilbert_sst weights not present; supply samples/data/distilbert_sst to compare]");
        Console.WriteLine();
        Console.WriteLine($"Seed: {seed} (student + baseline Kaiming init)");
        Console.WriteLine();
        return 0;
    }

    static string LabelOf(string teacherLabel) => teacherLabel;
    static string LabelOfOf(int v) => v == 1 ? "positive" : "negative";

    /// <summary>Reads or runs the teacher classify_sentiment tool over the given sentences. Results
    /// are cached in a resumable JSON file; <paramref name="limit"/> before a cached full set runs only
    /// the missing prefix (resumable incremental cache).</summary>
    static string[] LoadOrRunTeacher(
        string cachePath, IReadOnlyList<string> sentences, int limit, bool force,
        Func<string, string> classifyTeacher)
    {
        var cache = LoadLabelCache(cachePath);
        var labels = new string[sentences.Count];
        int cacheHits = 0;

        for (int i = 0; i < sentences.Count; i++)
        {
            if (!force && cache.TryGetValue(sentences[i], out var cached))
            {
                labels[i] = cached;
                cacheHits++;
                continue;
            }
            if (i >= limit)
            {
                // beyond the requested teacher-examples budget and not cached: leave as a best-effort guess
                labels[i] = "negative";
                continue;
            }

            Console.Write($"  [teacher] classifying [{i}] \"{Shorten(sentences[i])}\"... ");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            string label = classifyTeacher(sentences[i]);
            sw.Stop();
            labels[i] = label;
            cache[sentences[i]] = label;
            Console.WriteLine($"{label} ({sw.Elapsed.TotalSeconds:F0}s)");
            SaveLabelCache(cachePath, cache);
        }

        Console.WriteLine($"  teacher labels: {cacheHits}/{sentences.Count} from cache{(cacheHits > 0 ? "" : " (first pass, all new)")}");
        return labels;
    }

    /// <summary>The classify_sentiment tool turn, encoded. Shared by the CPU and Silk teachers so
    /// the two paths can only differ in the generation call, never in the prompt.</summary>
    static int[] BuildClassifyTurnIds(Gpt2BpeTokenizer tokenizer, string sentence)
    {
        string toolJson = QwenChatTemplate.ToolJson(
            ClassifyToolName, ClassifyToolDesc,
            [("text", "string", null, true), ("label", "string", null, true)]);
        string systemMessage = QwenChatTemplate.BuildToolsSystemMessage(toolJson);
        string prompt = QwenChatTemplate.RenderFirstTurn(systemMessage, $"Classify the sentiment of this movie review: \"{sentence}\"");
        return tokenizer.Encode(prompt).ToArray();
    }

    static string ParseClassification(string text)
    {
        var parsed = QwenToolParser.TryParseToolCall(text);
        string? label = QwenToolParser.ArgumentString(parsed, "label");
        if (!string.IsNullOrWhiteSpace(label))
        {
            var norm = label.Trim().ToLowerInvariant();
            if (norm.Contains("positive")) return "positive";
            if (norm.Contains("negative")) return "negative";
        }
        // Fallback: scan the raw generated text for a sentiment word.
        var lower = text.ToLowerInvariant();
        return lower.Contains("positive") ? "positive" : lower.Contains("negative") ? "negative" : "negative";
    }

    static string RunTeacherClassify<TModel, TWeight>(
        LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, Gpt2BpeTokenizer tokenizer, string sentence)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
    {
        var turnIds = Generate(model, config, BuildClassifyTurnIds(tokenizer, sentence), MaxNewTokens, useKvCache: true);
        return ParseClassification(tokenizer.Decode(turnIds));
    }

    static string Shorten(string s) => s.Length <= 48 ? s : s[..45] + "...";

    static Dictionary<string, string> LoadLabelCache(string path)
    {
        if (!File.Exists(path)) return new Dictionary<string, string>(StringComparer.Ordinal);
        try
        {
            using var doc = JsonDocument.Parse(File.ReadAllText(path));
            var result = new Dictionary<string, string>(StringComparer.Ordinal);
            foreach (var prop in doc.RootElement.EnumerateObject())
            {
                var v = prop.Value.ValueKind == JsonValueKind.String ? prop.Value.GetString() : null;
                if (v != null) result[prop.Name] = v;
            }
            return result;
        }
        catch (JsonException)
        {
            return new Dictionary<string, string>(StringComparer.Ordinal);
        }
    }

    static void SaveLabelCache(string path, Dictionary<string, string> cache)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, JsonSerializer.Serialize(cache, new JsonSerializerOptions { WriteIndented = true }));
    }

    // ----------------------------------------------------------------------------------
    // Distill helpers: feature hashing, student module, baseline
    // ----------------------------------------------------------------------------------

    static uint Fnv1a(string s)
    {
        uint hash = 2166136261u;
        foreach (var c in s) { hash ^= c; hash *= 16777619u; }
        return hash;
    }

    /// <summary>Hashes a sentence into a {FeatureDim}-dim word+bigram bag-of-words count vector
    /// using FNV-1a. Lowercased alphanumeric runs become tokens; adjacent pairs become bigrams.</summary>
    static int[] HashSentenceFeatures(string text)
    {
        var features = new int[FeatureDim];
        var words = Tokenize(text);
        foreach (var w in words)
            features[Fnv1a(w) % FeatureDim]++;
        for (int i = 0; i + 1 < words.Count; i++)
            features[Fnv1a(words[i] + " " + words[i + 1]) % FeatureDim]++;
        return features;
    }

    static List<string> Tokenize(string text)
    {
        var words = new List<string>();
        var sb = new StringBuilder();
        foreach (var c in text)
        {
            if (char.IsLetterOrDigit(c)) sb.Append(char.ToLowerInvariant(c));
            else if (sb.Length > 0) { words.Add(sb.ToString()); sb.Clear(); }
        }
        if (sb.Length > 0) words.Add(sb.ToString());
        return words;
    }

    static int ArgMax(ReverseGradTensor<float> logits)
    {
        logits.Data.TryGetSpan(out var span);
        return span[1] > span[0] ? 1 : 0;
    }

    sealed class SentimentMLP : Module<float>
    {
        public Linear<float> Hidden { get; }
        public Linear<float> Head { get; }

        public SentimentMLP(IInitializer<float> init)
        {
            Hidden = new Linear<float>(FeatureDim, 64, weightInitializer: init);
            Head = new Linear<float>(64, 2, weightInitializer: init);
            RegisterModules(Hidden, Head);
        }

        public override ReverseGradTensor<float> Forward(ReverseGradTensor<float> input)
            => Head.Forward(Activation.Relu(Hidden.Forward(input)));
    }

    sealed class LinearBaseline : Module<float>
    {
        public Linear<float> Head { get; }

        public LinearBaseline(IInitializer<float> init)
        {
            Head = new Linear<float>(FeatureDim, 2, weightInitializer: init);
            RegisterModules(Head);
        }

        public override ReverseGradTensor<float> Forward(ReverseGradTensor<float> input)
            => Head.Forward(input);
    }

    // ----------------------------------------------------------------------------------
    // Fixture readers / diffs
    // ----------------------------------------------------------------------------------

    static void PrintTrainLabels(string[] sentences, string[] labels)
    {
        Console.WriteLine("Train sentences (teacher labels):");
        for (int i = 0; i < sentences.Length; i++)
            Console.WriteLine($"  [{i}] {labels[i],-9}  \"{sentences[i]}\"");
        Console.WriteLine();
    }

    static int[] ReadInt32Fixture(string dir, string name)
        => ReadInt32Array(Path.Combine(dir, name));

    static void CompareInt32Fixture(string dir, string name, IReadOnlyList<int> ids, string label)
    {
        var expected = ReadInt32Fixture(dir, name);
        bool ok = expected.Length == ids.Count;
        if (ok)
            for (int i = 0; i < expected.Length; i++)
                if (ids[i] != expected[i]) { ok = false; break; }

        Console.WriteLine($"  [fixture] {label}: {(ok ? "MATCH" : $"MISMATCH ({Math.Min(expected.Length, ids.Count)} compared, expected {expected.Length}, got {ids.Count})")}");
        if (!ok)
        {
            int n = Math.Min(expected.Length, ids.Count);
            for (int i = 0; i < n; i++)
                if (ids[i] != expected[i])
                {
                    Console.WriteLine($"    first diff @{i}: C#={ids[i]} Py={expected[i]}");
                    break;
                }
        }
    }

    static void CompareGeneratedToolTurn(string idsPath, IReadOnlyList<int> toolTurnIds)
    {
        var expected = ReadInt32Array(idsPath);
        int match = 0;
        for (int i = 0; i < Math.Min(toolTurnIds.Count, expected.Length); i++)
            if (toolTurnIds[i] == expected[i]) match++;

        Console.WriteLine($"  [fixture] tool-call turn ids: {match}/{Math.Min(toolTurnIds.Count, expected.Length)} match " +
                          $"(Py has {expected.Length} total = tool {19} + final {expected.Length - 19})");
        if (match != Math.Min(toolTurnIds.Count, expected.Length))
            Console.WriteLine("    tool-call turn argmax parity differs — see the fixture tool ids above.");
    }

    static int[] ReadInt32Array(string path)
    {
        var raw = File.ReadAllBytes(path);
        var result = new int[raw.Length / 4];
        for (int i = 0; i < result.Length; i++)
            result[i] = BitConverter.ToInt32(raw, i * 4);
        return result;
    }

    public static int RunPlainSilkFromGguf(
        string ggufPath,
        string modelDir,
        string? userText,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
    {
        Console.WriteLine("=== Qwen2.5 GGUF: plain chat (no tools) -- Silk ===");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var (ggufConfig, _) = Nivara.AI.GgufQwenModelReader.Load(ggufPath);
        var config = ToLlamaConfig(ggufConfig);
        var (_, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
        var prompt = QwenChatTemplate.RenderPlain(userText ?? PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();
        Console.WriteLine($"Prompt ({promptIds.Count} tokens): {prompt.Replace("\n", "\\n")}");

        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        using var session = SilkQwenSession.OpenGgufQ4K(ToSilkConfig(config), ggufPath, enableQueueProfiling: false, flashDecodeMode: flashDecodeMode, flashDecodeKvChunkSize: flashDecodeKvChunkSize);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Model build: {buildSw.ElapsedMilliseconds} ms");
        if (session.UsesF32PrefillFallback)
            Console.WriteLine("Note: GGUF decode uses native quantized GEMV kernels; prefill uses native quantized GEMM kernels for supported types (Q4_K/Q5_0/Q6_K/Q8_0). Dequantized F32 projection copies are retained as bounded fallback for unsupported types.");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        var ids = GenerateSilk(session, config, promptIds, MaxNewTokens, useKvCache: true);
        sw.Stop();
        Console.WriteLine();
        Console.WriteLine($"Assistant: {tokenizer.Decode(ids)}");
        Console.WriteLine($"{ids.Count} tokens in {sw.Elapsed.TotalSeconds:F1}s");
        return 0;
    }

    public static int RunToolsSilkFromGguf(
        string ggufPath,
        string modelDir,
        bool useKvCache,
        string? userText,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256)
    {
        // Tool-loop path on Silk GGUF uses the same plain generation path for now.
        Console.WriteLine("[note] GGUF+Silk tool loop currently uses plain generation path.");
        return RunPlainSilkFromGguf(ggufPath, modelDir, userText, flashDecodeMode, flashDecodeKvChunkSize);
    }

    public static int RunBenchmarkSilkFromGguf(
        string ggufPath,
        string modelDir,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        bool profile = false)
    {
        Console.WriteLine(profile
            ? "=== Qwen2.5 GGUF: KV-cache decode profile -- Silk ==="
            : "=== Qwen2.5 GGUF: KV-cache decode benchmark -- Silk ===");
        Console.WriteLine($"FlashDecode: {flashDecodeMode} (kvChunk={flashDecodeKvChunkSize})");
        var (ggufConfig, _) = Nivara.AI.GgufQwenModelReader.Load(ggufPath);
        var config = ToLlamaConfig(ggufConfig);
        var (_, tokenizer) = LlamaLoader.LoadConfigAndTokenizer(modelDir);
        var prompt = QwenChatTemplate.RenderPlain(PlainPrompt);
        var promptIds = tokenizer.Encode(prompt).ToList();

        var buildSw = System.Diagnostics.Stopwatch.StartNew();
        using var session = SilkQwenSession.OpenGgufQ4K(ToSilkConfig(config), ggufPath, enableQueueProfiling: false, flashDecodeMode: flashDecodeMode, flashDecodeKvChunkSize: flashDecodeKvChunkSize);
        buildSw.Stop();
        Console.WriteLine($"Device: {session.DeviceDescription}  Model build: {buildSw.ElapsedMilliseconds} ms");
        if (session.UsesF32PrefillFallback)
            Console.WriteLine("Note: GGUF decode uses native quantized GEMV kernels; prefill uses native quantized GEMM kernels for supported types (Q4_K/Q5_0/Q6_K/Q8_0). Dequantized F32 projection copies are retained as bounded fallback for unsupported types.");

        var sw = System.Diagnostics.Stopwatch.StartNew();
        if (profile)
        {
            session.ProfilingEnabled = true;
            session.ResetDecodeProfile();
        }
        var ids = GenerateSilk(session, config, promptIds, MaxNewTokens, useKvCache: true);
        sw.Stop();
        double decodeMs = sw.Elapsed.TotalMilliseconds;
        Console.WriteLine($"Generated {ids.Count} tokens in {sw.Elapsed.TotalSeconds:F2}s ({(ids.Count / Math.Max(sw.Elapsed.TotalSeconds, 1e-9)):F2} tok/s)");
        Console.WriteLine($"Assistant: {tokenizer.Decode(ids)}");
        if (profile)
        {
            var decodeProfile = session.GetDecodeProfile();
            string qkvSummary = session.GetQkvDispatchSummary();
            string mlpSummary = session.GetMlpDispatchSummary();
            session.ProfilingEnabled = false;
            PrintSilkDecodeProfile(decodeProfile, qkvSummary, mlpSummary);
        }
        return 0;
    }

    public static int RunPlainBenchmarkSilkFromGguf(
        string ggufPath,
        string modelDir,
        string? userText,
        SilkFlashDecodeMode flashDecodeMode = SilkFlashDecodeMode.Off,
        int flashDecodeKvChunkSize = 256,
        bool profile = false)
    {
        return RunBenchmarkSilkFromGguf(ggufPath, modelDir, flashDecodeMode, flashDecodeKvChunkSize, profile);
    }

    static void CompareLogitsFixture(string logitsPath, float[] csLogits)
    {
        var raw = File.ReadAllBytes(logitsPath);
        var refLogits = new float[raw.Length / 4];
        Buffer.BlockCopy(raw, 0, refLogits, 0, raw.Length);

        int len = Math.Min(csLogits.Length, refLogits.Length);
        var diffArr = new float[len];
        TensorPrimitives.Subtract(csLogits.AsSpan(0, len), refLogits.AsSpan(0, len), diffArr);
        var absDiff = new float[len];
        TensorPrimitives.Abs(diffArr.AsSpan(), absDiff);
        float maxAbs = TensorPrimitives.Max(absDiff);
        float meanAbs = TensorPrimitives.Sum(absDiff) / len;
        float cosineSim = TensorPrimitives.CosineSimilarity(csLogits.AsSpan(0, len), refLogits.AsSpan(0, len));

        // Envelope: 3% relative to the reference's max |logit| + 0.5 absolute floor — the same
        // formulation (and observed ~0.4 worst-case) as QwenInstructParityTests.Model_
        // GreedyFinalAnswer_SemanticParityAndFinalLogitsWithinTolerance. Gross numeric errors
        // (rope/transpose/attention bugs) land far outside it.
        float refMaxAbs = 0f;
        for (int i = 0; i < len; i++)
        {
            float a = MathF.Abs(refLogits[i]);
            if (a > refMaxAbs) refMaxAbs = a;
        }
        bool within = maxAbs < 0.03f * refMaxAbs + 0.5f;

        Console.WriteLine($"  [fixture] final-position logits: maxAbs={maxAbs:F5}, meanAbs={meanAbs:F7}, cosine={cosineSim:F6}, within 3%·|ref|max+0.5 envelope: {(within ? "YES" : "NO")}");
    }
}

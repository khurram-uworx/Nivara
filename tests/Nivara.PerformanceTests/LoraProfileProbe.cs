using Nivara.Samples;
using Nivara.Silk;
using Nivara.Samples.Inference;
using NivaraInference;
using System.Runtime.InteropServices;

namespace Nivara.PerformanceTests;

/// <summary>
/// LoRA-enabled decode profiling for issue #1553. Captures dispatch/phase profile for
/// SmolLM/Qwen decode with f32 and int8 base weights, no-LoRA vs all-7-target LoRA (rank 8),
/// and flash-decode off/on when LoRA is active. Synthetic weights, shape-driven; profiling uses
/// per-phase Finish sync (attribution mode), so tok/s is lower than steady-state decode.
/// </summary>
internal static class LoraProfileProbe
{
    public static int Run()
    {
        try
        {
            RunCore();
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine(ex);
            return 1;
        }
    }

    static void RunCore()
    {
        Console.WriteLine("# LoRA-enabled decode profiling (#1553)");
        Console.WriteLine($"Date: {DateTimeOffset.Now:O}");
        Console.WriteLine($"OS: {Environment.OSVersion}");
        Console.WriteLine($".NET: {Environment.Version}");
        Console.WriteLine();

        var smolConfig = new LlamaConfig
        {
            HiddenSize = 576,
            NumHiddenLayers = 30,
            NumAttentionHeads = 9,
            NumKeyValueHeads = 3,
            IntermediateSize = 1536,
            VocabSize = 49152,
            MaxPositionEmbeddings = 2048,
            RmsNormEps = 1e-5f,
            RopeTheta = 10000f,
            TieWordEmbeddings = true,
            HiddenAct = "silu",
            AttentionBias = false,
        };
        var qwenConfig = new LlamaConfig
        {
            HiddenSize = 896,
            NumHiddenLayers = 24,
            NumAttentionHeads = 14,
            NumKeyValueHeads = 2,
            IntermediateSize = 4864,
            VocabSize = 151936,
            MaxPositionEmbeddings = 32768,
            RmsNormEps = 1e-6f,
            RopeTheta = 1_000_000f,
            TieWordEmbeddings = true,
            HiddenAct = "silu",
        };

        var smolSilk = new SmolLMConfig
        {
            HiddenSize = smolConfig.HiddenSize,
            NumHiddenLayers = smolConfig.NumHiddenLayers,
            NumAttentionHeads = smolConfig.NumAttentionHeads,
            NumKeyValueHeads = smolConfig.NumKeyValueHeads,
            IntermediateSize = smolConfig.IntermediateSize,
            VocabSize = smolConfig.VocabSize,
            MaxPositionEmbeddings = smolConfig.MaxPositionEmbeddings,
            RmsNormEps = smolConfig.RmsNormEps,
            RopeTheta = smolConfig.RopeTheta,
            AttentionBias = smolConfig.AttentionBias,
        };
        var qwenSilk = new QwenSilkConfig
        {
            HiddenSize = qwenConfig.HiddenSize,
            NumHiddenLayers = qwenConfig.NumHiddenLayers,
            NumAttentionHeads = qwenConfig.NumAttentionHeads,
            NumKeyValueHeads = qwenConfig.NumKeyValueHeads,
            IntermediateSize = qwenConfig.IntermediateSize,
            VocabSize = qwenConfig.VocabSize,
            MaxPositionEmbeddings = qwenConfig.MaxPositionEmbeddings,
            RmsNormEps = qwenConfig.RmsNormEps,
            RopeTheta = qwenConfig.RopeTheta,
        };

        Console.WriteLine("Synthesizing tensors...");
        var smolF32 = Qwen.SynthesizeTensors<float>(smolConfig);
        var qwenF32 = Qwen.SynthesizeTensors<float>(qwenConfig);
        Console.WriteLine("Tensors ready.");
        Console.WriteLine();

        string adapterPath = Path.Combine(Path.GetTempPath(), "nivara-lora-profile-1553-smol.json");
        WriteAllTargetsAdapter(adapterPath, rank: 8, alpha: 16f, smolConfig.NumHiddenLayers,
            smolConfig.HiddenSize,
            smolConfig.NumAttentionHeads * (smolConfig.HiddenSize / smolConfig.NumAttentionHeads),
            smolConfig.NumKeyValueHeads * (smolConfig.HiddenSize / smolConfig.NumAttentionHeads),
            smolConfig.IntermediateSize, "smollm");

        string qwenAdapterPath = Path.Combine(Path.GetTempPath(), "nivara-lora-profile-1553-qwen.json");
        WriteAllTargetsAdapter(qwenAdapterPath, rank: 8, alpha: 16f, qwenConfig.NumHiddenLayers,
            qwenConfig.HiddenSize,
            qwenConfig.NumAttentionHeads * (qwenConfig.HiddenSize / qwenConfig.NumAttentionHeads),
            qwenConfig.NumKeyValueHeads * (qwenConfig.HiddenSize / qwenConfig.NumAttentionHeads),
            qwenConfig.IntermediateSize, "qwen");

        var rows = new List<Row>();

        ProfileSmolLM(rows, smolSilk, smolF32, smolConfig, adapterPath, SilkWeightQuantization.None, "f32");
        ProfileSmolLM(rows, smolSilk, smolF32, smolConfig, adapterPath, SilkWeightQuantization.Int8Block32, "int8");

        ProfileQwen(rows, qwenSilk, qwenF32, qwenConfig, qwenAdapterPath, SilkWeightQuantization.None, "f32");
        ProfileQwen(rows, qwenSilk, qwenF32, qwenConfig, qwenAdapterPath, SilkWeightQuantization.Int8Block32, "int8");

        Console.WriteLine();
        Console.WriteLine("| Model | Base | LoRA | FlashDecode | Tok/s (profiled) | ms/tok | Dispatch/tok | Embed | QKV | RoPE | CacheCopy | Attn+O | MLP | Final+LM | Argmax |");
        Console.WriteLine("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
        foreach (var r in rows)
        {
            Console.WriteLine($"| {r.Model} | {r.Base} | {r.Lora} | {r.Flash} | {r.Profile.TokPerSec:F2} | {r.Profile.MsPerToken:F3} | {r.Profile.DispatchesPerToken:F1} | {Ms(r.Profile.EmbedMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.QkvMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.RotaryMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.CacheCopyMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.AttentionOProjMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.MlpMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.FinalNormLmHeadMs, r.Profile.TokenCount):F3} | {Ms(r.Profile.ArgmaxMs, r.Profile.TokenCount):F3} |");
        }

        Console.WriteLine();
        Console.WriteLine("Notes:");
        Console.WriteLine("- Synthetic weights, shape-driven profiling; absolute tok/s is not a production benchmark.");
        Console.WriteLine("- Profiling uses per-phase Finish sync (attribution mode), so tok/s is lower than steady-state decode.");
        Console.WriteLine("- LoRA = all 7 targets (Q,K,V,O,Gate,Up,Down), rank 8, alpha 16, fp32 A/B (A random, B zero-init common training init; kernels execute).");
        Console.WriteLine("- BF16 runner storage mode is not active in SmolLM/Qwen GPU runners (bf16Weights=false); bf16+LoRA composition is covered by op-level parity tests.");
        Console.WriteLine("- Profiling before adding specialized LoRA-aware int8/bf16 kernels; generic gemm_gemv_int8/gemm_int8 added for correctness.");
    }

    static double Ms(double total, int tokens) => tokens > 0 ? total / tokens : 0;

    record Row(string Model, string Base, string Lora, string Flash, SilkDecodeProfile Profile);

    static void ProfileSmolLM(List<Row> rows, SmolLMConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, LlamaConfig llama, string adapterPath, SilkWeightQuantization quant, string baseName)
    {
        ProfileSmolLMCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: false, flash: SilkFlashDecodeMode.Off);
        ProfileSmolLMCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: true, flash: SilkFlashDecodeMode.Off);
        ProfileSmolLMCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: true, flash: SilkFlashDecodeMode.On);
    }

    static void ProfileSmolLMCase(List<Row> rows, SmolLMConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, LlamaConfig llama, string adapterPath, SilkWeightQuantization quant, string baseName, bool lora, SilkFlashDecodeMode flash)
    {
        Console.WriteLine($"Profiling SmolLM base={baseName} lora={lora} flash={flash}...");
        using var session = new SilkSmolLMSession(config, tensors, enableQueueProfiling: false, quantization: quant, flashDecodeMode: flash, flashDecodeKvChunkSize: 256);
        if (lora) session.LoadAdapterBundle(adapterPath);
        var prompt = MakePrompt(llama.VocabSize, 64, 0x9E3779B9u);
        RunSmolLM(session, prompt, llama, 8);
        session.ProfilingEnabled = true;
        session.ResetDecodeProfile();
        RunSmolLM(session, prompt, llama, 16);
        var profile = session.GetDecodeProfile();
        session.ProfilingEnabled = false;
        rows.Add(new Row("SmolLM-135M", baseName, lora ? "all7/r8" : "none", flash == SilkFlashDecodeMode.On ? "on" : "off", profile));
        Console.WriteLine($"  {profile.TokPerSec:F2} tok/s, {profile.MsPerToken:F3} ms/tok, {profile.DispatchesPerToken:F1} dispatch/tok");
    }

    static void ProfileQwen(List<Row> rows, QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, LlamaConfig llama, string adapterPath, SilkWeightQuantization quant, string baseName)
    {
        ProfileQwenCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: false, flash: SilkFlashDecodeMode.Off);
        ProfileQwenCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: true, flash: SilkFlashDecodeMode.Off);
        ProfileQwenCase(rows, config, tensors, llama, adapterPath, quant, baseName, lora: true, flash: SilkFlashDecodeMode.On);
    }

    static void ProfileQwenCase(List<Row> rows, QwenSilkConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, LlamaConfig llama, string adapterPath, SilkWeightQuantization quant, string baseName, bool lora, SilkFlashDecodeMode flash)
    {
        Console.WriteLine($"Profiling Qwen base={baseName} lora={lora} flash={flash}...");
        using var session = new SilkQwenSession(config, tensors, enableQueueProfiling: false, quantization: quant, flashDecodeMode: flash, flashDecodeKvChunkSize: 256);
        if (lora) session.LoadAdapterBundle(adapterPath);
        var prompt = MakePrompt(llama.VocabSize, 64, 0x12345678u);
        RunQwen(session, prompt, llama, 8);
        session.ProfilingEnabled = true;
        session.ResetDecodeProfile();
        RunQwen(session, prompt, llama, 16);
        var profile = session.GetDecodeProfile();
        session.ProfilingEnabled = false;
        rows.Add(new Row("Qwen2.5-0.5B", baseName, lora ? "all7/r8" : "none", flash == SilkFlashDecodeMode.On ? "on" : "off", profile));
        Console.WriteLine($"  {profile.TokPerSec:F2} tok/s, {profile.MsPerToken:F3} ms/tok, {profile.DispatchesPerToken:F1} dispatch/tok");
    }

    static int[] MakePrompt(int vocab, int len, uint seed)
    {
        var p = new int[len];
        uint rng = seed;
        for (int i = 0; i < len; i++)
        {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            p[i] = (int)(rng % (uint)vocab);
        }
        return p;
    }

    static void RunSmolLM(SilkSmolLMSession session, int[] prompt, LlamaConfig config, int maxNewTokens)
    {
        session.ResetCache();
        int next = session.ForwardPrefillArgmax(prompt);
        int pos = prompt.Length;
        for (int i = 0; i < maxNewTokens; i++)
        {
            if (next == config.EosTokenId) break;
            next = session.ForwardCachedArgmax(next, pos++);
        }
    }

    static void RunQwen(SilkQwenSession session, int[] prompt, LlamaConfig config, int maxNewTokens)
    {
        session.ResetCache();
        int next = session.ForwardPrefillArgmax(prompt);
        int pos = prompt.Length;
        for (int i = 0; i < maxNewTokens; i++)
        {
            if (next == config.EosTokenId) break;
            next = session.ForwardCachedArgmax(next, pos++);
        }
    }

    static void WriteAllTargetsAdapter(string path, int rank, float alpha, int numLayers, int hidden, int qDim, int kvDim, int inter, string model)
    {
        var targets = new[] { "Q", "K", "V", "O", "Gate", "Up", "Down" };
        var entries = new List<object>();
        int index = 0;
        uint rng = 0xC0FFEEu;
        for (int layer = 0; layer < numLayers; layer++)
        {
            foreach (var t in targets)
            {
                (int inF, int outF) = t switch
                {
                    "Q" => (hidden, qDim),
                    "K" => (hidden, kvDim),
                    "V" => (hidden, kvDim),
                    "O" => (qDim, hidden),
                    "Gate" => (hidden, inter),
                    "Up" => (hidden, inter),
                    "Down" => (inter, hidden),
                    _ => throw new InvalidOperationException(t)
                };
                float[] a = MakeLoraData(inF * rank, ref rng, 0.01f);
                float[] b = MakeLoraData(rank * outF, ref rng, 0.0f);
                entries.Add(new
                {
                    index,
                    layer,
                    target = t,
                    aShape = new[] { inF, rank },
                    bShape = new[] { rank, outF },
                    a = Convert.ToBase64String(MemoryMarshal.AsBytes(a.AsSpan())),
                    b = Convert.ToBase64String(MemoryMarshal.AsBytes(b.AsSpan())),
                });
                index++;
            }
        }

        var bundle = new
        {
            format = LoraSftAdapterBundle.FormatId,
            baseModelId = model,
            template = "synthetic",
            rank,
            alpha,
            targets = "q,k,v,o,gate,up,down",
            trainableParams = entries.Count * rank * 2,
            adapters = entries,
        };
        var json = System.Text.Json.JsonSerializer.Serialize(bundle, new System.Text.Json.JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(path, json);
    }

    static float[] MakeLoraData(int len, ref uint rng, float scale)
    {
        var data = new float[len];
        for (int i = 0; i < len; i++)
        {
            rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
            float u = (rng / (float)uint.MaxValue) * 2f - 1f;
            data[i] = u * scale;
        }
        return data;
    }
}

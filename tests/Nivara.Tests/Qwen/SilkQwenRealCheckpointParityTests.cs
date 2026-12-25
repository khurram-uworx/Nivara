using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using Nivara.Samples.Inference;
using Nivara.Silk;
using NUnit.Framework;
using System.Numerics;

namespace Nivara.Tests.Qwen;

/// <summary>
/// Real-checkpoint CPU &lt;-&gt; Silk parity gates for Qwen claimed NivaraInference modes/configs (issue #1861).
/// GPU-gated and checkpoint-gated: ignores cleanly when OpenCL/checkpoints are absent.
/// Covers f32 + BF16/native precision, flash-decode off/on + kv-chunk, INT8/INT4 opt-in, and greedy generation parity.
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkQwenRealCheckpointParityTests
{
    const int MaxNewTokens = 8;
    const float LogitToleranceScale = 2e-3f; // real-checkpoint/device accumulation bound; tighten with captured evidence.

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping real-checkpoint Silk parity test. {ex.GetType().Name}: {ex.Message}"); }
    }

    static (LlamaConfig Config, int[] PromptIds, Dictionary<string, (float[] Data, int[] Shape)> F32Tensors) LoadF32()
    {
        Nivara.Tests.Inference.QwenCheckpoint.RequireCheckpoint();
        var config = LlamaConfig.FromJson(File.ReadAllText(Nivara.Tests.Inference.QwenCheckpoint.ConfigPath));
        var tokenizer = new Gpt2BpeTokenizer(
            Nivara.Tests.Inference.QwenCheckpoint.VocabPath,
            Nivara.Tests.Inference.QwenCheckpoint.MergesPath,
            tokenizerJsonPath: Nivara.Tests.Inference.QwenCheckpoint.TokenizerJsonPath);
        int[] promptIds = tokenizer.Encode("What is the capital of France?").ToArray();
        var tensors = SafeTensorsLoader.Read<float>(Nivara.Tests.Inference.QwenCheckpoint.ModelPath);
        return (config, promptIds, tensors);
    }

    static (LlamaConfig Config, int[] PromptIds, Dictionary<string, (BFloat16[] Data, int[] Shape)> Bf16Tensors) LoadBf16()
    {
        Nivara.Tests.Inference.QwenCheckpoint.RequireCheckpoint();
        var config = LlamaConfig.FromJson(File.ReadAllText(Nivara.Tests.Inference.QwenCheckpoint.ConfigPath));
        var tokenizer = new Gpt2BpeTokenizer(
            Nivara.Tests.Inference.QwenCheckpoint.VocabPath,
            Nivara.Tests.Inference.QwenCheckpoint.MergesPath,
            tokenizerJsonPath: Nivara.Tests.Inference.QwenCheckpoint.TokenizerJsonPath);
        int[] promptIds = tokenizer.Encode("What is the capital of France?").ToArray();
        var tensors = SafeTensorsLoader.Read<BFloat16>(Nivara.Tests.Inference.QwenCheckpoint.ModelPath);
        return (config, promptIds, tensors);
    }

    static QwenSilkConfig ToSilkConfig(LlamaConfig config) => QwenTestWeights.ToSilkConfig(config, config.MaxPositionEmbeddings);

    static int[] GreedyCpu<TModel, TWeight>(LlamaForCausalLM<TModel, TWeight> model, LlamaConfig config, int[] promptIds, int maxNewTokens)
        where TModel : struct, IFloatingPointIeee754<TModel>
        where TWeight : struct, IFloatingPointIeee754<TWeight>
        => QwenHelpers.Generate(model, config, promptIds, maxNewTokens, useKvCache: true).ToArray();

    static int[] GreedySilk(SilkQwenSession session, LlamaConfig config, int[] promptIds, int maxNewTokens)
        => QwenHelpers.GenerateSilk(session, config, promptIds, maxNewTokens, useKvCache: true).ToArray();

    static void AssertLogitsClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string context, float? toleranceScale = null)
    {
        float tol = toleranceScale ?? LogitToleranceScale;
        Assert.That(actual.Length, Is.EqualTo(expected.Length), $"{context}: vocab length");
        float maxAbs = 0f;
        float scale = 1f;
        for (int i = 0; i < expected.Length; i++)
        {
            maxAbs = MathF.Max(maxAbs, MathF.Abs(actual[i] - expected[i]));
            scale = MathF.Max(scale, 1f + MathF.Abs(expected[i]));
        }
        TestContext.Progress.WriteLine($"{context}: maxAbs={maxAbs:E6} scale={scale:E6} ratio={maxAbs / scale:E6} tol={(tol * scale):E6} (tolScale={tol:E3})");
        Assert.That(maxAbs, Is.LessThanOrEqualTo(tol * scale),
            $"{context}: maxAbs={maxAbs:E3} scale={scale:E3} tol={(tol * scale):E3}");
    }

    static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    [Test]
    public void RealCheckpoint_F32_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = SilkQwenSession.Open(ToSilkConfig(config), tensors);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "F32 real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_F32_PrefillLogits_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        var cpuLogits = cpuModel.Forward(promptIds);
        cpuLogits.Data.TryGetSpan(out var cpuSpan);
        var cpuLast = cpuSpan.Slice((promptIds.Length - 1) * config.VocabSize, config.VocabSize).ToArray();

        using var session = SilkQwenSession.Open(ToSilkConfig(config), tensors);
        var silkLast = session.ForwardPrefill(promptIds);

        Assert.That(ArgMax(silkLast), Is.EqualTo(ArgMax(cpuLast)), "F32 prefill argmax");
        AssertLogitsClose(silkLast, cpuLast, "F32 prefill logits");
    }

    [Test]
    public void RealCheckpoint_Bf16Native_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadBf16();

        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, tensors);
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = SilkQwenSession.Open(ToSilkConfig(config), tensors);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "BF16/native real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_F32_FlashDecodeOn_KvChunk64_MatchesOff()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        using var off = SilkQwenSession.Open(ToSilkConfig(config), tensors, enableQueueProfiling: false, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        using var on = SilkQwenSession.Open(ToSilkConfig(config), tensors, enableQueueProfiling: false, flashDecodeMode: SilkFlashDecodeMode.On, flashDecodeKvChunkSize: 64);

        int[] offIds = GreedySilk(off, config, promptIds, MaxNewTokens);
        int[] onIds = GreedySilk(on, config, promptIds, MaxNewTokens);

        Assert.That(onIds, Is.EqualTo(offIds), "FlashDecode On (kvChunk=64) must match Off for real-checkpoint Qwen");
    }

    [Test]
    public void RealCheckpoint_F32_FlashDecodeOn_KvChunk256_MatchesOff()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        using var off = SilkQwenSession.Open(ToSilkConfig(config), tensors, enableQueueProfiling: false, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        using var on = SilkQwenSession.Open(ToSilkConfig(config), tensors, enableQueueProfiling: false, flashDecodeMode: SilkFlashDecodeMode.On, flashDecodeKvChunkSize: 256);

        int[] offIds = GreedySilk(off, config, promptIds, MaxNewTokens);
        int[] onIds = GreedySilk(on, config, promptIds, MaxNewTokens);

        Assert.That(onIds, Is.EqualTo(offIds), "FlashDecode On (kvChunk=256) must match Off for real-checkpoint Qwen");
    }

    [Test]
    public void RealCheckpoint_Int8_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.QuantizeWeightsToInt8();
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int8Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "INT8 real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_Int8_PrefillLogits_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.QuantizeWeightsToInt8();
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<float>(config.NumHiddenLayers, kvWidth, initialCapacity: promptIds.Length + MaxNewTokens);
        var cpuLogits = cpuModel.ForwardPrefill(promptIds, cache);
        cpuLogits.Data.TryGetSpan(out var cpuSpan);
        var cpuLast = cpuSpan.Slice(0, config.VocabSize).ToArray();

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int8Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        var silkLast = session.ForwardPrefill(promptIds);

        Assert.That(ArgMax(silkLast), Is.EqualTo(ArgMax(cpuLast)), "INT8 prefill argmax");
        // Wider than default LogitToleranceScale: INT8 block-32 prefill logits show device-accumulation drift
        // while argmax/greedy remain exact (same drift observed for F32+INT8 and BF16+INT8 on this device).
        // CPU INT8 MatMulTransposedB now uses flat full-K scalar accumulation matching Silk gemm_int8 structure (#2039);
        // remaining drift is device-side prefill GEMM accumulation/order on this OpenCL device (not CPU-side), so bound is kept.
        // Re-measured after #2039 fix on Intel Ultra 2 / OpenCL 3.0 NEO (32.0.101.8991), 2026-12-25 (#2042): SmolLM maxAbs=0.308 scale=27.4 ratio=1.13%, Qwen maxAbs=0.623 scale=18.3 ratio=3.41% (4e-2 bound).
        AssertLogitsClose(silkLast, cpuLast, "INT8 prefill logits", toleranceScale: 4e-2f);
    }

    [Test]
    public void RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.QuantizeWeightsToInt4();
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int4Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "INT4 real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_Int4_PrefillLogits_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadF32();

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.QuantizeWeightsToInt4();
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<float>(config.NumHiddenLayers, kvWidth, initialCapacity: promptIds.Length + MaxNewTokens);
        var cpuLogits = cpuModel.ForwardPrefill(promptIds, cache);
        cpuLogits.Data.TryGetSpan(out var cpuSpan);
        var cpuLast = cpuSpan.Slice(0, config.VocabSize).ToArray();

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int4Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        var silkLast = session.ForwardPrefill(promptIds);

        Assert.That(ArgMax(silkLast), Is.EqualTo(ArgMax(cpuLast)), "INT4 prefill argmax");
        AssertLogitsClose(silkLast, cpuLast, "INT4 prefill logits");
    }

    [Test]
    public void RealCheckpoint_Bf16_Int8_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadBf16();

        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, tensors);
        cpuModel.QuantizeWeightsToInt8();
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int8Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "BF16+INT8 real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_Bf16_Int8_PrefillLogits_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadBf16();

        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, tensors);
        cpuModel.QuantizeWeightsToInt8();
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<float>(config.NumHiddenLayers, kvWidth, initialCapacity: promptIds.Length + MaxNewTokens);
        var cpuLogits = cpuModel.ForwardPrefill(promptIds, cache);
        cpuLogits.Data.TryGetSpan(out var cpuSpan);
        var cpuLast = cpuSpan.Slice(0, config.VocabSize).ToArray();

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int8Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        var silkLast = session.ForwardPrefill(promptIds);

        Assert.That(ArgMax(silkLast), Is.EqualTo(ArgMax(cpuLast)), "BF16+INT8 prefill argmax");
        // Wider than default LogitToleranceScale: INT8 block-32 prefill logits show device-accumulation drift
        // while argmax/greedy remain exact (same drift observed for F32+INT8 and BF16+INT8 on this device).
        // CPU INT8 MatMulTransposedB now uses flat full-K scalar accumulation matching Silk gemm_int8 structure (#2039);
        // remaining drift is device-side prefill GEMM accumulation/order on this OpenCL device (not CPU-side), so bound is kept.
        // Re-measured after #2039 fix on Intel Ultra 2 / OpenCL 3.0 NEO (32.0.101.8991), 2026-12-25 (#2042): SmolLM maxAbs=0.308 scale=27.4 ratio=1.13%, Qwen maxAbs=0.623 scale=18.3 ratio=3.41% (4e-2 bound).
        AssertLogitsClose(silkLast, cpuLast, "BF16+INT8 prefill logits", toleranceScale: 4e-2f);
    }

    [Test]
    public void RealCheckpoint_Bf16_Int4_GreedyDecode_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadBf16();

        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, tensors);
        cpuModel.QuantizeWeightsToInt4();
        int[] cpu = GreedyCpu(cpuModel, config, promptIds, MaxNewTokens);

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int4Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        int[] silk = GreedySilk(session, config, promptIds, MaxNewTokens);

        Assert.That(silk, Is.EqualTo(cpu), "BF16+INT4 real-checkpoint Qwen greedy tokens CPU<->Silk");
    }

    [Test]
    public void RealCheckpoint_Bf16_Int4_PrefillLogits_CpuMatchesSilk()
    {
        RequireOpenCl();
        var (config, promptIds, tensors) = LoadBf16();

        var cpuModel = LlamaLoader.Load<float, BFloat16>(config, tensors);
        cpuModel.QuantizeWeightsToInt4();
        int kvWidth = config.NumKeyValueHeads * (config.HiddenSize / config.NumAttentionHeads);
        using var cache = new LlamaKVCache<float>(config.NumHiddenLayers, kvWidth, initialCapacity: promptIds.Length + MaxNewTokens);
        var cpuLogits = cpuModel.ForwardPrefill(promptIds, cache);
        cpuLogits.Data.TryGetSpan(out var cpuSpan);
        var cpuLast = cpuSpan.Slice(0, config.VocabSize).ToArray();

        using var session = new SilkQwenSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, quantization: SilkWeightQuantization.Int4Block32, flashDecodeMode: SilkFlashDecodeMode.Off, flashDecodeKvChunkSize: 256);
        var silkLast = session.ForwardPrefill(promptIds);

        Assert.That(ArgMax(silkLast), Is.EqualTo(ArgMax(cpuLast)), "BF16+INT4 prefill argmax");
        AssertLogitsClose(silkLast, cpuLast, "BF16+INT4 prefill logits");
    }
}

using Nivara.AI;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Nn.Functional;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Silk;
using NUnit.Framework;
using System.Collections;
using System.Reflection;

namespace Nivara.Tests.Gpu;

[TestFixture]
[Category("Gpu")]
public sealed class SilkLlamaLoRATrainerParityTests
{
    [Test]
    public void Forward_SyntheticWeights_LoraQv_MatchesCpu()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] prompt = [1, 2, 3, 4];
        const int rank = 4;
        const float alpha = 8f;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);

        var cpuLogits = cpuModel.Forward(prompt).Data.ToArray();
        var silkLogits = silk.Forward(prompt);

        int seqLen = prompt.Length;
        Assert.That(silkLogits.Length, Is.EqualTo(seqLen * config.VocabSize));

        Assert.That(ArgMaxLast(silkLogits, seqLen, config.VocabSize),
            Is.EqualTo(ArgMaxLast(cpuLogits, seqLen, config.VocabSize)), "Last-token argmax mismatch");

        float maxAbs = MaxAbsDiff(cpuLogits, silkLogits);
        float scale = MaxAbs(cpuLogits) + 1f;
        Assert.That(maxAbs / scale, Is.LessThanOrEqualTo(1.5e-3f),
            $"Max abs diff {maxAbs}, scale {scale}, rel {maxAbs / scale}");
    }

    [Test]
    public void BackwardPromptMaskedCE_LoraQv_GradsMatchCpu()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);
        ZeroCpuLoraGrads(cpuModel);
        silk.ZeroLoraGradients();

        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            loss.Backward();
            cpuLoss = loss.Data.ToArray()[0];
        }

        silk.Forward(input);
        var (silkLoss, valid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        silk.BackwardTransformerBlocks(input.Length);

        Assert.That(valid, Is.EqualTo(3));
        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(1.5e-3f * (MathF.Abs(cpuLoss) + 1f)),
            $"Loss mismatch: cpu={cpuLoss}, silk={silkLoss}");

        AssertLoraGradsMatch(cpuModel, silk, config.NumHiddenLayers);
    }

    [Test]
    public void ForwardAndBackward_SmallChunkVocab_MatchesCpu()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;
        int chunkVocab = Math.Max(1, config.VocabSize / 3) | 1; // odd, not aligned to vocab

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, chunkVocab: chunkVocab);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);
        ZeroCpuLoraGrads(cpuModel);
        silk.ZeroLoraGradients();

        var cpuLogits = cpuModel.Forward(input).Data.ToArray();
        var silkLogits = silk.Forward(input);
        Assert.That(ArgMaxLast(silkLogits, input.Length, config.VocabSize),
            Is.EqualTo(ArgMaxLast(cpuLogits, input.Length, config.VocabSize)), "Last-token argmax mismatch");
        float maxAbs = MaxAbsDiff(cpuLogits, silkLogits);
        float scale = MaxAbs(cpuLogits) + 1f;
        Assert.That(maxAbs / scale, Is.LessThanOrEqualTo(1.5e-3f),
            $"Max abs diff {maxAbs}, scale {scale}, rel {maxAbs / scale}");

        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            loss.Backward();
            cpuLoss = loss.Data.ToArray()[0];
        }

        silk.Forward(input);
        var (silkLoss, valid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        silk.BackwardTransformerBlocks(input.Length);

        Assert.That(valid, Is.EqualTo(3));
        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(1.5e-3f * (MathF.Abs(cpuLoss) + 1f)),
            $"Loss mismatch: cpu={cpuLoss}, silk={silkLoss}");
        AssertLoraGradsMatch(cpuModel, silk, config.NumHiddenLayers);
    }

    static SilkLlamaLoRATrainer CreateSilkTrainer(SilkRuntime runtime, LlamaConfig config, Dictionary<string, (float[] Data, int[] Shape)> tensors, int rank, float alpha, SilkLlamaLoRATarget targets, int maxSeqLen = 16, int chunkVocab = 8192, SilkWeightQuantization quantization = SilkWeightQuantization.None)
    {
        var silk = new SilkLlamaLoRATrainer(runtime, new SilkLlamaLoRATrainer.Options(
            VocabSize: config.VocabSize,
            HiddenDim: config.HiddenSize,
            IntermediateDim: config.IntermediateSize,
            NumLayers: config.NumHiddenLayers,
            NumHeads: config.NumAttentionHeads,
            NumKvHeads: config.NumKeyValueHeads,
            MaxSeqLen: maxSeqLen,
            RmsNormEps: config.RmsNormEps,
            RopeTheta: config.RopeTheta,
            Rank: rank,
            Alpha: alpha,
            Targets: targets,
            ChunkVocab: chunkVocab,
            Quantization: quantization));
        silk.UploadBaseWeights(tensors);
        return silk;
    }

    static void AssertLoraGradsMatch(LlamaForCausalLM<float, float> cpu, SilkLlamaLoRATrainer silk, int layers, float relTol = 3e-2f)
    {
        var cpuLayers = GetCpuLayers(cpu);
        int li = 0;
        foreach (var cpuLayer in cpuLayers)
        {
            var attn = cpuLayer.GetType().GetProperty("Attention")!.GetValue(cpuLayer)!;
            CompareAdapterGrad(attn, "QAdapter", silk, li, SilkLlamaLoRATarget.Q, relTol);
            CompareAdapterGrad(attn, "KAdapter", silk, li, SilkLlamaLoRATarget.K, relTol);
            CompareAdapterGrad(attn, "VAdapter", silk, li, SilkLlamaLoRATarget.V, relTol);
            CompareAdapterGrad(attn, "OAdapter", silk, li, SilkLlamaLoRATarget.O, relTol);
            CompareAdapterGrad(cpuLayer, "GateAdapter", silk, li, SilkLlamaLoRATarget.Gate, relTol);
            CompareAdapterGrad(cpuLayer, "UpAdapter", silk, li, SilkLlamaLoRATarget.Up, relTol);
            CompareAdapterGrad(cpuLayer, "DownAdapter", silk, li, SilkLlamaLoRATarget.Down, relTol);
            li++;
        }
        Assert.That(li, Is.EqualTo(layers));
    }

    static void CompareAdapterGrad(object owner, string prop, SilkLlamaLoRATrainer silk, int layer, SilkLlamaLoRATarget target, float relTol)
    {
        var adapter = owner.GetType().GetProperty(prop)!.GetValue(owner);
        if (adapter is null) return;
        var (aGrad, bGrad) = GetAdapterGrads(adapter);
        var (silkGA, silkGB) = silk.DownloadLoraGrads(layer, target);
        float aRel = MaxAbsDiff(aGrad, silkGA) / (MaxAbs(aGrad) + 1e-6f);
        float bRel = MaxAbsDiff(bGrad, silkGB) / (MaxAbs(bGrad) + 1e-6f);
        Assert.That(aRel, Is.LessThanOrEqualTo(relTol), $"Layer {layer} {target} GradA rel diff {aRel} (maxAbs={MaxAbsDiff(aGrad, silkGA)})");
        Assert.That(bRel, Is.LessThanOrEqualTo(relTol), $"Layer {layer} {target} GradB rel diff {bRel} (maxAbs={MaxAbsDiff(bGrad, silkGB)})");
    }

    static void CopyCpuLoraToSilk(LlamaForCausalLM<float, float> cpu, SilkLlamaLoRATrainer silk, int layers)
    {
        var cpuLayers = GetCpuLayers(cpu);
        int li = 0;
        foreach (var cpuLayer in cpuLayers)
        {
            var attn = cpuLayer.GetType().GetProperty("Attention")!.GetValue(cpuLayer)!;
            CopyAdapter(attn, "QAdapter", silk, li, SilkLlamaLoRATarget.Q);
            CopyAdapter(attn, "KAdapter", silk, li, SilkLlamaLoRATarget.K);
            CopyAdapter(attn, "VAdapter", silk, li, SilkLlamaLoRATarget.V);
            CopyAdapter(attn, "OAdapter", silk, li, SilkLlamaLoRATarget.O);
            CopyAdapter(cpuLayer, "GateAdapter", silk, li, SilkLlamaLoRATarget.Gate);
            CopyAdapter(cpuLayer, "UpAdapter", silk, li, SilkLlamaLoRATarget.Up);
            CopyAdapter(cpuLayer, "DownAdapter", silk, li, SilkLlamaLoRATarget.Down);
            li++;
        }
        Assert.That(li, Is.EqualTo(layers));
    }

    static void CopyAdapter(object owner, string prop, SilkLlamaLoRATrainer silk, int layer, SilkLlamaLoRATarget target)
    {
        var adapter = owner.GetType().GetProperty(prop)!.GetValue(owner);
        if (adapter is null) return;
        var (aData, bData) = GetAdapterData(adapter);
        silk.SetLoraWeights(layer, target, aData, bData);
    }

    static void ZeroCpuLoraGrads(LlamaForCausalLM<float, float> cpu)
    {
        foreach (var cpuLayer in GetCpuLayers(cpu))
        {
            var attn = cpuLayer.GetType().GetProperty("Attention")!.GetValue(cpuLayer)!;
            ZeroAdapterGrad(attn, "QAdapter");
            ZeroAdapterGrad(attn, "KAdapter");
            ZeroAdapterGrad(attn, "VAdapter");
            ZeroAdapterGrad(attn, "OAdapter");
            ZeroAdapterGrad(cpuLayer, "GateAdapter");
            ZeroAdapterGrad(cpuLayer, "UpAdapter");
            ZeroAdapterGrad(cpuLayer, "DownAdapter");
        }
    }

    static void ZeroAdapterGrad(object owner, string prop)
    {
        var adapter = owner.GetType().GetProperty(prop)!.GetValue(owner);
        if (adapter is null) return;
        var aTensor = GetParamTensor(adapter, "A");
        var bTensor = GetParamTensor(adapter, "B");
        aTensor.GetType().GetMethod("ZeroGrad")!.Invoke(aTensor, null);
        bTensor.GetType().GetMethod("ZeroGrad")!.Invoke(bTensor, null);
    }

    static (float[] A, float[] B) GetAdapterData(object adapter)
    {
        var aTensor = GetParamTensor(adapter, "A");
        var bTensor = GetParamTensor(adapter, "B");
        return (GetTensorData(aTensor), GetTensorData(bTensor));
    }

    static (float[] A, float[] B) GetAdapterGrads(object adapter)
    {
        var aTensor = GetParamTensor(adapter, "A");
        var bTensor = GetParamTensor(adapter, "B");
        return (GetTensorGrad(aTensor), GetTensorGrad(bTensor));
    }

    static object GetParamTensor(object adapter, string paramName)
    {
        var param = adapter.GetType().GetProperty(paramName)!.GetValue(adapter)!;
        return param.GetType().GetProperty("Tensor")!.GetValue(param)!;
    }

    static float[] GetTensorData(object tensor) => ((IEnumerable<float>)tensor.GetType().GetProperty("Data")!.GetValue(tensor)!).ToArray();
    static float[] GetTensorGrad(object tensor)
    {
        var grad = tensor.GetType().GetProperty("Grad")?.GetValue(tensor);
        if (grad is float[] fa) return fa;
        if (grad is IEnumerable<float> ef) return ef.ToArray();
        throw new InvalidOperationException("Could not read tensor grad as float array.");
    }

    static IEnumerable GetCpuLayers(LlamaForCausalLM<float, float> cpu)
    {
        var field = cpu.GetType().GetField("layers", BindingFlags.NonPublic | BindingFlags.Instance);
        if (field?.GetValue(cpu) is IEnumerable e) return e;
        throw new InvalidOperationException("Could not access CPU model layers.");
    }

    static int ArgMaxLast(float[] data, int seqLen, int vocab)
    {
        int off = (seqLen - 1) * vocab;
        int best = 0;
        for (int i = 1; i < vocab; i++)
            if (data[off + i] > data[off + best]) best = i;
        return best;
    }

    static float MaxAbsDiff(float[] a, float[] b)
    {
        float m = 0;
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++) m = MathF.Max(m, MathF.Abs(a[i] - b[i]));
        return m;
    }

    static float MaxAbs(float[] a)
    {
        float m = 0;
        for (int i = 0; i < a.Length; i++) m = MathF.Max(m, MathF.Abs(a[i]));
        return m;
    }

    [Test]
    public void TrainStep_LoraQv_AdamStepMatchesCpu()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;
        const float lr = 1e-3f;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        var cpuAdapters = cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);
        var opt = new Nivara.AutoDiff.Optimizer.AdamW<float>(lr);
        foreach (var a in cpuAdapters) opt.AddParameterGroup(new[] { a.A, a.B });

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);

        // CPU one step
        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            opt.ZeroGrad();
            loss.Backward();
            opt.Step();
            cpuLoss = loss.Data.ToArray()[0];
        }

        float silkLoss = silk.TrainStep(input, labels, lr);

        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(1.5e-3f * (MathF.Abs(cpuLoss) + 1f)),
            $"Loss mismatch: cpu={cpuLoss}, silk={silkLoss}");

        // Compare updated LoRA weights
        var cpuLayers = GetCpuLayers(cpuModel);
        int li = 0;
        foreach (var cpuLayer in cpuLayers)
        {
            var attn = cpuLayer.GetType().GetProperty("Attention")!.GetValue(cpuLayer)!;
            CompareAdapterData(attn, "QAdapter", silk, li, SilkLlamaLoRATarget.Q);
            CompareAdapterData(attn, "VAdapter", silk, li, SilkLlamaLoRATarget.V);
            li++;
        }
    }

    static void CompareAdapterData(object attn, string prop, SilkLlamaLoRATrainer silk, int layer, SilkLlamaLoRATarget target)
    {
        var adapter = attn.GetType().GetProperty(prop)!.GetValue(attn);
        if (adapter is null) return;
        var (aData, bData) = GetAdapterData(adapter);
        var (silkA, silkB) = silk.DownloadLoraWeights(layer, target);
        float aRel = MaxAbsDiff(aData, silkA) / (MaxAbs(aData) + 1e-6f);
        float bRel = MaxAbsDiff(bData, silkB) / (MaxAbs(bData) + 1e-6f);
        Assert.That(aRel, Is.LessThanOrEqualTo(3e-2f), $"Layer {layer} {target} A rel diff {aRel}");
        Assert.That(bRel, Is.LessThanOrEqualTo(3e-2f), $"Layer {layer} {target} B rel diff {bRel}");
    }

    [Test]
    public void AdapterBundle_RoundTrip_PreservesWeights()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        const int rank = 4;
        const float alpha = 8f;
        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);
        using var silk2 = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);

        int inF = config.HiddenSize;
        int outF = config.HiddenSize;
        var a = Enumerable.Range(0, inF * rank).Select(i => (i % 13 - 6) * 0.01f).ToArray();
        var b = Enumerable.Range(0, rank * outF).Select(i => (i % 7 - 3) * 0.02f).ToArray();
        silk.SetLoraWeights(0, SilkLlamaLoRATarget.Q, a, b);

        var path = Path.Combine(Path.GetTempPath(), $"nivara-lora-bundle-{Guid.NewGuid():N}.json");
        try
        {
            silk.SaveAdapterBundle(path, "qwen2.5-0.5b-instruct", "qwen");
            silk2.LoadAdapterBundle(path);
            var (a2, b2) = silk2.DownloadLoraWeights(0, SilkLlamaLoRATarget.Q);
            Assert.That(MaxAbsDiff(a, a2), Is.EqualTo(0f));
            Assert.That(MaxAbsDiff(b, b2), Is.EqualTo(0f));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void AdapterBundle_LoadsIntoCpuModel_PreservesWeights()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        const int rank = 4;
        const float alpha = 8f;
        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);

        int inF = config.HiddenSize;
        int outF = config.HiddenSize;
        var a = Enumerable.Range(0, inF * rank).Select(i => (i % 13 - 6) * 0.01f).ToArray();
        var b = Enumerable.Range(0, rank * outF).Select(i => (i % 7 - 3) * 0.02f).ToArray();
        silk.SetLoraWeights(0, SilkLlamaLoRATarget.Q, a, b);

        var path = Path.Combine(Path.GetTempPath(), $"nivara-lora-bundle-{Guid.NewGuid():N}.json");
        try
        {
            silk.SaveAdapterBundle(path, "qwen2.5-0.5b-instruct", "qwen");

            // Load into a CPU model via the canonical adapter artifact.
            var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
            var artifact = Nivara.AI.LoraAdapterIO.Load(path);
            var targets = ParseCpuTargets(artifact.Manifest.Targets);
            var cpuAdapters = cpuModel.AttachLora(targets, artifact.Manifest.Rank, artifact.Manifest.Alpha);
            Nivara.AI.LoraCpuApplier.Apply(cpuAdapters, artifact);
            Assert.That(artifact.Slots.Count, Is.EqualTo(cpuAdapters.Count));

            // Verify the CPU adapter weights match the original Silk weights for layer 0 Q.
            var (cpuA, cpuB) = (GetTensorData(cpuAdapters[0].A.Tensor), GetTensorData(cpuAdapters[0].B.Tensor));
            Assert.That(MaxAbsDiff(cpuA, a), Is.EqualTo(0f));
            Assert.That(MaxAbsDiff(cpuB, b), Is.EqualTo(0f));
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    [Test]
    public void ForwardAndGrads_SmolLMShape_AllTargets_MatchesCpu()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA parity verification."); }

        var (tensors, smolConfig) = Nivara.Tests.SmolLM.SmolLMTestWeights.Synthesize(seed: 1234);
        var config = new LlamaConfig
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
            TieWordEmbeddings = true,
            HiddenAct = "silu",
            AttentionBias = smolConfig.AttentionBias,
        };

        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;
        var cpuTargets = LlamaLoRATarget.Q | LlamaLoRATarget.K | LlamaLoRATarget.V | LlamaLoRATarget.O | LlamaLoRATarget.FFN;
        var silkTargets = SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.K | SilkLlamaLoRATarget.V | SilkLlamaLoRATarget.O | SilkLlamaLoRATarget.FFN;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(cpuTargets, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, silkTargets);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);
        ZeroCpuLoraGrads(cpuModel);
        silk.ZeroLoraGradients();

        var cpuLogits = cpuModel.Forward(input).Data.ToArray();
        var silkLogits = silk.Forward(input);
        Assert.That(ArgMaxLast(silkLogits, input.Length, config.VocabSize),
            Is.EqualTo(ArgMaxLast(cpuLogits, input.Length, config.VocabSize)));
        Assert.That(MaxAbsDiff(cpuLogits, silkLogits) / (MaxAbs(cpuLogits) + 1f), Is.LessThanOrEqualTo(2e-3f));

        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            loss.Backward();
            cpuLoss = loss.Data.ToArray()[0];
        }

        silk.Forward(input);
        var (silkLoss, _) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        silk.BackwardTransformerBlocks(input.Length);

        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(2e-3f * (MathF.Abs(cpuLoss) + 1f)));
        AssertLoraGradsMatch(cpuModel, silk, config.NumHiddenLayers, relTol: 5e-2f);
    }

    [Test]
    [Explicit("Real-checkpoint parity smoke (small batch): forward+prompt-masked loss parity on real weights. CPU backward/step is too slow on 0.5B-class CPU AutoDiff; grad/step parity is covered by synthetic GPU tests. Requires OpenCL and local checkpoint.")]
    public void RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke()
    {
        var modelDir = ResolveModelDir("qwen2.5-0.5b-instruct");
        if (modelDir is null)
            Assert.Ignore("Qwen2.5-0.5B-Instruct checkpoint not found under samples/data; skipping real-checkpoint parity smoke.");
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping real-checkpoint Silk Llama LoRA parity smoke."); }

        var (config, tensors) = LoadRealCheckpoint(modelDir);
        int[] input = [1, 2, 3, 4];
        int[] labels = [-100, -100, -100, 4];
        const int rank = 4;
        const float alpha = 8f;
        const int maxSeqLen = 16;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, maxSeqLen);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);

        var cpuLogits = cpuModel.Forward(input).Data.ToArray();
        var silkLogits = silk.Forward(input);
        Assert.That(ArgMaxLast(silkLogits, input.Length, config.VocabSize),
            Is.EqualTo(ArgMaxLast(cpuLogits, input.Length, config.VocabSize)), "Qwen real-checkpoint last-token argmax mismatch");
        Assert.That(MaxAbsDiff(cpuLogits, silkLogits) / (MaxAbs(cpuLogits) + 1f), Is.LessThanOrEqualTo(1.5e-3f),
            "Qwen real-checkpoint forward rel diff exceeded tolerance");

        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            cpuLoss = loss.Data.ToArray()[0];
        }

        silk.Forward(input);
        var (silkLoss, valid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        Assert.That(valid, Is.EqualTo(1));
        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(2e-3f * (MathF.Abs(cpuLoss) + 1f)),
            $"Qwen real-checkpoint loss mismatch: cpu={cpuLoss}, silk={silkLoss}");

        cpuModel.Dispose();
    }

    [Test]
    [Explicit("Real-checkpoint parity smoke (small batch): forward+prompt-masked loss parity on real weights. CPU backward/step is too slow on 0.5B-class CPU AutoDiff; grad/step parity is covered by synthetic GPU tests. Requires OpenCL and local checkpoint.")]
    public void RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke()
    {
        var modelDir = ResolveModelDir("smollm-135m", "smollm-135m-instruct");
        if (modelDir is null)
            Assert.Ignore("SmolLM-135M checkpoint not found under samples/data; skipping real-checkpoint parity smoke.");
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping real-checkpoint Silk Llama LoRA parity smoke."); }

        var (config, tensors) = LoadRealCheckpoint(modelDir);
        int[] input = [1, 2, 3, 4];
        int[] labels = [-100, -100, -100, 4];
        const int rank = 4;
        const float alpha = 8f;
        const int maxSeqLen = 16;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, maxSeqLen);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);

        var cpuLogits = cpuModel.Forward(input).Data.ToArray();
        var silkLogits = silk.Forward(input);
        Assert.That(ArgMaxLast(silkLogits, input.Length, config.VocabSize),
            Is.EqualTo(ArgMaxLast(cpuLogits, input.Length, config.VocabSize)), "SmolLM real-checkpoint last-token argmax mismatch");
        Assert.That(MaxAbsDiff(cpuLogits, silkLogits) / (MaxAbs(cpuLogits) + 1f), Is.LessThanOrEqualTo(2e-3f),
            "SmolLM real-checkpoint forward rel diff exceeded tolerance");

        float cpuLoss;
        var lossFn = new CrossEntropyLoss<float>();
        using (GradientUtils.Grad())
        {
            var logits = cpuModel.Forward(input);
            var logits2d = logits;
            if (logits2d.Shape.Length == 3) logits2d.Reshape(input.Length, config.VocabSize);
            var loss = lossFn.Forward(logits2d, labels, ignoreIndex: -100);
            cpuLoss = loss.Data.ToArray()[0];
        }

        silk.Forward(input);
        var (silkLoss, valid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        Assert.That(valid, Is.EqualTo(1));
        Assert.That(silkLoss, Is.EqualTo(cpuLoss).Within(2e-3f * (MathF.Abs(cpuLoss) + 1f)),
            $"SmolLM real-checkpoint loss mismatch: cpu={cpuLoss}, silk={silkLoss}");

        cpuModel.Dispose();
    }

    static string? ResolveModelDir(params string[] candidateNames)
    {
        var repoRoot = Path.GetFullPath(Path.Combine(TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));
        foreach (var name in candidateNames)
        {
            var dir = Path.Combine(repoRoot, "samples", "data", name);
            if (File.Exists(Path.Combine(dir, "model.safetensors")) &&
                File.Exists(Path.Combine(dir, "config.json")))
            {
                return dir;
            }
        }
        return null;
    }

    static (LlamaConfig Config, Dictionary<string, (float[] Data, int[] Shape)> Tensors) LoadRealCheckpoint(string modelDir)
    {
        var config = LlamaConfig.FromJson(File.ReadAllText(Path.Combine(modelDir, "config.json")));
        var tensors = SafeTensorsLoader.Read<float>(Path.Combine(modelDir, "model.safetensors"));
        return (config, tensors);
    }

    static LlamaLoRATarget ParseCpuTargets(IReadOnlyList<string> targets)
    {
        var result = LlamaLoRATarget.None;
        foreach (var name in Nivara.AI.LoraAdapterIO.NormalizeTargets(targets))
        {
            result |= name switch
            {
                "q" => LlamaLoRATarget.Q,
                "k" => LlamaLoRATarget.K,
                "v" => LlamaLoRATarget.V,
                "o" => LlamaLoRATarget.O,
                "ffn" or "gate" or "up" or "down" => LlamaLoRATarget.FFN,
                _ => throw new ArgumentException($"Unknown LoRA target '{name}'.")
            };
        }
        if (result == LlamaLoRATarget.None) result = LlamaLoRATarget.Q | LlamaLoRATarget.V;
        return result;
    }

    [Test]
    public void EvaluatePromptMaskedCrossEntropyLoss_MatchesBackwardPath_AndLeavesLoraGradsZero()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA eval-loss verification."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;

        var cpuModel = LlamaLoader.Load<float, float>(config, tensors);
        cpuModel.AttachLora(LlamaLoRATarget.Q | LlamaLoRATarget.V, rank, alpha);

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V);
        CopyCpuLoraToSilk(cpuModel, silk, config.NumHiddenLayers);
        silk.ZeroLoraGradients();

        silk.Forward(input);
        var (refLoss, refValid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);

        var (evalLoss, evalValid) = silk.EvaluatePromptMaskedCrossEntropyLoss(input, labels);

        Assert.That(evalValid, Is.EqualTo(refValid));
        Assert.That(evalLoss, Is.EqualTo(refLoss).Within(1e-5f * (MathF.Abs(refLoss) + 1f)));

        for (int layer = 0; layer < config.NumHiddenLayers; layer++)
        {
            foreach (var target in new[] { SilkLlamaLoRATarget.Q, SilkLlamaLoRATarget.V })
            {
                var (gA, gB) = silk.DownloadLoraGrads(layer, target);
                Assert.That(MaxAbs(gA), Is.EqualTo(0f), $"Layer {layer} {target} GradA should remain zero after eval loss");
                Assert.That(MaxAbs(gB), Is.EqualTo(0f), $"Layer {layer} {target} GradB should remain zero after eval loss");
            }
        }

        cpuModel.Dispose();
    }

    [Test]
    public void ForwardAndTrainStep_SyntheticWeights_Int8Quantized_LossFinite()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk Llama LoRA INT8 quantization smoke."); }

        var (tensors, config) = Nivara.Tests.Qwen.QwenTestWeights.Synthesize(seed: 1234);
        int[] input = [1, 2, 3, 4, 5, 6];
        int[] labels = [-100, -100, -100, 4, 5, 6];
        const int rank = 4;
        const float alpha = 8f;

        using var runtime = new SilkRuntime();
        using var silk = CreateSilkTrainer(runtime, config, tensors, rank, alpha, SilkLlamaLoRATarget.Q | SilkLlamaLoRATarget.V, quantization: SilkWeightQuantization.Int8Block32);

        Assert.That(silk.Quantization, Is.EqualTo(SilkWeightQuantization.Int8Block32));

        var logits = silk.Forward(input);
        Assert.That(logits.Length, Is.EqualTo(input.Length * config.VocabSize));
        Assert.That(logits.Any(float.IsNaN), Is.False, "INT8 forward produced NaN logits");
        Assert.That(logits.Any(float.IsInfinity), Is.False, "INT8 forward produced Inf logits");

        var (loss, valid) = silk.BackwardPromptMaskedCrossEntropy(labels, input.Length);
        Assert.That(valid, Is.EqualTo(3));
        Assert.That(float.IsFinite(loss), Is.True, $"INT8 loss not finite: {loss}");
        Assert.That(loss, Is.GreaterThan(0f));

        float stepLoss = silk.TrainStep(input, labels, 1e-3f);
        Assert.That(float.IsFinite(stepLoss), Is.True, $"INT8 train-step loss not finite: {stepLoss}");
    }

}

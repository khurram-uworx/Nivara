using Nivara.AI;
using Nivara.AutoDiff.Utilities;
using Nivara.Samples;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Real-checkpoint CPU (non-Silk reference implementation) ↔ Silk parity gates for BERT-family
/// inference (MiniLM / DistilBERT / DistilBERT+SST-2), issue #1598.
///
/// <para>
/// These tests are <b>automated and GPU-gated</b>, but they require local checkpoints under
/// <c>samples/data/{minilm,distilbert,distilbert_sst}</c> and an OpenCL-capable GPU. They
/// <see cref="Assert.Ignore(string?)">ignore</see> cleanly when prerequisites are missing, so
/// CI/CD/Release Readiness do not run them as release claims. They are evidence probes, not
/// blanket device-independent certification.
/// </para>
///
/// <para>
/// Tolerances are device/driver-sensitive summation-order bounds. They are documented here and in
/// <c>docs/SILK-PARITY-EVIDENCE.md</c>; tighten only with captured evidence.
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkBertRealCheckpointParityTests
{
    // Scaled residual bound: max(|cpu-silk| / (1+|cpu|)) <= 1e-3 for real-checkpoint F32 CPU↔Silk.
    // Matches the SilkLayaNativeParityTests evidence style; device/driver accumulation order may vary.
    const double MaxScaledResidual = 1e-3;

    // Argmax must match exactly for classification logits.
    const int ExpectedArgmaxTolerance = 0;

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir(string model) => Path.Combine(RepoRoot, "samples", "data", model);

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex) { Assert.Ignore($"SilkRuntime unavailable; skipping real-checkpoint Silk parity test. {ex.GetType().Name}: {ex.Message}"); }
    }

    static string RequireFile(string path, string model)
    {
        if (!File.Exists(path))
            Assert.Ignore($"{model} checkpoint file absent: {path}. Real-checkpoint parity tests are local-checkpoint gates.");
        return path;
    }

    static string RequireDir(string path, string model)
    {
        if (!Directory.Exists(path))
            Assert.Ignore($"{model} checkpoint directory absent: {path}. Real-checkpoint parity tests are local-checkpoint gates.");
        return path;
    }

    static int[] FixedTokenIds(int seqLen, int vocabSize)
    {
        // Deterministic input; avoids tokenizer dependency and keeps comparison focused on model parity.
        // Includes [CLS]-like start, varied ids, and [SEP]-like end within vocab bounds.
        var ids = new int[seqLen];
        ids[0] = Math.Min(101, vocabSize - 1); // common BERT [CLS]
        for (int i = 1; i < seqLen - 1; i++)
            ids[i] = (i * 17 + 13) % Math.Max(2, vocabSize - 2) + 1;
        ids[seqLen - 1] = Math.Min(102, vocabSize - 1); // common BERT [SEP]
        return ids;
    }

    static float[] FullMask(int seqLen)
    {
        var mask = new float[seqLen];
        Array.Fill(mask, 1f);
        return mask;
    }

    static void AssertScaledClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected, string context)
    {
        Assert.That(actual.Length, Is.EqualTo(expected.Length), $"{context}: length");
        double maxScaled = 0;
        float maxAbs = 0;
        int worst = -1;
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(actual[i] - expected[i]);
            if (diff > maxAbs) maxAbs = diff;
            double scaled = diff / (1.0 + Math.Abs(expected[i]));
            if (scaled > maxScaled)
            {
                maxScaled = scaled;
                worst = i;
            }
        }

        Assert.That(maxScaled, Is.LessThanOrEqualTo(MaxScaledResidual),
            $"{context}: max scaled residual {maxScaled:E3} > {MaxScaledResidual:E3} (maxAbs={maxAbs:E3}, worst={worst}, expected={expected[worst >= 0 ? worst : 0]:G9}, actual={actual[worst >= 0 ? worst : 0]:G9})");
    }

    static float[] L2Normalize(ReadOnlySpan<float> vector)
    {
        double sumSq = 0;
        for (int i = 0; i < vector.Length; i++)
            sumSq += (double)vector[i] * vector[i];
        double norm = Math.Sqrt(sumSq);
        var result = new float[vector.Length];
        if (norm <= 1e-12)
        {
            vector.CopyTo(result);
            return result;
        }
        float inv = (float)(1.0 / norm);
        for (int i = 0; i < vector.Length; i++)
            result[i] = vector[i] * inv;
        return result;
    }

    static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
            if (values[i] > values[best]) best = i;
        return best;
    }

    [Test]
    public void MiniLM_RealCheckpoint_CpuVsSilk_ClsEmbeddingParity()
    {
        RequireOpenCl();

        string dir = RequireDir(DataDir("minilm"), "MiniLM");
        string configPath = RequireFile(Path.Combine(dir, "config.json"), "MiniLM");
        string modelPath = RequireFile(Path.Combine(dir, "model.safetensors"), "MiniLM");

        var config = BertConfig.FromJson(File.ReadAllText(configPath));
        var tensors = SafeTensorsLoader.Read(Path.Combine(dir, "model.safetensors"));

        const int seqLen = 16;
        int[] ids = FixedTokenIds(seqLen, config.VocabSize);
        float[] mask = FullMask(seqLen);

        // CPU reference: MiniLMDistilled returns L2-normalized CLS embedding.
        var cpuModel = MiniLMDistilled<float, float>.LoadWeights(tensors, config);
        var cpuOut = cpuModel.ForwardWithMask(ids, GradientUtils.Constant(mask));
        var cpuCls = new float[cpuOut.Length];
        cpuOut.Data.CopyTo(cpuCls.AsSpan(), 0f);

        // Silk: raw hidden [batch*seq, hidden]; compare normalized CLS row 0 for apples-to-apples contract.
        using var runtime = new SilkRuntime();
        using var silk = new SilkBertEncoderRunner(runtime, config, tensors, BertGpuNaming.Bert);
        var silkOut = silk.Forward(ids, mask, 1, seqLen);
        Assert.That(silkOut.Logits, Is.Null, "MiniLM encoder should not produce logits.");

        var silkClsRaw = silkOut.Hidden.AsSpan(0, config.HiddenSize).ToArray();
        var silkCls = L2Normalize(silkClsRaw);

        Assert.That(silkCls.Length, Is.EqualTo(cpuCls.Length), "CLS embedding dimension");
        AssertScaledClose(silkCls, cpuCls, "MiniLM real-checkpoint CPU↔Silk normalized CLS");
    }

    [Test]
    public void DistilBertBase_RealCheckpoint_CpuVsSilk_HiddenParity()
    {
        RequireOpenCl();

        string dir = RequireDir(DataDir("distilbert"), "DistilBERT");
        string configPath = RequireFile(Path.Combine(dir, "config.json"), "DistilBERT");
        string modelPath = RequireFile(Path.Combine(dir, "model.safetensors"), "DistilBERT");

        var distilConfig = DistilBertConfig.FromJson(File.ReadAllText(configPath));
        var bertConfig = distilConfig.ToBertConfig();
        var tensors = SafeTensorsLoader.Read(Path.Combine(dir, "model.safetensors"));

        const int seqLen = 16;
        int[] ids = FixedTokenIds(seqLen, distilConfig.VocabSize);
        float[] mask = FullMask(seqLen);

        // CPU reference: encoder-only hidden. Base checkpoint is DistilBertForMaskedLM (no seq-class head).
        var cpuEncoder = DistilBertLoader.LoadEncoder(tensors, bertConfig);
        var cpuMask = GradientUtils.Constant(mask);
        var cpuHiddenTensor = cpuEncoder.ForwardBatched(ids, cpuMask, 1, seqLen);
        var cpuHidden = new float[cpuHiddenTensor.Length];
        cpuHiddenTensor.Data.CopyTo(cpuHidden.AsSpan(), 0f);

        using var runtime = new SilkRuntime();
        using var silk = new SilkBertEncoderRunner(runtime, bertConfig, tensors, BertGpuNaming.DistilBert);
        var silkOut = silk.Forward(ids, mask, 1, seqLen);

        // Base checkpoint has no classifier head; Silk should return hidden only.
        Assert.That(silkOut.Logits, Is.Null, "DistilBERT base (MLM) checkpoint should not produce classification logits.");
        Assert.That(silkOut.Hidden.Length, Is.EqualTo(cpuHidden.Length), "hidden length");
        AssertScaledClose(silkOut.Hidden, cpuHidden, "DistilBERT base real-checkpoint CPU↔Silk hidden");
    }

    [Test]
    public void DistilBertSst2_RealCheckpoint_CpuVsSilk_LogitsParity()
    {
        RequireOpenCl();

        string dir = RequireDir(DataDir("distilbert_sst"), "DistilBERT-SST-2");
        string configPath = RequireFile(Path.Combine(dir, "config.json"), "DistilBERT-SST-2");
        string modelPath = RequireFile(Path.Combine(dir, "model.safetensors"), "DistilBERT-SST-2");

        var distilConfig = DistilBertConfig.FromJson(File.ReadAllText(configPath));
        var bertConfig = distilConfig.ToBertConfig();
        var tensors = SafeTensorsLoader.Read(Path.Combine(dir, "model.safetensors"));

        const int seqLen = 16;
        int[] ids = FixedTokenIds(seqLen, distilConfig.VocabSize);
        float[] mask = FullMask(seqLen);

        // CPU reference: DistilBertForSequenceClassification returns [batch, numClasses] logits.
        var cpuModel = new DistilBertForSequenceClassification<float>(bertConfig, numClasses: 2);
        cpuModel.LoadWeights(tensors);
        cpuModel.Eval();
        var cpuMask = GradientUtils.Constant(mask);
        var cpuLogitsTensor = cpuModel.Forward(ids, cpuMask, 1, seqLen);
        var cpuLogits = new float[cpuLogitsTensor.Length];
        cpuLogitsTensor.Data.CopyTo(cpuLogits.AsSpan(), 0f);

        using var runtime = new SilkRuntime();
        using var silk = new SilkBertEncoderRunner(runtime, bertConfig, tensors, BertGpuNaming.DistilBert);
        var silkOut = silk.Forward(ids, mask, 1, seqLen);

        Assert.That(silkOut.Logits, Is.Not.Null, "DistilBERT-SST-2 checkpoint should produce classification logits.");
        Assert.That(silkOut.Logits!.Length, Is.EqualTo(cpuLogits.Length), "logits length");

        int cpuArgmax = ArgMax(cpuLogits);
        int silkArgmax = ArgMax(silkOut.Logits);
        Assert.That(silkArgmax, Is.EqualTo(cpuArgmax),
            $"DistilBERT-SST-2 argmax mismatch: cpu={cpuArgmax} [{string.Join(", ", cpuLogits.Select(x => x.ToString("G9")))}], silk={silkArgmax} [{string.Join(", ", silkOut.Logits.Select(x => x.ToString("G9")))}]");

        AssertScaledClose(silkOut.Logits, cpuLogits, "DistilBERT-SST-2 real-checkpoint CPU↔Silk logits");
    }
}

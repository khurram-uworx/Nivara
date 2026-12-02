using Nivara.AI;
using Nivara.AutoDiff.Utilities;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Real-checkpoint CPU (non-Silk reference implementation) ↔ Silk parity gate for ModernBERT
/// encoder inference, issue #1595.
///
/// <para>
/// This test is <b>automated and GPU-gated</b>, but requires a local checkpoint under
/// <c>samples/data/modernbert</c> and an OpenCL-capable GPU. It
/// <see cref="Assert.Ignore(string?)">ignores</see> cleanly when prerequisites are missing, so
/// CI/CD/Release Readiness do not run it as a release claim. It is an evidence probe, not blanket
/// device-independent certification.
/// </para>
///
/// <para>
/// Tolerance is a device/driver-sensitive summation-order bound aligned with
/// <c>GateRelTol</c> in <c>samples/NivaraInference/ModernBert.cs</c> and the #1598 BERT-family
/// real-checkpoint gate: <c>max(|cpu-silk| / (1+|cpu|)) &lt;= 1e-3</c>. Tighten only with captured
/// evidence.
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkModernBertRealCheckpointParityTests
{
    const double MaxScaledResidual = 1e-3;

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir => Path.Combine(RepoRoot, "samples", "data", "modernbert");

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping ModernBERT real-checkpoint Silk parity test."); }
    }

    static string RequireFile(string path)
    {
        if (!File.Exists(path))
            Assert.Ignore($"ModernBERT checkpoint file absent: {path}. Real-checkpoint parity tests are local-checkpoint gates.");
        return path;
    }

    static int[] FixedTokenIds(int seqLen, int validLength, int vocabSize, int padTokenId)
    {
        var ids = new int[seqLen];
        int clsLike = Math.Min(50281, vocabSize - 1); // common ModernBERT [CLS] id in shipped checkpoints
        int sepLike = Math.Min(50282, vocabSize - 1); // common ModernBERT [SEP] id
        ids[0] = clsLike;
        for (int i = 1; i < Math.Max(1, validLength - 1); i++)
            ids[i] = (i * 17 + 13) % Math.Max(2, vocabSize - 3) + 1;
        if (validLength > 1)
            ids[validLength - 1] = sepLike;
        for (int i = validLength; i < seqLen; i++)
            ids[i] = padTokenId;
        return ids;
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

    static void AssertAllFinite(ReadOnlySpan<float> values, string context)
    {
        for (int i = 0; i < values.Length; i++)
        {
            Assert.That(float.IsFinite(values[i]), Is.True,
                $"{context}: non-finite value at index {i}: {values[i]}");
        }
    }

    [Test]
    public void ModernBert_RealCheckpoint_CpuVsSilk_HiddenParity()
    {
        RequireOpenCl();

        string configPath = RequireFile(Path.Combine(DataDir, "config.json"));
        string modelPath = RequireFile(Path.Combine(DataDir, "model.safetensors"));

        var config = ModernBertConfig.FromJson(File.ReadAllText(configPath));
        var tensors = SafeTensorsLoader.Read(modelPath);

        const int seqLen = 16;
        const int validLength = 12;
        int[] ids = FixedTokenIds(seqLen, validLength, config.VocabSize, config.PadTokenId);

        // CPU reference: ModernBERT encoder returns [seqLen, hidden] last hidden state.
        var cpuModel = ModernBertEncoder<float, float>.LoadWeights(tensors, config);
        var cpuTensor = cpuModel.Forward(ids, validLength);
        var cpuHidden = new float[cpuTensor.Length];
        cpuTensor.Data.TryGetSpan(out var cpuSpan);
        if (!cpuSpan.IsEmpty) cpuSpan.CopyTo(cpuHidden);

        // Silk session: same contract, returns float[] hidden.
        using var silk = SilkModernBertSession.Open(config, tensors);
        var silkHidden = silk.Forward(ids, validLength);

        Assert.That(silkHidden.Length, Is.EqualTo(seqLen * config.HiddenSize), "Silk hidden length");
        Assert.That(cpuHidden.Length, Is.EqualTo(silkHidden.Length), "CPU/Silk hidden length");
        AssertAllFinite(cpuHidden, "ModernBERT CPU hidden");
        AssertAllFinite(silkHidden, "ModernBERT Silk hidden");
        AssertScaledClose(silkHidden, cpuHidden, "ModernBERT real-checkpoint CPU↔Silk hidden");
    }
}

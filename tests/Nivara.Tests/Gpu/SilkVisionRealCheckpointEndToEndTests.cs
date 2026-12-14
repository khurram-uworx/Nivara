using Nivara.AI;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Real-checkpoint end-to-end Silk vision gates for MobileNetV2 / ResNet18 (issue #1837).
///
/// <para>
/// These tests are <b>automated and GPU-gated</b>, but they require local checkpoints under
/// <c>samples/data/mobilenet_v2</c> and <c>samples/data/resnet18</c> and an OpenCL-capable GPU.
/// They <see cref="Assert.Ignore(string?)">ignore</see> cleanly when prerequisites are missing, so
/// CI/CD/Release Readiness do not run them as release claims. They are device/checkpoint-specific
/// evidence probes, not blanket certification.
/// </para>
///
/// <para>
/// Boundary (explicit): this is an end-to-end <b>Silk model</b> load+forward gate (real checkpoint,
/// real Silk session, deterministic input) beyond kernel-level Torch parity. It is <b>not</b> a
/// CPU↔Silk numeric parity gate because the CPU reference models live in sample-only code
/// (<c>samples/NivaraInference/MobileNetV2.cs</c>, <c>ResNet18.cs</c>) and are not referenced by the
/// test project. CPU-vs-Silk numeric comparison remains a human-run/sample workflow (see
/// <c>docs/SILK-PARITY-EVIDENCE.md</c> and <c>release/vCurrent/vision-inference.md</c>).
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkVisionRealCheckpointEndToEndTests
{
    const int ImageSize = 224;
    const int InputElements = 1 * 3 * ImageSize * ImageSize;

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir(string model) => Path.Combine(RepoRoot, "samples", "data", model);

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping real-checkpoint Silk vision test."); }
    }

    static string RequireFile(string path, string model)
    {
        if (!File.Exists(path))
            Assert.Ignore($"{model} checkpoint file absent: {path}. Real-checkpoint vision tests are local-checkpoint gates.");
        return path;
    }

    static float[] DeterministicInput()
    {
        // Deterministic NCHW input in a normalized-image-like range; avoids file dependency.
        var input = new float[InputElements];
        for (int i = 0; i < input.Length; i++)
            input[i] = ((i % 257) - 128) / 128f;
        return input;
    }

    static void AssertFiniteLogits(ReadOnlySpan<float> logits, string context)
    {
        for (int i = 0; i < logits.Length; i++)
        {
            Assert.That(float.IsFinite(logits[i]), Is.True,
                $"{context}: non-finite logit at index {i} ({logits[i]}).");
        }
    }

    static int ArgMax(ReadOnlySpan<float> values)
    {
        int best = 0;
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > values[best]) best = i;
        }

        return best;
    }

    static void AssertDeterministic(ReadOnlySpan<float> first, ReadOnlySpan<float> second, string context)
    {
        Assert.That(second.Length, Is.EqualTo(first.Length), $"{context}: length");
        for (int i = 0; i < first.Length; i++)
        {
            Assert.That(second[i], Is.EqualTo(first[i]),
                $"{context}: non-deterministic output at index {i} (first={first[i]:G9}, second={second[i]:G9}).");
        }
    }

    [Test]
    public void MobileNetV2_RealCheckpoint_SilkEndToEnd_LoadsAndProducesDeterministicLogits()
    {
        RequireOpenCl();
        var modelPath = RequireFile(Path.Combine(DataDir("mobilenet_v2"), "model.safetensors"), "mobilenet_v2");
        var tensors = SafeTensorsLoader.Read<float>(modelPath);

        using var session = SilkMobileNetV2Session.Open(tensors);
        var input = DeterministicInput();

        var logits1 = session.Forward(input);
        var logits2 = session.Forward(input);

        Assert.That(logits1.Length, Is.EqualTo(1001), "mobilenet_v2: expected 1001 logits (ImageNet-1K + background).");
        AssertFiniteLogits(logits1, "mobilenet_v2");
        AssertDeterministic(logits1, logits2, "mobilenet_v2");

        int argmax = ArgMax(logits1);
        Assert.That(argmax, Is.InRange(0, logits1.Length - 1), "mobilenet_v2: argmax in range");
        TestContext.Out.WriteLine($"mobilenet_v2 Silk end-to-end: classes={logits1.Length}, argmax={argmax}, logit={logits1[argmax]:G9}");
    }

    [Test]
    public void ResNet18_RealCheckpoint_SilkEndToEnd_LoadsAndProducesDeterministicLogits()
    {
        RequireOpenCl();
        var modelPath = RequireFile(Path.Combine(DataDir("resnet18"), "model.safetensors"), "resnet18");
        var tensors = SafeTensorsLoader.Read<float>(modelPath);

        using var session = SilkResNet18Session.Open(tensors);
        var input = DeterministicInput();

        var logits1 = session.Forward(input);
        var logits2 = session.Forward(input);

        Assert.That(logits1.Length, Is.EqualTo(1000), "resnet18: expected 1000 logits (ImageNet-1K).");
        AssertFiniteLogits(logits1, "resnet18");
        AssertDeterministic(logits1, logits2, "resnet18");

        int argmax = ArgMax(logits1);
        Assert.That(argmax, Is.InRange(0, logits1.Length - 1), "resnet18: argmax in range");
        TestContext.Out.WriteLine($"resnet18 Silk end-to-end: classes={logits1.Length}, argmax={argmax}, logit={logits1[argmax]:G9}");
    }
}

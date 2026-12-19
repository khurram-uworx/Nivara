using Nivara.AI;
using Nivara.AutoDiff;
using Nivara.AutoDiff.Nn;
using Nivara.Samples;
using Nivara.Silk;
using NUnit.Framework;
using System.Security.Cryptography;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Real-checkpoint numeric CPU↔Silk model-level parity gates for MobileNetV2 / ResNet18 (#1860).
///
/// <para>
/// Both backends consume the identical F32 safetensors and the committed NCHW
/// <c>samples/data/compare_input.bin</c>. The CPU reference is the shared
/// <c>Nivara.Samples</c> implementation used by NivaraInference; the device path uses the
/// runtime-owning Silk sessions. These tests are GPU-gated and require local checkpoints;
/// they ignore cleanly when prerequisites are missing. They are local device evidence, not
/// universal certification.
/// </para>
///
/// <para>
/// Contract: scaled residual <c>max |silk - cpu| / (1 + |cpu|) &lt;= tolerance</c> with identical
/// argmax. F32 is a summation-order allowance for the 18/53-layer convolution stacks; BF16/FP16
/// bounds additionally allow for F32→narrow weight rounding (CPU reference always consumes F32
/// weights). All bounds are measured device evidence, not bit identity; tighten only with
/// captured evidence.
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
public sealed class SilkVisionRealCheckpointParityTests
{
    const int ImageSize = 224;
    const int InputElements = 3 * ImageSize * ImageSize;

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir(string model) => Path.Combine(RepoRoot, "samples", "data", model);

    static void RequireOpenCl()
    {
        try { using var probe = new SilkRuntime(); }
        catch (Exception ex)
        {
            Assert.Ignore($"SilkRuntime unavailable: {ex.GetType().Name}: {ex.Message}. "
                + "Check the actual exception before assuming there is no OpenCL GPU.");
        }
    }

    static string RequireFile(string path, string model)
    {
        if (!File.Exists(path))
            Assert.Ignore($"{model} prerequisite absent: {path}. Real-checkpoint parity tests need local files.");
        return path;
    }

    static float[] LoadInput()
    {
        string path = RequireFile(Path.Combine(RepoRoot, "samples", "data", "compare_input.bin"), "vision");
        var bytes = File.ReadAllBytes(path);
        Assert.That(bytes.Length, Is.EqualTo(InputElements * sizeof(float)), "compare_input.bin shape (1x3x224x224 F32)");
        var input = new float[InputElements];
        Buffer.BlockCopy(bytes, 0, input, 0, bytes.Length);
        return input;
    }

    static string Sha256Hex(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }

    static float[] CpuLogits(Module<float> model, float[] input)
    {
        var tensor = ReverseGradTensor<float>.FromMatrix(input, 1, InputElements);
        tensor.Reshape(1, 3, ImageSize, ImageSize);
        var output = model.Forward(tensor);

        var logits = new float[output.Shape[^1]];
        if (output.Data.TryGetSpan(out var span) && !span.IsEmpty)
            span[..logits.Length].CopyTo(logits);
        else
            output.Data.CopyTo(logits, 0f);
        return logits;
    }

    static void AssertFinite(ReadOnlySpan<float> values, string context)
    {
        for (int i = 0; i < values.Length; i++)
            Assert.That(float.IsFinite(values[i]), Is.True, $"{context}: non-finite logit at {i} ({values[i]}).");
    }

    static void AssertParity(float[] silk, float[] cpu, string model, double tolerance, string? label = null)
    {
        string context = label ?? model;
        Assert.That(silk.Length, Is.EqualTo(cpu.Length), $"{context}: logit count");
        AssertFinite(cpu, $"{context} CPU");
        AssertFinite(silk, $"{context} Silk");

        var stats = VisionParity.Compare(silk, cpu);
        TestContext.Out.WriteLine($"{context}: checkpoint_sha256={Sha256Hex(Path.Combine(DataDir(model), "model.safetensors"))}");
        TestContext.Out.WriteLine($"{context}: maxAbs={stats.MaxAbs:E3} maxRel={stats.MaxRel:E3} "
            + $"tol={tolerance:E3} cpuArgmax={VisionParity.ArgMax(cpu)} silkArgmax={VisionParity.ArgMax(silk)}");

        Assert.That(stats.MaxRel, Is.LessThanOrEqualTo(tolerance),
            $"{context}: CPU↔Silk scaled residual {stats.MaxRel:E3} exceeds {tolerance:E3} (maxAbs={stats.MaxAbs:E3}).");
        Assert.That(stats.ArgmaxMismatches, Is.Zero, $"{context}: CPU↔Silk argmax mismatch.");
    }

    [Test]
    public void MobileNetV2_RealCheckpoint_CpuVsSilk_LogitsParity()
    {
        RequireOpenCl();
        string model = "mobilenet_v2";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();

        var cpu = CpuLogits(MobileNetV2.LoadWeights(tensors), input);
        using var silk = SilkMobileNetV2Session.Open(tensors);
        var silkLogits = silk.Forward(input);

        Assert.That(cpu.Length, Is.EqualTo(1001), "mobilenet_v2: expected 1001 logits.");
        AssertParity(silkLogits, cpu, model, VisionParity.F32MaxScaledResidual);
    }

    [Test]
    public void ResNet18_RealCheckpoint_CpuVsSilk_LogitsParity()
    {
        RequireOpenCl();
        string model = "resnet18";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();

        var cpu = CpuLogits(ResNet18.LoadWeights(tensors), input);
        using var silk = SilkResNet18Session.Open(tensors);
        var silkLogits = silk.Forward(input);

        Assert.That(cpu.Length, Is.EqualTo(1000), "resnet18: expected 1000 logits.");
        AssertParity(silkLogits, cpu, model, VisionParity.F32MaxScaledResidual);
    }

    [Test]
    public void MobileNetV2_RealCheckpoint_Bf16Silk_LogitsParity()
    {
        RequireOpenCl();
        string model = "mobilenet_v2";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();
        var cpu = CpuLogits(MobileNetV2.LoadWeights(tensors), input);

        using var runtime = new SilkRuntime();
        using var runner = new SilkMobileNetV2GpuRunner(runtime, VisionTensorConversion.ToBFloat16(tensors));
        AssertParity(runner.Forward(input), cpu, model, VisionParity.Bf16MaxScaledResidual, label: model + " bf16");
    }

    [Test]
    public void MobileNetV2_RealCheckpoint_Fp16Silk_LogitsParity()
    {
        RequireOpenCl();
        string model = "mobilenet_v2";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();
        var cpu = CpuLogits(MobileNetV2.LoadWeights(tensors), input);

        using var runtime = new SilkRuntime();
        using var runner = new SilkMobileNetV2GpuRunner(runtime, VisionTensorConversion.ToHalf(tensors));
        AssertParity(runner.Forward(input), cpu, model, VisionParity.Fp16MaxScaledResidual, label: model + " fp16");
    }

    [Test]
    public void ResNet18_RealCheckpoint_Bf16Silk_LogitsParity()
    {
        RequireOpenCl();
        string model = "resnet18";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();
        var cpu = CpuLogits(ResNet18.LoadWeights(tensors), input);

        using var runtime = new SilkRuntime();
        using var runner = new SilkResNet18GpuRunner(runtime, VisionTensorConversion.ToBFloat16(tensors));
        AssertParity(runner.Forward(input), cpu, model, VisionParity.Bf16MaxScaledResidual, label: model + " bf16");
    }

    [Test]
    public void ResNet18_RealCheckpoint_Fp16Silk_LogitsParity()
    {
        RequireOpenCl();
        string model = "resnet18";
        var tensors = SafeTensorsLoader.Read<float>(RequireFile(Path.Combine(DataDir(model), "model.safetensors"), model));
        var input = LoadInput();
        var cpu = CpuLogits(ResNet18.LoadWeights(tensors), input);

        using var runtime = new SilkRuntime();
        using var runner = new SilkResNet18GpuRunner(runtime, VisionTensorConversion.ToHalf(tensors));
        AssertParity(runner.Forward(input), cpu, model, VisionParity.Fp16MaxScaledResidual, label: model + " fp16");
    }
}

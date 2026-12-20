using NUnit.Framework;

namespace Nivara.Tests.Samples;

/// <summary>
/// Gate for the argument surface of <c>NivaraClassifier --benchmark</c> (#901). Spawns the built
/// sample once per rejected arg set and asserts the guard's observable contract: exit code 2 and the
/// message on stderr. Asserting the message — not only the exit code — is what makes the gate real.
/// No wall-clock assertions, so no <c>Performance</c> category.
/// </summary>
[TestFixture]
public class ClassifierCliArgumentTests
{
    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("NivaraClassifier.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-classifier-cli-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        SampleCliProcess.AssertBuilt(DllPath);
        ProcessTimeoutMs = SampleCliProcess.CalibratedTimeoutMs(DllPath, CliWorkingDirectory);
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void Silk_Generate_Rejected()
    {
        var result = Run("--silk", "--command", "generate");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--silk is supported only with --command train, predict, benchmark or parity."),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Benchmark_LoadOnnx_Rejected()
    {
        var result = Run("--benchmark", "--load-onnx", "x");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--benchmark does not use --load-onnx"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Parity_WithoutSilk_Rejected()
    {
        var result = Run("--command", "parity");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--command parity requires --silk"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Parity_WithLoadOnnx_Rejected()
    {
        var result = Run("--command", "parity", "--silk", "--load-onnx", "x");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--command parity does not use --load-onnx"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Parity_UnsupportedPrecision_Rejected()
    {
        var result = Run("--command", "parity", "--precision", "int4");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Supported: f32, bf16, fp16"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Parity_UnsupportedQuantization_Rejected()
    {
        var result = Run("--command", "parity", "--quantization", "int8");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Supported: none, int8-block32"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Checkpoint_OutsideParity_Rejected()
    {
        var result = Run("--command", "train", "--checkpoint", "missing.model.json");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--checkpoint is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Checkpoint_Missing_Rejected()
    {
        var result = Run("--command", "parity", "--silk", "--checkpoint", "missing.model.json");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Checkpoint not found"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Checkpoint_Corrupt_Rejected()
    {
        string path = Path.Combine(CliWorkingDirectory, "corrupt.model.json");
        File.WriteAllText(path, "not a Nivara checkpoint");
        try
        {
            var result = Run("--command", "parity", "--silk", "--checkpoint", path, "--mode", "linear");
            Assert.That(result.ExitCode, Is.EqualTo(2),
                $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain("Checkpoint cannot be used for parity"),
                $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public void Checkpoint_WithModeAll_Rejected()
    {
        string path = Path.Combine(CliWorkingDirectory, "checkpoint.model.json");
        File.WriteAllText(path, "not a real checkpoint");
        try
        {
            var result = Run("--command", "parity", "--silk", "--checkpoint", path, "--mode", "all");
            Assert.That(result.ExitCode, Is.EqualTo(2),
                $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain("--checkpoint requires an explicit --mode"),
                $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Test]
    public void NumClasses_OutsideParity_Rejected()
    {
        var result = Run("--command", "train", "--num-classes", "3");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--num-classes is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void LearningRate_OutsideBenchmark_Rejected()
    {
        var result = Run("--command", "train", "--lr", "0.01");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--lr is supported only with --command benchmark"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Precision_OutsideParity_Rejected()
    {
        var result = Run("--command", "predict", "--precision", "bf16");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--precision is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Quantization_OutsideParity_Rejected()
    {
        var result = Run("--command", "train", "--quantization", "int8-block32");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--quantization is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Tolerance_OutsideParity_Rejected()
    {
        var result = Run("--command", "train", "--tolerance", "0.1");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--tolerance is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    [Test]
    public void Json_OutsideParity_Rejected()
    {
        var result = Run("--command", "train", "--json");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--json is supported only with --command parity"),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    static SampleCliResult Run(params string[] args)
    {
        var result = SampleCliProcess.Run(DllPath, CliWorkingDirectory, ProcessTimeoutMs, args);
        if (result.ExitCode == -1)
            Assert.Fail($"NivaraClassifier {string.Join(' ', args)} did not exit within {ProcessTimeoutMs / 1000} s.");
        return result;
    }
}

using NUnit.Framework;
using System.Diagnostics;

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
    readonly record struct CliResult(int ExitCode, string StdOut, string StdErr);

    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = ResolveDllPath("NivaraClassifier.dll");

    static string ResolveDllPath(string dllName)
    {
        var inBin = Path.Combine(AppContext.BaseDirectory, dllName);
        if (File.Exists(inBin)) return inBin;

        // Wave 5 removed the CLI ProjectReference from Nivara.Tests, so the DLL is no longer
        // copied into the test output. Fall back to the sample's own build output.
        var sampleName = Path.GetFileNameWithoutExtension(dllName);
        var baseDir = AppContext.BaseDirectory;
        foreach (var config in new[] { "Release", "Debug" })
        {
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
                "samples", sampleName, "bin", config, "net11.0", dllName));
            if (File.Exists(candidate)) return candidate;
        }

        return inBin; // preserve the original failure message path
    }

    static readonly string CliWorkingDirectory = CreateEmptyWorkingDirectory();

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        Assert.That(File.Exists(DllPath), Is.True,
            $"NivaraClassifier.dll was not found at {DllPath}. Build the solution before testing "
            + "(e.g. 'dotnet build Nivara.slnx -c Release') so the sample DLL is produced.");

        int canaryMs = MeasureCanary();
        int calibrated = Math.Max(30_000, canaryMs * 10);
        if (int.TryParse(Environment.GetEnvironmentVariable("NIVARA_CLI_TIMEOUT_MS"), out int overrideMs)
            && overrideMs > 0)
            calibrated = Math.Max(calibrated, overrideMs);
        ProcessTimeoutMs = calibrated;
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => Directory.Delete(CliWorkingDirectory, recursive: true);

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

    static int MeasureCanary()
    {
        var startInfo = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = CliWorkingDirectory,
        };
        startInfo.ArgumentList.Add(DllPath);
        startInfo.ArgumentList.Add("--help");

        var stopwatch = Stopwatch.StartNew();
        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start 'dotnet' for the canary.");
        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(60_000))
        {
            process.Kill(entireProcessTree: true);
            throw new InvalidOperationException("NivaraClassifier canary did not exit within 60 s.");
        }
        stopwatch.Stop();
        _ = stdout.GetAwaiter().GetResult();
        _ = stderr.GetAwaiter().GetResult();
        return (int)stopwatch.ElapsedMilliseconds;
    }

    static CliResult Run(params string[] args)
    {
        var startInfo = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = CliWorkingDirectory,
        };
        startInfo.ArgumentList.Add(DllPath);
        foreach (string arg in args)
            startInfo.ArgumentList.Add(arg);

        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start 'dotnet'.");

        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(ProcessTimeoutMs))
        {
            process.Kill(entireProcessTree: true);
            Assert.Fail($"NivaraClassifier {string.Join(' ', args)} did not exit within {ProcessTimeoutMs / 1000} s.");
        }

        string stdoutText = stdout.GetAwaiter().GetResult();
        string stderrText = stderr.GetAwaiter().GetResult();
        return new CliResult(process.ExitCode, stdoutText, stderrText);
    }

    static string CreateEmptyWorkingDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "nivara-classifier-cli-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}

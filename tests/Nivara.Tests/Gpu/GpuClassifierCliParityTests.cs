using NUnit.Framework;
using Nivara.AutoDiff.Nn;
using Nivara.AutoDiff.Serialization;
using Nivara.Silk;
using System.Diagnostics;
using System.Text.Json;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Executes the NivaraClassifier CPU↔Silk numeric parity oracle through the real CLI.
/// Unlike the CI-safe source-token gates, this asserts the measured result (JSON and exit
/// code) of the shipped command. Ignored when no OpenCL device is present.
/// </summary>
[TestFixture]
[Category("Gpu")]
public class GpuClassifierCliParityTests
{
    readonly record struct CliResult(int ExitCode, string StdOut, string StdErr);

    static readonly string DllPath = ResolveDllPath("NivaraClassifier.dll");
    static readonly string CliWorkingDirectory = CreateEmptyWorkingDirectory();
    static int ProcessTimeoutMs = 120_000;

    [OneTimeSetUp]
    public void SampleAndDeviceMustBeAvailable()
    {
        Assert.That(File.Exists(DllPath), Is.True,
            $"NivaraClassifier.dll was not found at {DllPath}. Build the solution in Release first.");
        ProcessTimeoutMs = Math.Max(ProcessTimeoutMs, MeasureCanary() * 10);
        try
        {
            using var probe = new GpuTextLinearClassifier(16, 8, 8, seed: 1, numClasses: 2);
        }
        catch
        {
            Assert.Ignore("No OpenCL GPU available; skipping GpuClassifierCliParityTests.");
        }
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => Directory.Delete(CliWorkingDirectory, recursive: true);

    [Test]
    public void Parity_AllModes_F32_Synthetic_JsonPasses()
    {
        var result = Run("--command", "parity", "--silk", "--mode", "all", "--json", "--tolerance", "0.0002");
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.True, result.StdOut + result.StdErr);
        Assert.That(doc.RootElement.GetProperty("source").GetString(), Is.EqualTo("synthetic"));
        AssertModes(doc.RootElement, 3, 0.0002f);
    }

    [Test]
    public void Parity_Bf16_JsonPassesWithinNarrowBound()
    {
        var result = Run("--command", "parity", "--silk", "--mode", "all", "--precision", "bf16", "--json", "--tolerance", "0.5");
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.True, result.StdOut + result.StdErr);
        Assert.That(doc.RootElement.GetProperty("precision").GetString(), Is.EqualTo("bf16"));
        AssertModes(doc.RootElement, 3, 0.5f);
    }

    [Test]
    public void Parity_Fp16_JsonPassesWithinNarrowBound()
    {
        var result = Run("--command", "parity", "--silk", "--mode", "all", "--precision", "fp16", "--json", "--tolerance", "0.1");
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.True, result.StdOut + result.StdErr);
        Assert.That(doc.RootElement.GetProperty("precision").GetString(), Is.EqualTo("fp16"));
        AssertModes(doc.RootElement, 3, 0.1f);
    }

    [Test]
    public void Parity_Int8Block32Runtime_FailsLoudly()
    {
        var result = Run("--command", "parity", "--silk", "--mode", "linear", "--quantization", "int8-block32", "--json");
        Assert.That(result.ExitCode, Is.EqualTo(1), result.StdOut + result.StdErr);
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.False);
        Assert.That(doc.RootElement.GetProperty("error").GetString(), Is.EqualTo("unsupported"));
        Assert.That(doc.RootElement.GetProperty("message").GetString(), Does.Contain("Int8Block32"));
    }

    [Test]
    public void Parity_Checkpoint_RecordsModelIdAndUsesArtifactWeights()
    {
        var model = new TextClassifierModel<float>(64, 32, 64, 2, 20);
        string checkpoint = Path.Combine(CliWorkingDirectory, "parity-checkpoint.model.json");
        ModelSerializer.Save(model, checkpoint);

        var result = Run("--command", "parity", "--silk", "--mode", "linear", "--checkpoint", checkpoint, "--json");
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.True, result.StdOut + result.StdErr);
        Assert.That(doc.RootElement.GetProperty("source").GetString(), Is.EqualTo("checkpoint"));
        string modelId = doc.RootElement.GetProperty("modelId").GetString()!;
        string sha256 = doc.RootElement.GetProperty("checkpointSha256").GetString()!;
        Assert.That(modelId, Does.StartWith("nivara-classifier-"));
        Assert.That(sha256, Has.Length.EqualTo(64));
        Assert.That(modelId, Is.EqualTo("nivara-classifier-" + sha256[..16]));
        AssertModes(doc.RootElement, 1, 0.0002f);
    }

    [Test]
    public void Parity_ConvCheckpoint_RecordsModelIdAndUsesArtifactWeights()
    {
        var model = new ConvTextClassifierModel<float>(64, 32, 64, 2, 20);
        string checkpoint = Path.Combine(CliWorkingDirectory, "parity-conv-checkpoint.model.json");
        ModelSerializer.Save(model, checkpoint);

        var result = Run("--command", "parity", "--silk", "--mode", "conv", "--checkpoint", checkpoint, "--json");
        using var doc = ParseJson(result);
        Assert.That(doc.RootElement.GetProperty("ok").GetBoolean(), Is.True, result.StdOut + result.StdErr);
        Assert.That(doc.RootElement.GetProperty("source").GetString(), Is.EqualTo("checkpoint"));
        string modelId = doc.RootElement.GetProperty("modelId").GetString()!;
        string sha256 = doc.RootElement.GetProperty("checkpointSha256").GetString()!;
        Assert.That(modelId, Is.EqualTo("nivara-classifier-" + sha256[..16]));
        AssertModes(doc.RootElement, 1, 0.0002f);
    }

    static void AssertModes(JsonElement root, int expectedCount, float tolerance)
    {
        var results = root.GetProperty("results");
        Assert.That(results.GetArrayLength(), Is.EqualTo(expectedCount));
        foreach (var mode in results.EnumerateArray())
        {
            string name = mode.GetProperty("mode").GetString()!;
            Assert.That(mode.GetProperty("pass").GetBoolean(), Is.True, $"mode {name} failed numeric parity.");
            Assert.That(mode.GetProperty("maxAbsLogitDiff").GetSingle(), Is.LessThanOrEqualTo(tolerance), $"mode {name} exceeded tolerance.");
            Assert.That(mode.GetProperty("argmaxMismatches").GetInt32(), Is.EqualTo(0), $"mode {name} had argmax mismatches.");
        }
    }

    static JsonDocument ParseJson(CliResult result)
    {
        Assert.That(result.StdOut.TrimStart().StartsWith('{'), Is.True,
            $"expected JSON output, got: {result.StdOut}{Environment.NewLine}{result.StdErr}");
        return JsonDocument.Parse(result.StdOut);
    }

    static int MeasureCanary()
    {
        var startInfo = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        startInfo.ArgumentList.Add(DllPath);
        startInfo.ArgumentList.Add("--help");
        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException("Failed to start 'dotnet' for the canary.");
        var stopwatch = Stopwatch.StartNew();
        _ = process.StandardOutput.ReadToEndAsync();
        _ = process.StandardError.ReadToEndAsync();
        process.WaitForExit(60_000);
        stopwatch.Stop();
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
        return new CliResult(process.ExitCode, stdout.GetAwaiter().GetResult(), stderr.GetAwaiter().GetResult());
    }

    static string ResolveDllPath(string dllName)
    {
        var inBin = Path.Combine(AppContext.BaseDirectory, dllName);
        if (File.Exists(inBin)) return inBin;
        var baseDir = AppContext.BaseDirectory;
        foreach (var config in new[] { "Release", "Debug" })
        {
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
                "samples", "NivaraClassifier", "bin", config, "net11.0", dllName));
            if (File.Exists(candidate)) return candidate;
        }
        return inBin;
    }

    static string CreateEmptyWorkingDirectory()
    {
        string path = Path.Combine(Path.GetTempPath(), "nivara-classifier-parity-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }
}

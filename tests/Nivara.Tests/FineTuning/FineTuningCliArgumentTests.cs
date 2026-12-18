using NUnit.Framework;
using System.Diagnostics;

namespace Nivara.Tests.FineTuning;

/// <summary>
/// CLI guard tests for NivaraFineTuning precision/mode/device options (#1682) and the canonical
/// quantization knob/aliases (#1856). Mirrors the NivaraInference CLI argument test pattern:
/// spawn the built sample DLL in an empty temp working directory and assert exit code + stderr
/// message. Asserting the message (not only exit code) makes the gate real.
/// </summary>
[TestFixture]
public class FineTuningCliArgumentTests
{
    readonly record struct CliResult(int ExitCode, string StdOut, string StdErr);

    static readonly string DllPath = ResolveDllPath("NivaraFineTuning.dll");
    static readonly string CliWorkingDirectory = CreateEmptyWorkingDirectory();

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        Assert.That(File.Exists(DllPath), Is.True,
            $"NivaraFineTuning.dll was not found at {DllPath}. Build the solution before testing "
            + "(e.g. 'dotnet build Nivara.slnx -c Release') so the sample DLL is produced.");
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory()
    {
        if (Directory.Exists(CliWorkingDirectory))
            Directory.Delete(CliWorkingDirectory, recursive: true);
    }

    [Test]
    public void Precision_UnparseableValue_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--precision", "foo"),
            "--precision expects f32, bf16, fp16 or native; got 'foo'.");

    [Test]
    public void FtLora_Fp16_Rejected_ForSmolLmQwen()
    {
        AssertRejected(Run("--mode", "ft-lora", "--precision", "fp16", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "SmolLM/Qwen precision error: fp16 (Half) is not supported for SmolLM/Qwen fine-tuning/eval.");
        AssertRejected(Run("--mode", "ft-lora", "--precision", "f16", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "SmolLM/Qwen precision error: fp16 (Half) is not supported for SmolLM/Qwen fine-tuning/eval.");
    }

    [Test]
    public void FtEval_Fp16_Rejected_ForSmolLmQwen() =>
        AssertRejected(Run("--mode", "ft-eval", "--precision", "fp16", "--model-dir", "nope", "--test-data", "t.jsonl"),
            "SmolLM/Qwen precision error: fp16 (Half) is not supported for SmolLM/Qwen fine-tuning/eval.");

    [Test]
    public void SilkFtLora_F32_Rejected_NoSilentFallback() =>
        AssertRejected(Run("--mode", "ft-lora", "--silk", "--precision", "f32", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "--silk ft-lora/ft-eval uses the native BF16-storage/F32-compute device path; --precision f32 is not supported for --silk (no silent widen/fallback).");

    [Test]
    public void SilkFtEval_F32_Rejected_NoSilentFallback() =>
        AssertRejected(Run("--mode", "ft-eval", "--silk", "--precision", "f32", "--model-dir", "nope", "--test-data", "t.jsonl"),
            "--silk ft-lora/ft-eval uses the native BF16-storage/F32-compute device path; --precision f32 is not supported for --silk (no silent widen/fallback).");

    [Test]
    public void DistilBert_Native_Rejected()
    {
        AssertRejected(Run("--mode", "train", "--precision", "native"),
            "--precision native is not supported for DistilBERT mode 'train'. Use --precision f32 or bf16.");
        AssertRejected(Run("--mode", "eval", "--precision", "native"),
            "--precision native is not supported for DistilBERT mode 'eval'. Use --precision f32 or bf16.");
    }

    [Test]
    public void DistilBert_Fp16_Rejected() =>
        AssertRejected(Run("--mode", "predict", "--precision", "fp16"),
            "--precision fp16 is not supported for DistilBERT mode 'predict'. Use --precision f32 or bf16.");

    [Test]
    public void FtLora_Native_PassesValidation_ReachesModelLoad()
    {
        var result = Run("--mode", "ft-lora", "--precision", "native", "--model-dir", "no-such-model-dir", "--train-data", "missing-train.jsonl", "--val-data", "missing-val.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void FtLora_F32_PassesValidation_ReachesModelLoad()
    {
        var result = Run("--mode", "ft-lora", "--precision", "f32", "--model-dir", "no-such-model-dir", "--train-data", "missing-train.jsonl", "--val-data", "missing-val.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: f32"));
    }

    [Test]
    public void FtLora_Bf16Alias_PassesValidation_ReachesModelLoad()
    {
        var result = Run("--mode", "ft-lora", "--precision", "bf16", "--model-dir", "no-such-model-dir", "--train-data", "missing-train.jsonl", "--val-data", "missing-val.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void FtLora_DefaultPrecision_IsNative_PassesValidation()
    {
        var result = Run("--mode", "ft-lora", "--model-dir", "no-such-model-dir", "--train-data", "missing-train.jsonl", "--val-data", "missing-val.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void FtEval_Native_PassesValidation_ReachesModelLoad()
    {
        var result = Run("--mode", "ft-eval", "--precision", "native", "--model-dir", "no-such-model-dir", "--test-data", "missing-test.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void FtEval_F32_PassesValidation_ReachesModelLoad()
    {
        var result = Run("--mode", "ft-eval", "--precision", "f32", "--model-dir", "no-such-model-dir", "--test-data", "missing-test.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: f32"));
    }

    [Test]
    public void SilkFtLora_Native_PassesValidation_ReachesPastPrecisionGuard()
    {
        var result = Run("--mode", "ft-lora", "--silk", "--precision", "native", "--model-dir", "no-such-model-dir", "--train-data", "missing-train.jsonl", "--val-data", "missing-val.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void SilkFtEval_Bf16Alias_PassesValidation_ReachesPastPrecisionGuard()
    {
        var result = Run("--mode", "ft-eval", "--silk", "--precision", "bf16", "--model-dir", "no-such-model-dir", "--test-data", "missing-test.jsonl");
        AssertPassedValidation(result);
        Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision: native"));
    }

    [Test]
    public void Help_IncludesPrecisionOptions()
    {
        var result = Run("--help");
        Assert.That(result.StdOut, Does.Contain("--precision     f32|bf16|fp16|native"));
        Assert.That(result.StdOut, Does.Contain("fp16 rejected for qwen/smollm"));
    }

    [Test]
    public void Readme_ContainsPrecisionMatrixSection()
    {
        var repoRoot = FindRepoRoot();
        var readme = File.ReadAllText(Path.Combine(repoRoot, "samples", "NivaraFineTuning", "README.md"));

        Assert.That(readme, Does.Contain("### Precision/mode/device support matrix (authoritative)"));
        Assert.That(readme, Does.Contain("| ft-lora | Silk (`--silk`) | reject (Silk uses native BF16-storage/F32-compute; no silent widen/fallback) | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |"));
        Assert.That(readme, Does.Contain("| ft-eval | CPU | OK | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |"));
        Assert.That(readme, Does.Contain("| ft-generate | CPU | OK | OK | OK | OK |"));
        Assert.That(readme, Does.Contain("| train | CPU | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |"));
    }

    [Test]
    public void Quantization_InvalidValue_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--silk", "--quantization", "nope", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "invalid value 'nope' for --quantization");

    [Test]
    public void Quantization_Int4_FtLora_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--silk", "--quantization", "int4", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "Fine-tuning Silk LoRA quantization supports only 'int8'");

    [Test]
    public void Quantization_Int8_WithoutSilk_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--quantization", "int8", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "supported only for --silk ft-lora in this path");

    [Test]
    public void QuantInt8Alias_WithoutSilk_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--quant-int8", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "supported only for --silk ft-lora in this path");

    [Test]
    public void Quantization_ConflictingAlias_Rejected() =>
        AssertRejected(Run("--mode", "ft-lora", "--silk", "--quantization", "none", "--quant-int8", "--model-dir", "nope", "--train-data", "a.jsonl", "--val-data", "b.jsonl"),
            "Conflicting quantization options");

    static void AssertRejected(CliResult result, string message)
    {
        Assert.Multiple(() =>
        {
            Assert.That(result.ExitCode, Is.EqualTo(1), $"Expected exit code 1. stdout:{Environment.NewLine}{result.StdOut}{Environment.NewLine}stderr:{Environment.NewLine}{result.StdErr}");
            Assert.That(result.StdErr, Does.Contain(message));
        });
    }

    static void AssertPassedValidation(CliResult result)
    {
        Assert.Multiple(() =>
        {
            Assert.That(result.StdErr, Does.Not.Contain("--precision expects"));
            Assert.That(result.StdErr, Does.Not.Contain("is not supported for DistilBERT mode"));
            Assert.That(result.StdErr, Does.Not.Contain("fp16 (Half) is not supported for SmolLM/Qwen fine-tuning/eval"));
            Assert.That(result.StdErr, Does.Not.Contain("no silent widen/fallback"));
            // It should have gotten past parsing/validation to actual work (banner/model-load/error).
            Assert.That(result.StdOut + result.StdErr, Does.Contain("Precision:").Or.Contain("Model dir not found").Or.Contain("No such file").Or.Contain("Could not find"));
        });
    }

    static CliResult Run(params string[] args)
    {
        var psi = new ProcessStartInfo("dotnet")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            WorkingDirectory = CliWorkingDirectory,
        };
        psi.ArgumentList.Add(DllPath);
        foreach (var arg in args)
            psi.ArgumentList.Add(arg);

        using var process = Process.Start(psi)!;
        var stdoutTask = process.StandardOutput.ReadToEndAsync();
        var stderrTask = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(120_000))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            process.WaitForExit();
            return new CliResult(-1, stdoutTask.GetAwaiter().GetResult(), "TIMEOUT\n" + stderrTask.GetAwaiter().GetResult());
        }
        return new CliResult(process.ExitCode, stdoutTask.GetAwaiter().GetResult(), stderrTask.GetAwaiter().GetResult());
    }

    static string ResolveDllPath(string dllName)
    {
        var inBin = Path.Combine(AppContext.BaseDirectory, dllName);
        if (File.Exists(inBin)) return inBin;

        var sampleName = Path.GetFileNameWithoutExtension(dllName);
        var baseDir = AppContext.BaseDirectory;
        foreach (var config in new[] { "Release", "Debug" })
        {
            var candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
                "samples", sampleName, "bin", config, "net11.0", dllName));
            if (File.Exists(candidate)) return candidate;
        }

        return inBin;
    }

    static string CreateEmptyWorkingDirectory()
    {
        var dir = Path.Combine(Path.GetTempPath(), "nivara-finetuning-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "Nivara.slnx")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Could not locate repo root (Nivara.slnx).");
    }
}

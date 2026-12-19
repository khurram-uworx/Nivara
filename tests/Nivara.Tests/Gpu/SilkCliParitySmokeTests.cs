using Nivara.Silk;
using NUnit.Framework;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;

namespace Nivara.Tests.Gpu;

/// <summary>
/// End-to-end CLI mode-gated Silk parity smoke for top NivaraInference paths (issues #1834, #1861).
///
/// <para>
/// This is an <b>automated GPU-gated smoke</b>: it spawns the real <c>NivaraInference</c> CLI and
/// asserts exit/signal behavior for claimed CPU/Silk mode paths. It is not a numeric parity oracle and
/// not a release certification. Device-specific evidence only.
/// </para>
///
/// <para>
/// Prerequisites: OpenCL-capable GPU (Silk) and the built <c>NivaraInference.dll</c>. Synthetic cases
/// require no checkpoints. Real-checkpoint cases <see cref="Assert.Ignore(string?)">ignore</see> cleanly
/// when local checkpoints are absent. CI/CD exclude <c>Category=Gpu</c>.
/// </para>
///
/// <para>
/// When <c>NIVARA_SILK_SMOKE_OUT</c> is set to a directory, the test writes standardized metadata to
/// <c>silk-cli-parity-smoke.json</c> in that directory (used by <c>release/silk-cli-parity-smoke.cmd</c>).
/// </para>
/// </summary>
[TestFixture]
[Category("Gpu")]
[Category("Performance")]
public sealed class SilkCliParitySmokeTests
{
    sealed record SmokeCase(
        string Model,
        string Mode,
        string Device,          // cpu|silk
        string Precision,       // f32|bf16|fp16|native (as passed/expected)
        string Flags,
        string CheckpointClass, // synthetic|real
        string[] Args,
        string? RequiredCheckpointDir = null,
        string? ExpectedSignal = null);

    sealed record SmokeResult(
        string Model,
        string Mode,
        string Device,
        string Precision,
        string Flags,
        string CheckpointClass,
        string Command,
        int ExitCode,
        long DurationMs,
        string Status,          // pass|fail|skipped
        string? SkipReason,
        string? ExpectedSignal,
        bool SignalMatched,
        string DeviceName,
        string DriverVersion,
        string Runtime,
        string Machine,
        string Os,
        string DotNet,
        string Commit,
        string Branch,
        string? Tag,
        string? CheckpointProvenance,
        string? CheckpointSha256,
        string? ParityComparedWith,
        string? ParityStatus,
        string? ParityDetail);

    static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    static readonly List<SmokeResult> Results = new();
    static readonly object ResultsLock = new();

    static string RepoRoot => Path.GetFullPath(Path.Combine(
        TestContext.CurrentContext.TestDirectory, "..", "..", "..", "..", ".."));

    static string DataDir(string model) => Path.Combine(RepoRoot, "samples", "data", model);

    static readonly string DllPath = ResolveDllPath("NivaraInference.dll");
    static readonly string CliWorkingDirectory = CreateEmptyWorkingDirectory();
    static readonly string RuntimeInfo = System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription;
    static readonly string OsInfo = System.Runtime.InteropServices.RuntimeInformation.OSDescription;
    static readonly string MachineInfo = Environment.MachineName;
    static readonly string CpuInfo = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "unknown";
    static readonly string DotNetSdk = ResolveDotNetSdk();

    static string DeviceName = "unknown";
    static string DriverVersion = "unknown";
    static string CommitSha = "unknown";
    static string BranchName = "unknown";
    static string? TagName;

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
        var dir = Path.Combine(Path.GetTempPath(), "nivara-silk-cli-smoke-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        return dir;
    }

    static string ResolveDotNetSdk()
    {
        try
        {
            var (exit, stdout, _, _) = RunProcess("dotnet", ["--version"], RepoRoot, 10_000);
            return exit == 0 && !string.IsNullOrWhiteSpace(stdout) ? stdout.Trim() : RuntimeInfo;
        }
        catch { return RuntimeInfo; }
    }

    static (int ExitCode, string StdOut, string StdErr, long DurationMs) RunProcess(string fileName, string[] args, string? workingDirectory, int timeoutMs)
    {
        var psi = new ProcessStartInfo(fileName)
        {
            WorkingDirectory = workingDirectory ?? RepoRoot,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        foreach (var arg in args) psi.ArgumentList.Add(arg);
        var sw = Stopwatch.StartNew();
        using var process = Process.Start(psi)!;
        var stdoutTask = process.StandardOutput.ReadToEndAsync();
        var stderrTask = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(timeoutMs))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            process.WaitForExit();
            sw.Stop();
            return (-1, stdoutTask.GetAwaiter().GetResult(), stderrTask.GetAwaiter().GetResult() + "\n<timed out>", sw.ElapsedMilliseconds);
        }
        string stdout = stdoutTask.GetAwaiter().GetResult();
        string stderr = stderrTask.GetAwaiter().GetResult();
        sw.Stop();
        return (process.ExitCode, stdout, stderr, sw.ElapsedMilliseconds);
    }

    static string ResolveGit(string[] args)
    {
        try
        {
            var (exit, stdout, _, _) = RunProcess("git", args, RepoRoot, 5000);
            return exit == 0 ? stdout.Trim() : "unknown";
        }
        catch { return "unknown"; }
    }

    static string? ResolveTag()
    {
        string tag = ResolveGit(["describe", "--tags", "--exact-match"]);
        return string.IsNullOrWhiteSpace(tag) || tag == "unknown" ? null : tag;
    }

    static string? CheckpointSha256(string? checkpointDirName)
    {
        if (string.IsNullOrWhiteSpace(checkpointDirName)) return null;
        string path = Path.Combine(DataDir(checkpointDirName), "model.safetensors");
        if (!File.Exists(path)) return null;
        using var stream = File.OpenRead(path);
        byte[] hash = SHA256.HashData(stream);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    [OneTimeSetUp]
    public void SetUp()
    {
        Assert.That(File.Exists(DllPath), Is.True,
            $"NivaraInference.dll was not found at {DllPath}. Build the solution/sample before running this smoke "
            + "(e.g. 'dotnet build Nivara.slnx -c Release').");

        try
        {
            using var probe = new SilkRuntime();
            DeviceName = probe.DeviceName;
            DriverVersion = probe.DriverVersion;
        }
        catch
        {
            Assert.Ignore("No OpenCL GPU available; skipping NivaraInference CLI Silk parity smoke.");
        }

        CommitSha = ResolveGit(["rev-parse", "--short", "HEAD"]);
        BranchName = ResolveGit(["rev-parse", "--abbrev-ref", "HEAD"]);
        TagName = ResolveTag();
        TestContext.Progress.WriteLine($"[silk-cli-smoke] device={DeviceName} driver={DriverVersion} commit={CommitSha} branch={BranchName} dll={DllPath}");
    }

    [OneTimeTearDown]
    public void TearDown()
    {
        try { if (Directory.Exists(CliWorkingDirectory)) Directory.Delete(CliWorkingDirectory, recursive: true); } catch { }

        SmokeResult[] snapshot;
        lock (ResultsLock) snapshot = Results.ToArray();
        if (snapshot.Length == 0) return;

        string? outDir = Environment.GetEnvironmentVariable("NIVARA_SILK_SMOKE_OUT");
        if (string.IsNullOrWhiteSpace(outDir)) return;

        Directory.CreateDirectory(outDir);
        string jsonPath = Path.Combine(outDir, "silk-cli-parity-smoke.json");
        var payload = new
        {
            schema = "nivara.silk-cli-parity-smoke.v2",
            issue = 1861,
            capturedUtc = DateTime.UtcNow.ToString("o"),
            machine = MachineInfo,
            cpu = CpuInfo,
            os = OsInfo,
            dotnetSdk = DotNetSdk,
            runtime = RuntimeInfo,
            commit = CommitSha,
            branch = BranchName,
            tag = TagName,
            device = DeviceName,
            driver = DriverVersion,
            results = snapshot,
        };
        File.WriteAllText(jsonPath, JsonSerializer.Serialize(payload, JsonOptions));
        TestContext.Progress.WriteLine($"[silk-cli-smoke] wrote {jsonPath}");
    }

    static bool HasCheckpoint(string model)
    {
        string dir = DataDir(model);
        return File.Exists(Path.Combine(dir, "model.safetensors")) || File.Exists(Path.Combine(dir, "config.json"));
    }

    static void RequireCheckpoint(string model)
    {
        if (!HasCheckpoint(model))
            Assert.Ignore($"{model} checkpoint absent under {DataDir(model)}. Real-checkpoint CLI smoke is a local-checkpoint gate.");
    }

    static (int ExitCode, string StdOut, string StdErr, long DurationMs) RunCli(string[] args, string? workingDirectory = null, int timeoutMs = 300_000)
        => RunProcess("dotnet", [DllPath, .. args], workingDirectory ?? CliWorkingDirectory, timeoutMs);

    static void Record(SmokeResult result)
    {
        lock (ResultsLock) Results.Add(result);
        TestContext.Progress.WriteLine(
            $"[silk-cli-smoke] {result.Status} {result.Model}/{result.Mode} device={result.Device} prec={result.Precision} flags={result.Flags} exit={result.ExitCode} ms={result.DurationMs} signal={result.SignalMatched} parity={result.ParityStatus ?? "n/a"}");
    }

    static SmokeResult MakeResult(SmokeCase c, int exitCode, long ms, string status, string? skipReason, bool signalMatched,
        string? parityComparedWith = null, string? parityStatus = null, string? parityDetail = null)
        => new(c.Model, c.Mode, c.Device, c.Precision, c.Flags, c.CheckpointClass,
            "dotnet NivaraInference.dll " + string.Join(" ", c.Args), exitCode, ms,
            status, skipReason, c.ExpectedSignal, signalMatched,
            DeviceName, DriverVersion, RuntimeInfo, MachineInfo, OsInfo, DotNetSdk, CommitSha, BranchName, TagName,
            c.RequiredCheckpointDir is null ? null : DataDir(c.RequiredCheckpointDir),
            CheckpointSha256(c.RequiredCheckpointDir),
            parityComparedWith, parityStatus, parityDetail);

    static (int ExitCode, string StdOut, string StdErr, long DurationMs, SmokeResult Result) RunSmokeCore(SmokeCase c)
    {
        if (c.CheckpointClass == "real")
        {
            string model = c.RequiredCheckpointDir ?? c.Model;
            if (!HasCheckpoint(model))
            {
                var skipped = MakeResult(c, -2, 0, "skipped", $"checkpoint missing: {DataDir(model)}", false);
                Record(skipped);
                Assert.Ignore($"{model} checkpoint absent under {DataDir(model)}. Real-checkpoint CLI smoke is a local-checkpoint gate.");
                return (-2, "", "", 0, skipped);
            }
        }

        string workDir = c.CheckpointClass == "real" ? RepoRoot : CliWorkingDirectory;
        var (exitCode, stdout, stderr, ms) = RunCli(c.Args, workDir);
        string combined = stdout + "\n" + stderr;
        bool signalMatched = c.ExpectedSignal is null || combined.Contains(c.ExpectedSignal, StringComparison.OrdinalIgnoreCase);
        bool noFatal = !combined.Contains("Unhandled exception", StringComparison.OrdinalIgnoreCase);
        var result = MakeResult(c, exitCode, ms, exitCode == 0 && signalMatched && noFatal ? "pass" : "fail", null, signalMatched);
        return (exitCode, stdout, stderr, ms, result);
    }

    static (string StdOut, string StdErr) RunSmoke(SmokeCase c)
    {
        var (exitCode, stdout, stderr, _, result) = RunSmokeCore(c);
        Record(result);
        Assert.Multiple(() =>
        {
            Assert.That(exitCode, Is.EqualTo(0), $"CLI exited non-zero. stderr:\n{stderr}\nstdout:\n{stdout}");
            Assert.That(result.SignalMatched, Is.True, $"Expected signal '{c.ExpectedSignal}' not found. stdout:\n{stdout}\nstderr:\n{stderr}");
            Assert.That((stdout + "\n" + stderr).Contains("Unhandled exception", StringComparison.OrdinalIgnoreCase), Is.False,
                $"CLI output contained fatal marker. stderr:\n{stderr}");
        });
        return (stdout, stderr);
    }

    static void RunSmokeExpectFail(SmokeCase c, string expectedError)
    {
        var (exitCode, stdout, stderr, ms, _) = RunSmokeCore(c);
        string combined = stdout + "\n" + stderr;
        bool matched = combined.Contains(expectedError, StringComparison.OrdinalIgnoreCase);
        var result = MakeResult(c, exitCode, ms, exitCode != 0 && matched ? "pass" : "fail", null, matched,
            parityDetail: $"expected non-zero exit with '{expectedError}'");
        Record(result);
        Assert.Multiple(() =>
        {
            Assert.That(exitCode, Is.Not.EqualTo(0), $"Expected non-zero exit. stdout:\n{stdout}\nstderr:\n{stderr}");
            Assert.That(matched, Is.True, $"Expected error '{expectedError}' not found. stdout:\n{stdout}\nstderr:\n{stderr}");
        });
    }

    static string? ExtractGeneratedTokenIds(string output)
    {
        var m = Regex.Match(output, @"TOKEN_IDS:\s*\[(?<ids>[^\]]*)\]", RegexOptions.IgnoreCase);
        if (!m.Success)
            m = Regex.Match(output, @"Generated token ids:\s*\[(?<ids>[^\]]*)\]", RegexOptions.IgnoreCase);
        if (!m.Success) return null;
        return Regex.Replace(m.Groups["ids"].Value, @"\s+", "");
    }

    static void RunPairedParity(SmokeCase cpu, SmokeCase silk, Func<string, string?> extract)
    {
        var (cpuExit, cpuOut, cpuErr, _, cpuResult) = RunSmokeCore(cpu);
        Assert.That(cpuExit, Is.EqualTo(0), $"CPU case failed. stderr:\n{cpuErr}\nstdout:\n{cpuOut}");
        var (silkExit, silkOut, silkErr, _, silkResult) = RunSmokeCore(silk);
        Assert.That(silkExit, Is.EqualTo(0), $"Silk case failed. stderr:\n{silkErr}\nstdout:\n{silkOut}");

        string? cpuToken = extract(cpuOut + "\n" + cpuErr);
        string? silkToken = extract(silkOut + "\n" + silkErr);
        bool comparable = cpuToken is not null && silkToken is not null;
        bool match = comparable && string.Equals(cpuToken, silkToken, StringComparison.Ordinal);
        string detail = comparable ? $"cpu={cpuToken} silk={silkToken}" : "missing comparable token signal";

        string cpuCommand = "dotnet NivaraInference.dll " + string.Join(" ", cpu.Args);
        string silkCommand = "dotnet NivaraInference.dll " + string.Join(" ", silk.Args);
        Record(cpuResult with { ParityComparedWith = silkCommand, ParityStatus = comparable ? (match ? "match" : "mismatch") : "not-comparable", ParityDetail = detail });
        Record(silkResult with { ParityComparedWith = cpuCommand, ParityStatus = comparable ? (match ? "match" : "mismatch") : "not-comparable", ParityDetail = detail });

        Assert.Multiple(() =>
        {
            Assert.That(comparable, Is.True, $"CPU/Silk outputs missing comparable token signal. cpu:\n{cpuOut}\nsilk:\n{silkOut}");
            Assert.That(match, Is.True, $"CPU/Silk token parity mismatch. {detail}");
        });
    }

    // ---------------------------------------------------------------------
    // Priority 1: SmolLM (synthetic CLI smoke; no checkpoint required)
    // ---------------------------------------------------------------------

    [Test]
    public void SmolLM_Synthetic_Silk_Benchmark_DefaultPrecision_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "silk", "native", "--synthetic-weights --silk",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--silk", "--precision", "native"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Cpu_Benchmark_Native_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "cpu", "native", "--synthetic-weights",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--precision", "native"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Silk_Default_Smoke()
        => RunSmoke(new SmokeCase("smollm", "default", "silk", "native", "--synthetic-weights --silk",
            "synthetic",
            ["smollm", "--synthetic-weights", "--silk", "--precision", "native"],
            ExpectedSignal: null));

    [Test]
    public void SmolLM_Synthetic_Cpu_Default_Smoke()
        => RunSmoke(new SmokeCase("smollm", "default", "cpu", "native", "--synthetic-weights",
            "synthetic",
            ["smollm", "--synthetic-weights", "--precision", "native"],
            ExpectedSignal: null));

    [Test]
    public void SmolLM_Synthetic_Silk_Profile_Smoke()
        => RunSmoke(new SmokeCase("smollm", "profile", "silk", "native", "--synthetic-weights --silk",
            "synthetic",
            ["smollm", "profile", "--synthetic-weights", "--silk", "--precision", "native"],
            ExpectedSignal: null));

    [Test]
    public void SmolLM_Synthetic_Cpu_Benchmark_Bf16_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "cpu", "bf16", "--synthetic-weights",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--precision", "bf16"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Silk_Benchmark_Bf16_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "silk", "bf16", "--synthetic-weights --silk",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--silk", "--precision", "bf16"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Silk_Benchmark_FlashDecodeOn_KvChunk64_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "silk", "native", "--synthetic-weights --silk --flash-decode on --flash-decode-kv-chunk 64",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--flash-decode", "on", "--flash-decode-kv-chunk", "64"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Cpu_Benchmark_Int8_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "cpu", "native", "--synthetic-weights --quantization int8",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--precision", "native", "--quantization", "int8"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_Synthetic_Silk_Benchmark_Int8_Smoke()
        => RunSmoke(new SmokeCase("smollm", "benchmark", "silk", "native", "--synthetic-weights --silk --quantization int8",
            "synthetic",
            ["smollm", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--quantization", "int8"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void SmolLM_RealCheckpoint_Generate_CpuSilk_TokenParity()
    {
        RequireCheckpoint("smollm-135m");
        RunPairedParity(
            new SmokeCase("smollm", "generate", "cpu", "native", "--precision native --emit-token-ids", "real",
                ["smollm", "generate", "--precision", "native", "--emit-token-ids"],
                RequiredCheckpointDir: "smollm-135m",
                ExpectedSignal: "TOKEN_IDS:"),
            new SmokeCase("smollm", "generate", "silk", "native", "--silk --precision native --emit-token-ids", "real",
                ["smollm", "generate", "--silk", "--precision", "native", "--emit-token-ids"],
                RequiredCheckpointDir: "smollm-135m",
                ExpectedSignal: "TOKEN_IDS:"),
            ExtractGeneratedTokenIds);
    }

    // ---------------------------------------------------------------------
    // Priority 1: Qwen (synthetic CLI smoke; no checkpoint required)
    // ---------------------------------------------------------------------

    [Test]
    public void Qwen_Synthetic_Silk_Benchmark_Native_Smoke()
        => RunSmoke(new SmokeCase("qwen", "benchmark", "silk", "native", "--synthetic-weights --silk --plain",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--plain"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void Qwen_Synthetic_Silk_Benchmark_Bf16_Smoke()
        => RunSmoke(new SmokeCase("qwen", "benchmark", "silk", "bf16", "--synthetic-weights --silk --plain --precision bf16",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--silk", "--precision", "bf16", "--plain"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void Qwen_Synthetic_Silk_Benchmark_FlashDecodeOn_KvChunk64_Smoke()
        => RunSmoke(new SmokeCase("qwen", "benchmark", "silk", "native", "--synthetic-weights --silk --plain --flash-decode on --flash-decode-kv-chunk 64",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--plain", "--flash-decode", "on", "--flash-decode-kv-chunk", "64"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void Qwen_Synthetic_Silk_Benchmark_Int8_Smoke()
        => RunSmoke(new SmokeCase("qwen", "benchmark", "silk", "native", "--synthetic-weights --silk --plain --quantization int8",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--plain", "--quantization", "int8"],
            ExpectedSignal: "tok/s"));

    [Test]
    public void Qwen_Synthetic_Cpu_Benchmark_Int8_Smoke()
        => RunSmoke(new SmokeCase("qwen", "benchmark", "cpu", "native", "--synthetic-weights --plain --quantization int8",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--precision", "native", "--plain", "--quantization", "int8"],
            ExpectedSignal: "tok/s"));

    // Qwen CPU synthetic benchmark (non-INT8) intentionally omitted: Silk is the parity target
    // and CPU synthetic benchmark can exceed a practical smoke timeout on shared machines.

    [Test]
    public void Qwen_Synthetic_Silk_Profile_Native_Smoke()
        => RunSmoke(new SmokeCase("qwen", "profile", "silk", "native", "--synthetic-weights --silk --plain",
            "synthetic",
            ["qwen", "profile", "--synthetic-weights", "--silk", "--precision", "native", "--plain"],
            ExpectedSignal: null));

    [Test]
    public void Qwen_RealCheckpoint_Silk_Tools_Smoke()
    {
        RequireCheckpoint("qwen2.5-0.5b-instruct");
        RunSmoke(new SmokeCase("qwen", "tools", "silk", "native", "--silk --text",
            "real",
            ["qwen", "tools", "--silk", "--text", "What is the weather in Prague?"],
            RequiredCheckpointDir: "qwen2.5-0.5b-instruct",
            ExpectedSignal: null));
    }

    [Test]
    public void Qwen_RealCheckpoint_Cpu_Tools_Smoke()
    {
        RequireCheckpoint("qwen2.5-0.5b-instruct");
        RunSmoke(new SmokeCase("qwen", "tools", "cpu", "f32", "--text",
            "real",
            ["qwen", "tools", "--text", "What is the weather in Prague?"],
            RequiredCheckpointDir: "qwen2.5-0.5b-instruct",
            ExpectedSignal: null));
    }

    [Test]
    public void Qwen_RealCheckpoint_Silk_Distill_Smoke()
    {
        RequireCheckpoint("qwen2.5-0.5b-instruct");
        RunSmoke(new SmokeCase("qwen", "distill", "silk", "f32", "--silk --teacher-examples 1 --seed 42",
            "real",
            ["qwen", "distill", "--silk", "--teacher-examples", "1", "--seed", "42", "--precision", "f32"],
            RequiredCheckpointDir: "qwen2.5-0.5b-instruct",
            ExpectedSignal: null));
    }

    // ---------------------------------------------------------------------
    // Negative / loud-rejection smoke (CLI contract parity)
    // ---------------------------------------------------------------------

    [Test]
    public void SmolLM_Silk_Fp16_Rejected()
        => RunSmokeExpectFail(new SmokeCase("smollm", "default", "silk", "fp16", "--synthetic-weights --silk --precision fp16",
            "synthetic",
            ["smollm", "--synthetic-weights", "--silk", "--precision", "fp16"]),
            "not supported");

    [Test]
    public void Qwen_Silk_Fp16_Rejected()
        => RunSmokeExpectFail(new SmokeCase("qwen", "default", "silk", "fp16", "--synthetic-weights --silk --precision fp16 --plain",
            "synthetic",
            ["qwen", "--synthetic-weights", "--silk", "--precision", "fp16", "--plain"]),
            "not supported");

    [Test]
    public void SmolLM_Cpu_Int4_Rejected()
        => RunSmokeExpectFail(new SmokeCase("smollm", "default", "cpu", "native", "--synthetic-weights --quantization int4",
            "synthetic",
            ["smollm", "--synthetic-weights", "--precision", "native", "--quantization", "int4"]),
            "requires --silk");

    [Test]
    public void Qwen_Silk_FlashDecodeKvChunkWithoutOn_Rejected()
        => RunSmokeExpectFail(new SmokeCase("qwen", "benchmark", "silk", "native", "--synthetic-weights --silk --plain --flash-decode-kv-chunk 64",
            "synthetic",
            ["qwen", "benchmark", "--synthetic-weights", "--silk", "--precision", "native", "--plain", "--flash-decode-kv-chunk", "64"]),
            "requires --flash-decode on");

    // ---------------------------------------------------------------------
    // Priority 2: Laya (synthetic CLI smoke; no checkpoint required)
    // ---------------------------------------------------------------------

    [Test]
    public void Laya_Synthetic_Silk_Default_Native_Smoke()
        => RunSmoke(new SmokeCase("laya", "default", "silk", "native", "--synthetic-weights --silk",
            "synthetic",
            ["laya", "--synthetic-weights", "--silk", "--precision", "native"],
            ExpectedSignal: "Laya"));

    [Test]
    public void Laya_Synthetic_Silk_Benchmark_Native_Smoke()
        => RunSmoke(new SmokeCase("laya", "benchmark", "silk", "native", "--synthetic-weights --silk",
            "synthetic",
            ["laya", "benchmark", "--synthetic-weights", "--silk", "--precision", "native"],
            ExpectedSignal: "ms"));

    [Test]
    public void Laya_Synthetic_Silk_Train_F32_Smoke()
        => RunSmoke(new SmokeCase("laya", "train", "silk", "f32", "--synthetic-weights --silk",
            "synthetic",
            ["laya", "train", "--synthetic-weights", "--silk", "--precision", "f32"],
            ExpectedSignal: null));

    // ---------------------------------------------------------------------
    // Priority 2: BERT-family (real checkpoint, local gate)
    // ---------------------------------------------------------------------

    [Test]
    public void MiniLM_RealCheckpoint_Silk_Default_Smoke()
    {
        RequireCheckpoint("minilm");
        RunSmoke(new SmokeCase("minilm", "default", "silk", "f32", "--silk",
            "real",
            ["minilm", "--silk"],
            RequiredCheckpointDir: "minilm",
            ExpectedSignal: "MiniLM"));
    }

    [Test]
    public void DistilBert_RealCheckpoint_Silk_Default_Smoke()
    {
        RequireCheckpoint("distilbert");
        RunSmoke(new SmokeCase("distilbert", "default", "silk", "f32", "--silk",
            "real",
            ["distilbert", "--silk"],
            RequiredCheckpointDir: "distilbert",
            ExpectedSignal: "DistilBERT"));
    }

    [Test]
    public void DistilBertSst_RealCheckpoint_Silk_Default_Smoke()
    {
        RequireCheckpoint("distilbert_sst");
        RunSmoke(new SmokeCase("distilbert_sst", "default", "silk", "f32", "--silk",
            "real",
            ["distilbert_sst", "--silk"],
            RequiredCheckpointDir: "distilbert_sst",
            ExpectedSignal: "SST"));
    }

    // ---------------------------------------------------------------------
    // Priority 2: ModernBERT (real checkpoint, local gate)
    // ---------------------------------------------------------------------

    [Test]
    public void ModernBert_RealCheckpoint_Silk_Default_Smoke()
    {
        RequireCheckpoint("modernbert");
        RunSmoke(new SmokeCase("modernbert", "default", "silk", "f32", "--silk",
            "real",
            ["modernbert", "--silk"],
            RequiredCheckpointDir: "modernbert",
            ExpectedSignal: "ModernBERT"));
    }

    [Test]
    public void ModernBert_RealCheckpoint_Silk_Benchmark_Smoke()
    {
        RequireCheckpoint("modernbert");
        RunSmoke(new SmokeCase("modernbert", "benchmark", "silk", "f32", "--silk --seq 128 --warmup 1 --iters 1",
            "real",
            ["modernbert", "benchmark", "--silk", "--seq", "128", "--warmup", "1", "--iters", "1"],
            RequiredCheckpointDir: "modernbert",
            ExpectedSignal: "ms"));
    }

    // ---------------------------------------------------------------------
    // Priority 3: EmbeddingGemma2 (real checkpoint, local gate)
    // ---------------------------------------------------------------------

    [Test]
    public void EmbeddingGemma2_RealCheckpoint_Silk_Default_Smoke()
    {
        RequireCheckpoint("embeddinggemma2");
        RunSmoke(new SmokeCase("embeddinggemma2", "default", "silk", "f32", "--silk",
            "real",
            ["embeddinggemma2", "--silk"],
            RequiredCheckpointDir: "embeddinggemma2",
            ExpectedSignal: "EmbeddingGemma"));
    }

    [Test]
    public void EmbeddingGemma2_RealCheckpoint_Silk_Benchmark_Smoke()
    {
        RequireCheckpoint("embeddinggemma2");
        RunSmoke(new SmokeCase("embeddinggemma2", "benchmark", "silk", "f32", "--silk",
            "real",
            ["embeddinggemma2", "benchmark", "--silk"],
            RequiredCheckpointDir: "embeddinggemma2",
            ExpectedSignal: "ms"));
    }
}


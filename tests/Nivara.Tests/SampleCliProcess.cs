using NUnit.Framework;
using System.Diagnostics;

namespace Nivara.Tests;

internal readonly record struct SampleCliResult(int ExitCode, string StdOut, string StdErr, long DurationMs);

internal static class SampleCliProcess
{
    public static string ResolveDllPath(string dllName)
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

    public static void AssertBuilt(string dllPath)
    {
        var dllName = Path.GetFileName(dllPath);
        var sampleName = Path.GetFileNameWithoutExtension(dllName);
        Assert.That(File.Exists(dllPath), Is.True,
            $"{dllName} was not found at {dllPath}. Build the sample before testing "
            + $"(e.g. 'dotnet build samples/{sampleName}/{sampleName}.csproj -c Release') "
            + "or build the solution (e.g. 'dotnet build Nivara.slnx -c Release').");

        AssertFresh(dllPath, dllName, sampleName);
    }

    static void AssertFresh(string dllPath, string dllName, string sampleName)
    {
        if (IsFreshnessCheckDisabled())
            return;

        DateTime dllWriteUtc = File.GetLastWriteTimeUtc(dllPath);
        string? newestInput = null;
        DateTime newestWriteUtc = DateTime.MinValue;
        string newestKind = "sample sources";

        string? projectDir = TryFindSampleProjectDirectory(sampleName);
        if (projectDir is not null)
        {
            foreach (string path in EnumerateSampleSourceInputs(projectDir))
                ConsiderInput(path, "sample sources", ref newestInput, ref newestWriteUtc, ref newestKind);

            foreach (string path in EnumerateSharedBuildInputs(projectDir))
                ConsiderInput(path, "build inputs", ref newestInput, ref newestWriteUtc, ref newestKind);
        }

        if (newestInput is not null && dllWriteUtc < newestWriteUtc)
        {
            Assert.Fail(
                $"{dllName} appears stale relative to {newestKind}. "
                + $"DLL: {dllPath} ({dllWriteUtc:O}, UTC). "
                + $"Newer input: {newestInput} ({newestWriteUtc:O}, UTC). "
                + $"Build the sample before testing (e.g. 'dotnet build samples/{sampleName}/{sampleName}.csproj -c Release') "
                + "or build the solution (e.g. 'dotnet build Nivara.slnx -c Release').");
        }

        // Dependency DLL timestamps can differ by seconds due to copy/build ordering (especially in
        // test-bin copies on CI). Require a small tolerance to avoid false positives while still
        // catching real library-rebuilt/sample-not-rebuilt staleness.
        string? newestDependency = null;
        DateTime newestDependencyWriteUtc = DateTime.MinValue;
        string dependencyKind = "dependency outputs";
        foreach (string path in EnumerateDependencyInputs(dllPath, dllName))
            ConsiderInput(path, "dependency outputs", ref newestDependency, ref newestDependencyWriteUtc, ref dependencyKind);

        if (newestDependency is not null && dllWriteUtc.AddSeconds(30) < newestDependencyWriteUtc)
        {
            Assert.Fail(
                $"{dllName} appears stale relative to {dependencyKind}. "
                + $"DLL: {dllPath} ({dllWriteUtc:O}, UTC). "
                + $"Newer input: {newestDependency} ({newestDependencyWriteUtc:O}, UTC). "
                + $"Build the sample before testing (e.g. 'dotnet build samples/{sampleName}/{sampleName}.csproj -c Release') "
                + "or build the solution (e.g. 'dotnet build Nivara.slnx -c Release').");
        }
    }

    static void ConsiderInput(string path, string kind, ref string? newestInput, ref DateTime newestWriteUtc, ref string newestKind)
    {
        DateTime writeUtc = File.GetLastWriteTimeUtc(path);
        if (writeUtc <= newestWriteUtc)
            return;

        newestWriteUtc = writeUtc;
        newestInput = path;
        newestKind = kind;
    }

    static bool IsFreshnessCheckDisabled()
    {
        string? value = Environment.GetEnvironmentVariable("NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK");
        return string.Equals(value, "1", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "true", StringComparison.OrdinalIgnoreCase);
    }

    static string? TryFindSampleProjectDirectory(string sampleName)
    {
        var baseDir = AppContext.BaseDirectory;
        string candidate = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "..",
            "samples", sampleName));
        return Directory.Exists(candidate) ? candidate : null;
    }

    static IEnumerable<string> EnumerateSampleSourceInputs(string projectDir)
    {
        foreach (string pattern in new[] { "*.cs", "*.csproj", "*.props", "*.targets" })
        {
            foreach (string path in Directory.EnumerateFiles(projectDir, pattern, SearchOption.AllDirectories))
            {
                if (!IsBuildOutputPath(path))
                    yield return path;
            }
        }
    }

    static IEnumerable<string> EnumerateSharedBuildInputs(string projectDir)
    {
        string? samplesDir = Path.GetDirectoryName(projectDir);
        if (samplesDir is null)
            yield break;

        foreach (string name in new[] { "Directory.Build.props", "Directory.Build.targets" })
        {
            string path = Path.Combine(samplesDir, name);
            if (File.Exists(path))
                yield return path;
        }

        string? repoRoot = Path.GetDirectoryName(samplesDir);
        if (repoRoot is null)
            yield break;

        foreach (string name in new[] { "Directory.Build.props", "Directory.Build.targets" })
        {
            string path = Path.Combine(repoRoot, name);
            if (File.Exists(path))
                yield return path;
        }
    }

    static IEnumerable<string> EnumerateDependencyInputs(string dllPath, string dllName)
    {
        string? directory = Path.GetDirectoryName(dllPath);
        if (directory is null)
            yield break;

        foreach (string dependencyName in new[] { "Nivara.dll", "Nivara.Extensions.dll", "Nivara.Samples.dll" })
        {
            if (string.Equals(dependencyName, dllName, StringComparison.OrdinalIgnoreCase))
                continue;

            string path = Path.Combine(directory, dependencyName);
            if (File.Exists(path))
                yield return path;
        }
    }

    static bool IsBuildOutputPath(string path)
    {
        string normalized = path.Replace(Path.AltDirectorySeparatorChar, Path.DirectorySeparatorChar);
        string sep = Path.DirectorySeparatorChar.ToString();
        return normalized.Contains($"{sep}bin{sep}", StringComparison.OrdinalIgnoreCase)
            || normalized.Contains($"{sep}obj{sep}", StringComparison.OrdinalIgnoreCase);
    }

    public static string CreateEmptyWorkingDirectory(string prefix)
    {
        string path = Path.Combine(Path.GetTempPath(), prefix + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(path);
        return path;
    }

    public static void DeleteWorkingDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch { }
    }

    public static SampleCliResult Run(string dllPath, string workingDirectory, int timeoutMs, params string[] args)
        => RunProcess("dotnet", [dllPath, .. args], workingDirectory, timeoutMs);

    public static SampleCliResult RunProcess(string fileName, string[] args, string? workingDirectory, int timeoutMs)
    {
        var startInfo = new ProcessStartInfo(fileName)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
        };
        if (workingDirectory is not null)
            startInfo.WorkingDirectory = workingDirectory;
        foreach (string arg in args)
            startInfo.ArgumentList.Add(arg);

        var stopwatch = Stopwatch.StartNew();
        using var process = Process.Start(startInfo)
            ?? throw new InvalidOperationException($"Failed to start '{fileName}'.");

        Task<string> stdout = process.StandardOutput.ReadToEndAsync();
        Task<string> stderr = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(timeoutMs))
        {
            try { process.Kill(entireProcessTree: true); } catch { }
            process.WaitForExit();
            stopwatch.Stop();
            return new SampleCliResult(-1, stdout.GetAwaiter().GetResult(),
                "TIMEOUT\n" + stderr.GetAwaiter().GetResult(), stopwatch.ElapsedMilliseconds);
        }

        stopwatch.Stop();
        return new SampleCliResult(process.ExitCode, stdout.GetAwaiter().GetResult(),
            stderr.GetAwaiter().GetResult(), stopwatch.ElapsedMilliseconds);
    }

    public static int CalibratedTimeoutMs(string dllPath, string workingDirectory, int floorMs = 30_000,
        int canaryMultiplier = 10, bool applyEnvOverrides = true)
    {
        int canaryMs = MeasureCanaryMs(dllPath, workingDirectory);
        int calibrated = Math.Max(floorMs, canaryMs * canaryMultiplier);
        if (applyEnvOverrides
            && int.TryParse(Environment.GetEnvironmentVariable("NIVARA_CLI_TIMEOUT_MS"), out int overrideMs)
            && overrideMs > 0)
            calibrated = Math.Max(calibrated, overrideMs);
        if (applyEnvOverrides
            && double.TryParse(Environment.GetEnvironmentVariable("NIVARA_CLI_TIMEOUT_MULTIPLIER"), out double multiplier)
            && multiplier > 0)
            calibrated = (int)(calibrated * multiplier);
        return calibrated;
    }

    public static int MeasureCanaryMs(string dllPath, string workingDirectory, int timeoutMs = 60_000)
    {
        var result = Run(dllPath, workingDirectory, timeoutMs, "--help");
        if (result.ExitCode == -1)
            throw new InvalidOperationException($"{Path.GetFileName(dllPath)} canary did not exit within {timeoutMs / 1000} s.");
        return (int)result.DurationMs;
    }
}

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
        string? projectDir = TryFindSampleProjectDirectory(sampleName);
        if (projectDir is null)
            return;

        string? newestSource = null;
        DateTime newestWriteUtc = DateTime.MinValue;
        foreach (string path in EnumerateSampleSourceInputs(projectDir))
        {
            DateTime writeUtc = File.GetLastWriteTimeUtc(path);
            if (writeUtc > newestWriteUtc)
            {
                newestWriteUtc = writeUtc;
                newestSource = path;
            }
        }

        if (newestSource is null)
            return;

        DateTime dllWriteUtc = File.GetLastWriteTimeUtc(dllPath);
        if (dllWriteUtc >= newestWriteUtc)
            return;

        Assert.Fail(
            $"{dllName} appears stale relative to sample sources. "
            + $"DLL: {dllPath} ({dllWriteUtc:O}, UTC). "
            + $"Newest source: {newestSource} ({newestWriteUtc:O}, UTC). "
            + $"Build the sample before testing (e.g. 'dotnet build samples/{sampleName}/{sampleName}.csproj -c Release') "
            + "or build the solution (e.g. 'dotnet build Nivara.slnx -c Release').");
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
        foreach (string pattern in new[] { "*.cs", "*.csproj" })
        {
            foreach (string path in Directory.EnumerateFiles(projectDir, pattern, SearchOption.AllDirectories))
            {
                if (!IsBuildOutputPath(path))
                    yield return path;
            }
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

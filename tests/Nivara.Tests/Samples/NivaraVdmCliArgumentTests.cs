using Nivara.AI;
using NUnit.Framework;
using System.Globalization;

namespace Nivara.Tests.Samples;

/// <summary>
/// Guard for the NivaraVdm <c>--decision-log</c> mode (#1919). The mode is the
/// compile-checked library-user example for batch decisions, epsilon metadata,
/// ranking, and outcome logs. Propensity numbers are same-runtime only.
/// </summary>
[TestFixture]
public class NivaraVdmCliArgumentTests
{
    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("NivaraVdm.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-vdm-cli-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        SampleCliProcess.AssertBuilt(DllPath);
        ProcessTimeoutMs = SampleCliProcess.CalibratedTimeoutMs(DllPath, CliWorkingDirectory);
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void DecisionLog_MissingEmbedder_FailsBeforeTheMode()
    {
        var result = Run("--decision-log");

        Assert.That(result.ExitCode, Is.Not.EqualTo(0),
            $"expected a non-zero exit, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Missing required --embedder"));
        Assert.That(result.StdOut, Does.Not.Contain("decision-log state="));
    }

    [Test]
    public void DecisionLog_HashEmbedder_PrintsLogsAndTieBreakAndRepeats()
    {
        var first = Run("--decision-log", "--embedder", "hash");
        var second = Run("--decision-log", "--embedder", "hash");

        AssertCompleted(first);
        AssertCompleted(second);
        Assert.That(StableLines(second.StdOut), Is.EqualTo(StableLines(first.StdOut)),
            "two hash runs did not print the same decision-log lines");
    }

    static void AssertCompleted(SampleCliResult result)
    {
        Assert.That(result.ExitCode, Is.EqualTo(0),
            $"expected exit 0, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}{Environment.NewLine}stdout:{Environment.NewLine}{result.StdOut}");
        Assert.That(result.StdOut, Does.Not.Contain("Serving decision endpoint"));
        Assert.That(result.StdOut, Does.Contain("--decision-log: demo complete."));

        var lines = StableLines(result.StdOut);
        Assert.That(lines, Has.Length.EqualTo(4));
        Assert.That(lines[0], Does.StartWith("decision-log state=state-0 "));
        Assert.That(lines[1], Does.StartWith("decision-log state=state-1 "));
        Assert.That(lines[2], Does.StartWith("decision-log state=state-2 "));
        AssertLogShape(lines[0]);
        AssertLogShape(lines[1]);
        AssertLogShape(lines[2]);
        Assert.That(lines[3], Does.StartWith("decision-log ranking: acct-3:0.9, bill-3:0.9, ship-3:0.4 | "));
        Assert.That(lines[3], Does.Contain(VdmRanking.DefaultSemantics));
    }

    static void AssertLogShape(string line)
    {
        Assert.That(line, Does.Contain(" answer="));
        Assert.That(line, Does.Contain(" action="));
        Assert.That(line, Does.Not.Contain("action=null"));
        Assert.That(line, Does.Match(@"exploratory=(True|False)"));
        Assert.That(line, Does.Match(@"evidence=account:\[[^\[\]]+\]"));
        Assert.That(line, Does.Match(@";billing:\[[^\[\]]+\]"));
        Assert.That(line, Does.Match(@";shipping:\[[^\[\]]+\]"));

        string propensity = line.Split(" propensity=")[1].Split(' ')[0];
        Assert.That(double.TryParse(propensity, NumberStyles.Float, CultureInfo.InvariantCulture, out double value), Is.True, line);
        Assert.That(double.IsFinite(value), Is.True, line);
        Assert.That(value, Is.GreaterThan(0d).And.LessThanOrEqualTo(1d));
    }

    static string[] StableLines(string stdout) =>
        stdout.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(line => line.StartsWith("decision-log ", StringComparison.Ordinal))
            .ToArray();

    static SampleCliResult Run(params string[] args) =>
        SampleCliProcess.Run(DllPath, CliWorkingDirectory, ProcessTimeoutMs, args);
}

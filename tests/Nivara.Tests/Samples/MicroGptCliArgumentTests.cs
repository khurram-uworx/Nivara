using NUnit.Framework;

namespace Nivara.Tests.Samples;

/// <summary>
/// Guard for the MicroGpt sample CLI argument surface (#1995). Spawns the built sample and
/// asserts the guard's observable contract: exit code 2 and the message on stderr. MicroGpt is
/// intentionally CPU-only (faithful Karpathy per-position reference); Silk options must be rejected
/// loudly as unknown options.
/// </summary>
[TestFixture]
public class MicroGptCliArgumentTests
{
    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("MicroGpt.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-microgpt-cli-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        SampleCliProcess.AssertBuilt(DllPath);
        ProcessTimeoutMs = SampleCliProcess.CalibratedTimeoutMs(DllPath, CliWorkingDirectory);
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void Silk_RejectedAsUnknownOption()
    {
        var result = Run("--silk");
        Assert.That(result.ExitCode, Is.EqualTo(2),
            $"expected exit code 2, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("Unknown option '--silk'."),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    static SampleCliResult Run(params string[] args) => SampleCliProcess.Run(DllPath, CliWorkingDirectory, ProcessTimeoutMs, args);
}

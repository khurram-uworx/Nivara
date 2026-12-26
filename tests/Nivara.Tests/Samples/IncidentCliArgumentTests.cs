using NUnit.Framework;

namespace Nivara.Tests.Samples;

/// <summary>
/// Guard for the NivaraIncident sample CLI. An unrecognized dash token is rejected
/// before a command runs. A known flag is not that error.
/// </summary>
[TestFixture]
public class IncidentCliArgumentTests
{
    static int ProcessTimeoutMs = 30_000;
    static readonly string DllPath = SampleCliProcess.ResolveDllPath("NivaraIncident.dll");
    static readonly string CliWorkingDirectory = SampleCliProcess.CreateEmptyWorkingDirectory("nivara-incident-cli-");

    [OneTimeSetUp]
    public void TheSampleMustBeBuilt()
    {
        SampleCliProcess.AssertBuilt(DllPath);
        ProcessTimeoutMs = SampleCliProcess.CalibratedTimeoutMs(DllPath, CliWorkingDirectory);
    }

    [OneTimeTearDown]
    public void RemoveCliWorkingDirectory() => SampleCliProcess.DeleteWorkingDirectory(CliWorkingDirectory);

    [Test]
    public void UnknownOption_Rejected()
    {
        AssertRejected(Run("streamix", "--blas"), "Unknown option '--blas'.");
        AssertRejected(Run("analyze", "--nope"), "Unknown option '--nope'.");
        AssertRejected(Run("analyze", "--clblast"), "--clblast is valid on streamix, or on analyze --benchmark --compare.");
        AssertRejected(Run("streamix", "--clblast", "--openblas"), "--clblast and --openblas cannot be combined.");
    }

    [Test]
    public void KnownFlag_IsNotAnUnknownOption()
    {
        SampleCliResult result = Run("streamix", "--threads", "2");
        Assert.That(result.ExitCode, Is.EqualTo(1),
            $"expected the scoped-flag reject, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain("--threads is an option of '--openblas' only"));
        Assert.That(result.StdErr, Does.Not.Contain("Unknown option"));
    }

    static void AssertRejected(SampleCliResult result, string message)
    {
        Assert.That(result.ExitCode, Is.EqualTo(1),
            $"expected exit code 1, got {result.ExitCode}. stderr:{Environment.NewLine}{result.StdErr}");
        Assert.That(result.StdErr, Does.Contain(message),
            $"stderr did not contain the guard message. stderr:{Environment.NewLine}{result.StdErr}");
    }

    static SampleCliResult Run(params string[] args) =>
        SampleCliProcess.Run(DllPath, CliWorkingDirectory, ProcessTimeoutMs, args);
}

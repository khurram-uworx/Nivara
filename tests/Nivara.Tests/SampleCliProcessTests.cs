using NUnit.Framework;

namespace Nivara.Tests;

[TestFixture]
public sealed class SampleCliProcessTests
{
    [Test]
    public void AssertBuilt_WhenDllIsMissing_FailsWithBuildMessage()
    {
        string dllPath = Path.Combine(Path.GetTempPath(), "NoSuchSampleMissing.dll");

        var ex = Assert.Throws<AssertionException>(() => SampleCliProcess.AssertBuilt(dllPath));

        Assert.That(ex!.Message, Does.Contain("NoSuchSampleMissing.dll was not found"));
        Assert.That(ex.Message, Does.Contain("dotnet build samples/NoSuchSampleMissing/NoSuchSampleMissing.csproj -c Release"));
    }

    [Test]
    public void AssertBuilt_WhenDllIsStale_FailsWithFreshnessMessage()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "nivara-sample-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string dllPath = Path.Combine(tempDir, "NivaraInference.dll");
            File.WriteAllText(dllPath, "not-a-real-dll");
            File.SetLastWriteTimeUtc(dllPath, DateTime.UtcNow.AddDays(-30));

            var ex = Assert.Throws<AssertionException>(() => SampleCliProcess.AssertBuilt(dllPath));

            Assert.That(ex!.Message, Does.Contain("appears stale relative to sample sources"));
            Assert.That(ex.Message, Does.Contain("NivaraInference.dll"));
            Assert.That(ex.Message, Does.Contain("dotnet build samples/NivaraInference/NivaraInference.csproj -c Release"));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Test]
    public void AssertBuilt_WhenSourceDirectoryIsMissing_SkipsFreshnessCheck()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "nivara-sample-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string dllPath = Path.Combine(tempDir, "NoSuchSample.dll");
            File.WriteAllText(dllPath, "not-a-real-dll");
            File.SetLastWriteTimeUtc(dllPath, DateTime.UtcNow.AddYears(-10));

            Assert.DoesNotThrow(() => SampleCliProcess.AssertBuilt(dllPath));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Test]
    public void AssertBuilt_WhenDllIsFresh_DoesNotFail()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "nivara-sample-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string dllPath = Path.Combine(tempDir, "NivaraInference.dll");
            File.WriteAllText(dllPath, "not-a-real-dll");
            File.SetLastWriteTimeUtc(dllPath, DateTime.UtcNow.AddDays(1));

            Assert.DoesNotThrow(() => SampleCliProcess.AssertBuilt(dllPath));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Test]
    public void AssertBuilt_WhenDependencyDllIsNewer_FailsWithDependencyMessage()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "nivara-sample-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        try
        {
            string dllPath = Path.Combine(tempDir, "NoSuchSample.dll");
            File.WriteAllText(dllPath, "not-a-real-dll");
            File.SetLastWriteTimeUtc(dllPath, DateTime.UtcNow.AddDays(-2));

            string dependencyPath = Path.Combine(tempDir, "Nivara.dll");
            File.WriteAllText(dependencyPath, "dependency");
            File.SetLastWriteTimeUtc(dependencyPath, DateTime.UtcNow.AddDays(-1));

            var ex = Assert.Throws<AssertionException>(() => SampleCliProcess.AssertBuilt(dllPath));

            Assert.That(ex!.Message, Does.Contain("appears stale relative to dependency outputs"));
            Assert.That(ex.Message, Does.Contain("Nivara.dll"));
            Assert.That(ex.Message, Does.Contain("dotnet build samples/NoSuchSample/NoSuchSample.csproj -c Release"));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Test]
    [NonParallelizable]
    public void AssertBuilt_WhenFreshnessCheckDisabled_SkipsStaleCheck()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), "nivara-sample-cli-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(tempDir);
        string? previous = Environment.GetEnvironmentVariable("NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK");
        try
        {
            Environment.SetEnvironmentVariable("NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK", "1");

            string dllPath = Path.Combine(tempDir, "NivaraInference.dll");
            File.WriteAllText(dllPath, "not-a-real-dll");
            File.SetLastWriteTimeUtc(dllPath, DateTime.UtcNow.AddDays(-30));

            Assert.DoesNotThrow(() => SampleCliProcess.AssertBuilt(dllPath));
        }
        finally
        {
            Environment.SetEnvironmentVariable("NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK", previous);
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }
}

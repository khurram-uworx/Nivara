namespace Nivara.Tests.Gpu;

using NUnit.Framework;

[SetUpFixture]
public sealed class GpuTestSuiteGuard
{
    [OneTimeSetUp]
    public void SkipOnCi()
    {
        if (string.Equals(Environment.GetEnvironmentVariable("CI"), "true", StringComparison.OrdinalIgnoreCase))
            Assert.Ignore("GPU tests are not run on CI.");
    }
}

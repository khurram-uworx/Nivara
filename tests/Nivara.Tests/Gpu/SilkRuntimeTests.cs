using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

[TestFixture]
[Category("Gpu")]
public sealed class SilkRuntimeTests
{
    [Test]
    public void Dispose_WithoutCompiledKernels_DoesNotCrash()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch (Exception ex)
        {
            Assert.Ignore($"No OpenCL GPU available; skipping Silk runtime dispose verification. {ex.Message}");
            return;
        }

        using (runtime)
        {
            // No kernels compiled, no commands enqueued: pure issue-1150 construct+dispose shape.
            Assert.That(runtime.DeviceName, Is.Not.Null.And.Not.Empty);
        }
    }
}

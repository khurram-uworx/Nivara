namespace Nivara.Tests.Gpu;

using NUnit.Framework;

internal static class SilkTestGuards
{
    /// <summary>
    /// Skips the test only when no OpenCL GPU/device is available. Real Silk init/build/kernel
    /// failures propagate so they are not hidden as environment skips.
    /// </summary>
    public static void IgnoreIfNoGpu(Exception ex)
    {
        if (string.Equals(Environment.GetEnvironmentVariable("CI"), "true", StringComparison.OrdinalIgnoreCase))
            Assert.Ignore("GPU tests are not run on CI.");

        if (ex is DllNotFoundException || ex is FileNotFoundException)
            Assert.Ignore($"No OpenCL runtime available; skipping. ({ex.Message})");

        if (ex is InvalidOperationException ioe
            && (ioe.Message.Contains("none was found", StringComparison.Ordinal)
                || ioe.Message.Contains("non-GPU device type", StringComparison.Ordinal)))
            Assert.Ignore($"No OpenCL GPU device available; skipping. ({ioe.Message})");
    }
}

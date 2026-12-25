using System.Runtime.InteropServices;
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
            SilkTestGuards.IgnoreIfNoGpu(ex);
            throw;
        }

        using (runtime)
        {
            // No kernels compiled, no commands enqueued: pure issue-1150 construct+dispose shape.
            Assert.That(runtime.DeviceName, Is.Not.Null.And.Not.Empty);
        }
    }

    [Test]
    public void DownloadSByte_And_DownloadByte_RoundTripSignBoundary()
    {
        SilkRuntime runtime;
        try
        {
            runtime = new SilkRuntime();
        }
        catch (Exception ex)
        {
            SilkTestGuards.IgnoreIfNoGpu(ex);
            throw;
        }

        using (runtime)
        {
            // Same device bits, two interpretations. Quantizer parity never isolates this.
            sbyte[] signed = [-128, -1, 0, 1, 127];
            byte[] unsignedBits = [128, 255, 0, 1, 127];
            Assert.That(MemoryMarshal.Cast<sbyte, byte>(signed).ToArray(), Is.EqualTo(unsignedBits));

            nint buffer = runtime.AllocateBytes((ulong)signed.Length);
            try
            {
                runtime.Upload(buffer, signed);
                Assert.That(runtime.DownloadSByte(buffer, signed.Length), Is.EqualTo(signed));
                Assert.That(runtime.DownloadByte(buffer, signed.Length), Is.EqualTo(unsignedBits));
            }
            finally
            {
                runtime.Release(buffer);
            }
        }
    }
}

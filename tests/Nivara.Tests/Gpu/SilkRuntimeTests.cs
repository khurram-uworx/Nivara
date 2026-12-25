using System.Numerics;
using System.Runtime.InteropServices;
using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

[TestFixture]
[Category("Gpu")]
public sealed class SilkRuntimeTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch (Exception ex) { SilkTestGuards.IgnoreIfNoGpu(ex); throw; }
    }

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

    [Test]
    public void Download_RoundTripPreservesBits()
    {
        using SilkRuntime runtime = Device();
        float[] values =
        [
            -0.0f,
            -1.0f,
            0.0f,
            BitConverter.Int32BitsToSingle(0x7FC00001),
        ];

        nint buffer = runtime.Allocate(values.Length);
        try
        {
            runtime.Upload(buffer, values);
            float[] actual = runtime.Download(buffer, values.Length);
            Assert.That(actual, Has.Length.EqualTo(values.Length));
            for (int i = 0; i < values.Length; i++)
            {
                Assert.That(BitConverter.SingleToInt32Bits(actual[i]),
                    Is.EqualTo(BitConverter.SingleToInt32Bits(values[i])),
                    $"index {i}");
            }
        }
        finally
        {
            runtime.Release(buffer);
        }
    }

    [Test]
    public void DownloadInt_RoundTripSignBoundary()
    {
        using SilkRuntime runtime = Device();
        int[] values = [int.MinValue, -1, 0, 1, int.MaxValue];
        nint buffer = runtime.AllocateBytes((ulong)values.Length * sizeof(int));
        try
        {
            runtime.Upload(buffer, values);
            Assert.That(runtime.DownloadInt(buffer, values.Length), Is.EqualTo(values));
        }
        finally
        {
            runtime.Release(buffer);
        }
    }

    [Test]
    public void DownloadUshort_RoundTripHighBit()
    {
        using SilkRuntime runtime = Device();
        ushort[] values = [0, 1, 0x8000, 0xFFFF];
        nint buffer = runtime.AllocateUshort(values.Length);
        try
        {
            runtime.Upload(buffer, values);
            Assert.That(runtime.DownloadUshort(buffer, values.Length), Is.EqualTo(values));
        }
        finally
        {
            runtime.Release(buffer);
        }
    }

    [Test]
    public void DownloadBFloat16_RoundTripMatchesUshortBits()
    {
        using SilkRuntime runtime = Device();
        ushort[] bits = [0x0000, 0x8000, 0x3F80, 0xFF80];
        var values = new BFloat16[bits.Length];
        for (int i = 0; i < bits.Length; i++)
            values[i] = BitConverter.UInt16BitsToBFloat16(bits[i]);

        nint buffer = runtime.AllocateBFloat16(values.Length);
        try
        {
            runtime.Upload(buffer, values);
            BFloat16[] actual = runtime.DownloadBFloat16(buffer, values.Length);
            Assert.That(runtime.DownloadUshort(buffer, values.Length), Is.EqualTo(bits));
            Assert.That(actual, Has.Length.EqualTo(bits.Length));
            for (int i = 0; i < bits.Length; i++)
                Assert.That(BitConverter.BFloat16ToUInt16Bits(actual[i]), Is.EqualTo(bits[i]), $"index {i}");
        }
        finally
        {
            runtime.Release(buffer);
        }
    }
}

using Nivara.Silk;
using NUnit.Framework;

namespace Nivara.Tests.Gpu;

/// <summary>
/// Minimal OpenCL subgroup semantics probe for #1889. Validates that the subgroup
/// broadcast/shuffle primitives named in the reverted #1886 cooperative Q5_0 gate/up attempt
/// actually share lane-0 header values across a 32-lane subgroup on the current driver.
/// </summary>
[Category("Gpu")]
public sealed class SilkSubgroupBroadcastShuffleProbeTests
{
    static SilkRuntime Device()
    {
        try { return new SilkRuntime(); }
        catch { Assert.Ignore("No OpenCL GPU available; skipping Silk subgroup probe."); throw; }
    }

    [Test]
    public void SubgroupBroadcastShuffleProbe_Lane0Header_IsSharedAcross32Lanes()
    {
        using var silk = Device();
        if (!silk.SupportsSubgroups || !silk.HasKernel(SilkKernels.SubgroupBroadcastShuffleProbe))
            Assert.Ignore("Subgroups not supported on this device; skipping subgroup probe.");

        const float dVal = 0.125f;      // representative Q5_0 block scale (fp16-representable)
        const uint qhVal = 0xA5B6C7D8u; // representative Q5_0 qh bit pattern

        nint outFloat = silk.Allocate(32 * 4);
        nint outUintBits = silk.Allocate(32 * 4);
        try
        {
            SilkLauncher.SubgroupBroadcastShuffleProbe(silk, outFloat, outUintBits, dVal, qhVal);

            float[] floats = silk.Download(outFloat, 32 * 4);
            float[] uintBits = silk.Download(outUintBits, 32 * 4);

            int observedSubgroupSize = (int)floats[1];
            Assert.That(observedSubgroupSize, Is.EqualTo(32),
                "Probe assumes 32-lane subgroup shape (local size 32). " +
                $"Observed subgroup size={observedSubgroupSize}. Device: {silk}");

            for (int lane = 0; lane < 32; lane++)
            {
                int f = lane * 4;
                int u = lane * 4;

                Assert.That((int)floats[f + 0], Is.EqualTo(lane), $"lane id mismatch at lane {lane}");
                Assert.That((int)floats[f + 1], Is.EqualTo(32), $"subgroup size mismatch at lane {lane}");

                Assert.That(floats[f + 2], Is.EqualTo(dVal),
                    $"sub_group_broadcast(float d) did not share lane-0 value at lane {lane}; " +
                    "this would explain #1886 cooperative Q5_0 header decode corruption.");

                uint gotQh = BitConverter.SingleToUInt32Bits(uintBits[u + 2]);
                Assert.That(gotQh, Is.EqualTo(qhVal),
                    $"sub_group_broadcast(uint qh) did not share lane-0 value at lane {lane} " +
                    $"(got 0x{gotQh:X8}, expected 0x{qhVal:X8}).");

                if (silk.SubgroupIntel)
                {
                    Assert.That(floats[f + 3], Is.EqualTo(dVal),
                        $"intel_sub_group_shuffle(float d, 0) did not share lane-0 value at lane {lane}.");

                    uint gotShuffleQh = BitConverter.SingleToUInt32Bits(uintBits[u + 3]);
                    Assert.That(gotShuffleQh, Is.EqualTo(qhVal),
                        $"intel_sub_group_shuffle(uint qh, 0) did not share lane-0 value at lane {lane} " +
                        $"(got 0x{gotShuffleQh:X8}, expected 0x{qhVal:X8}).");
                }
                else
                {
                    // Kernel only emits intel_sub_group_shuffle when SILK_SUBGROUP_INTEL is defined.
                    Assert.That(floats[f + 3], Is.EqualTo(-555.0f),
                        $"Expected shuffle sentinel on non-Intel-subgroup device at lane {lane}.");
                    uint gotShuffleQh = BitConverter.SingleToUInt32Bits(uintBits[u + 3]);
                    Assert.That(gotShuffleQh, Is.EqualTo(0xFEEDFACEu),
                        $"Expected shuffle sentinel on non-Intel-subgroup device at lane {lane}.");
                }
            }
        }
        finally
        {
            silk.Release(outFloat);
            silk.Release(outUintBits);
        }
    }
}

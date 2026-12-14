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
    public void SubgroupBroadcastShuffleProbe_Lane0Header_IsSharedAcrossSubgroupLanes()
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
            Assert.That(observedSubgroupSize, Is.GreaterThan(0).And.LessThanOrEqualTo(32),
                $"Unexpected subgroup size. Device: {silk}");
            TestContext.Out.WriteLine($"subgroup probe device={silk} subgroupSize={observedSubgroupSize} intel={silk.SubgroupIntel} khr={silk.SubgroupKhr}");

            for (int lane = 0; lane < 32; lane++)
            {
                int f = lane * 4;
                int u = lane * 4;
                int sgLocal = (int)floats[f + 0];
                int sgSize = (int)floats[f + 1];

                Assert.That(sgSize, Is.EqualTo(observedSubgroupSize), $"subgroup size mismatch at local lane {lane}");
                Assert.That(sgLocal, Is.EqualTo(lane % observedSubgroupSize),
                    $"subgroup local id mismatch at work-item {lane} (sgSize={observedSubgroupSize})");

                Assert.That(floats[f + 2], Is.EqualTo(dVal),
                    $"broadcast(float d) did not share subgroup-lane-0 value at work-item {lane} (sgLocal={sgLocal}); " +
                    "this would explain #1886 cooperative Q5_0 header decode corruption.");

                uint gotQh = BitConverter.SingleToUInt32Bits(uintBits[u + 2]);
                Assert.That(gotQh, Is.EqualTo(qhVal),
                    $"broadcast(uint qh) did not share subgroup-lane-0 value at work-item {lane} " +
                    $"(sgLocal={sgLocal}, got 0x{gotQh:X8}, expected 0x{qhVal:X8}).");

                if (silk.SubgroupIntel)
                {
                    Assert.That(floats[f + 3], Is.EqualTo(dVal),
                        $"intel_sub_group_shuffle(float d, 0) did not share subgroup-lane-0 value at work-item {lane}.");

                    uint gotShuffleQh = BitConverter.SingleToUInt32Bits(uintBits[u + 3]);
                    Assert.That(gotShuffleQh, Is.EqualTo(qhVal),
                        $"intel_sub_group_shuffle(uint qh, 0) did not share subgroup-lane-0 value at work-item {lane} " +
                        $"(got 0x{gotShuffleQh:X8}, expected 0x{qhVal:X8}).");
                }
                else
                {
                    // Kernel only emits intel_sub_group_shuffle when SILK_SUBGROUP_INTEL is defined.
                    Assert.That(floats[f + 3], Is.EqualTo(-555.0f),
                        $"Expected shuffle sentinel on non-Intel-subgroup device at work-item {lane}.");
                    uint gotShuffleQh = BitConverter.SingleToUInt32Bits(uintBits[u + 3]);
                    Assert.That(gotShuffleQh, Is.EqualTo(0xFEEDFACEu),
                        $"Expected shuffle sentinel on non-Intel-subgroup device at work-item {lane}.");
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

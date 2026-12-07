using Nivara.PerformanceTests;
using NUnit.Framework;

namespace Nivara.Tests.PerfGate;

[TestFixture]
public class GateEvaluatorTests
{
    const string BandwidthBoundRow = "Qwen LM head matmul [1x896 @ 151936x896]";
    const string StableRow = "ColumnAdd 1M x float";

    static GateRow Row(string name, double opsPerSec, double bytesPerOp = 0, double gen0PerOp = 0)
        => new(name, opsPerSec, bytesPerOp, gen0PerOp);

    [Test]
    public void EvaluateRow_BandwidthBoundThreeTimesSlowerUnderLoad_Passes()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 100);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 300);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.False);
        Assert.That(verdict.OpsFloor, Is.EqualTo(GateEvaluator.BandwidthBoundMinOpsFraction));
        Assert.That(verdict.CatastrophicOpsFloor, Is.EqualTo(GateEvaluator.BandwidthBoundMinOpsFraction));
    }

    [Test]
    public void EvaluateRow_BandwidthBoundJustAboveFloor_Passes()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 260);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 1000);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.OpsOk, Is.True);
        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_BandwidthBoundAtExactBandwidthFloor_Passes()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 100);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 400);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.OpsOk, Is.True);
        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_BandwidthBoundBelowBandwidthFloor_Fails()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 80);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 400);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.OpsOk, Is.False);
        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_BandwidthBoundOpsFineButAllocationOverFloor_Fails()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 400, bytesPerOp: 1011, gen0PerOp: 0);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 400, bytesPerOp: 1000, gen0PerOp: 0);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.OpsOk, Is.True);
        Assert.That(verdict.BytesOk, Is.False);
        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_BandwidthBoundOpsFineButGen0OverTolerance_Fails()
    {
        var measured = Row(BandwidthBoundRow, opsPerSec: 400, bytesPerOp: 1000, gen0PerOp: 0.06);
        var baseline = Row(BandwidthBoundRow, opsPerSec: 400, bytesPerOp: 1000, gen0PerOp: 0);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: true);

        Assert.That(verdict.OpsOk, Is.True);
        Assert.That(verdict.Gen0Ok, Is.False);
        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_StableRowThreeTimesSlower_Fails()
    {
        var measured = Row(StableRow, opsPerSec: 333);
        var baseline = Row(StableRow, opsPerSec: 1000);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.OpsOk, Is.False);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_StableRowJustBelowOpsFloor_AllocClean_WarnsWithoutHardFail()
    {
        var measured = Row(StableRow, opsPerSec: 899);
        var baseline = Row(StableRow, opsPerSec: 1000);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.True);
        Assert.That(verdict.OpsOk, Is.False);
        Assert.That(verdict.BytesOk, Is.True);
        Assert.That(verdict.Gen0Ok, Is.True);
    }

    [Test]
    public void EvaluateRow_StableRowIssue354FrameSliceShape_AllocClean_WarnsWithoutHardFail()
    {
        // #354: Frame Slice 7,091 -> 5,366 ops/s (75.7%) with byte-identical B/op and gen0.
        var baseline = Row("Frame Slice [10k x 128]", opsPerSec: 7090.689924129618, bytesPerOp: 89942.4, gen0PerOp: 0.02);
        var measured = Row("Frame Slice [10k x 128]", opsPerSec: 5366.0, bytesPerOp: 89936.0, gen0PerOp: 0.02);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.True);
        Assert.That(verdict.OpsOk, Is.False);
        Assert.That(verdict.BytesOk, Is.True);
        Assert.That(verdict.Gen0Ok, Is.True);
    }

    [Test]
    public void EvaluateRow_StableRowAtExactOpsFloor_Passes()
    {
        var measured = Row(StableRow, opsPerSec: 900);
        var baseline = Row(StableRow, opsPerSec: 1000);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.OpsOk, Is.True);
        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.False);
    }

    [Test]
    public void EvaluateRow_StableRowAboveOpsFloor_Passes()
    {
        var measured = Row(StableRow, opsPerSec: 910);
        var baseline = Row(StableRow, opsPerSec: 1000);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.False);
        Assert.That(verdict.Warn, Is.False);
        Assert.That(verdict.OpsFloor, Is.EqualTo(0.90).Within(1e-12));
        Assert.That(verdict.CatastrophicOpsFloor, Is.EqualTo(0.50).Within(1e-12));
    }

    [Test]
    public void EvaluateRow_StableRowBelowCatastrophicFloor_HardFails()
    {
        var measured = Row(StableRow, opsPerSec: 490, bytesPerOp: 1000, gen0PerOp: 0.10);
        var baseline = Row(StableRow, opsPerSec: 1000, bytesPerOp: 1000, gen0PerOp: 0.10);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.Warn, Is.False);
        Assert.That(verdict.OpsOk, Is.False);
    }

    [Test]
    public void EvaluateRow_StableRowAllocRegression_HardFailsEvenWhenOpsAreFine()
    {
        var measured = Row(StableRow, opsPerSec: 1000, bytesPerOp: 200, gen0PerOp: 0.10);
        var baseline = Row(StableRow, opsPerSec: 1000, bytesPerOp: 100, gen0PerOp: 0.10);

        var verdict = GateEvaluator.EvaluateRow(measured, baseline, 0.90, bandwidthBound: false);

        Assert.That(verdict.HardFail, Is.True);
        Assert.That(verdict.Warn, Is.False);
        Assert.That(verdict.BytesOk, Is.False);
    }

    [Test]
    public void EvaluateRow_CustomToleranceAppliesToStableRowsOnly()
    {
        var stable = GateEvaluator.EvaluateRow(
            Row(StableRow, opsPerSec: 810), Row(StableRow, opsPerSec: 1000), minOpsFraction: 0.80, bandwidthBound: false);
        var unstable = GateEvaluator.EvaluateRow(
            Row(BandwidthBoundRow, opsPerSec: 80), Row(BandwidthBoundRow, opsPerSec: 400), minOpsFraction: 0.80, bandwidthBound: true);

        Assert.That(stable.HardFail, Is.False);
        Assert.That(stable.Warn, Is.False);
        Assert.That(stable.OpsFloor, Is.EqualTo(0.80).Within(1e-12));
        Assert.That(unstable.HardFail, Is.True);
        Assert.That(unstable.Warn, Is.False);
        Assert.That(unstable.OpsFloor, Is.EqualTo(GateEvaluator.BandwidthBoundMinOpsFraction));
    }
}

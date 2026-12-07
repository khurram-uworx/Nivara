namespace Nivara.PerformanceTests;

/// <summary>
/// The per-row metrics the <c>--compare</c> gate consumes. The harness measures
/// <c>NsPerOp</c> too, but the gate policy has no use for it - keeping this record
/// minimal lets <see cref="GateEvaluator"/> be compiled into both the harness and
/// the test project as a shared source file (no project reference).
/// </summary>
internal sealed record GateRow(string Name, double OpsPerSec, double BytesPerOp, double Gen0PerOp);

/// <summary>
/// Pure per-row decision logic for the <c>--compare</c> no-regression gate (issue #420, #354).
/// B/op and gen0 are hard regression signals for every row. ops/s is load-sensitive on shared
/// machines: stable rows gate ops/s at a warn/target floor (<see cref="DefaultMinOpsFraction"/>)
/// and only hard-fail below a catastrophic floor (<see cref="CatastrophicMinOpsFraction"/>), so
/// an allocation-neutral throughput wobble warns but does not block. Bandwidth-bound rows
/// (single-row GEMV / memory-streaming kernels - the Qwen decode and prefill scenarios, ~30 GB/s
/// effective DRAM ceiling) see ops/s swing ~2.5-3x with machine state while B/op stays
/// byte-stable, so their ops/s leg uses a single wide catastrophic floor
/// (<see cref="BandwidthBoundMinOpsFraction"/>) with no separate warn band. Shared with the test
/// project via a linked compile (see Nivara.Tests.csproj).
/// </summary>
internal static class GateEvaluator
{
    /// <summary>Default ops/s floor for stable rows, as a fraction of the baseline.</summary>
    public const double DefaultMinOpsFraction = 0.90;

    /// <summary>
    /// Catastrophic ops/s floor for stable rows. An allocation-neutral throughput drop below this
    /// is treated as a hard regression (not load noise). Stable rows between this floor and
    /// <see cref="DefaultMinOpsFraction"/> produce a non-blocking warning when B/op and gen0 are clean.
    /// </summary>
    public const double CatastrophicMinOpsFraction = 0.50;

    /// <summary>B/op floor - measured allocation must not exceed the baseline reading by more than 1%.</summary>
    public const double MaxAllocationFraction = 1.01;

    /// <summary>gen0 floor - GC scheduling is not allocation-proportional, so a small plus is tolerated.</summary>
    public const double Gen0Tolerance = 0.05;

    /// <summary>
    /// ops/s floor for bandwidth-bound rows. DRAM-bandwidth-bound kernels read 2.5-3x slower
    /// under machine load, which swamps the ~10% deltas real perf changes produce - so the
    /// floor is wide enough to absorb observed machine-state drift while still catching
    /// catastrophic (4x+) regressions. This is the only ops/s floor for bandwidth-bound rows.
    /// </summary>
    public const double BandwidthBoundMinOpsFraction = 0.25;

    /// <summary>Per-row gate verdict. Each leg's pass state is surfaced so the caller can render it.</summary>
    internal sealed record Verdict(
        bool HardFail,
        bool Warn,
        bool OpsOk,
        bool BytesOk,
        bool Gen0Ok,
        double OpsFloor,
        double CatastrophicOpsFloor);

    /// <summary>Evaluates one measured row against its baseline row under the gate policy.</summary>
    internal static Verdict EvaluateRow(
        GateRow current,
        GateRow baseline,
        double minOpsFraction,
        bool bandwidthBound)
    {
        double opsFloor = bandwidthBound ? BandwidthBoundMinOpsFraction : minOpsFraction;
        double catastrophicOpsFloor = bandwidthBound ? BandwidthBoundMinOpsFraction : CatastrophicMinOpsFraction;
        bool opsOk = current.OpsPerSec >= baseline.OpsPerSec * opsFloor;
        bool opsCatastrophicOk = current.OpsPerSec >= baseline.OpsPerSec * catastrophicOpsFloor;
        bool bytesOk = current.BytesPerOp <= baseline.BytesPerOp * MaxAllocationFraction;
        bool gen0Ok = current.Gen0PerOp <= baseline.Gen0PerOp + Gen0Tolerance;

        bool hardFail = !bytesOk || !gen0Ok || !opsCatastrophicOk;
        bool warn = !hardFail && !opsOk;
        return new Verdict(hardFail, warn, opsOk, bytesOk, gen0Ok, opsFloor, catastrophicOpsFloor);
    }
}

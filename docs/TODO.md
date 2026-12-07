# TODO: Issue #354 — perf gate ops/s-only flakiness (Frame Slice / AutoDiff RMSNorm)

## Problem

Issue #354 (`khurram-uworx/Nivara#354`, open): `--compare` against `tests/Nivara.PerformanceTests/baseline-v140.json` fails two stable rows on **ops/s only** while `B/op` and `gen0/op` are byte-identical (not an allocation regression):

- `Frame Slice [10k x 128]` (`Program.cs:838-844`): 7,091 → 5,366 ops/s (75.7%), B/op 89,942→89,936, gen0 0.02 (`baseline-v140.json:127-132`).
- `AutoDiff RMSNorm fwd+bwd 1M x float` (`Program.cs:498-513`): 405 → 356 ops/s (87.9%), B/op 8,002,194 identical, gen0 0.15 (`baseline-v140.json:218-223`).

Context (confirmed): baseline was recorded on released .NET 11.0.0 (`baseline-v140.json` header, 2026-08-30, 3 runs); repo is on released SDK/runtime (`global.json` pins 11.0.100, `dotnet --version` 11.0.100, runtime 11.0.0 installed). The issue title/body mention "net11 preview" (stale wording relative to the recorded baseline) but the symptom is real ops/s volatility on a machine-sensitive microbenchmark. README already states ops/s is load-sensitive/order-of-magnitude and B/op+gen0 are the reliable `--compare` signals (`tests/Nivara.PerformanceTests/README.md:1067-1071, 1082-1088`). The owner comment recommends harness mitigation so `--compare` stops FAILing on ops/s-only noise.

## Grounding / evidence (G1)

- Code-memory navigation (symbol/relationship):
  - `NivaraFrame.Slice(int,int)` `src/Nivara/NivaraFrame.cs:1104-1138` -> `sliceColumn` `:54-55` (direct `IColumn.Slice`, no reflection) -> `NivaraColumn<T>.Slice` `src/Nivara/NivaraColumn.cs:1821-1831` (explicit `IColumn.Slice` at 1831) -> `ColumnStorage<T>.Slice` `src/Nivara/Storage/ColumnStorage.cs:190-205` (zero-copy). `IColumn.Slice` declared `src/Nivara/Interfaces.cs:55`.
  - RMSNorm perf row exercises `ReverseGradOperations.RMSNorm<T>` (`src/Nivara/AutoDiff/Operations/ReverseGradOperations.cs:2329`) via `GradOperationKernels.ApplyRMSNorm/ApplyRMSNormGradient` (`.../GradOperationKernels.cs:192/209`).
- Gate logic: `GateEvaluator.EvaluateRow` (`tests/Nivara.PerformanceTests/GateEvaluator.cs`) — stable rows hard-fail on ops/s < 90% of baseline; B/op <= baseline*1.01; gen0 <= baseline+0.05. Bandwidth-bound (`Qwen ` prefix) uses 25% ops floor. `Program.cs:Compare` (`:1234-1291`) treats any `!verdict.Pass` as failure (exit 1). `GateEvaluator.cs` is linked into `Nivara.Tests.csproj` (`Compile Include="..\Nivara.PerformanceTests\GateEvaluator.cs" Link="PerfGate\GateEvaluator.cs"`); no existing tests reference it.
- No new .NET/Tensor/Vector API is introduced; change is harness policy/logic only. microsoft-learn grounding not applicable beyond confirming no new API surface. No runtime API probe needed.

## Proposed changes

1. **Make ops/s a soft gate for stable rows; keep B/op and gen0 hard (issue #354 option 1 / owner-comment mitigation).**
   - In `GateEvaluator.cs`: keep `DefaultMinOpsFraction` (90%, warn/target floor) and `BandwidthBoundMinOpsFraction` (25%, catastrophic floor for BW rows). Add a catastrophic ops floor for stable rows (e.g. `CatastrophicMinOpsFraction = 0.50`) so a real 2x+ throughput collapse still fails. Extend `Verdict` to distinguish hard failure vs warn: hard fail when bytes/gen0 fail OR ops/s is below the catastrophic floor; warn when ops/s is below the target floor but >= catastrophic floor and bytes/gen0 pass. For bandwidth-bound rows keep a single catastrophic floor (25%) with no separate warn band (current behavior preserved).
   - In `Program.cs:Compare`: count only hard failures toward exit code; print `WARN` (non-blocking) for ops/s-only soft misses; keep `FAIL` for hard failures. Update the gate header line to describe the policy (hard: B/op/gen0 + catastrophic ops; soft/warn: ops/s below target floor). Exit 0 when there are only WARNs.
2. **Update `tests/Nivara.PerformanceTests/README.md`** to document the policy: B/op and gen0 are hard gates; ops/s is a soft/load-sensitive signal (WARN below target floor, FAIL only below catastrophic floor / or when allocative gates fail). Note the stable catastrophic floor and that BW rows remain catastrophic-floor-only. Refresh the #354 note to reflect the mitigation (and that baseline/runtime is GA 11.0.0).
3. **Add a small focused test** for the evaluator's new verdict semantics (stable-row ops-only miss => warn, not hard fail; catastrophic ops miss => hard fail; alloc/gen0 miss => hard fail; BW row unchanged). Place in `tests/Nivara.Tests/` (the linked compile makes `GateEvaluator` available). Keep it minimal/behavior-focused.

## Blast radius

- `tests/Nivara.PerformanceTests/GateEvaluator.cs` — gate decision logic (also linked-compiled into `Nivara.Tests`).
- `tests/Nivara.PerformanceTests/Program.cs` — compare output/exit-code handling.
- `tests/Nivara.PerformanceTests/README.md` — harness documentation.
- `tests/Nivara.Tests/<new GateEvaluator test>.cs` — new test only.
- No `src/` changes, no public API changes, no `docs/` changes, no package/baseline changes. No DocsCoveragePins impact expected.

## Verification

- `dotnet build tests/Nivara.PerformanceTests/Nivara.PerformanceTests.csproj -c Release`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release` (confirms linked GateEvaluator compiles)
- Ask before running tests: targeted `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GateEvaluator"` (and/or the new test name).
- Ask before any broader/long-running suite run. Do NOT run perf benchmarks (machine-sensitive; #354 comment requires original measuring machine).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before pushing.

## Planned commits

1. `docs: plan issue 354 perf gate ops/s soft-gate mitigation in TODO.md`
2. `test: pin perf compare gate warn-vs-hard-fail semantics` (red/guard test for evaluator behavior) — may be combined with impl if trivial, but prefer separate.
3. `fix: soften perf compare ops/s gate for stable rows (#354)` (GateEvaluator + Program.Compare + README)
4. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] #354 — perf: Frame Slice and AutoDiff RMSNorm fwd+bwd gate-flaky on net11 preview (ops/s noise) (this plan; address via harness mitigation)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.

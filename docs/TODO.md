# TODO: #1864 NivaraIncident Silk parity for claimed sample surface

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issues created during execution here)

## Problem

Issue #1864 (`khurram-uworx/Nivara`, OPEN): "NivaraIncident Silk support matches its CPU sample surface (no partial grouped-aggregation-only parity)".

Current state (source-verified, code-memory + source):
- `src/Nivara.Extensions/Silk/SilkAnalytics.cs` (`Nivara.Silk.SilkAnalytics`, 7-429) exposes 5 public Silk-runtime-bound kernels: `GroupedHashReduce` (16-100), `RollingMean` (110-166), `RollingMin` (176-228), `RollingMax` (238-290), `GroupedMultiStatReduce` (301-428). All require `SilkRuntime` first arg; no CPU same-name overloads (intentional per #1838 contract, pinned by `tests/Nivara.Tests/Incident/SilkAnalyticsContractTests.cs`).
- Sample wires only `GroupedHashReduce` into `Analysis.AnalyzeGroupedAggregation(datasetPath, scenario, useSilk)` (`samples/Nivara.Samples/Incident/Analysis.cs:210`); Program/README claim `--silk` = grouped aggregation only (`samples/NivaraIncident/Program.cs:147-149, 213-215, 251-254`; `samples/NivaraIncident/README.md` options/CLI).
- Staged-but-unwired kernels already have parity+cost-gate tests: `RollingMean|RollingMin|RollingMax|GroupedMultiStat` `*SilkParityTests.cs` + `*SilkCostGateTests.cs` under `tests/Nivara.Tests/Incident/` (GPU-gated).
- #1838 (closed) recorded "Silk-specific acceleration surface / no same-name public CPU API in Nivara.Silk / CPU reference sample-owned / fails loud" and documented partial scope. #1854 (closed) set cross-sample knob contract (`--silk` explicit, no silent fallback). `docs/SILK-PARITY.md` rows 22/100/107/121 and `docs/SILK.md` lines 35/65/871 encode the partial/exception.

Direction (human, this session): "library should offer all knobs... samples should show possibilities... let the library user decide what to use when"; "correct the course where need be". This means do not keep a hidden partial sample surface; make knobs explicit; prefer correcting stale contract over preserving it silently.

## Parity target (CPU / Silk / N/A) — Incident sample surface

| Surface | CPU (today) | Silk knob/library surface | Decision |
|---|---|---|---|
| `Analysis.AnalyzeGroupedAggregation` | manual `AggregateOnCpu` (sample-owned) | `SilkAnalytics.GroupedHashReduce` (wired) | **CPU+Silk** (keep). |
| `Analysis.AnalyzeDegradationOrdering` | QueryFrame `RollingMean` + Shift (CPU engine) | `SilkAnalytics.RollingMean` exists (flat float window, no partition) — shape matches (global rolling mean over sorted incident window, window=60). | **CPU+Silk**: add opt-in Silk path using `SilkAnalytics.RollingMean` for the rolling-mean computation; keep CPU QueryFrame path as default/reference. |
| `Analysis.AnalyzeSaturationOrdering` | QueryFrame `RollingMax` partitioned by `Service` window=10 + typed LINQ group | `SilkAnalytics.RollingMax` exists but is flat (no partition). | **CPU+Silk (demonstrated)**: add opt-in Silk path that applies `SilkAnalytics.RollingMax` per-service partition (sample-owned partitioning, library kernel = the knob) OR explicitly document partitioning as sample-side composition. No silent fallback; fails loud on OpenCL unavailable when requested. |
| `Analysis.AnalyzeRegionalPartitioning` | PercentRank + typed LINQ | no `SilkAnalytics` kernel | **CPU-only (explicit N/A for Silk)** — no kernel exists; `--silk` must not silently pretend to accelerate it. Report/mark as N/A. |
| `Analysis.AnalyzeDeploymentCorrelation` | manual join/categorize | no kernel | **CPU-only (explicit N/A for Silk)**. |
| `Analysis.AnalyzeGroupedAggregationWithTypedLinq` | typed LINQ | `SilkAnalytics.GroupedMultiStatReduce` exists (superset stats) but different output shape | **CPU+Silk (demonstrated via multistat knob)**: expose a Silk multistat demonstration path (sample shows library knob) returning the grouped-multistat result; keep typed-LINQ CPU path. Do not fake typed-LINQ-on-GPU. |
| `replay` | Parquet row-group streaming | no analytics kernel | **CPU-only / N/A**. |
| `bench-stream` | streaming harness | no analytics kernel | **CPU-only / N/A** (harness). |
| `bench-kernels` | DiagnosticsTracker harness | no analytics kernel | **CPU-only / N/A** (harness). |
| `streamix` (3 scenarios) | Streamix + AutoDiff | no analytics kernel; has `--blas` CPU knob | **CPU (+BLAS knob) / Silk N/A**. |
| `generate` | dataset generator | N/A | **CPU-only / N/A**. |

Knob contract (align #1854): `--silk` remains explicit opt-in, fail-loud when OpenCL unavailable, no silent CPU fallback. `--silk` scope expands from "grouped aggregation only" to "analyses with a SilkAnalytics kernel backing (grouped aggregation, degradation rolling-mean, saturation rolling-max, grouped multistat demo)"; other analyses/modes explicitly report N/A (not hidden). Precision F32-only for these kernels (documented). No `--gpu-force`/profitability auto-gate added to CLI (keep explicit; existing `SilkProfitability`/`GpuOffloadDecision` surface remains).

Course correction: #1838 recorded "no same-name public CPU API in Nivara.Silk" — we KEEP this (it is an explicit, non-ambiguous knob boundary; CPU ref stays sample-owned). The correction is making the sample/docs honest and complete about all Silk knobs (not hiding staged kernels). No public library API signature break required.

## Proposed changes

1. **`samples/Nivara.Samples/Incident/Analysis.cs`**
   - Add `AnalyzeDegradationOrderingWithSilk(datasetPath, scenario)` (or `..., bool useSilk`) that computes the rolling-mean via `SilkAnalytics.RollingMean` on the filtered+sorted CPU data, then builds the same result shape. CPU path remains default.
   - Add `AnalyzeSaturationOrderingWithSilk` (or bool) that applies `SilkAnalytics.RollingMax` per service partition (sample composes partitioning; kernel is the knob) then aggregates like CPU path.
   - Add `AnalyzeGroupedAggregationWithSilkMultiStat(datasetPath, scenario)` demonstrating `SilkAnalytics.GroupedMultiStatReduce` (returns counts/errors/sums/sumsq/mins/maxs per group) — new public method (shows library knob). Keep existing grouped-agg + typed-LINQ.
   - Keep `SilkRuntime` creation per call (matches existing pattern); no silent fallback.
2. **`samples/NivaraIncident/Program.cs`**
   - When `--silk`: run Silk-backed path for analyses that support it (degradation, saturation, grouped-agg hash-reduce, grouped multistat demo) and clearly label N/A for the rest; fail loud on OpenCL unavailable.
   - Benchmark mode: benchmark Silk-backed variants where supported.
   - Update usage/help text to reflect expanded (but explicit) scope.
3. **`samples/NivaraIncident/README.md`** — update CLI/options/architecture to show all Silk knobs / which analyses accelerated / which N/A.
4. **`docs/SILK-PARITY.md`** and **`docs/SILK.md`** — correct rows/wording: NivaraIncident Silk scope = grouped hash-reduce + rolling mean/max + grouped multistat demo (all explicit, F32, fail-loud), other analyses/modes N/A; staged-kernels note updated.
5. **Tests** (`tests/Nivara.Tests/Incident/`)
   - Extend `IncidentSurfaceTests` registry for any new public Analysis members (reflection gate will require it).
   - Add/extend contract test asserting `--silk` scope is explicit / no hidden fallback (CPU-only analyses remain CPU-only when no kernel). 
   - Add CPU-side unit tests for new sample methods' result shape (non-GPU), and keep GPU parity tests as existing `[Category("Gpu")]`.
   - Update `AnalysisTests` / surface expectations as needed.
6. **DocsCoveragePins** — review and revise only if doc/citation counts changed.

## Grounding (G1)

- Code-memory used to locate symbols/relationships (`SilkAnalytics`, callers of `GroupedHashReduce`, `Analysis` methods, `SilkKernels` fields).
- microsoft-learn MCP: confirm no .NET API behavior assumptions beyond existing repo patterns (OpenCL/Silk.NET is external; follow existing `SilkRuntime`/`SilkAnalytics` pattern). 
- Blast radius: sample code (`samples/Nivara.Samples/Incident/Analysis.cs`, `samples/NivaraIncident/Program.cs`, README), docs (`docs/SILK-PARITY.md`, `docs/SILK.md`), incident tests (`tests/Nivara.Tests/Incident/*Surface*/*Analysis*/*Silk*contract*`). No core `Nivara` engine changes; no `SilkAnalytics` public signature changes; no package/API baseline changes expected.

## Planned commits (logical units)

1. `docs: plan #1864 incident silk parity surface in TODO.md`
2. `feat(incident): wire staged silk analytics kernels into sample surface` (Analysis + Program + README)
3. `test(incident): cover expanded silk sample surface and parity contract`
4. `docs: align silk parity docs with incident surface` (SILK-PARITY/SILK.md + any pins)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Verification

- Ask before running tests (AGENTS.md).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Incident"`
- Build sample: `dotnet build samples/NivaraIncident/NivaraIncident.csproj -c Release`
- Docs gate if docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Risks / red flags (escalate, do not assume)

- SaturationOrdering is partitioned by Service in CPU path; `SilkAnalytics.RollingMax` is flat. Composing per-partition on sample side is faithful but must be stated (not hidden). 
- `--silk` semantics change from "grouped agg only" to "supported analyses" — this is a visible contract change; must be explicit in docs/CLI/help.
- `IncidentSurfaceTests` reflection gate will fail until new public members are registered — must update in same change.
- No OpenCL device in CI for GPU tests; GPU tests remain `[Category("Gpu")]`/ignored when unavailable. CPU-side shape tests must cover the new surface.

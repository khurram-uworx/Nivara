# NivaraIncident: tighten #1864 Silk parity closure (follow-up)

## GitHub issues log

- [ ] (none yet — record any deferred concern found during execution immediately)

## Problem

PR #2003 (issue #1864) landed the main Silk-parity expansion, but a post-merge recheck found stale/conflicting docs and thin GPU parity assertions for the newly wired sample-owned Silk analysis methods.

## Acceptance target (from #1864, verify closure quality)

- CPU-parity target for the Incident sample/library surface is explicit (per analysis/mode/knob), with no hidden limitation.
- Missing Silk/CPU surfaces for claimed scenarios are wired or explicitly re-scoped.
- Contract tests + release evidence exist; knob behavior aligned with cross-sample knob contract.

## Proposed changes

1. **README reconciliation** (`samples/NivaraIncident/README.md`)
   - Replace stale "Availability and status" table/policy/profitability block that still says rolling/multistat are "No (staged) / not wired" and that `SilkProfitability` is "not invoked by --silk".
   - Align with actual behavior: RollingMean/Max/GroupedHashReduce/GroupedMultiStatReduce are demonstrated sample Silk paths when `--silk` is selected; RollingMin is library-only (not a named Incident scenario); PercentRank and no-kernel analyses remain explicit CPU-only N/A.
   - Document `--silk-policy`/`--gpu-force` as the grouped-aggregation offload-decision knobs (profitability gate) and `--min-periods` scope.
   - Keep the "not a universal claim / device-specific" honesty.

2. **Evidence map update** (`docs/SILK-PARITY-EVIDENCE.md`)
   - Refresh NivaraIncident row to reflect expanded per-analysis surface, new knobs (`--silk-policy`, `--gpu-force`, `--min-periods`), and new GPU tests (`GpuIncidentTests` now includes Degradation/Saturation/GroupedMultiStat Silk cases).
   - Refresh the "Silk profitability / unsupported kernels" row to reflect that profitability is now wired into grouped-aggregation policy (not an unwired claim) while still not a release-claim surface.

3. **Strengthen GPU parity assertions** (`tests/Nivara.Tests/Incident/GpuIncidentTests.cs`)
   - `DegradationOrderingSilk_MatchesCpuShape_AndHasRows`: assert value-level parity against CPU reference for ErrorRate/PrevErrorRate (valid rows, F32 tolerance) not just shape.
   - `SaturationOrderingSilk_ReturnsSameServicesAsCpu`: assert key aggregate parity against CPU reference (same service rows; PeakQueueDepth/P95/P99/StdDev comparable within tolerance where expected).
   - Keep tests GPU-gated (`[Category("Gpu")]`) and skip cleanly when no OpenCL device.

4. **Knob-scope clarity** (`samples/NivaraIncident/Program.cs`, README/help text)
   - Make it explicit that `--silk-policy`/`--gpu-force` control grouped-aggregation offload decision; other Silk-backed analyses run the selected Silk kernel when `--silk` is requested (fail-loud).
   - Remove redundant `silkPolicy` ternary.

5. **Docs coverage / verification**
   - Review diff for citation/doc-count changes; revise `DocsCoveragePins` only if required.
   - Verify formatting (`dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`), targeted tests, and docs gate as needed.

## Blast radius

- `samples/NivaraIncident/README.md` (docs only)
- `docs/SILK-PARITY-EVIDENCE.md` (docs only)
- `tests/Nivara.Tests/Incident/GpuIncidentTests.cs` (GPU-category tests only; CI-excluded by default filter)
- `samples/NivaraIncident/Program.cs` (small CLI/help/knob-scope clarification; no new public API)
- Possibly `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` only if doc/citation counts move (not expected).

No `Nivara.Silk` public API changes. No new knobs except clarifying existing ones. No silent CPU fallback.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Incident"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (if docs change)
- GPU tests not run in CI; local GPU run only if device available / human requests.

## Planned commits

1. `docs: plan #1864 follow-up parity cleanup in TODO.md`
2. `test(incident): strengthen silk sample parity assertions`
3. `docs(incident): reconcile silk parity docs and evidence map`
4. `chore(incident): clarify silk knob scope in CLI`
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

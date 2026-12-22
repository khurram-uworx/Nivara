# NivaraIncident: follow-up hardening for #1864 (PR #2009)

## GitHub issues log

- [ ] #2010 — CI-safe composition test seam for GPU-only Incident Silk analysis methods (deferred; needs design)

## Problem

Post-closure follow-ups from PR #2009 review:

1. `GpuIncidentTests` teardown can fail with `IOException` when temp parquet files are still locked on Windows (observed once during focused run; test itself passed). This makes a passing test look like a process failure.
2. `--silk-policy`/`--gpu-force` UX scope: policy applies only to grouped aggregation. Grouped aggregation runs for every selected scenario when `--silk` is on, so no "unused knob" warning is needed; existing help/README clarification is sufficient. No code change.
3. Saturation Silk demo defaults to `minPeriods=1` (expanding window) to keep non-nullable `PeakQueueDepth` mapping safe; CPU reference uses default window minPeriods (10) and may produce null warmup semantics. This is intentional but under-documented in code. Clarify code/docs so the delta is explicit.
4. GPU-only sample methods lack a CI-safe composition test seam. Too large/risky for this follow-up (would require refactor/factory seam); capture as GitHub issue.

## Planned changes

- `tests/Nivara.Tests/Incident/GpuIncidentTests.cs`: make `OneTimeTearDown` resilient (retry/delete best-effort) so file-lock cleanup noise does not fail the test process.
- `samples/Nivara.Samples/Incident/Analysis.cs`: clarify minPeriods comment in `AnalyzeSaturationOrderingSilk` (default 1 = expanding/no-nulls for non-nullable mapping; pass window size to mimic CPU window warmup; CPU reference uses default window minPeriods).
- `samples/NivaraIncident/README.md`: clarify the minPeriods default note.
- Record deferred seam issue in GitHub issues log.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Incident"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (if docs touched)

## Planned commits

1. `docs: plan #1864 follow-up hardening in TODO.md`
2. `test(incident): harden gpu temp-dir teardown against file locks`
3. `docs(incident): clarify saturation minPeriods semantics`
4. `docs: remove TODO.md — plan executed` (after G2)
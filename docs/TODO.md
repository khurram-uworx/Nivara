# Plan: #1838 SilkAnalytics / NivaraIncident grouped-aggregation CPU-Silk contract

## Problem

Issue #1838 (milestone 1.5.8): source-of-truth review found public `SilkAnalytics.GroupedHashReduce(...)` (`src/Nivara.Extensions/Silk/SilkAnalytics.cs`, `Nivara.Silk`) used by `samples/NivaraIncident` (`--silk` grouped aggregation) with no decided parity contract in `docs/SILK-PARITY.md`. The matrix already has a TBD row; the contract must be decided and documented.

## Grounding (G1)

- Code: `SilkAnalytics.GroupedHashReduce` is a public static Silk/OpenCL kernel driver taking `SilkRuntime` (device-bound). No same-name CPU API exists in `Nivara.Silk`. CPU equivalent is sample-owned (`samples/Nivara.Samples/Incident/Analysis.cs::AggregateOnCpu`). Sample opts in via `--silk` and fails loudly when OpenCL unavailable (no silent fallback).
- Existing evidence: `tests/Nivara.Tests/Gpu/SilkGroupedHashReduceTests.cs` (GPU-gated Silk-vs-CPU reference equivalence). Incident rolling/multistat parity+cost gates exist for other `SilkAnalytics` methods (staged, not wired into sample).
- Docs: `docs/SILK-PARITY.md` has TBD row for this surface; `docs/SILK-PARITY-EVIDENCE.md` maps `analyze --silk` but omits `SilkGroupedHashReduceTests`; `docs/SILK.md` lists kernel but no API contract/fallback.
- Decision inputs: option (2) fits — Silk-specific acceleration surface, not a CPU/Silk parity target. Signature is inherently device-bound (`SilkRuntime`); adding a same-shape CPU public API in `Nivara.Silk` would be misleading. Caller owns CPU-vs-Silk choice; no silent fallback.

## Decision (to record)

- `SilkAnalytics.GroupedHashReduce` / NivaraIncident grouped-aggregation acceleration is a **Silk-specific acceleration surface** (best-effort / documented limits), **not** a CPU-parity target and **not** a release claim.
- Contract: requires `SilkRuntime` + OpenCL; fails loudly when unavailable. No silent CPU fallback. No same-named CPU API in `Nivara.Silk`; CPU reference path is sample-owned (`Analysis.AggregateOnCpu`) for the incident analysis.
- Scope limited to grouped-hash-reduce / incident grouped-aggregation surface. Other public `SilkAnalytics` methods (rolling mean/min/max, grouped multistat) remain staged Silk analytics kernels with existing parity/cost-gate tests; they are not promoted to a release claim by this decision.

## Proposed changes

1. `docs/SILK-PARITY.md` — resolve the existing TBD "Library analytics surfaces" row for `SilkAnalytics.GroupedHashReduce` with the recorded decision/status/rationale; keep NivaraIncident sample row consistent.
2. `docs/SILK.md` — add a small "SilkAnalytics (analytics kernels)" contract note: Silk-specific, runtime-bound, fail-loud, no silent fallback, GroupedHashReduce wired by NivaraIncident `--silk`; others staged/test-covered.
3. `docs/SILK-PARITY-EVIDENCE.md` — update `analyze --silk` row to include `Gpu/SilkGroupedHashReduceTests.cs` and contract-gate evidence; make fallback/contract explicit.
4. `samples/NivaraIncident/README.md` — tighten wording to state Silk-specific/no-silent-fallback/no-same-name-CPU-API contract (small, consistent with existing text).
5. Tests: add CI-safe contract test `tests/Nivara.Tests/Incident/SilkAnalyticsContractTests.cs` pinning public static `GroupedHashReduce` signature requires `SilkRuntime` (Silk-specific, no CPU-runtime-free overload) and method is on `Nivara.Silk.SilkAnalytics`. Existing GPU parity test remains the equivalence evidence.

## Blast radius

- Docs only: `docs/SILK-PARITY.md`, `docs/SILK.md`, `docs/SILK-PARITY-EVIDENCE.md`, `samples/NivaraIncident/README.md`.
- New CI-safe test only: `tests/Nivara.Tests/Incident/SilkAnalyticsContractTests.cs` (no GPU, no OpenCL). No production code changes.
- No public API changes, no behavior changes, no package/baseline impact.
- Doc gates affected: `DocsCoveragePins` only if citation/ref counts change (expect none; will verify). Snippet gate unaffected (no new fenced C# blocks).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkAnalyticsContractTests|FullyQualifiedName~GroupedHashReduce"`
- Docs gate (if docs touched): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm no unintended DocsCoveragePins drift.

## Planned commits

1. `docs: plan #1838 SilkAnalytics parity contract`
2. `docs: record SilkAnalytics grouped-hash-reduce contract decision`
3. `test: pin SilkAnalytics grouped-hash-reduce Silk-specific contract` (and any doc-pin fixes if needed)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1838 — SilkAnalytics/NivaraIncident CPU-Silk contract decision and docs/tests (this plan)

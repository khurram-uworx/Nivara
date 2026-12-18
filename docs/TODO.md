# Plan: Add CancellationToken to LeaveOneOutCentroidDistances (#1946 follow-up)

## GitHub issues log

- [ ] (none)

## Problem

PR #1964 added frame-native LeaveOneOutCentroidDistances but omitted `CancellationToken` because the flat core was non-cancellable. SpaceOps is unreleased, so we can add cancellation now without compat concerns, matching the established `KnnOutlierScores` pattern.

## Grounding (G1)

- Pattern (code-memory/source): `KnnOutlierScores` flat overloads take `CancellationToken cancellationToken = default` last (`src/Nivara.Extensions/AI/SpaceOps.Knn.cs:21-85`), pass to `KnnOutlierScoresCore` which calls `cancellationToken.ThrowIfCancellationRequested()` per row (`:162+`). Frame adapters pass token through (`SpaceOps.Frame.cs:16-66`). MEAI tool binds token (`samples/Nivara.Samples/SpaceOpsAIFunctions.cs:185-199`).
- LeaveOneOut current: `SpaceOps.cs:87-123` flat overloads/core have no token; frame overloads (`SpaceOps.Frame.cs`) no token; MEAI tool (`SpaceOpsAIFunctions.cs:201-218`) no token; PublicAPI.Unshipped has 4 LeaveOneOut entries without token.
- No .NET Tensor/Vector API uncertainty involved; cancellation pattern is established in-repo. No decision/red flag.

## Proposed changes

1. `src/Nivara.Extensions/AI/SpaceOps.cs`
   - Add `CancellationToken cancellationToken = default` (last) to both public flat overloads; pass to core.
   - Add `CancellationToken cancellationToken` to `LeaveOneOutCentroidDistancesCore`; call `ThrowIfCancellationRequested()` per row in both loops (sum pass + distance pass).
2. `src/Nivara.Extensions/AI/SpaceOps.Frame.cs`
   - Add `CancellationToken cancellationToken = default` (last) to both frame overloads; pass through to flat row-major / frame adapter. Add XML param doc.
3. `src/Nivara.Extensions/PublicAPI.Unshipped.txt`
   - Update 4 LeaveOneOut entries to include cancellation token (unshipped, no compat issue).
4. `samples/Nivara.Samples/SpaceOpsAIFunctions.cs`
   - Add `CancellationToken cancellationToken = default` to `CreateLeaveOneOutCentroidDistancesTool()` delegate and pass through (consistent with Knn tool).
5. `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`
   - Extend `FrameAdapters_Cancellation_ThrowsOperationCanceled` with LeaveOneOut frame case.
   - Add flat row-major pre-canceled cancellation test.

## Blast radius

- Additive optional param on unreleased public API (4 Unshipped entries edited). No shipped API break.
- Callers: existing callers/tests unaffected due to default. MEAI tool gains optional token binding.
- Files: SpaceOps.cs, SpaceOps.Frame.cs, PublicAPI.Unshipped.txt, SpaceOpsAIFunctions.cs, SpaceOpsFrameTests.cs.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- Ask before running tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOps"`

## Planned commits

1. `docs: plan LeaveOneOut cancellation support in TODO.md`
2. `Add CancellationToken to LeaveOneOutCentroidDistances APIs`
3. `docs: remove TODO.md — plan executed`

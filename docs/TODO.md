# Plan: follow-up to #1945 — population-label all-null dimension errors

## GitHub issues log

- [ ] (none) — follow-up identified during PR #1965 review; implementing on same branch.

## Problem

After #1945, `ReadRowMajor` includes the population/role label in missing-policy, bad-replacement, and dimension-mismatch errors. But `ResolveEmbeddingDimension` (called by `ReadRowMajor`, `SpaceOps.Frame.cs`) throws for all-null columns without an explicit dimension as:

`Column '{embeddingColumnName}' contains no non-null embedding. Supply a '{nameof(dimension)}' when all rows may be null.`

This does not identify which population/frame failed, so the same ambiguity exists for the all-null case.

## Proposed changes

- Extend `ResolveEmbeddingDimension` to accept a `populationLabel` parameter and include it in the all-null/no-dimension message.
- Update `ReadRowMajor` call site to pass `populationLabel`.
- Add/adjust a test asserting the population is identified for the all-null case in population shift (A and B).

## Blast radius

- Code: `src/Nivara.Extensions/AI/SpaceOps.Frame.cs` only (private method + its single call site).
- Public API: none.
- Tests: `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan #1945 follow-up in TODO.md`
2. `fix: identify population in all-null embedding dimension errors`
3. `docs: remove TODO.md — plan executed`
# 1935 follow-up — broaden VDM --space-ops-tools smoke

## GitHub issues log

- [ ] (none)

## Problem

PR #1963 smoke (`samples/NivaraVdm --space-ops-tools --embedder hash`) invokes only 3/6
SpaceOps MEAI tools (nearest-reference, knn-outlier-scores, leave-one-out-centroid-distances).
The other 3 registered tools (membership, population-shift-rbf-mmd, compare-choice-logits) are
covered by unit tests but not exercised end-to-end by the sample smoke.

## Proposed changes

- `samples/NivaraVdm/Program.cs` (`--space-ops-tools` block): add invocations for
  `spaceMembershipByKnnDistance`, `spacePopulationShiftRbfMmd`, and `spaceCompareChoiceLogits`
  using the same seed/query vectors already prepared, mirroring the non-tool `--space-ops` demo
  values (deterministic, hash embedder). Print tool name + result like existing calls.

## Blast radius

- One sample file only (`samples/NivaraVdm/Program.cs`); no library/API/tests/docs/pins.

## Verification

- `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore` (or VDM project build)
- `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan VDM space-ops-tools smoke follow-up in TODO.md`
2. `samples: exercise remaining SpaceOps MEAI tools in VDM smoke`
3. `docs: remove TODO.md — plan executed`

Reminder: if deferred work/concern found, create GitHub issue immediately and record here.

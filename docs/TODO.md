# Plan: #1939 follow-up — record benchmark + align probe

## GitHub issues log

- [ ] (none so far)

## Problem

PR #1966 follow-up suggestions:
1. Record a fresh human-approved `--spaceops-mmd` run for closure evidence (agent has explicit approval to run now).
2. `SpaceOpsMmdProbe` uses `System.Random` for permutation generation, not the production xoshiro256** stream; make the probe's permutation generation match production so timing/parity reflects the real path.

## Proposed changes

1. **Run benchmark (human-approved).** Run `dotnet run --no-build -c Release --project tests/Nivara.PerformanceTests -- --spaceops-mmd` sequentially, capture output to `release/vCurrent/spaceops-mmd.txt` (and console log). Record medians in PR comment.
2. **`tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs`** — replace `Random`-based permutation generation with the same xoshiro256** Fisher-Yates shuffle used by production (`SpaceOps.PopulationShift.cs`) so the probe mirrors real permutation shape. Keep probe self-contained (small private RNG copy). Keep header/behavior as timing A/B.
3. **Docs** — none. No DocsCoveragePins impact.

## Blast radius

- `tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs` only (standalone probe, not referenced by tests). No production code changes. No public API.

## Verification

- [ ] `dotnet build tests/Nivara.PerformanceTests/Nivara.PerformanceTests.csproj -c Release`
- [ ] Run benchmark with explicit approval (captured to `release/vCurrent/`).
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan #1939 probe follow-up`
2. `test: align SpaceOpsMmdProbe permutations with production RNG`
3. `docs: remove TODO.md — plan executed` (after G2) 

## Notes

- Benchmark run explicitly approved by human in this session. Run sequentially, capture under `release/vCurrent/`.
- No production code changes.
# Replace the battery BLAS table with an AC run that shows the spread

The published comparison is the 2026-12-26 battery capture. AC is now plugged in. The usage table prints only medians, so a round-trip that beats resident on one shape can be read as a ranking.

## GitHub issues log

- No issues. These two gaps are the work, not deferred items. If a new concern appears, create it with `gh issue create --repo khurram-uworx/Nivara` and record it here.

## Problem

- `docs/BLAS.md` and `tests/Nivara.GpuProbe/CLBLAST.md` carry medians from AC offline, battery 59%.
- The probe already stores every steady sample and then keeps only the median. Min and max are discarded.

## Probe lifecycle

`clblast-compare` already answers the question. Do not add a mode. Print the spread from the samples it already takes, then re-run it.

## Proposed changes

Extend `CompareRow` with min and max for the four usage-table legs (managed, hybrid, resident, round-trip). Print 1-thread min/max on the per-shape steady line too, so the probe record can show it. Usage-table cells are `median (min, max)`, one unit, microseconds. Do not add a second ranking table.

Re-run `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20`. If the printed power line is not `ac=online`, stop and do not replace the table.

Replace the `docs/BLAS.md` table and its reading from that output only. Move the battery medians into `tests/Nivara.GpuProbe/CLBLAST.md` as a prior capture, labeled superseded by the AC run. Do not leave them as the comparison.

## Grounding (G1)

No new BCL API. The samples are already `double[]` from `Stopwatch.Elapsed.TotalMicroseconds`. Min and max are the ends of that array after the sort `Median` already performs, or `Array.Min` / `Array.Max` before the sort. Blast radius is `ClBlastProbe.RunCompare` and the two markdown tables. No `src/` caller. No pin change expected unless a new `docs/*.md` link is added. Do not add one.

## Verification

- Build the probe in Release.
- The AC run above. Exit status of that process. Refuse the table if power is not online.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the last commit.
- Docs fixture only if a pin moves.

## Planned commits

1. `docs: plan the AC BLAS recapture in TODO.md`
2. `Print min and max on the clblast-compare table`
3. `Replace the battery BLAS table with the AC run`
4. `docs: remove TODO.md — plan executed` after G2.

## Blast radius

`tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`, `docs/BLAS.md`, `tests/Nivara.GpuProbe/CLBLAST.md`. PR 2075 is updated after G2. The human asked for that update.

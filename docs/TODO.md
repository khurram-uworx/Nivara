# Incident analysis: sort and rank

Nivara's 1M incident benchmark loses to a textbook span program on sort and rank, not on the numeric kernels. `release/vCurrent/nivaraincident-1m-nivara.txt` is the baseline (degradation sort 388 ms, regional rank 1451 ms). Polars on the same file is about 320 ms for all five analyses. The textbook edge is about 2416 ms, and its sort of the timestamp array is a small part of that.

Human cleared this scope: branch `khurram/incident` off `main` (the textbook command stays on its own PR), fix one problem at a time, re-time `analyze --benchmark` after each fix, and overwrite the vCurrent baseline only when the median improves. Push and open a PR when the measured steps are done.

## GitHub issues log

- none yet

## Probe lifecycle

`tests/Nivara.SimdProbe/Program.cs` has no sort mode. This is not a "does the BCL beat a handwritten kernel" question. The library already calls `Array.Sort`, but through an `IComparer<int>` delegate. The fix belongs in `SortOperation` and `RankKernel`, which the incident benchmark and `SortOperationTests` already cover. No temp harness.

## Problem

`SortOperation.ComputeSortIndices` builds `0..n-1` and calls `Array.Sort(indices, IComparer<int>)`. Each comparison is a `Func<int,int,int>` indexing a copied array. `RankKernel` does the same per partition. The incident sort key is a non-null `long`. The rank key is a non-null `double`. Both should sort the key array.

The comparer is a total order: value order, then original index. `Array.Sort` is not stable, so a raw `Array.Sort(keys, indices)` would scramble ties. Timestamps are millisecond ticks, so ties exist. The fast path must restore ascending index order inside each equal-key run, including when the value order is descending.

## Proposed changes

1. Add an internal single-key sort used by `SortOperation` when there is one key, the column is a null-free span of `int`, `long`, `double`, or `float`, and the pre-captured path would otherwise run. Nulls, strings, and multi-key sorts stay on the existing comparer. Descending reverses runs after the tie repair, so ties still keep the lower original index.
2. Use that helper in `RankKernel` for a single primitive order key with no nulls in the partition. String partitions and null keys stay on the comparer.
3. Re-time. If the median sum drops, overwrite `release/vCurrent/nivaraincident-1m-nivara.txt`.
4. Only then touch the sample. Deployment's sort is real work until step 1 lands. Regional percent-rank is real work until step 2 lands. Do not delete those calls in the same commit as the kernel. Grouped aggregation is already in the textbook band. Skip its Silk calibration on the CPU path only if a measurement says that call is visible. Typed LINQ grouped runs percent-rank and then boxes rows. Leave it until the rank number is in, then decide from the new phase line. If removing the rank changes an asserted column, stop and ask.

## Blast radius

- `src/Nivara/Operations/SortOperation.cs` and a new helper beside it. Every `Sort` / `OrderBy` on a null-free primitive key uses the new path. Multi-key, null, and string sorts do not.
- `src/Nivara/Tensors/RankKernel.cs`. Rank, dense rank, percent rank, and row number on a single primitive order key.
- Tests: `SortOperationTests`, rank tests, incident analysis tests. They pin order, nulls, and ties. A new test must pin equal-key order for both directions.
- No public API change. No `DocsCoveragePins` move unless a doc citation is added. None is planned.
- Downstream: query execution, incident sample, anything that sorts a frame. Chunked columns must still go through the comparer if `TryGetSpan` fails.

## Measurements (this machine, scenario A, 1,000,000 rows)

Quiet baseline, before these commits: degradation 886.0 (sort 368.9), deployment 1140.3 (sort 415.2), saturation 61.7, regional 1133.8 (rank 689.9), grouped 408.0, typed LINQ 1744.5.

Later runs on the same box moved scan and rank by hundreds of milliseconds on paths a commit did not touch. That noise is larger than the sort-phase change, so `release/vCurrent/nivaraincident-1m-nivara.txt` has not been overwritten.

A later quiet run, after the sort, gather, and rank commits, is the new baseline in `release/vCurrent/nivaraincident-1m-nivara.txt`: degradation 610.0 (sort 207.1), deployment 597.7 (sort 137.9), saturation 30.0, regional 459.5 (rank 129.4), grouped 241.9, typed LINQ 811.5. Rank 689.9 to 129.4 and deployment sort 415.2 to 137.9 are the commits. Scan also fell on the quiet box, so part of the wall-clock drop is the machine, not the diff.

## Verification

- `dotnet build src/Nivara/Nivara.csproj -c Release`
- Targeted `SortOperationTests` and rank tests after each kernel commit. Ask stands for the full suite.
- After each landed fix: `dotnet run --project samples/NivaraIncident -c Release -- analyze --benchmark --dataset ./samples/data/benchmark-1m --scenario A`
- Compare with the previous capture. Overwrite `release/vCurrent/nivaraincident-1m-nivara.txt` only when the median sum is lower.

## Planned commits

1. `docs: plan incident sort and rank in TODO.md`
2. `Sort a primitive key array instead of an index delegate`
3. `Sort rank partitions on the key array`
4. Sample commits only if a later measurement still shows a sample-owned cost.
5. `docs: remove TODO.md — plan executed` after both reviews clear.

## Grounding

Pending the post-commit pass. The contract to preserve is the one already in `PreCapturedMultiColumnComparer`: value order, then original index, for both directions. `Array.Sort` is documented as unstable, so the tie repair is required rather than optional.

# Row-group gather (#2111)

Consecutive `Where` calls and the following `Sort` copy every column. On the 2026-12-27 Release capture (`release/vCurrent/nivaraincident-1m-nivara.txt`) degradation is `scan=1261.5ms Filter=756.9ms Filter=232.6ms Sort=728.7ms` and deployment is `scan=1481.9ms Filter=433.1ms Filter=215.2ms Sort=746.6ms`. Polars on the same files sums to 319.9 ms. The rolling mean is 11.4 ms. The seconds are the copies.

## GitHub issues log

- [x] #2111 — Gather each Parquet row group once (this plan).
- Follow-ups are recorded under "Follow-ups" and are **not** filed. This session's instruction is to share them with the human and open issues only after an OK.

As each task executes, if deferred work appears, add it to Follow-ups immediately. Do not file a GitHub issue until the human oks it. Compaction can drop an item that is only in chat; the list below is the record.

## Problem

`QueryFrame.Collect` builds an `ExecutionEngine` with no optimizer, so two `Where` calls stay two `FilterOperation`s. `OperationFusionRule.FuseFilters` is never consulted on this path.

`LazyExecutionStrategy.executeAsyncCore` then:

1. Calls `ParquetLazySource.ExecuteAsync`, which reads every non-skipped row group and concatenates before any filter. `TryExtractPredicatePushdown` pushes only the first `ComparisonExpression`, so the `<= end` bound never reaches `RowGroupFilterEvaluator` even though that evaluator already understands an `AND` chain. `ApplyFilterPredicate` replaces `skippedRowGroups`; a second call would drop the first bound.
2. Each filter builds its own `List<int>` and `ColumnFilterHelper.CreateFilteredColumn` reflection-invokes a typed copy per column. Strings go through `GetValue`.
3. `SortOperation` builds another index and `ReorderColumn` does the same reflection copy again.

`NivaraColumn<T>` is the only `IColumn` implementer. `TryGetSpan` is a zero-copy view when the column has no nulls, and returns false for chunked storage. A Parquet row group is one flat array, so the gather can copy from that span.

## Proposed changes

No new public query API. No Silk, OpenBLAS, or CLBlast. Do not replace Parquet.Net string materialization. Do not touch the regional numeric rank. Eager, Parallel, and Streaming keep today's per-operation loop. `QueryFrame.Collect` uses Lazy; that is the path.

### 1. Counted chunk seam

`IQuerySource.ReadChunk` returns an empty dictionary for a skipped row group, and the streaming loop treats empty as EOF. The gather must not.

Add an internal interface in core, implemented only by `ParquetLazySource`:

```csharp
internal interface ICountedChunkSource
{
    int ChunkCount { get; }
}
```

`ChunkCount` is `RowGroupCount`. The loop is `for (i = 0; i < ChunkCount; i++)`. An empty `ReadChunk` is a skip, not the end. Do not add a member to `IQuerySource`; every test fake implements that interface.

### 2. One selection index for consecutive filters

In the lazy executor (sync `ExecuteCore` and async `executeAsyncCore`), a run of `FilterOperation`s is one index. Evaluate each condition with `FusedExpressionEvaluator.EvaluateBoolean`, intersect the true positions, and do not materialize a column between them. This holds for an in-memory frame as well as a row group.

A filter that is not a `FilterOperation`, or a condition the evaluator cannot run on the batch alone, falls back to `operation.Execute`.

### 3. Row-group loop before concatenation

When `plan.Source` is `ICountedChunkSource` and `CanReadInChunks`, and the plan starts with one or more `FilterOperation`s, do not call `Execute` / `ExecuteAsync`.

Before the loop, if the source is `IPredicatePushdownSource` and `CanPushdownFilter` accepts the leading filters AND-ed together, call `ApplyFilterPredicate` once with that combined expression. Use the source schema, not `QueryPlan.ResultSchema` (a later `Select` can drop the filter column). `TryExtractPredicatePushdown` still runs first and may have pushed only the first comparison; the combined call replaces that skip set, which is what we want. Do not call it twice with each bound separately.

Per row group:

- Time `ReadChunk` as `scan`.
- Build one selection index from every leading filter. Time that as one `Filter` phase, not two.
- Keep the row-group columns alive. Append survivor refs `(group, localIndex)`.
- If a `SortOperation` follows, also append the sort-key values into key columns so `SortOperation` can order them. Keys on the incident path are `long`. A string sort key gets a working copy in that key buffer; the output gather below is still one copy of each string column out of the Parquet arrays.
- If no sort follows, gather the surviving rows of that group once and append the gathered chunks. Do not concatenate the raw groups first.

### 4. Sort gathers from one index

Reuse `SortOperation.ComputeSortIndices` (make it internal) on the gathered key columns so stability and null ordering stay the existing contract. `Array.Sort` on the fast path is whatever that method already does; do not invent a new comparer.

Then gather every output column once, in that index order, from the still-live row-group columns. Strings are copied out of the Parquet arrays only in this gather.

Dispatch without `MethodInfo.Invoke`. `NivaraColumn<T>` implements an internal `IIndexGather`:

```csharp
internal interface IIndexGather
{
    IColumn Gather(ReadOnlySpan<int> indices);
}
```

Null-free columns copy from `TryGetSpan`. Null-bearing columns preserve the mask, matching `createFilteredColumnTyped`. Chunked columns (TryGetSpan false) use the indexer. The incident row groups are flat, so the hot path is the span copy.

`CreateFilteredColumn` and `ReorderColumn` are not called on this path. Other callers (Distinct, SelectRows, joins, `FilterByMask`, Eager, Parallel) keep calling them. An internal counter on those two methods is the acceptance probe: the `Where` / `Where` / `Sort` / `Collect` path must not increment it.

After the gather, dispose the row-group columns. Remaining operations (Rolling, Shift, Select, Rank) run on the gathered frame as today. Regional `Rank` is unchanged; its two filters take the gather.

Empty selection across every group returns schema-correct empty columns, not a throw.

### 5. Phases

Keep the names the README quotes:

- `scan` — `ReadChunk` only.
- `Filter` — one line for the combined selection.
- `Sort` — index plus the one gather.

Do not fold the filter into `scan`.

### 6. Docs after measurement

Baseline is the committed `release/vCurrent/nivaraincident-1m-nivara.txt`. Run the incident analyze benchmark only after the code is in, redirecting to a new file first so the baseline is not deleted by `release/run-benchmarks.cmd`. Compare filter and sort lines against:

- Degradation: `Filter=756.9ms Filter=232.6ms Sort=728.7ms`
- Deployment: `Filter=433.1ms Filter=215.2ms Sort=746.6ms`

Those lines must drop. Then copy the new phase line into `samples/NivaraIncident/README.md` from the artefact, and update `docs/plan/INCIDENT.md` so it does not contradict the README. Do not claim the 1 s or 3 s bar. Do not invent a ratio that the artefact does not support. Update the 1M table from the same artefact so it is not a mix of old and new numbers. Leave the v1.5.8 table alone.

## Blast radius

- `src/Nivara/Query/ICountedChunkSource.cs` (new, internal) — no public surface. `ParquetLazySource` is the only implementer.
- `src/Nivara/Execution/LazyExecutionStrategy.cs` — Collect's path. Sync and async must match.
- `src/Nivara/Execution/ExecutionStrategyBase.cs` — only if the combined pushdown cannot live entirely in the gather helper. Prefer the helper so Eager/Parallel/Streaming pushdown behavior stays as it is today.
- `src/Nivara/Operations/SortOperation.cs` — `ComputeSortIndices` visibility. `Execute` stays for Eager/Parallel.
- `src/Nivara/Operations/FilterOperation.cs` — not rewritten. The lazy executor stops calling `Execute` for a fused run. Eager still calls it.
- `src/Nivara/Helpers/ColumnFilterHelper.cs` — counter only. Behavior of the reflection helpers unchanged.
- `src/Nivara/NivaraColumn.cs` — internal `IIndexGather`. No public member. PublicAPI files should not move.
- `src/Nivara.Extensions/IO/ParquetDataSource.cs` — `ICountedChunkSource`. `Execute` stays for callers that want the full file.
- Tests: lazy execution, Parquet row-group filter, column gather, incident analysis. `IncidentSurfaceTests` only requires `scan=` in the phase line.
- Docs: incident README and `docs/plan/INCIDENT.md` after the artefact exists. Citation pins move only if a `File.cs` citation is added. Do not add one unless a new doc sentence needs it.

Downstream of `CreateFilteredColumn` / `ReorderColumn` is unchanged. `QueryFrame.Where` / `Sort` / `Collect` signatures are unchanged.

## Verification

Run 2026-12-28. Targeted tests passed (IndexGather, FilterRun, RowGroupGather, Parquet streaming, row-group filter, lazy execution, query executor, incident analysis, async streaming). Full suite not run.

Benchmark, Release, sequential, `analyze --benchmark --scenario A` on `samples/data/benchmark-1m`. Baseline was the committed `release/vCurrent/nivaraincident-1m-nivara.txt`. New capture replaced that file after comparison. Filter and sort lines dropped. Rank was 6.6 s while survivors stayed chunked; flattening them brought Rank back to 1450.8 ms on the second capture. The 1 s and 3 s end-to-end bars are not claimed. DocsCoveragePins do not move: no new `docs/*.md`, no new `File.cs` citation, and `docs/plan/` is outside the document scan.

- Two `Where`s on an in-memory frame match sequential filters, and the reflection counter does not move.
- A two-row-group Parquet file whose window keeps rows from both groups and drops rows inside a group matches filter-after-full-read. A skipped group between two kept groups does not end the scan.
- Null masks and stable sort match `SortOperation` on the same keys.
- All groups filtered out returns a schema-correct empty frame.
- Existing incident analysis tests stay green.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR.

Benchmark, human-approved for this session, sequential, Release, after the code is in:

```powershell
dotnet run --project samples/NivaraIncident -c Release -- analyze --benchmark --dataset ./samples/data/benchmark-1m --scenario A
```

Write the output to a new file under `release/vCurrent/` first. Do not let `run-benchmarks.cmd` delete the baseline before the comparison is recorded. Promote the new capture over `nivaraincident-1m-nivara.txt` only when the README is updated from it.

## Planned commits

1. `docs: plan row-group gather in TODO.md` (this file).
2. `Add an index gather that does not reflect per column` — `IIndexGather`, null-mask span copy, reflection counter, unit tests.
3. `Fuse consecutive filters onto one selection index` — lazy executor, in-memory two-Where test.
4. `Filter and gather each Parquet row group before concatenation` — counted chunk seam, pushdown of the combined predicate, sort-from-one-index, Parquet tests.
5. `docs: record the row-group gather phase line` — README and plan doc, from the artefact only. Omit if the benchmark has not been run.

## Follow-ups

Not filed. Share with the human at the end.

- Streaming still treats an empty `ReadChunk` as EOF, so a skipped row group in the middle truncates `AsStream`. The gather loop must not copy that bug. Fixing streaming is a separate change.
- Eager and Parallel still run each `FilterOperation.Execute` and still call `CreateFilteredColumn` / `ReorderColumn` per column. Collect does not use them.
- A string sort key is copied into the key buffer and gathered once into the output. The incident sort key is `long`.
- `JoinOperation.GatherColumn` still reflection-invokes and boxes. Not this issue.

## Grounding

G1, 2026-12-28. Microsoft Learn (`MemoryExtensions.CopyTo`, `MemoryExtensions.Sort`, `Array.Sort` key/item overloads) and code-memory impact on `LazyExecutionStrategy`, `SortOperation.ComputeSortIndices`, and `ParquetLazySource`.

- Indexed copy from `ReadOnlySpan<T>` is the gather. A bulk `CopyTo` would copy the whole column, which is the bug. `Array.Sort(keys, items, comparer)` exists, but sort semantics stay in `ComputeSortIndices` (only caller is `SortOperation.Execute`). Do not replace it with `MemoryExtensions.Sort`.
- `ComputeSortIndices` can become internal. `ParquetLazySource.Execute` stays. Streaming-vs-lazy tests compare results, so the gather must match today's row set, null masks, and sort order.
- Interface method takes `int[]`, not `ReadOnlySpan<int>`. The index is already an array, and a ref-struct interface parameter is an unnecessary compile risk.
- No decision for the human. Implementation proceeds.

# Preserve row-group chunks on eager Nvz and Parquet assembly

Issue #2079. Eager reads of two or more row groups copy every element into one flat array. The assembled column should keep those row groups as chunks, through the existing coalesce seam, instead of a second copy.

## GitHub issues log

- No deferred issues yet. Create one at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold follow-ups in memory.

## Decision already made

`ColumnFilterHelper.ConcatenateColumns` only preserves chunks when an input is already a `ChunkedColumn<T>`. Row-group columns are flat `ColumnStorage<T>`. That method is also public `NivaraFrame.Concat` (`ConcatenationOperation.ConcatenateColumns`), and `Concatenate_FlatPlusFlat_KeepsFlatStorage` pins the flat result.

Calling it as written fails the two-chunk acceptance test. Changing it changes public concat topology for large flat+flat inputs, which #2079 forbids.

Human choice: add an internal method on `ColumnFilterHelper` that always runs the existing `CoalesceConcatChunks` + `FromChunkStorages` path, including flat inputs. Nvz and Parquet call that. Public `ConcatenateColumns` and `NivaraFrame.Concat` stay unchanged.

## Problem

- `NivaraNvzReader.AssembleFrame` returns one chunk unchanged, then `NivaraNvzReaderTypeHelper.ConcatT<T>` / `ConcatString` allocate one array and walk `IsNull` per index. `ConcatString` stores `string.Empty` under the mask.
- `NivaraParquetWriter.ConcatenateFrames` is the other copy. `NivaraParquetReader.ConvertParquetToNivaraFrame` and `ParquetDataSource.ToColumns` both call it. `ConcatenateColumnTyped<T>` builds a `T?[]` and rents an unused `int` buffer. `ConcatenateStringColumn` rents an unused byte buffer. Both then copy element by element.
- `CoalesceConcatChunks<T>` already keeps a chunk as-is when it cannot pack with the next under `ConcatCoalesceMaxChunkRows` (10,000). `FromChunkStorages` drops empty chunks and collapses a single survivor to `ColumnStorage<T>`. IO reimplemented a worse concat beside that seam.

Compute may still materialise a chunked column on first arithmetic. That is a different issue. This change is structural.

## Proposed changes

### 1. Internal preserve seam

In `src/Nivara/Helpers/ColumnFilterHelper.cs`, add `internal static IColumn ConcatenatePreservingChunks(List<IColumn> columns)`.

- Empty list throws `ArgumentException`. One column returns unchanged.
- Element types must match, same check as `ConcatenateColumns`.
- Reflection dispatch into a private `concatenatePreservingChunksTyped<T>`, same pattern as `s_concatenateColumnsTyped`. Acceptable on this cold path.
- For each `NivaraColumn<T>`, flatten `ChunkedColumn<T>.ChunkStorages` or append the flat `ColumnStorage<T>`. A non-`NivaraColumn<T>` throws `ArgumentException`. Do not fall back to the element copy. That fallback is the bug this issue removes.
- Call `CoalesceConcatChunks<T>` then `ChunkedColumn<T>.FromChunkStorages`. Do not re-express coalescing. Do not change `ConcatenateColumns` or `CoalesceConcatChunks`.

Extracting the flatten body so `concatenateColumnsTyped` and the new method share one loop is fine if it does not change the `anyChunked` guard. Prefer a small private helper over duplicating the flatten. Do not route public concat through the new method.

`Nivara.Extensions` already has `InternalsVisibleTo` on `Nivara`. The method stays internal. No `PublicAPI` edit. ADR-010 is read-only.

### 2. Nvz

`NivaraNvzReader.ConcatenateChunks` calls `ConcatenatePreservingChunks`. Delete `NivaraNvzReaderTypeHelper.Concat`, `ConcatT<T>`, and `ConcatString`. `CreateEmpty` stays. `AssembleFrame` still returns a single chunk as-is and still builds an empty column when a selected column has no chunks.

String nulls stay whatever the decoded column stored. The seam copies `Data` and `NullMask`. It does not re-walk `GetValue`.

### 3. Parquet

`ConcatenateFrames` collects each named column across frames and calls `ConcatenatePreservingChunks`. Delete `ConcatenateColumn`, `ConcatenateColumnTyped<T>`, and `ConcatenateStringColumn`, including both unused `BufferPool` rents on those two methods. Other `BufferPool` rents in this file (extract paths) stay.

`ConvertParquetToNivaraFrame` and `ParquetDataSource.ToColumns` keep calling `ConcatenateFrames`. No change at those call sites beyond the new behaviour they inherit.

Deleting the type switch means concat is no longer limited to the types listed in that switch. Any `NivaraColumn<T>` the reader already produced can be joined. That is a consequence of using the helper, not a new reader type.

### Out of scope

- Arrow default flatten. `PreserveChunkStructure` stays false. `FromArrowTable_DefaultOption_FlattensToColumnStorage` must remain true.
- `ReadChunk` / `ReadChunkAsync`. They already return one group.
- Public `NivaraFrame.Concat`.
- Zero-copy Parquet pages or Nvz Brotli memory-map (issue 1740).
- Chunk-wise arithmetic kernels.
- Making `ChunkedColumn<T>` public.
- Editing ADR-010.

## Tests

New fixture `tests/Nivara.Tests/IO/RowGroupChunkAssemblyTests.cs`. NUnit 4.x, `Method_Scenario_ExpectedBehavior`, no `[TestCase]`. Build expected values in the test. Do not snapshot the old helper. See chunk structure the way `ChunkedArrowRoundTripTests` does: cast `column.Storage` to `ChunkedColumn<T>` and read `ChunkStorages`. Tests already have `InternalsVisibleTo`.

- `LoadNivara_TwoLargeRowGroups_PreservesChunksAndNulls`: `RowGroupRows = 10001`, 20,002 rows, an int column and a string column, a null in each group (string null stays null, not empty). Eager `LoadNivara` yields `ChunkedColumn<T>` with at least two chunks, and the same values and `IsNull` sequence the test built.
- `ReadChunk_TwoLargeRowGroups_ReturnsOnlyFirstGroup`: same file shape (or the same file). `ScanNivaraAsQueryFrame(...).ToQueryPlan().Source.ReadChunk(0, 1)` returns length 10,001 and only the first group's values. Do not change `ReadChunk`.
- `LoadNivara_TwoSmallRowGroups_PreservesValuesAndNulls`: two groups whose lengths sum to 10,000 or fewer. Assert values and nulls only, not chunk count. Coalescing may legally produce one chunk.
- `ReadParquet_TwoLargeRowGroups_PreservesChunksAndNulls`: `RowGroupSize = 10001`, same value/null identity and chunk-count assertion via `NivaraParquetReader.ReadParquet`.
- `ReadChunk_TwoLargeParquetRowGroups_ReturnsOnlyFirstGroup`: `ParquetLazySource.ReadChunk(0, 1)` returns only the first group.
- `ReadParquet_TwoSmallRowGroups_PreservesValuesAndNulls`: values and nulls only.

20,002 rows is a correctness fixture, not a timing test. No `[Category("Performance")]` unless a run exceeds 2 seconds.

`ChunkedConcatTests` must stay green. They pin public flat+flat concat.

## Verification

Ask before `dotnet test` unless the human has already authorised the run. Targeted filter only:

`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RowGroupChunkAssemblyTests|FullyQualifiedName~ChunkedConcatTests|FullyQualifiedName~NvzRoundTripTests|FullyQualifiedName~ParquetStreamingTests|FullyQualifiedName~FromArrowTable_DefaultOption_FlattensToColumnStorage"`

Then `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

No docs citation or `docs/*.md` reader file is added or removed (`docs/TODO.md` is scan-excluded). `DocsCoveragePins` should not move. Re-check at G2 and revise only if a pin actually moved.

## Planned commits

1. `docs: plan row-group chunk assembly in TODO.md` (this file).
2. `Keep row-group boundaries when Nvz and Parquet assemble columns` — helper, Nvz, Parquet, tests.
3. Fix commits only if verification fails.
4. `docs: remove TODO.md — plan executed` after G2 clears.

## Blast radius

- `ColumnFilterHelper.ConcatenatePreservingChunks` is new and internal. Callers: `NivaraNvzReader.ConcatenateChunks`, `NivaraParquetWriter.ConcatenateFrames`. No other symbol should call it.
- `ConcatenateColumns`, `CoalesceConcatChunks`, `NivaraFrame.Concat`, `ConcatenationOperation.ConcatenateColumns`, and `ParallelExecutionHelper.ConcatenateColumnDictionaries` are not edited. Downstream of public concat (`ChunkedConcatTests`, `ColumnFilterHelperTests`, `ConcatenationOperationTests`, parallel execution tests) must keep their current topology.
- `ConcatenateFrames` callers, unchanged call sites: `NivaraParquetReader.ConvertParquetToNivaraFrame`, `ParquetDataSource.ToColumns`, `NivaraParquetWriter.WriteParquetBatchAsync`. Batch write concatenates frames before writing. After this change a multi-frame batch write assembles a chunked column, then the writer extracts values for Parquet. Values must still round-trip. Existing batch-write tests cover values. Chunk topology of the intermediate frame is not a Parquet file property.
- `ReadChunk` / `ReadChunkAsync` on `NvzLazySource` and `ParquetLazySource` are not edited. Streaming tests stay valid.
- Arrow import is not on this path. `FromArrowTable_DefaultOption_FlattensToColumnStorage` stays true.
- Observable eager-read change: a multi-group Nvz or Parquet column whose groups cannot coalesce becomes `ChunkedColumn<T>`. `TryGetSpan` returns false until materialised. Values and nulls match the old copy. Single-group files stay flat. Public API signatures do not change. No `PublicAPI` or package-validation edit.
- No CHANGELOG entry unless G2 finds a user-facing contract worth recording. Topology of an eager multi-group read is observable but not a signature break. Record it in the PR body rather than as a breaking change.

## Grounding (G1)

Cleared. No new decision.

- Issue text says call `ConcatenateColumns`. Source does not preserve flat+flat chunks, and that method is public concat. Human already chose the internal preserve method. Do not reopen that.
- `Span<T>.CopyTo` copies the whole source and throws `ArgumentException` if the destination is shorter (Microsoft Learn, .NET 11 `Span<T>.CopyTo`). `CoalesceConcatChunks` already sizes the destination to the packed length and copies each chunk span into that window. The new method calls that seam. It does not write a new copy.
- `NivaraColumn<T>.Slice` stores `storage.Slice(start, length)`. Reusing `Storage` on a sliced frame concatenates the visible range, which is what `WriteParquetBatchAsync` needs. No extra slice handling.
- No Tensor, Half, or BFloat16 member is involved. No compile probe required.
- Blast radius from the index matches the plan: `ConcatenateFrames` callers are `WriteParquetBatchAsync`, `ParquetDataSource.ToColumns`, and `ConvertParquetToNivaraFrame`. `Nivara.Extensions` already has `InternalsVisibleTo`.

## Reminder

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately and record its number in the log above. Do not wait until the plan finishes.

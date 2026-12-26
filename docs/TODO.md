# Close the Parquet extract and eager-read notes left by #2079

Follow-ups on `khurram/2079`, updating PR #2093. Do not open new issues. Do not change public `NivaraFrame.Concat` or Arrow's default flatten.

## GitHub issues log

- No new issues. These two gaps are in scope for this branch. If another concern appears, create it immediately and record it here.

## Problem

1. `NivaraParquetWriter.ExtractColumnDataArrayTyped<T>` and `ExtractStringColumnDataArray` rent a buffer they never read, then walk `column[i]` / `IsNull(i)`. `ExtractConvertedColumnDataArray` has the same walk and no rent. `ChunkedColumn<T>.AsSpan()` materialises. The indexer does not, but it binary-searches every element. Eager multi-group reads and batch writes now produce chunked columns, so that walk is the remaining copy.
2. An eager Nvz or Parquet read of groups longer than 10,000 rows can return a chunked column. `TryGetSpan` then returns false until something materialises it. No reader note says that, so it looks like a regression.

## Proposed changes

### Extract

In `src/Nivara.Extensions/IO/NivaraParquetWriter.cs`:

- Delete the unused `BufferPool.RentIntBuffer` and `RentByteBuffer` calls, and the duplicated loops that existed only to wrap them.
- Copy each `ColumnStorage<T>.Data.Span` into the destination array. For a `ChunkedColumn<T>`, copy `ChunkStorages` in order. Do not call `AsSpan()` on the chunked storage. That materialises.
- Null mask polarity is `true` means null (`NivaraColumn<T>.IsNull`). An empty mask means no nulls. Nullable extract writes `null` where the mask is true, and the stored value otherwise. String extract writes `null`, not `string.Empty`.
- `ExtractConvertedColumnDataArray` uses the same span walk, then applies the existing convert function. Do not change the on-disk widened types.
- A storage that is neither `ColumnStorage<T>` nor `ChunkedColumn<T>` throws `InvalidOperationException`. Do not keep an indexer fallback. That fallback is the walk this change removes.
- Parquet still receives a newly allocated array. This is not zero-copy Parquet.

### Reader note

Add a short prose note to `docs/AGENT-CODE-EXAMPLES.md` under the existing `.nvz` section, and a matching Parquet paragraph beside it. State:

- Eager `LoadNivara` / `ReadParquet` of two or more row groups keeps groups that are longer than 10,000 rows as chunks. Groups that sum to 10,000 or fewer may be one column.
- `TryGetSpan` returns false on that chunked column until something materialises it. Indexers still work. `ReadChunk(0)` still returns only the first group.
- Do not add a `File.cs::Symbol` citation or a backtick path to another `docs/*.md`. Those move `DocsCoveragePins`. Use a `text` fence, not a gated `csharp` fence.
- Add one Unreleased Changed bullet to `CHANGELOG.md` with the same fact. No signature change. No `docs/` backtick.

## Tests

Extend `tests/Nivara.Tests/IO/RowGroupChunkAssemblyTests.cs`. NUnit 4.x, no `[TestCase]`.

- `WriteParquet_ChunkedColumn_RoundTripsValuesAndDoesNotMaterialise`: two 10,001-row columns, a null in each, joined with `ConcatenatePreservingChunks`, written with `ParquetCompression.None`. After write, `ChunkedColumn<T>.IsMaterialized` is false. `ReadParquet` matches values and nulls, including a string null.
- Existing flat Parquet writer tests must stay green. They cover the non-chunked extract.

## Verification

Targeted Release tests only. Ask is already covered by the request to update the PR; do not start the full suite.

`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RowGroupChunkAssemblyTests|FullyQualifiedName~ParquetWriterTests|FullyQualifiedName~Nivara.Tests.Docs.DocsCoverageTests"`

Then `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

`DocsCoveragePins` should not move. Re-check at G2.

## Planned commits

1. `docs: plan parquet extract and eager-read note in TODO.md`
2. `Copy Parquet column extract from chunk spans` — writer and tests.
3. `docs: note that eager multi-group reads can be chunked` — example note and changelog.
4. `docs: remove TODO.md — plan executed` after G2.

## Blast radius

- `ExtractColumnDataArray`, `ExtractColumnDataArrayTyped`, `ExtractStringColumnDataArray`, `ExtractConvertedColumnDataArray`. Callers are `ConvertNivaraFrameToParquet` only. Values written to Parquet must match the indexer path, including nulls and widened types.
- `WriteParquet` and `WriteParquetBatch` both extract. Batch write of large frames now extracts a chunked column. The dispose-safety tests from the previous commit must stay green.
- No public API change. No `PublicAPI` edit. No change to `ConcatenatePreservingChunks`, `ReadChunk`, or Arrow import.
- Reader-facing behavior note only. Pins stay put if the note avoids citation and document-reference forms.

## Grounding (G1)

Cleared. No new decision.

- `ReadOnlySpan<T>.CopyTo` copies the whole source and throws `ArgumentException` if the destination is shorter (Microsoft Learn, .NET 11). Destinations are sized to `column.Length`. Each chunk span is copied into a slice of that length.
- `ChunkedColumn<T>.AsSpan()` calls `EnsureMaterialized`. Extract must use `ChunkStorages` and `Data.Span`, not `AsSpan()`.
- `ExtractColumnDataArray` is called only from `ConvertNivaraFrameToParquet`, which both `WriteParquetAsync` and `WriteParquetBatchAsync` reach. No other caller.
- Mask polarity is already in source: `IsNull` returns `nullMask[index]`, and an empty mask means no nulls.

## Reminder

Create a GitHub issue immediately if a new out-of-scope concern appears, and record it above.

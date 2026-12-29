# Parquet dictionary decode in the normal Nivara reader

## GitHub issues log

- [x] No separate issue opened — human asked to address the normal `NivaraIncident` reader gap on this branch (PR #2128) instead of filing follow-ups.

## Problem

The writer now opts into dictionary encoding for low-cardinality string columns, and the textbook edge decodes dictionary-encoded projected strings directly to integer codes. The normal `NivaraIncident` scenario (`analyze --benchmark`) goes through `NivaraParquetReader`/`ParquetLazySource`, which still calls Parquet.Net's `ReadAsync(string[])` for string columns. That path is faster on dictionary files because the files are smaller, but it still materializes per-row strings; a dictionary page could instead decode once to `string[] names` + `int[] codes` and fill the column with shared string references (`values[i] = names[codes[i]]`). Current allocation diagnostics on scenario A are 167.16 MB with dictionary files vs 169.91 MB on the old plain baseline, confirming per-row string allocation remains.

Scope is the normal reader path only. Nivara's public string columns remain `NivaraColumn<string>`; this change does not add an encoded-string column type.

## Proposed changes

1. **Promote the private dictionary decoder into `Nivara.Extensions` (internal).**
   - Move `samples/NivaraIncident/DictionaryColumnReader.cs` to `src/Nivara.Extensions/IO/DictionaryColumnReader.cs` in `Nivara.IO`, keeping it internal (add `InternalsVisibleTo` for `NivaraIncident`; no public API change).
   - Add a small internal `DictionaryColumnFile` wrapper (`SafeFileHandle` + length via `File.OpenHandle` / `RandomAccess.GetLength`, disposed by callers) and `TryReadStrings(...)` that maps codes to `names[code]` so every row shares one string reference per distinct dictionary value.
   - Keep `TryRead` returning `(int[] Codes, string[] Names)` for the textbook code path.
   - Move the direct `Snappier` package reference from `NivaraIncident` to `Nivara.Extensions` (the only code using Snappier APIs now lives there); update `src/Nivara.Extensions/packages.lock.json` accordingly. `Snappier` remains centrally pinned in `Directory.Packages.props`.
   - The decoder continues to fall back (false) for nullable pages, plain encodings, unsupported codecs/encodings, repeated fields, or malformed input. Catch `IOException` around positional reads so a handle problem falls back to Parquet.Net.

2. **Use the decoder in the normal reader paths.**
   - `NivaraParquetReader.ReadParquetColumn` / `ReadParquetColumnAsync` accept an optional `DictionaryColumnFile`; for string fields try `TryReadStrings` first, then fall back to existing `ReadAsync(string[])`.
   - `ParquetLazySource` opens a `DictionaryColumnFile` for `filePath` (once per row-group read) and passes it to `ReadRowGroupColumns`/`ReadRowGroupColumnsAsync`.
   - `NivaraParquetReader.ReadParquetAsync(string filePath, ...)` passes a `DictionaryColumnFile` through `ConvertParquetToNivaraFrame`; the `Stream` overload and public behavior stay unchanged (no path inference).
   - `ReadParquetStreamingInternal` opens one `DictionaryColumnFile` around its row-group loop and passes it to `ReadParquetColumn`.
   - `samples/NivaraIncident/TextbookBenchmark.cs` uses `Nivara.IO.DictionaryColumnReader` (via `InternalsVisibleTo`) with no duplicate decoder.

3. **Tests.**
   - `ParquetReaderTests`: reading a dictionary-encoded file via file path (`ReadParquet`, `ReadParquetAsync`), lazy `ScanAsQueryFrame` (`Execute`/`ExecuteAsync`/`ReadChunk`), and `ReadParquetStreaming` returns the same string values as the plain-encoded equivalent.
   - `ParquetReaderTests`: a nullable dictionary-encoded string column with actual nulls still round-trips through the fallback (nulls preserved, null mask intact).
   - Existing writer, streaming, incident, and `TextbookBenchmarkTests` suites remain green; textbook fingerprints remain bit-identical.

4. **Verification.**
   - Build `Nivara.slnx` Release after locked restore.
   - Targeted tests: `ParquetReaderTests`, `ParquetWriterTests`, `ParquetStreamingTests`, `TextbookBenchmarkTests`.
   - Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
   - Measure normal `NivaraIncident` `analyze --benchmark --dataset ./samples/data/benchmark-1m --scenario A` before/after (sequential, quiet box); record allocation and scan changes in the PR notes. No new benchmark harness needed — existing `analyze --benchmark` mode covers the question (probe lifecycle: not applicable, no new probe created).

## Planned commits

1. `docs: plan dictionary decode in normal Parquet reader`
2. `Decode dictionary Parquet string columns in normal reader` — move decoder + context into Extensions, wire `NivaraParquetReader`/`ParquetLazySource`/streaming, update lock file and textbook using.
3. Follow-up test commit if test changes land separately (or include tests in commit 2 if one coherent unit).
4. G2 review fixes if any.
5. `docs: remove TODO.md — plan executed` after both reviews clear.

## Blast radius

- `src/Nivara.Extensions/IO/NivaraParquetReader.cs`, `ParquetDataSource.cs`, new `DictionaryColumnReader.cs`; callers are all Parquet reads through the public reader, lazy `ScanAsQueryFrame`, and streaming. Existing tests in `ParquetReaderTests`, `ParquetStreamingTests`, `RowGroupFilterEvaluatorIntegrationTests`, `RowGroupChunkAssemblyTests`, `AsyncStreamingTests`, and incident tests cover the affected behavior.
- `samples/NivaraIncident/TextbookBenchmark.cs` switches from its private copy to the shared internal type; `NivaraIncident.csproj` drops direct Snappier and `Nivara.Extensions.csproj` adds it.
- `src/Nivara.Extensions/packages.lock.json` update is required for `dotnet restore --locked-mode`; no public API (`PublicAPI.*.txt`) or `DocsCoveragePins` changes.

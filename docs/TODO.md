# Parquet dictionary-encoded strings and code-only decode

The 1M textbook incident benchmark reads projected string columns through `Parquet.Net`'s `ReadAsync(string[])` and turns the strings back into integer codes in `WindowTable.Concat`. PR #2127's textbook edge measured a median sum of 2416.5 ms against Polars 320.1 ms, and its conclusion is that the managed string decode, not the numeric kernels, is the gap.

The benchmark files in `samples/data/benchmark-1m` were written by `NivaraParquetWriter` with only `CompressionMethod = Snappy`. Parquet.Net 6.1.0 does not dictionary-encode strings unless the column has an explicit `EncodingHint.Dictionary` in `ParquetOptions.ColumnEncodingHints`; a probe on this repo's Parquet.Net 6.1.0 confirmed the generated files are `PLAIN, RLE` and that a hint shrinks low-cardinality string columns (Service ~27 KB to 9 KB, Endpoint ~33 KB to 10 KB) while the default 0.8 dictionary threshold still rejects unique TraceId columns. `DictionaryPageOffset` is null even when a column is `PLAIN_DICTIONARY`, so page locations must come from the column chunk metadata.

Human cleared this scope: branch `khurram/parquet` off `main`, phase-time first, then dictionary-encode at write time, then only add a dictionary-page-to-code reader if the measurements justify it. Re-time textbook and Polars on the new files. Push and open a PR when the measured steps are done.

## GitHub issues log

- none yet

## Probe lifecycle

The existing throwaway probe at `%TEMP%\dict-probe` was used for the encoding and per-group decode timings already recorded in the prior assessment. Phase timing and the page-layout checks for this plan reuse it; no new harness is added to the repo. If the private decoder keeps an encoding probe after the change, it belongs in a targeted NUnit test under `tests/Nivara.Tests/Incident/`, not a new sample project.

## Problem

1. Benchmark files are not dictionary-encoded, so the textbook edge's string phase pays full PLAIN decode for Service, Endpoint, and Region even though those columns have 8-10 distinct values per file. The sample generator never opts into dictionary encoding, and `ParquetWriteOptions` exposes no way to ask for it.
2. Even on dictionary-encoded files, `ReadAsync(string[])` materializes one string reference per row before `WindowTable.Concat` interns each string into an `int` code. The kernels only consume the codes and the distinct name table. A projected read that decodes dictionary pages to dictionary indices can hand codes directly to the kernels, with the old string path kept as fallback.

## Proposed changes

1. Phase-time the current textbook run on the real 1M dataset (scenario A): string `ReadAsync`, numeric `ReadAsync`, filter/copy, and kernels. Stop if the string phase is not the bulk.
2. Add an additive, default-off option to `ParquetWriteOptions` (`DictionaryEncoding`) with a fluent builder method, and honor it in `NivaraParquetWriter` by setting `EncodingHint.Dictionary` on string fields only. Update `PublicAPI.Unshipped.txt`. Do not change the existing shipped `With(...)` signature.
3. Opt the incident `DatasetGenerator` into the new option, regenerate `samples/data/benchmark-1m`, and confirm encodings and sizes from file metadata (Service/Endpoint/Region dictionary-encoded, TraceId still PLAIN).
4. Re-time the textbook edge on dictionary-encoded files. Then implement a private, sample-owned dictionary-page-to-int-code walker in `samples/NivaraIncident` (raw page headers, Snappy, RLE/bit-packed indices), falling back to the existing `ReadColumn` path for non-dictionary, nullable, or unsupported pages. Digests must stay bit-identical.
5. Re-time textbook and Polars on the new files and record the measured table.
6. Do not reflect into `Parquet.Net` internals, do not fold this reader into `NivaraParquetReader`, and do not change the incident fingerprints.

## Blast radius

- `src/Nivara.Extensions/IO/ParquetWriteOptions.cs`: new property and builder method, default off. Existing callers and shipped `With` signature unchanged.
- `src/Nivara.Extensions/IO/NivaraParquetWriter.cs`: sets column encoding hints only when the option is on. Applies to every `WriteParquet`/`ToParquet` entry point through `ConvertNivaraFrameToParquet`.
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt`: new public members. No shipped API break, so no suppression.
- `samples/Nivara.Samples/Incident/DatasetGenerator.cs`: sample-generated files become dictionary-encoded for low-cardinality string columns. `TextbookBenchmarkTests.Grouped_GeneratedScenarioA_MatchesCsvOracle` already exercises generation.
- `samples/NivaraIncident/TextbookBenchmark.cs` and `NivaraIncident.csproj` (only if a direct Snappier reference is needed for the fallback decoder): read path only. Plain-encoded or nullable files stay on the existing path.
- `samples/data/benchmark-1m/` is regenerated but gitignored.
- Tests: `ParquetWriterTests` for the option and on-disk encodings, `TextbookBenchmarkTests` for decoder parity and fallback.
- No core `NivaraParquetReader`, query engine, or kernel changes. No `docs/` reader-facing change, so `DocsCoveragePins` should stay put.

## Planned commits

1. `docs: plan parquet dictionary decoding in TODO.md`
2. `docs: record G1 grounding for parquet dictionary decoding`
3. Writer option and dictionary hint commit with update to `PublicAPI.Unshipped.txt`
4. Sample generator opt-in commit
5. Private dictionary page to int codes reader commit (only if measurements justify)
6. Tests and measured-readme update commit(s)
7. `docs: remove TODO.md — plan executed` after both reviews clear

## Verification

- Targeted `ParquetWriterTests`, `ParquetReaderTests`, `ParquetStreamingTests`, and `TextbookBenchmarkTests` (Release).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet run --project samples/NivaraIncident -c Release -- textbook --check`
- Textbook digests on the generated 2,000-row scenario match the CSV oracle and stay identical before/after decode changes.
- 1M scenario A textbook and Polars run sequentially on the same regenerated files.
- Ask before the full suite.

## Grounding (G1)

Cleared. No new decision.

- Baseline on the current tree (`samples/data/benchmark-1m`, scenario A, quiet box): textbook median sum 922.1 ms (degradation 388.6, deployment 146.5, saturation 4.7, regional 204.8, grouped 177.4); Polars 1.43.2 median sum 172.4 ms (34.8, 64.4, 2.9, 53.2, 17.3).
- Phase timing probe over `requests.parquet` (100 row groups, full scan, median of 3 runs): `Service+Endpoint+StatusCode` reads ~411 ms in string `ReadAsync` (plus ~92 ms code interning), ~411 ms numeric/timestamp decode; `Service+StatusCode` ~150 ms string; `Region+StatusCode+DurationMs` ~158 ms string. String decode is the single largest phase, so step 4 is justified if dictionary pages plus code-only decode improve it.
- `pyarrow.parquet` confirms the current file is `PLAIN, RLE`, SNAPPY, no dictionary page offset on any column; Parquet.Net 6.1.0's `DataField.ClrType` for string columns is `ReadOnlyMemory<char>`, which is why the existing `IsString` helper checks both types.
- Parquet.Net 6.1.0 public surface: `ParquetOptions.ColumnEncodingHints` keyed by `field.Path.ToString()`, `EncodingHint.Dictionary`, `DictionaryEncodingThreshold` default 0.8; `ParquetRowGroupReader.GetMetadata(field)` exposes `ColumnChunk.MetaData` with `DataPageOffset`, `DictionaryPageOffset`, `Encodings`, `Codec`. The sample can read page offsets without reflecting into internals.
- Parquet format contract (Apache Parquet format spec, dictionary encoding and RLE/bit-packed hybrid): dictionary page holds PLAIN values; data page values are bit-width byte followed by RLE/bit-packed hybrid indices; data page v1 puts repetition/definition levels before values, v2 carries level byte lengths in the header and compresses only the values section. The existing file is format version 1.0; the decoder will read page v1 and v2 headers, verify `Codec == SNAPPY` (fallback otherwise), and fall back to `ReadColumn` on anything unexpected.
- `Snappier` 1.3.1 is already a transitive Parquet.Net 6.1.0 dependency and exposes `Snappy.Decompress(ReadOnlySpan<byte>, Span<byte>)`; if the sample decoder needs it directly, the package pin must be added to `Directory.Packages.props` and `NivaraIncident.csproj`.

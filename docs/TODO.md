# Sub-second incident analyses — plan

The fair fight with Polars is the four heavy request-table analyses. Each must come in under 1000 ms, warm median, on the same Parquet and the same incident window. Saturation is already there. Beating Polars' 40–150 ms is not the bar.

## GitHub issues log

Create a tracked issue at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold deferred work in memory.

- (none yet)

## Problem

On the 2026-12-27 session, Managed wall time was 3749.3 ms (degradation), 3756.2 ms (deployment), 6194.9 ms (regional), and 1977.0 ms (grouped). Polars one-shot on the same files was 125.3, 148.4, 112.0, and 40.6 ms. The window is 666,665 returned and 840,000 read.

`ScanAsQueryFrame` reads every column. `requests.parquet` has eight columns, four of them strings, including `TraceId`, which no timed analysis uses. Sort then reorders every loaded column. Grouped aggregation calls `GetValue` once per cell. Silk's last kernel submit was 14.7 ms, so the kernel is not the wall. OpenBLAS and CLBlast do not run these plans.

## Requirements

- Each of the four heavy analyses under 1000 ms, warm median, same dataset, same window. If a phase is still over 1000 ms after the changes below, record that phase and do not pretend the target was met.
- Same clocks before a ratio: Polars warmup plus five-iteration median.
- Do not invent a GEMM. Do not add an OpenCL sort.
- Fixes belong on the path the sample already calls.

## Design

Grounded before implementation. [MemoryMappedFile](https://learn.microsoft.com/dotnet/api/system.io.memorymappedfiles.memorymappedfile?view=net-11.0) is for random access and shared views of a file. Parquet column chunks are compressed. Mapping the file does not skip decompression or unused-column decode. [System.IO.Pipelines](https://learn.microsoft.com/dotnet/standard/io/pipelines) is a streaming parser for delimited messages. Wrapping the Parquet reader in a pipe adds a copy. Neither is this fight.

[FileStream](https://learn.microsoft.com/dotnet/api/system.io.filestream?view=net-11.0) is opened today with the default 4096-byte buffer and no sequential hint. A larger buffer and `FileOptions.SequentialScan` is the documented read hint. It is not expected to move a 3.7 s decode. It lands as the open path, and the phase line says whether it mattered.

The cut that matches the gap:

1. `ParquetReadOptions.Columns`. When set, row-group reads skip every other field. A name that is not in the file throws. Null or empty means all columns, so existing callers do not change.
2. Incident analyses pass only the columns they filter, sort, or return. Sort then reorders only those columns. That is the projection, without a planner rewrite.
3. Grouped aggregation reads spans. Typed LINQ was 6903.9 ms against the manual loop's 1977.0 ms, so switching to that overload would be a loss. The fair path is the span loop. Library `GroupBy` speed is a follow-up if the span loop is still over 1000 ms.
4. The benchmark prints scan, filter, sort, compute, and materialize by timing the source execute and each operation in `QueryExecutor` when diagnostics are on. One line per analysis. That is the phase split.
5. `benchmark.py` runs one warmup plus five iterations and prints the median. The old one-shot numbers are not reused as a ratio.

## Decision gates

Cleared by the human: implement this fight on `khurram/polars`, push, and open a PR. Branch restarted from `origin/main` after PR 2108 merged.

IO choice, recorded rather than re-asked: mmap and pipes do not skip compressed column decode. They are not used. Sequential `FileStream` is the IO change the docs support.

## Blast radius

- `ParquetReadOptions` — additive property. `PublicAPI.Unshipped.txt`. Existing null options keep reading every column.
- `ParquetDataSource.ReadRowGroupColumns` and the async twin — honor the column set. `CreateReader` — larger sequential buffer.
- `QueryExecutor` — record per-operation milliseconds on the existing diagnostics object when present.
- `samples/Nivara.Samples/Incident` — column lists, span group-by, print the phase line.
- `samples/NivaraIncident/Python/benchmark.py` — warmup plus median.
- Tests: one projection test (requested columns only, missing name throws). Docs pins only if a `docs/*.md` reference is added. This plan does not add one.

## Verification

- Build the incident sample and Extensions.
- Targeted parquet options test and the new projection test. The human already asked for the PR test plan after the PR opens.
- One Release `analyze --benchmark` and one Polars median, sequential, into `release/vCurrent/`. Fill the README only from those files. If a heavy analysis is still over 1000 ms, the table says so.

## Planned commits

1. `docs: plan the sub-second incident fight in TODO.md`
2. `Read only the Parquet columns a query names`
3. `Time each query operation and stop boxing the incident group-by`
4. `Align the Polars benchmark with the Nivara median`
5. Capture and README, only after the numbers exist.
6. `docs: remove TODO.md — plan executed`

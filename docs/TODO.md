# Textbook incident benchmark

The Polars script in `samples/NivaraIncident/Python/benchmark.py` and the Nivara `analyze --benchmark` path are not the two edges of this workload. The missing edge is a textbook .NET program: projected Parquet reads into contiguous columns, dictionary-coded strings, and span kernels. No Channels, Pipes, PLINQ, or row streaming. The result of each analysis matches the Polars script (float rounding and tie order aside). The shape does not.

Human cleared this scope in the implementation request: branch `khurram/polars`, code in `samples/NivaraIncident`, a 1M-row command, then push and open a PR.

## GitHub issues log

- none yet

## Probe lifecycle

Checked before writing a harness. `tests/Nivara.SimdProbe` answers isolated kernel-vs-BCL questions. `tests/Nivara.PerformanceTests` already times the Nivara incident path. Neither reads this dataset as a Polars-comparable textbook edge, and the human placed the command in `samples/NivaraIncident` next to the Python script. No temp project.

## Problem

There is no way to time the five incident analyses as idiomatic high-performance .NET against the same Parquet files the Polars script uses. Routing them through Nivara would not be the other edge.

## Command

`textbook`, a peer of `bench-stream` and `bench-kernels`. Not a flag on `analyze`.

```text
dotnet run --project samples/NivaraIncident -c Release -- textbook --dataset ./samples/data/benchmark-1m --scenario A
dotnet run --project samples/NivaraIncident -c Release -- textbook --check
```

`--check` runs synthetic assertions and does not need the dataset. `--iterations` and `--quick` match the other modes. `--silk`, `--stream`, `--compare`, `--openblas`, and `--clblast` are rejected on this command.

Timing protocol matches the Python script, not the Nivara harness: one warmup, then `--iterations` (default 5), median, no forced GC. Each figure includes that analysis's own projected read, because the Polars functions do too. Header says so.

## Semantics (Polars script, not the Nivara query shape)

- Window is `scenario.IncidentStart.Ticks` .. `IncidentEnd.Ticks`, inclusive. That is the generator's window and Polars `is_between`.
- Quantile is Polars' default `nearest`: index `round(q * (n - 1))` with half away from zero, on the sorted non-null values.
- `std` is sample (`ddof = 1`). Null when `n < 2`.
- Rolling mean window 60 and rolling max window 10 use `min_samples = window`. Warmup rows are null (`NaN` in the kernel). Inputs on this dataset are non-null, so a prefix sum is exact for the mean.
- `max(rolling_max(window))` equals `max(values)` when `n >= window`, else null. Used for saturation peak, pinned by a test.
- Percent-rank max is 1 when the region has more than one duration, else 0. Durations are non-null. Pinned by a test.
- Latest deployment is the max timestamp per service. `TimeSinceDeploySec` is `(request - deploy) / 10_000_000` when `deploy <= request`, else -1. Missing deploy is -1.
- Error category: `>= 500` server, `>= 400` client, else success.
- Deployment does not sort. The multiset matches; order is not the contract.
- Grouped and regional outputs are sorted by the same keys the script sorts by. Equal error rates break by region name.

## Shape

- `samples/NivaraIncident/TextbookKernels.cs` — pure kernels, public, no Parquet.
- `samples/NivaraIncident/TextbookBenchmark.cs` — Parquet.Net reader, dictionary codes, timing.
- Direct `PackageReference` to `Parquet.Net` and `System.Numerics.Tensors`. The textbook file does not call Nivara.
- One `FileStream` (`SequentialScan`), project the columns that analysis uses, skip row groups whose timestamp stats miss the window. Parallel decode is not used: Parquet.Net's reader owns one stream, and reopening the footer per 10,000-row group costs more than the decode. Compute uses `Partitioner.Create` so the delegate runs once per range, with thread-local dense accumulators. `TensorPrimitives` for flat reductions. No PLINQ, Channels, or Pipes.
- Tests in `tests/Nivara.Tests/Incident/TextbookBenchmarkTests.cs` via a project reference to the sample exe. They call the kernels and `--check`'s assertion set. They do not generate the 1M file.

## Blast radius

- New files only, plus `Program.cs` dispatch, the sample csproj, the sample README, and the test csproj reference.
- No `src/` change. No public Nivara API change. No `DocsCoveragePins` move if the README adds no `docs/` citation and no new `docs/*.md`.
- Downstream: the sample exe gains a command. Tests gain a reference to that exe (same pattern as `NivaraFineTuning`).

## Grounding

Already fetched before this plan, and re-checked against the implementation choices:

- `TensorPrimitives` is the API for flat spans. It does the SIMD. https://learn.microsoft.com/dotnet/standard/simd and https://learn.microsoft.com/dotnet/standard/tensor-shapes-and-storage
- PLINQ does not pay for a cheap per-element predicate. https://learn.microsoft.com/dotnet/standard/parallel-programming/understanding-speedup-in-plinq
- Small bodies use `Partitioner.Create(0, n)` so the delegate runs once per range. https://learn.microsoft.com/dotnet/standard/parallel-programming/how-to-speed-up-small-loop-bodies
- Channels are a producer/consumer queue. A few instructions per item do not win. https://learn.microsoft.com/dotnet/core/extensions/channels and https://learn.microsoft.com/dotnet/standard/collections/thread-safe/when-to-use-a-thread-safe-collection
- Pipes parse byte streams. https://learn.microsoft.com/dotnet/standard/io/pipelines
- Dataflow is coarse-grained stage plumbing. https://learn.microsoft.com/dotnet/standard/parallel-programming/dataflow-task-parallel-library
- Memory-mapped files are for large uncompressed files and sharing, not compressed Parquet pages. https://learn.microsoft.com/dotnet/standard/io/memory-mapped-files

No open decision. Quantile and std follow the Polars script's defaults, not the fixture generator's explicit linear interpolation.

## Verification

- `dotnet build samples/NivaraIncident/NivaraIncident.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter FullyQualifiedName~TextbookBenchmarkTests` (authorized by the implementation request's PR test step; ask stands for any suite beyond that)
- `textbook --check`
- If `samples/data/benchmark-1m` exists, one Release `textbook` run and, if Polars imports, the Python script. Sequential, not parallel. Numbers go in the PR comment, not in a gated doc.

## Planned commits

1. `docs: plan textbook incident benchmark in TODO.md`
2. `Add textbook incident benchmark command`
3. Fix commits only if verification fails.
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

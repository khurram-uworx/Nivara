# Plan: #1093 — measure chunked-vs-flat Slice churn before pooling

Issue: https://github.com/khurram-uworx/Nivara/issues/1093
Branch: `khurram/1093`

## Problem

`ChunkedColumn<T>.Slice` (`src/Nivara/Storage/ChunkedColumn.cs:143-173`) allocates a temporary `List<ColumnStorage<T>>` (no capacity hint) plus, for multi-chunk results, a new `ChunkedColumn<T>` whose constructor (`:29-55`) allocates three arrays (`chunkStorages`, `chunks`, `starts`). Element data is not copied — slices are zero-copy `ColumnStorage<T>` views (`Chunk.Slice` → `ColumnStorage.Slice`, `src/Nivara/Storage/ColumnStorage.cs:190-209`).

Issue #1093 asks whether pooling these per-slice allocations pays off in streaming windows, or whether materialisation dominates. It explicitly forbids implementing pooling until the chunked-vs-flat baseline (Issue #1076 probe, `--chunked-baseline`) and the chunk-wise compute baseline identify slice churn as a hot spot.

The existing #1076 baseline (`tests/Nivara.PerformanceTests/ChunkedColumnProbe.cs`, mode `--chunked-baseline`) includes `slice+scalar add` cells, but those conflate slice allocation with the subsequent op, which materialises the chunked slice result. There is no pure-slice (allocation/structural only) measurement, and no streaming-window-shaped repeated-slice pattern.

## Blast radius

- **Production code:** none. No pooling, no `ChunkedColumn`/`ColumnStorage` behaviour changes.
- **Tests/harness:** `tests/Nivara.PerformanceTests/ChunkedColumnProbe.cs` (extend existing probe), `tests/Nivara.PerformanceTests/README.md` (document new cells/command).
- **Docs:** `docs/TODO.md` (this plan, removed at G2). No `docs/*.md` reader-facing doc changes; `DocsCoveragePins` not expected to change.
- **Downstream:** PerformanceTests console harness only; not part of `dotnet test` NUnit suites. No CI/CD workflow impact.
- **Risk:** low. Additive probe cells; existing probe cells unchanged. Measurement-only.

## Proposed changes

1. **Extend `ChunkedColumnProbe` with pure-slice churn cells** (`tests/Nivara.PerformanceTests/ChunkedColumnProbe.cs`).
   - Add pure-slice cells that time `Slice(...)` only (no following op), so materialisation is excluded. Compare flat vs chunked at the same chunk counts (2/8/64) and `TotalN`.
   - Cover at least: single pure slice over a multi-chunk-spanning range (the case that allocates `List + 3 arrays + ChunkedColumn`), and a single-chunk-result slice case (returns `ColumnStorage` view only) for contrast.
   - Add a streaming-window-shaped repeated-slice cell: loop a fixed number of slices per timed action (e.g. sliding/advancing window offsets over a chunked column), to model `StreamingWindowProcessor.sliceRange`/`takeLastRows` churn. Report it as a batch (ratio remains meaningful).
   - Keep the existing A/B discipline: warmups, interleaved rounds, alternating first-measured route, median ratio, no single-estimate comparison, no timing assertions in NUnit.
   - Prevent dead-code elimination by consuming the slice result (assign to local + `GC.KeepAlive` / volatile sink as needed; verify the pattern compiles and is not elided in Release).
   - Add `using System.Runtime.CompilerServices;` or the minimal imports needed only if required.

   Sketch (shape, not final):

   ```csharp
   // Pure slice: isolates allocation/structural churn from materialisation.
   AddCell("pure slice (multi-chunk span)", k, false,
       flat: () => { var s = flatCachedA.Slice(sliceStart, sliceLength); Consume(s); },
       chunked: () => { var s = chunkedCachedA.Slice(sliceStart, sliceLength); Consume(s); });

   // Streaming-window-shaped: repeated slices, models window processor churn.
   AddCell("repeated slice window (N/round)", k, false,
       flat: () => { for (int i = 0; i < WindowSlices; i++) { var s = flatCachedA.Slice(i, WindowLen); Consume(s); } },
       chunked: () => { for (int i = 0; i < WindowSlices; i++) { var s = chunkedCachedA.Slice(i, WindowLen); Consume(s); } });
   ```

2. **Document the new cells in `tests/Nivara.PerformanceTests/README.md`**.
   - Update the `--chunked-baseline` description to mention pure-slice churn cells and the streaming-window-shaped repeated-slice cell, and state that it answers #1093 (slice churn vs materialisation). Keep command unchanged.

3. **Do not implement pooling.** If measurements identify slice churn as a hot spot, record the evidence and leave the pooling decision/follow-up as a tracked issue (only if not already covered by #1093 itself — #1093 is the tracking issue; do not duplicate).

## Verification

- `dotnet build tests/Nivara.PerformanceTests/Nivara.PerformanceTests.csproj -c Release` — must build clean.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — clean before push.
- Targeted NUnit: none expected (no production/NUnit test changes). If any test file is touched, run its fixture.
- Docs tests: not expected (no `docs/*.md` change besides TODO.md which is excluded from doc scan). Confirm before G2.
- **Benchmark run (human-run / explicit approval required):** `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --chunked-baseline`. Per AGENTS.md, benchmarks are human-run unless the human explicitly grants approval for the agent to run them. Capture output if run. The numbers answer #1093's question; record them in the PR/test plan comment.

## Planned commits

1. `docs: plan #1093 slice churn baseline in TODO.md`
2. `perf: add pure-slice churn cells to chunked baseline probe (#1093)` — probe + README update.
3. `docs: remove TODO.md — plan executed (#1093)` — only after G2 clears.

## GitHub issues log

- [ ] #1093 — measure chunked-vs-flat Slice churn before pooling (this work). No new issues created during planning; create immediately if deferred work/concern is discovered during execution.

## Grounding / G1 notes (to be completed before implementation)

- Verify `GC.KeepAlive` / consumption pattern is sufficient under Release JIT for a pure `Slice` return (no dead-code elimination). Compile probe or inspect existing probe conventions.
- Confirm `NivaraColumn<T>.Slice` returns `NivaraColumn<T>` and `IColumnStorage<T>.Slice` returns `IColumnStorage<T>`; pure-slice cell should exercise the same path as streaming windows (`IColumn.Slice` / `NivaraColumn.Slice` -> storage.Slice).
- Confirm streaming-window slice shapes in `src/Nivara/Execution/StreamingWindowProcessor.cs:519,529,599` for representative repeated-slice pattern.
- Blast radius confirmed above (harness-only).

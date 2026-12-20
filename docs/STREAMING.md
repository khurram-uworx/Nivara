# Streaming (AsStream) — Behavior Reference

Public entry points for chunked, lazy processing of query frames:

| API | Location |
|---|---|
| `QueryFrame.AsStream(int chunkSize = 10000, CancellationToken ct = default)` | `src/Nivara/Query/QueryFrame.cs` |
| `QueryFrame.AsStream(NivaraExecutionContext context, CancellationToken ct = default)` | `src/Nivara/Query/QueryFrame.cs` |
| `QueryFrame.AsStream(NivaraExecutionContext context, int chunkSize, CancellationToken ct = default)` | `src/Nivara/Query/QueryFrame.cs` |
| `NivaraQuery<T>.AsStream(int chunkSize = 10000, CancellationToken ct = default)` | `src/Nivara/Linq/NivaraQuery.cs` |
| `NivaraQuery<T>.AsStream(NivaraExecutionContext context, CancellationToken ct = default)` | `src/Nivara/Linq/NivaraQuery.cs` |
| `NivaraQuery<T>.AsStream(NivaraExecutionContext context, int chunkSize, CancellationToken ct = default)` | `src/Nivara/Linq/NivaraQuery.cs` |
| `NivaraFrame.AsQueryFrame()` / `NivaraQuery<T>.AsQueryFrame()` | `src/Nivara/NivaraFrame.cs` / `src/Nivara/Linq/NivaraQuery.cs` |
| `Csv.ScanAsQueryFrame(string, CsvOptions?)` | `src/Nivara.Extensions/IO/CsvExtensions.cs` |
| `Json.ScanAsQueryFrame(string, JsonOptions?)` | `src/Nivara/IO/JsonExtensions.cs` |
| `NivaraParquetReader.ScanAsQueryFrame(string, ParquetReadOptions?)` | `src/Nivara.Extensions/IO/NivaraParquetReader.cs` |
| `NivaraFrameNvzExtensions.ScanNivaraAsQueryFrame(string, NivaraReadOptions?)` | `src/Nivara/IO/NivaraFrameNvzExtensions.cs` |

## When to use streaming

Prefer `AsStream` over `CollectAsync` when:

- the result is large and you want constant-memory processing (one chunk at a time), and
- the query is **fully streamable** over a **chunk-capable source** (CSV, JSON, Parquet).

When the query is not fully streamable, `AsStream` still works but degrades to a single
full-result frame — see the boundary contract below.

## The streaming contract

`AsStream` yields **one `NivaraFrame` per source chunk** when **both** hold:

1. **Fully streamable plan** — the plan contains only streamable operations
   (`Filter`, `Select`, `Slice`, `SelectRows`) and no window expressions.
2. **Chunk-capable source** — the source reports `CanReadInChunks == true`
   (CSV, JSON, Parquet lazy sources do; in-memory frames and other in-memory sources do not).

Unpartitioned rolling, cumulative, and lag window boundaries keep this per-chunk
contract too (tier 1 below). Other plans degrade as described there: partitioned
windows yield a single drained frame; remaining boundaries yield a single frame whose
rows are identical to `CollectAsync()`.

### Boundary operations: tiered streaming

When a plan hits a boundary operation, streaming degrades in tiers rather than falling
back wholesale:

1. **Per-chunk windows** — unpartitioned rolling aggregates, cumulative aggregates, lag
   (`Shift` with non-negative periods), and lookahead windows (`Lead`, negative-period
   `Shift`) stream per chunk. Cross-chunk state is bounded: each round re-runs the
   boundary over one contiguous run of the last `max(rolling lookback, lag periods) +
   max(lead periods)` input rows plus the fresh chunk, and emits only the rows whose
   window contexts are fully satisfied by data seen so far (delayed emission for the
   lookahead kinds). The final held-back rows are flushed at drain with the operation's
   natural end-of-data semantics (nulls or fill values). Applies to window expressions
   inside `SelectOperation` as well as standalone `RollingOperation`,
   `CumulativeOperation`, and `ShiftOperation` boundaries.
2. **Partitioned windows pipelined at drain** — standalone window operations with a
   `WindowSpec` buffer their rows into per-partition lists while chunks flow, compute
   each partition once when the source drains (stable per-partition ordering by the
   spec's order keys), and restore original row order. Results arrive as a single
   frame, because partition results are only final once the source has drained.
3. **Full materialization** — everything else executes once over the concatenated data,
   exactly as before: `Sort`, `SortByExpression`, `GroupBy`, `Join`, `Distinct`,
   rank-family window expressions (`RowNumber`, `.Rank`, `.DenseRank`, `.PercentRank`),
   and broadcast aggregates (`Quantile`, `Median`).

Tiers 2 and 3 yield one frame from `AsStream`; tier 1 preserves a one-frame-per-chunk
cadence, except that plans containing lookahead windows run one chunk behind (each
yielded frame is only final once the next chunk has been read) and add one final flush
frame carrying exactly the held-back tail rows.

### Materialization diagnostics

Tier-3 boundaries are observable on `NivaraExecutionContext.ExecutionDiagnostics`:
`StreamMaterializationCount` counts how many boundary operations materialized, and
`RowsMaterializedAtBoundaries` counts the rows fed through them. Fully streamed plans
report zero materializations.

### Note: Collect vs AsStream

The `Collect`/`CollectAsync` path uses **segmented flush-concatenate-resume**: leading
streamable operations still run per chunk, tier-1 window boundaries run per chunk,
partitioned windows flush at drain, and remaining boundary operations run once over the
concatenated result before trailing streamable operations resume. `AsStream` follows
the same tiers: tier-1 plans chunk, others fall back to fewer/one merged frames. This
asymmetry is deliberate — chunked `AsStream` output must be independently processable,
so any boundary needing the whole dataset defeats chunking.

## chunkSize semantics

- **Default:** 10,000 rows. The bare `QueryFrame.AsStream()` and
  `NivaraQuery<T>.AsStream()` overloads keep this default.
- **Row-oriented sources (CSV, JSON):** the target rows per chunk; honored by the reader.
- **Columnar sources (Parquet):** advisory — chunks align to native row-group boundaries.
- **Explicit always wins:** a caller-supplied `chunkSize` — the `AsStream(..., chunkSize)`
  overload or `NivaraExecutionContext.ChunkSize` — overrides the budget-derived default below.
- **Opt in to the derivation with a context:** `AsStream(NivaraExecutionContext)`. The
  strategy resolves `resolveChunkSize` as `ChunkSize ?? <budget-derived>`; the bare `int`
  overload always supplies 10,000, so the budget-derived value is used only when a context
  is passed with `NivaraExecutionContext.ChunkSize` left null — see §"Memory budget → chunk size".

## Chunk-count growth policy on concat

Concatenation (`ConcatenateColumns`) coalesces adjacent chunks whose combined length is at or below
`ColumnFilterHelper.ConcatCoalesceMaxChunkRows` (10,000 rows, matching the `AsStream` default). This
prevents streaming-window accumulation from growing one chunk per window. The policy applies to
concat only; Arrow import/export preserves per-column chunk counts via `FromChunkStorages`
and is intentionally exempt (see ADR-010).

## Memory budget → chunk size

When no explicit chunk size is set anywhere, the streaming strategy derives one from the
memory budget (`StreamingExecutionStrategy.CalculateChunkSize`):

```
chunkSize = clamp((memoryBudget / 10) / 100 bytes-per-row, 1_000, 100_000)
```

- `memoryBudget / 10` — only 10% of the budget is reserved for one in-flight chunk.
- `100 bytes-per-row` — fixed estimate for a typical columnar row.
- Integer division truncates at each step, and the clamp is applied to the `long` result
  *before* it is narrowed to `int`. Narrowing first is unchecked, so clamping afterwards
  would wrap above ~2.1 TB and collapse the largest budgets to the 1,000-row floor.
- Only budgets between roughly 1 MB and 100 MB land strictly inside the clamp. Worked
  values, in bytes so the arithmetic can be checked by hand:

  | `MemoryBudget` | `/ 10` | `/ 100` | `chunkSize` |
  |---|---|---|---|
  | 67,108,864 — inside the clamp | 6,710,886 | 67,108 | **67,108** |
  | 1,073,741,824 — the 1 GB default | 107,374,182 | 1,073,741 | 100,000 (clamped) |

The default `MemoryBudget` is **1 GB** (`1024 * 1024 * 1024`, assigned in
`NivaraExecutionContext.cs::NivaraExecutionContext()`). That is above the unclamped range, so the default always
yields the 100,000-row ceiling. It is the *core query pipeline's* budget and is unrelated
to the 256 MB default owned by the IO-layer `StreamingBufferManager` — see
§"AC3 resolution" below.

### Channel capacity (async pipeline)

The bounded producer/consumer channel between source and consumer is sized from the same
budget (`StreamingExecutionStrategy.CalculateChannelCapacity`):

```
capacity = clamp(memoryBudget / (chunkSize * 100 bytes-per-row), 2, 16)
```

This bounds how many chunk frames are in flight **on the materializing path**, keeping peak
in-flight memory there inside the budget.

The channel is built on the **materializing path** — `ExecutionEngine.Execute`/`ExecuteAsync`
with `Strategy = Streaming`, which returns one frame — via `CreateBoundChannel`. At the 1 GB
default with 10,000-row chunks this resolves to `clamp(1,073,741,824 / 1,000,000, 2, 16)` =
**16**. Because that is the ceiling, capacity does not respond to the budget at all until it
falls below 16,000,000 bytes (~15.3 MiB), and it reaches the floor of 2 at 2,000,000 bytes.
`StreamingBudgetTracker` warns at twice the budget, i.e. **2 GB** at the default.

`QueryFrame.AsStream` does **not** use this channel: it enumerates the underlying query source
directly, so backpressure on the chunked stream is the pull-based `IAsyncEnumerable` semantics,
not `CalculateChannelCapacity`. On the `AsStream`
path the budget's observable effects are the derived chunk size (§"Memory budget → chunk
size") and the advisory `StreamingBudgetTracker` warning.

`ToAsyncEnumerable` is a plain pull iterator — it calls the source's `ReadChunkAsync` once per
`MoveNextAsync` and nothing runs ahead — so the chunked path holds **at most one chunk frame in
flight** between consumer pulls. That is a bound strictly tighter than the channel's `[2, 16]`,
which is why `AsStream` needs no channel to keep memory bounded: adding one would let the producer
run up to `capacity` frames ahead of the consumer and would invert the pull semantics. Pinned by
`StreamingBackpressureTests.StreamChunksAsync_PullBased_ProducerNeverRunsAheadOfConsumer`
([#556](https://github.com/khurram-uworx/Nivara/issues/556)).

### AC3 resolution (memory budget enforcement)

On the materializing path the bounded channel *is* the query pipeline's memory-budget
enforcement: at most `capacity` row-chunk frames are accepted before the producer blocks on
`WriteAsync`, so peak in-flight memory stays inside the configured budget. This is verified
by `StreamingBackpressureTests` (formula bounds + an in-flight probe that asserts a fast
producer never exceeds capacity against a slow consumer).

`QueryFrame.AsStream` reaches the strategy through `StreamChunksAsync`, which has no bounded
channel: it pulls chunk after chunk from the source and yields each one, so the consumer's
own pace is the natural backpressure. With the default advisory mode the budget bounds the
*derived chunk size* and drives the advisory tracker.

With `BudgetEnforcement.Enforced`, the byte gate is `MemoryBudget` (acquire before producing a
chunk frame, release after it is handed off/consumed). Current coverage: the materializing async
path (`executeCoreInternalAsync`) uses a bounded channel and gates when enforced, and the pure-
streamable `StreamChunksAsync` yield path gates each yielded chunk frame when enforced. The sync
`ExecuteCore` path and the non-pure-streamable `StreamChunksAsync` window/boundary branches
currently use advisory tracking only; the gate also does not make boundary materialization
constant-memory. Remaining work is tracked in [docs/plan/STREAMING2.md](plan/STREAMING2.md) (#743).

`StreamingBufferManager.IsMemoryBudgetExceeded` (Nivara.Extensions) is an IO-layer-only
helper for chunk-buffered readers (CSV/Parquet). It is **intentionally not** wired into
`StreamingExecutionStrategy`. Its 256 MB default therefore describes the IO layer only; the
core pipeline's default is the 1 GB in `NivaraExecutionContext.cs::NivaraExecutionContext()`.

### Setting the budget

The derivation in §"Memory budget → chunk size" is reachable through the context-taking
`AsStream` overload (recorded as
[ADR-006](adr/006-streaming-memory-budget-exposure.md)). Set
`NivaraExecutionContext.MemoryBudget` (`NivaraExecutionContext.cs::MemoryBudget`), pass the context, and
leave `ChunkSize` null, e.g.
`new NivaraExecutionContext(ExecutionStrategy.Streaming) { MemoryBudget = 64 * 1024 * 1024 }`
to `AsStream(context)` — a 64 MB budget derives a 67,108-row chunk. The context is cloned
before execution, so the caller's instance is not mutated. An explicit chunk size — the
`AsStream(context, chunkSize)` overload or a populated
`NivaraExecutionContext.ChunkSize` — always wins over the derived value. The typed-LINQ wrapper
`NivaraQuery<T>.AsStream` mirrors the same three overloads and forwards the context verbatim,
so the route is available from the LINQ DSL without an `AsQueryFrame()` hop.

### Budget enforcement (opt-in)

Budget sizing and enforcement are separate knobs on `NivaraExecutionContext`:

- `BudgetEnforcement` defaults to `Advisory`: `StreamingBudgetTracker` records estimated memory
  and emits a warning when accumulated usage exceeds the threshold (2× budget). Reads are not
  blocked.
- `BudgetEnforcement.Enforced` gates chunk production with the internal byte-aware `MemoryBudget`
  (acquire before produce/yield, release after handoff/consume). Configure it with
  `NivaraExecutionContext.WithBudgetEnforcement(BudgetEnforcement.Enforced)` or set
  `BudgetEnforcement` on the context, then pass the context to `AsStream(context)`.

Current enforced coverage is limited (see “AC3 resolution” above and
[docs/plan/STREAMING2.md](plan/STREAMING2.md)): materializing async path and the pure-streamable
`StreamChunksAsync` yield path. Enforced mode bounds in-flight chunk bytes; it does not provide
spill or constant-memory boundary materialization.

## Example

<!-- gate
preamble: streaming-as-stream
locals: CancellationToken ct = default;
-->
```csharp
await using var query = Csv.ScanAsQueryFrame("telemetry.csv")
    .Where(ColumnExpressions.Col("status") == "OK")
    .Select("timestamp", "value");

await foreach (var chunk in query.AsStream(chunkSize: 50_000, ct))
{
    try
    {
        var sum = chunk.GetColumn<double>("value").Sum();
        Report(sum, chunk.RowCount);
    }
    finally
    {
        chunk.Dispose();
    }
}

// Non-streamable fallback: Sort needs the whole dataset → single frame.
// The single frame is consumer-owned too — dispose it when done.
await using var sorted = Csv.ScanAsQueryFrame("telemetry.csv")
    .Sort("timestamp");

await foreach (var frame in sorted.AsStream())
{
    // frame holds ALL rows — same as CollectAsync()
    frame.Dispose();
}
```

## Resource management

- `QueryFrame` implements `IDisposable` and `IAsyncDisposable`; wrap scan/query chains in
  `await using` where possible.
- **Dispose the scan you created, not just its result.** A lazy scan holds the file open.
  `using var expected = Csv.ScanAsQueryFrame(p).Collect();` binds the `using` to the returned
  `NivaraFrame` and discards the `QueryFrame`, which is the frame that actually owns the
  source. Bind the scan to a named local and dispose that:
  `await using var scan = Csv.ScanAsQueryFrame(p); var result = scan.Collect();`
- **A failed release propagates.** `QueryFrame.Dispose`/`DisposeAsync` (and the typed-query
  equivalents) no longer swallow a source-disposal failure, so a scope exit can throw an I/O or
  close error (for example a Parquet reader that fails to close). Disposing twice is still safe —
  the second call is a no-op — and a failed release still leaves the chain disposed. Wrap cleanup
  in `try`/`finally` when you need to observe or translate that error.

- **There is no safety net of our own.** Nivara has no process-global abandoned-resource
  cleanup. A scan you do not dispose is released only when its underlying stream is finalized
  (non-deterministic, and blocked while any live chain still references it) — and on the async
  I/O path (JSON, and CSV when read asynchronously) finalization alone is *not* enough: the
  `ThreadPoolBoundHandle` is unbound only by an explicit `Dispose()`, so a dropped async scan
  would otherwise leak the handle until the process exits. `JsonLazySource` and `CsvLazySource`
  therefore carry a finalizer that disposes their reader, so a dropped scan releases within
  one collection cycle. Even so, disposing the scan you created is the whole contract. Partial
  reads on an undisposed scan are where the leak actually happens, and Parquet holds its
  reader until disposal in every case.
- **A full read masks a missing `Dispose`.** CSV and JSON close their chunk reader on their own
  once a read reaches EOF, so reading to completion releases the handle even if the scan was
  never disposed. Partial reads (a filter, a `break`, cancellation) are where an undisposed scan
  actually leaks, and Parquet holds its reader until disposal in every case. Do not use
  "the test passes" as evidence that a scan is disposed.
- **The consumer owns each yielded chunk frame.** `AsStream` yields raw `NivaraFrame`s to the
  caller; the pipeline never disposes them (disposing the enumerator only disposes the
  enumerator). Dispose each chunk when you are done with it — wrap the loop body in
  `try/finally chunk.Dispose()` as shown above. This also applies to the single-frame
  fallback.
- **Deferred operators need the frame to outlive the setup call.** `ToFlux`, `Publish` and
  `FluxResult` all defer the read until the consumer subscribes or the response body is
  enumerated. A `using` in the method that builds the pipeline would dispose the frame first,
  and by the "one source, one release" rule above every later read would throw
  `ObjectDisposedException`. Tie the frame to whatever actually owns the subscription — for a
  response, `HttpContext.Response.RegisterForDispose(frame)`; see the `Publish` and
  `FluxResult` examples below.
- Cancellation (via `ct`) propagates into the source reader; a cancelled enumeration stops
  pulling and the in-flight `ReadChunkAsync` is cancelled. There is no channel on this path to
  complete or fault — see §"Channel capacity (async pipeline)".

## Streamix bridge (`NivaraFlux`)

The `Nivara.Streamix` namespace (in `Nivara.Extensions`) bridges `QueryFrame` async streaming
to [Streamix](https://www.nuget.org/packages/Streamix)'s `IFlux<T>` ecosystem. Once wrapped in
a `Flux`, Nivara chunks gain Streamix operators: retries, backpressure, structured concurrency,
time-based windowing, observability, and ASP.NET Core streaming.

**Composition rule:** Streamix orchestrates item flow; Nivara computes inside each chunk.

### Bridge API

| Method | Signature | Description |
|--------|-----------|-------------|
| `QueryFrame.ToFlux(...)` | `→ IFlux<NivaraFrame>` | Wraps `AsStream` in `Flux.From`; optional `PipeThroughChannel` for backpressure |
| `NivaraFrame.ToFlux(...)` | `→ IFlux<NivaraFrame>` | One-shot single-chunk stream (useful for mixing with live data) |
| `QueryFrame.ToFluxRows(...)` | `→ IFlux<NivaraRow>` | Row-level bridge for live/event-oriented sources |
| `NivaraFrame.ToFluxRows(...)` | `→ IFlux<NivaraRow>` | Row-level bridge from an in-memory frame |
| `QueryFrame.ToFluxWithTimestamp(...)` | `→ IFlux<Timestamped<NivaraRow>>` | Event-time bridge for `WindowByTime` operators (lambda or column-name overload) |
| `NivaraFrame.ToFluxWithTimestamp(...)` | `→ IFlux<Timestamped<NivaraRow>>` | Event-time bridge from an in-memory frame (lambda or column-name overload) |
| `IFlux<NivaraFrame>.ToNivaraFrameAsync(...)` | `→ Task<NivaraFrame>` | Reverse terminal (frame-level) via `ConcatenateVertical` |
| `IFlux<NivaraRow>.ToNivaraFrameAsync(...)` | `→ Task<NivaraFrame>` | Reverse terminal (row-level) via schema inference |
| `IFlux<Timestamped<NivaraRow>>.ToNivaraFrameAsync(...)` | `→ Task<NivaraFrame>` | Reverse terminal for timestamped streams (collects window items into a frame) |
| `IFlux<NivaraRow>.BufferByCount(...)` | `→ IFlux<IList<NivaraRow>>` | Batch rows into fixed-size lists |
| `IFlux<NivaraRow>.BufferFrames(...)` | `→ IFlux<NivaraFrame>` | Batch rows into `NivaraFrame` instances |

All methods are in `src/Nivara.Extensions/Streamix/NivaraFlux.cs`.

### When to use the bridge vs raw `AsStream`

Use `AsStream` (raw `IAsyncEnumerable`) when:
- you control the consumption loop (`await foreach`) and don't need Streamix operators
- you want minimal dependencies (no Streamix reference)

Use `ToFlux` (Streamix bridge) when you need:
- **Backpressure** — `PipeThroughChannel(capacity, mode)` with `Wait`, `DropNewest`, `DropOldest`, `LatestOnly`, or `Fail`
- **Retries** — `.Retry(3, (attempt, ex) => delay)` for flaky sources
- **Structured concurrency** — `Flux.ScopedAsync` with fail-fast supervision
- **Time-based windowing** — `.WindowByTime(duration, slide, outOfOrderness)` for event-time processing
- **Hot-stream fan-out** — `.Publish()` / `.Replay()` / `.RefCount()` for multi-consumer scenarios
- **Observability** — `.Checkpoint()`, `.Named()`, `.Trace()`, `.Log()`
- **ASP.NET Core SSE** — `Streamix.AspNetCore` for streaming results to browsers

### Examples

**Streaming chunks with retries:**

<!-- gate
preamble: streaming-flux-basic
locals: ISink sink = new RecordingSink();
-->
```csharp
await using var cpuSpikes = NivaraParquetReader.ScanAsQueryFrame("telemetry.parquet")
    .Where(ColumnExpressions.Col("cpu") > 80);

await cpuSpikes.ToFlux(chunkSize: 50_000)
    .Named("cpu-spike-scan")
    .Retry(3, (attempt, ex) => TimeSpan.FromMilliseconds(100 * attempt))
    .Checkpoint("chunk")
    .ForEachAsync(chunk => sink.WriteAsync(chunk));
```

**Event-time windowing with `ToFluxWithTimestamp`:**

<!-- gate
preamble: streaming-flux-window
locals: IPager pager = new RecordingPager();
-->
```csharp
// String-based overload (column must be DateTimeOffset)
await using var telemetry = Csv.ScanAsQueryFrame("telemetry.csv");

await telemetry.ToFluxWithTimestamp("observed_at", chunkSize: 1000)
    .WindowByTime(TimeSpan.FromMinutes(5), TimeSpan.FromMinutes(1))
    .FlatMap(async window =>
    {
        var frame = await window.ToNivaraFrameAsync();
        using var result = frame.AsQueryFrame()
            .RollingMean("cpu", "cpu_avg", windowSize: 10, minPeriods: 1)
            .Collect();
        var lastAvg = result.GetColumn<double>("cpu_avg").Last();
        return (Frame: result, LastRollingAvg: lastAvg);
    })
    .Where(result => result.LastRollingAvg > 90)
    .ForEachAsync(result => pager.Ping(result.Frame));
```

**Mini-batch framing for online learning:**

<!-- gate
locals: QueryFrame query = Csv.ScanAsQueryFrame("training.csv"); int featureCount = 8;
-->
```csharp
var model = new Linear<float>(featureCount, 1);
var optimizer = new Adam<float>((float)1e-3);
optimizer.AddParameterGroup(model.GetParameters().Values);
var lossFn = new MSELoss<float>(Reduction.Mean);

await query
    .ToFluxRows(chunkSize: 10_000)
    .BufferFrames(batchSize: 128)
    .Map(batch =>
    {
        var features = batch.GetColumn<float>("feature").ToArray();
        var targets = batch.GetColumn<float>("target").ToArray();

        using (GradientUtils.Grad())
        {
            var input = ReverseGradTensor<float>.FromMatrix(features, features.Length, 1);
            var pred = model.Forward(input);
            var target = ReverseGradTensor<float>.FromMatrix(targets, targets.Length, 1);
            var loss = lossFn.Forward(pred, target);
            loss.Backward();
            optimizer.Step();
            optimizer.ZeroGrad();
            return loss[0];
        }
    })
    .ForEachAsync(lossValue => Console.WriteLine($"Loss: {lossValue:F4}"));
```

**Row-level reverse terminal (collect a row stream back to a frame):**

```csharp
await using var events = Csv.ScanAsQueryFrame("events.csv");
var fluxRows = events.ToFluxRows(chunkSize: 5000);

using var result = await fluxRows.ToNivaraFrameAsync();
// result is the full NivaraFrame, same as CollectAsync()
```

**Reverse terminal (collect a frame stream back to a frame):**

<!-- gate
locals: QueryFrame queryFrame = Csv.ScanAsQueryFrame("events.csv");
-->
```csharp
var flux = queryFrame.ToFlux(chunkSize: 10_000);
using var result = await flux.ToNivaraFrameAsync();
// result is the concatenated NivaraFrame, same as CollectAsync()
```

### Backpressure modes

| Mode | Behavior |
|------|----------|
| `Wait` (default) | Producer blocks when channel is full |
| `DropNewest` | Newest item is discarded when channel is full |
| `DropOldest` | Oldest buffered item is discarded when channel is full |
| `LatestOnly` | Channel keeps only the most recent item |
| `Fail` | Throws `BackpressureException` when channel is full |

### Hot-stream fan-out with `Publish` / `Replay`

Streamix's `Publish()` and `Replay()` let a single Nivara query fan out to multiple
consumers without re-executing the source:

<!-- gate
preamble: streaming-flux-publish
locals: Dashboard dashboard = new(); Archival archival = new();
-->
```csharp
// Publish defers every read until Connect(), and the shared subscription outlives
// this setup - so the frame cannot be disposed here. It is owned by whoever tears
// the subscription down.
var metrics = NivaraParquetReader.ScanAsQueryFrame("metrics.parquet")
    .Where(ColumnExpressions.Col("status") == "active");

var shared = metrics.ToFlux(chunkSize: 50_000).Publish();

// Both consumers read the one shared upstream enumeration.
var dashTask = shared.ForEachAsync(chunk => dashboard.Update(chunk));    // consumer 1
var archiveTask = shared.ForEachAsync(chunk => archival.Write(chunk));   // consumer 2

// Connect() returns the handle that owns the shared subscription.
var connection = shared.Connect();

// On shutdown:
connection.Dispose();
await Task.WhenAll(dashTask, archiveTask);
metrics.Dispose();
```

`Replay(bufferSize)` additionally replays the last N items to late subscribers:

<!-- gate
preamble: streaming-flux-publish
locals: QueryFrame query = Csv.ScanAsQueryFrame("events.csv"); LiveUi liveUI = new();
-->
```csharp
var replayed = query.ToFlux(chunkSize: 10_000).Replay(bufferSize: 3);

// gets the last 3 items immediately, then live
var uiTask = replayed.ForEachAsync(chunk => liveUI.Push(chunk));

var replayConnection = replayed.Connect();
```

### ASP.NET Core SSE streaming

`Streamix.AspNetCore` provides `ToSseAsync` (extension on `IFlux<T>`) and
`FluxResult<T>` (`IActionResult`) for streaming Nivara query results as Server-Sent Events.
Since `ToFlux` returns `IFlux<T>`, it plugs in directly.

Requires the `Streamix.AspNetCore` NuGet package in your web project.

**Controller pattern (`FluxResult<T>`):**

<!-- gate
exclude: streamix-aspnetcore
reason: requires the Streamix.AspNetCore package and ASP.NET Core, neither of which the doc gate's compilation references include
-->
```csharp
using Nivara.Streamix;
using Streamix.AspNetCore;

[ApiController]
[Route("api/[controller]")]
public class TelemetryController : ControllerBase
{
    [HttpGet("stream")]
    public IActionResult StreamTelemetry()
    {
        var telemetry = Csv.ScanAsQueryFrame("telemetry.csv")
            .Where(ColumnExpressions.Col("host") == "prod-01");

        // ToFlux defers every read until the response body is enumerated, so the frame must
        // outlive this method. Tie it to the request, not to a using — a using here would
        // dispose the source before FluxResult ever enumerates it.
        HttpContext.Response.RegisterForDispose(telemetry);

        return new FluxResult<NivaraFrame>(telemetry.ToFlux(chunkSize: 1000));
    }
}
```

**Minimal API pattern (`ToSseAsync`):**

<!-- gate
exclude: streamix-aspnetcore
reason: requires the Streamix.AspNetCore package and ASP.NET Core, neither of which the doc gate's compilation references include
-->
```csharp
using Nivara.Streamix;
using Streamix.AspNetCore;

app.MapGet("/api/telemetry/stream", async (HttpResponse response) =>
{
    // ToSseAsync is awaited to completion, so the frame can be scoped to this handler.
    await using var telemetry = Csv.ScanAsQueryFrame("telemetry.csv")
        .Where(ColumnExpressions.Col("host") == "prod-01");

    await telemetry.ToFlux(chunkSize: 1000)
        .ToSseAsync(response);
});
```

> **Note:** Phase 3b of the Incident Lab (`samples/NivaraIncident/PHASE3B.md`) will use
> `Streamix.AspNetCore` for the SSE replay endpoint streaming live chunk results to the browser.

### Pipeline observability

Streamix's diagnostic operators compose directly with Nivara `IFlux<T>` streams.
Use them for visibility into chunk flow, latency, and pipeline health:

<!-- gate
preamble: streaming-flux-basic
locals: ISink sink = new RecordingSink();
-->
```csharp
await using var telemetry = NivaraParquetReader.ScanAsQueryFrame("telemetry.parquet");

await telemetry.ToFlux(chunkSize: 50_000)
    .Named("telemetry-pipeline")       // appears in logs and diagnostics
    .Checkpoint("after-scan")          // logs item count + elapsed time
    .Trace("chunk-flow")               // logs OnNext/OnError/OnComplete lifecycle
    .Log()                             // logs each item's summary
    .Filter(chunk => chunk.RowCount > 0)
    .ForEachAsync(chunk => sink.WriteAsync(chunk));
```

`Checkpoint` and `Trace` use `Microsoft.Extensions.Logging.ILogger` when available,
falling back to `Console.WriteLine`. All operators are zero-cost when not subscribed
(no allocations until the pipeline is consumed).

### Memory recommendations vs. the memory budget

`NivaraFrame.GetMemoryRecommendations(string operationType, long? memoryBudgetBytes)` is **advisory
heuristics**: it compares an estimated frame size against an available-memory figure (defaulting to
`GC.GetGCMemoryInfo().TotalAvailableMemoryBytes`) and against megabyte-scale absolute thresholds
(5 MB / 20 MB / 100 MB), and returns a warning level plus textual advice. It is intentionally
conservative and does not enforce anything.

The enforceable governor is `MemoryBudget` / `NivaraExecutionContext.MemoryBudget` (see sections above):
it gates chunk allocation on the materializing path and derives chunk sizes on the streaming path.
To keep advice aligned with the governor, pass the budget through:
`frame.GetMemoryRecommendations(operationType, memoryBudgetBytes: context.MemoryBudget)`.

### Known limitations

- **In-memory frames yield a single chunk.** `MemoryQuerySource.CanReadInChunks` is `false`,
  so `ToFlux()` on an in-memory frame produces a one-item stream. Use CSV/Parquet sources
  for actual multi-chunk streaming.

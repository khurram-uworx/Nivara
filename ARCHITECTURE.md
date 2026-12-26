# Nivara Architecture & Design Decisions

This document describes the **internal architecture and design decisions** of Nivara. It is intended for contributors, advanced users, and AI agents working on the codebase.

> **Scope**
> - Explains *how* Nivara is implemented and *why* it was designed this way
> - Describes major subsystems, their responsibilities, and the decisions behind them
> - References [**GUIDELINES**](GUIDELINES.md) for rationale, trade-offs, and learned constraints
>
> **Out of scope**
> - How to build or contribute (see CONTRIBUTING.md)
> - User-facing tutorials (see README.md)

---

## Design Principles

Nivara is guided by a small set of non-negotiable principles:

1. **Type safety over convenience**
2. **Explicitness over implicit behavior**
3. **Immutability by default**
4. **Performance where it is provable and measurable**
5. **Early failure over late surprises**

Many implementation choices make more sense when viewed through this lens. These principles emerged from real constraints: incomplete information, time and complexity limits, and trade-offs between correctness, performance, and extensibility.

---

## High-Level Architecture

At a high level, Nivara consists of:

- **Columnar storage abstractions** (`Nivara.Storage.ColumnStorage<T>` — a single unified storage class for all element types; `ChunkedColumn<T>` composes multi-chunk columns)
- **Schema-aware frames** (`NivaraFrame`, `Nivara.Query.QueryFrame`)
- **A lazy query layer** with optimization engine (`Nivara.Query`, `Nivara.Optimization`)
- **Fused expression engine** (SIMD-accelerated `FusedExpressionEvaluator` with `TensorPrimitives` backend, flat IR fallback, chunked streaming execution)
- **Execution strategies** (`Nivara.Execution` - lazy, eager, streaming, parallel; budget-aware streaming)
- **Operation implementations** (`Nivara.Operations` - joins, aggregations, filtering, sorting, window functions)
- **Frame-scoped metrics** (`Nivara.Metrics` - confusion/per-class/regression summaries over column pairs)
- **Diagnostics and planning infrastructure** (`Nivara.Diagnostics`)
- **Interop boundaries** (`Nivara.Tensors`, Arrow/Parquet/CSV/JSON extensions, AI/model loading)

```
Data Source (CSV/Parquet/Arrow)
        ↓
Nivara.Query.QueryFrame (lazy construction)
        ↓
Logical Plan (operations + schema)
        ↓
Query Optimization (Nivara.Optimization - rule-based)
        ↓
Physical Plan (Nivara.Execution strategy + kernels)
        ↓
Execution Engine (scalar/vectorized kernels)
        ↓
Materialized NivaraFrame  (Collect / CollectAsync / AsStream chunks)
```

---

## Column Storage Model

### NivaraColumn<T>

`NivaraColumn<T>` is the fundamental data container implemented using a pluggable storage architecture.

Key characteristics:

- **Strongly typed** (`T` is never erased at the API level)
- **Immutable** (operations return new columns)
- **Unified storage backend** (single `ColumnStorage<T>`; kernel dispatch via `KernelSelector`)
- **Explicit null handling** via optional boolean masks

Each column delegates to an `IColumnStorage<T>` implementation. The primary implementation is `ColumnStorage<T>` (a sole-owner `T[]` plus an optional `bool[]` null mask); kernel dispatch (scalar vs vectorized) is decided by `KernelSelector`, never by the storage class.

### Storage Backend Selection

All columns use a single storage class — `ColumnStorage<T>`. There is no Memory-vs-Tensor split at the storage layer; whether a column dispatches to vectorized `TensorPrimitives` kernels is decided at runtime by `KernelSelector.DetermineKernelType()` (which considers `ColumnStorageFactory.IsVectorizable<T>()`, `Vector.IsHardwareAccelerated`, and a length threshold).

- **Unified `T[]` backing** with an optional `bool[]` null mask, shared by all types
- **Kernel dispatch** (scalar vs vectorized) is a runtime decision, not a storage-type decision
- `ColumnStorageFactory.IsVectorizable<T>()` reports whether `T` supports SIMD (`int`, `float`, `double`, `long`, `short`, `byte`, `bool`, etc.)

This selection is **transparent** to users and happens at column creation time. It is an internal storage and execution choice, not a promise that Nivara owns tensor math APIs.

### Storage Layout and Span Access

```
NivaraColumn<T> → IColumnStorage<T> → ColumnStorage<T> (sole-owner T[] + optional bool[] null mask)
  TryGetSpan   → zero-copy VIEW over T[] when no nulls; returns false when nulls present
  Slice        → zero-copy shared-buffer view (mutations to the source array are visible)
  AsTensorView → lazy zero-copy Tensor<T> view for unmanaged element types (check HasNulls first)
```

Span-access semantics are uniform across all types because there is a single storage class:

- **`TryGetSpan`** returns a true zero-copy read-only view over the backing `T[]` when the
  column has no nulls; it returns `false` (no span) when a null mask is present so callers
  take the explicit-fill path.
- **`Slice`** returns a zero-copy shared-buffer view — it shares the source array and null
  mask, so mutations to the source are visible through the slice.
- **`AsTensorView()`** exposes a lazy zero-copy `Tensor<T>` view over the same array for
  unmanaged element types (cached after first access); callers must check `HasNulls` first
  since null positions hold `default(T)`.

### Chunked Storage (`ChunkedColumn<T>`)

`ChunkedColumn<T>` (`src/Nivara/Storage/ChunkedColumn.cs`) is an `IColumnStorage<T>` composed of an ordered list of **at least two** `ColumnStorage<T>` chunks. It exists to preserve chunk structure through slice/concat and opt-in Arrow import/export paths without forcing eager flattening.

- **Invariant:** a single chunk never produces a `ChunkedColumn<T>`; factories collapse it to flat `ColumnStorage<T>`, keeping the flat hot path untouched.
- **Structure preservation:** chunk boundaries are carried through `Slice` and concatenation (with coalescing policy per ADR-010 / `ConcatCoalesceMaxChunkRows` where applicable).
- **Lazy materialization:** compute materializes one contiguous copy on first request and caches it; `IsMaterialized` exposes whether that copy exists.
- **Ownership:** chunks are views over buffers owned elsewhere; `ChunkedColumn<T>` does not dispose chunk buffers.
- **Nulls:** `HasNulls` is tracked across chunks; per-index null checks resolve by chunk without materializing a contiguous mask.

### Null Representation Decision

**Decision**: Use **explicit validity masks** to represent nulls instead of sentinel values, and
represent that mask as a **byte-wise `ReadOnlySpan<bool>`** — one byte per element — rather than as
a bit-packed bitmap. This is a deliberate design decision (ADR-007), not an accident of
implementation.

**Context**: The system operates on strongly typed, columnar data and must support both numeric and
non-numeric types consistently.

**Alternatives Considered**:
- Sentinel values (e.g. `NaN`)
- Type-specific nullable encodings
- A bit-packed validity bitmap (1 bit per element, the Apache Arrow representation) as the primary
  in-core form

**Why This Was Chosen**:
- Sentinel values do not generalize beyond floating-point types
- They leak into user-visible results and complicate semantics
- A separate validity mask keeps data and nullness orthogonal
- Byte-wise keeps the mask in the shape every null-aware kernel already consumes. `nullMask` is
  exposed as `ReadOnlySpan<bool>` through `IColumnStorage<T>` and `ColumnStorage<T>`, and the fused
  expression engine ORs an output mask from leaf masks in the same pass it computes values. A
  bit-packed primary form would charge unpack-on-entry and pack-on-exit to **every** kernel in order
  to save mask memory that is small relative to the payload it annotates

**Canonical representation**:

- Storage holds a sole-owner `bool[]` null mask alongside the data buffer, sliced together with it so
  the mask stays aligned one-to-one with the values in every view.
- **`true` means null.** The polarity is part of the contract and is never inverted inside the engine.
- **An absent mask means no nulls.** `HasNulls` is true only when a mask exists; an all-false mask is
  never materialised, and an explicit empty mask is normalised to absent. A column with no nulls
  therefore pays nothing for validity.

**Arrow boundary**:

Apache Arrow requires a **bit-packed** validity buffer — 1 bit per element, least-significant-bit
numbering, with a set bit meaning *valid* and a zero bit meaning *null* — so the representation must
change at the interop boundary. That is a boundary concern, never a storage concern, and it does two
things rather than one:

- **Packing and unpacking**, because Arrow is bit-dense and Nivara is byte-wise.
- **Polarity inversion**, because Nivara's mask is true-at-null while Arrow's bit is true-at-valid.

Both sides also have an "absent" convention, with the same meaning but different mechanics: Nivara
omits the mask entirely, and Arrow permits eliding the validity buffer when the null count is zero.
The conversion belongs solely to the Arrow interop layer.

**How that conversion works today — and its limit.** It is element-wise in both directions: export
walks each value through the Apache.Arrow builders (which maintain the bitmap internally), apart from
the fixed-size-binary path, which writes the bitmap directly; import reads each slot and materialises
boxed values. A buffer-level mask-to-bitmap conversion — the one that would make the boundary cheap
and non-allocating — **exists as an internal, unit-tested helper** (`Nivara.IO.ArrowValidityMask`),
but it is not wired into the interop path, so the conversion described above is still element-wise.

**Consequences**:
- 1 byte per element against Arrow's 1 bit: **8× the validity memory, only when nulls are present**,
  additive to the data payload. This is the deliberate cost of the fast path, not an oversight
- Much clearer and more predictable null propagation
- No pack/unpack cost at any kernel boundary, including the fused single-pass mask OR
- Interop pays an element-wise packing cost today, because the buffer-level helper is not wired in yet

**Revisit when**: validity becomes a dominant memory consumer (very wide, densely-null, narrow-element
frames), or when the Arrow roadmap needs a buffer-level validity handoff for real zero-copy. At that
point the packing cost is paid once at the boundary, which is the trade this decision already assumes.

## Tensor Interop Boundary

Nivara's public tensor boundary is conversion and metadata preservation:

- `ToTensor()` exports null-free columns, series, and homogeneous frames to `Tensor<T>`
- `ToNullableTensor()` exports data plus an explicit `Tensor<bool>` null mask
- `FromTensor()` / `FromMatrix()` ingest 2D tensors as schema-aware frames
- `FromRows()` ingests labeled row vectors as a label column plus feature columns

Nivara does not implement a competing tensor math layer. Callers should use `System.Numerics.Tensors.TensorPrimitives`, `Tensor<T>`, `ReadOnlySpan<T>`, and Microsoft AI abstractions for numerical kernels, embeddings, and model-facing APIs. Nivara owns the tabular concerns around those APIs: typed columns, schemas, labels, query planning, and explicit null masks.

### Vectorization Strategy Decision

**Decision**: Apply vectorization selectively and only where semantics are trivial.

**Context**: SIMD execution can provide performance gains but complicates control flow and debugging.

**Alternatives Considered**:
- Aggressive vectorization throughout
- Pure scalar execution

**Why This Was Chosen**:
- Premature vectorization obscured correctness issues
- Many operations are not safely vectorizable

**Consequences**:
- Mixed execution paths
- Easier correctness validation

---

## Frames and Schemas

### NivaraFrame

A `NivaraFrame` is a collection of named columns governed by a schema.

Ownership and disposal:

- A frame owns only the columns it created. Columns borrowed from another frame
  (via `SelectColumns`, `WithoutColumn`, `RenameColumn`, `Skip(0)`, identity
  `ReorderByIndices`, and carried columns in `Normalize`) are shared and are NOT
  disposed when the borrowing frame is disposed.
- `NivaraFrame.Create` and the public constructor own every column they receive.
- Disposing an owning frame disposes its owned columns; any borrower of those
  columns becomes invalid.
- Disposing a borrowing frame leaves its source fully usable.
- Lazy query sources own one file handle released through `QuerySourceHandle`; see
  `## File I/O Architecture` → `### Lazy source ownership and release` (#1189).

Schema responsibilities:

- Column name resolution
- Type consistency enforcement
- Validation of transformations

### Schema Enforcement Decision

**Decision**: Make schemas **explicit, immutable, and mandatory** for all frame operations.

**Context**: Dynamic column manipulation is error-prone and often fails late.

**Alternatives Considered**:
- Implicit schema inference
- Mutable schemas

**Why This Was Chosen**:
- Early schema validation catches many classes of errors
- Immutability simplifies reasoning about transformations

**Consequences**:
- More upfront validation work
- Fewer runtime surprises

Schemas are:

- Immutable
- Validated eagerly
- Required for all frame operations

This allows many errors to surface during query construction rather than execution.

---

## Expression System

Nivara queries are built using a strongly typed expression tree system.

Expression responsibilities:

- Represent column references
- Encode arithmetic and comparison operations
- Preserve type information

Expressions are **pure** and side-effect free.

### Fused Expression Engine

The `FusedExpressionEvaluator` (`src/Nivara/Expressions/FusedExpressionEvaluator.cs`) lowers a validated `ColumnExpression` AST into a single-pass kernel over the whole column with no intermediate columns and no per-element `object?` boxing:

- **SIMD backend** (primary path): Compiles the expression tree with `System.Linq.Expressions` into a cached delegate over typed leaf arrays. The JIT-emitted straight-line loop body auto-vectorizes for numeric leaves. No intermediate columns, no boxing.
- **Flat IR span interpreter** (fallback): A generic node-tree kernel (`FusedKernel`) handles expressions that cannot be compiled to delegates (e.g., null-bearing columns where masks must be OR'd from leaf masks in a separate pass).
- **Chunked streaming**: Expressions are evaluated per-chunk in streaming mode, keeping memory bounded.
- **Ternary `?:`** is supported alongside arithmetic and comparisons — compiled to conditional branches in the delegate path.
- Expressions that cannot be fused at all throw (no boxed fallback). Comparisons produce masked-false at nulls (SQL-like semantics).

---

## Lazy Query Engine

### QueryFrame

`Nivara.Query.QueryFrame` represents a lazily constructed computation graph.

**Characteristics:**
- **Lazy construction** - no data processing until materialization (`Collect()`, `CollectAsync()`, or stream enumeration)
- **Operation chaining** - builds logical plans through method calls
- **Schema validation** - validates operations before execution
- **Optimization opportunities** - plans can be analyzed and optimized
- **Async + streaming materialization** - `CollectAsync(ct)` executes asynchronously; `AsStream(...)` yields chunked `NivaraFrame`s

> **API boundary (ADR-011):** query-planning types (`IQueryOperation` / `IQueryOperation<T>`, `IQuerySource`, `QueryPlan`, `ToQueryPlan`) are internal. The supported query contract is expressed through `NivaraFrame`/`QueryFrame` and public diagnostics APIs.

### Execution Strategies

Nivara supports multiple execution strategies via the `Nivara.Execution.ExecutionStrategy` enum. All strategies share a common `ExecutionStrategyBase` class that eliminates boilerplate (null checks, cancellation, error wrapping). All four strategies are fully implemented — Parallel and Streaming are no longer placeholders.

#### 1. Lazy (Default)
- Builds complete query plan before execution
- Applies optimizations transparently
- Best memory efficiency through deferred evaluation
- Optimal for complex multi-operation queries

#### 2. Eager
- Executes operations immediately without planning
- Simpler debugging with predictable execution order
- Good for simple, single-operation queries
- No optimization overhead

#### 3. Streaming
- Processes data in configurable chunks using memory budget
- Controlled memory usage for large datasets
- Automatic chunk size calculation (or explicit `NivaraExecutionContext.ChunkSize`)
- Suitable for datasets larger than available memory
- Falls back to lazy for operations requiring full data (Sort, GroupBy, Join)
- **Public API**: `QueryFrame.AsStream(chunkSize, ct)` yields one `NivaraFrame` per source chunk via `IAsyncEnumerable<T>`; overloads also accept `NivaraExecutionContext` (budget-aware; context is cloned before execution). `NivaraQuery<T>.AsStream`/`CollectAsync` passthrough. Lazy query-frame factories (`Csv.ScanAsQueryFrame`, `Json.ScanAsQueryFrame`, `NivaraParquetReader.ScanAsQueryFrame`) open streaming directly from files.

#### 4. Parallel
- Uses multiple threads for CPU-intensive operations
- Automatic detection of parallelizable operations via `IParallelSortOperation`, `IParallelGroupByOperation`, `IParallelJoinOperation`, `IParallelConcatenationOperation`
- Configurable degree of parallelism
- Best for compute-heavy workloads on multi-core systems

#### Execution Context Configuration

```csharp
var context = new NivaraExecutionContext
{
    Strategy = ExecutionStrategy.Parallel,
    MaxDegreeOfParallelism = Environment.ProcessorCount,
    MemoryBudget = 1024 * 1024 * 1024, // 1GB
    BudgetEnforcement = BudgetEnforcement.Advisory,
    ChunkSize = null, // derive from MemoryBudget for streaming
    CancellationToken = cancellationToken,
    Progress = progressReporter,
    ExecutionDiagnostics = new ExecutionDiagnostics()
};

// After execution, inspect diagnostics (internal execution engine API)
var engine = new ExecutionEngine();
var result = engine.Execute(plan, context);
Console.WriteLine(engine.LastDiagnostics?.GenerateReport());
```

### Planning Stages

1. **Logical Plan Construction**
   - Operation validation and type checking
   - Schema transformation and compatibility verification
   - Dependency analysis for optimization safety

2. **Query Optimization** (Lazy strategy only)
   - Rule-based optimization engine
   - Conservative transformations that preserve correctness
   - Predicate pushdown, projection pruning, operation fusion

3. **Physical Plan Generation**
   - Execution strategy selection
   - Kernel selection (scalar vs vectorized)
   - Resource allocation and memory planning

4. **Execution**
   - Triggered by `Collect()`, `CollectAsync()`, or `AsStream(...)` enumeration
   - Error handling with structured context
   - Progress reporting and cancellation support

Execution begins only when a materialization method is invoked (`Collect()`, `CollectAsync()`, or `AsStream(...)`). Lazy/streaming sources may also expose chunked reads (`IQuerySource.CanReadInChunks` / `ReadChunk*` / `ToAsyncEnumerable`) so the streaming strategy can process data incrementally.

### Public Streaming API

`QueryFrame.AsStream(...)` yields one `NivaraFrame` per source chunk via `IAsyncEnumerable<T>`. Overloads:
- `AsStream(int chunkSize = 10000, CancellationToken ct = default)`
- `AsStream(NivaraExecutionContext context, CancellationToken ct = default)`
- `AsStream(NivaraExecutionContext context, int chunkSize, CancellationToken ct = default)`

The context overloads make the streaming memory budget reachable (ADR-006): the caller's context is cloned before execution, and `NivaraExecutionContext.ChunkSize` / `MemoryBudget` / `BudgetEnforcement` control chunk sizing and budget handling.

Fully-streamable plans (Filter, Select, Slice, SelectRows) process each chunk independently; non-streamable boundaries (Sort, GroupBy, Join, Rolling, Cumulative, Shift, Rank) or window expressions fall back to a single merged frame identical to `CollectAsync()`.

Lazy query-frame factories open streaming directly from files — each takes a path and an
options object, and no chunk size:
- `Csv.ScanAsQueryFrame(string filePath, CsvOptions? options = null)` — `src/Nivara.Extensions/IO/CsvExtensions.cs`
- `Json.ScanAsQueryFrame(string filePath, JsonOptions? options = null)` — `src/Nivara/IO/JsonExtensions.cs`
- `NivaraParquetReader.ScanAsQueryFrame(string filePath, ParquetReadOptions? options = null)` — `src/Nivara.Extensions/IO/NivaraParquetReader.cs`

There is no `Parquet` factory class and no `chunkSize` parameter on any of the three; the
chunk size is supplied when streaming, by `AsStream(chunkSize:)`. It is honored by
row-oriented sources and advisory (row-group aligned) for Parquet; when unset it is derived
from the memory budget (`clamp(budget/10 ÷ 100 bytes/row, 1000, 100000)`). Full contract in
`docs/STREAMING.md`.

## Query Optimization Engine

### OptimizationEngine Architecture

Rule-based optimization is implemented in `Nivara.Optimization` and surfaced through `Nivara.Query.QueryOptimizer` (`src/Nivara/Query/QueryOptimizer.cs`). The internal `OptimizationEngine` (defined in `src/Nivara/Optimization/OptimizationRule.cs`) applies ordered rules to a `QueryPlan`:

**Core Components:**
- **`OptimizationRule`** base class for implementing optimization strategies (`src/Nivara/Optimization/OptimizationRule.cs`)
- **Rule prioritization** system for applying optimizations in correct order
- **Statistics tracking** for performance analysis and debugging (`OptimizationResult` / per-rule statistics)
- **Conservative approach** that preserves correctness over aggressive optimization

### Built-in Optimization Rules

#### 1. PredicatePushdownRule
- **Purpose**: Moves filter operations closer to data sources
- **Benefit**: Reduces data movement and processing overhead
- **Safety**: Only applied when predicate dependencies are verified
- **Location**: `src/Nivara/Optimization/PredicatePushdownRule.cs`

#### 2. ProjectionPushdownRule  
- **Purpose**: Eliminates unused columns early in the pipeline
- **Benefit**: Reduces memory usage and I/O overhead
- **Safety**: Analyzes column usage across entire query plan
- **Location**: `src/Nivara/Optimization/ProjectionPushdownRule.cs`

#### 3. ColumnEliminationRule
- **Purpose**: Removes columns not needed by subsequent operations
- **Benefit**: Minimizes memory footprint and processing time
- **Safety**: Performs dependency analysis to ensure required columns are preserved
- **Location**: `src/Nivara/Optimization/ColumnEliminationRule.cs`

#### 4. OperationFusionRule
- **Purpose**: Combines compatible operations (multiple filters, projections)
- **Benefit**: Reduces operation overhead and improves cache locality
- **Safety**: Only fuses operations with identical semantics
- **Location**: `src/Nivara/Optimization/OperationFusionRule.cs`

### Optimization Process

```csharp
var optimizer = new Nivara.Query.QueryOptimizer();
var optimizedPlan = optimizer.Optimize(originalPlan);

// For detailed optimization statistics, use OptimizeWithStatistics(...)
var result = optimizer.OptimizeWithStatistics(originalPlan);
var optimizedPlanWithStats = result.OptimizedPlan;
```

### Safety Guarantees

- **Correctness Preserved**: Optimizations never change query semantics or results
- **Conservative Approach**: When optimization safety cannot be proven, the rule is skipped
- **Graceful Degradation**: Failed optimizations don't break queries - original plan is used
- **Schema Validation**: All optimizations respect type safety and schema constraints
- **Dependency Analysis**: Rules analyze operation dependencies before applying transformations

---

## DataFrame Operations Architecture

### Operation Implementation Pattern

DataFrame operations implement internal query interfaces in `Nivara.Query` (ADR-011 keeps planning types internal). The non-generic execution interface is `IQueryOperation` (operation type id + schema transform + execute, with a default async fallback); typed operations also implement `IQueryOperation<T>`. Operation types are referenced via `OperationType` constants (`OperationType.Filter`, `OperationType.Select`, etc.) instead of magic strings:

```csharp
internal interface IQueryOperation
{
    string OperationType { get; }
    Schema TransformSchema(Schema inputSchema);
    IReadOnlyDictionary<string, IColumn> Execute(IReadOnlyDictionary<string, IColumn> input);
    ValueTask<IReadOnlyDictionary<string, IColumn>> ExecuteAsync(
        IReadOnlyDictionary<string, IColumn> input,
        CancellationToken ct = default); // default sync fallback
}
```

### Core Operations

#### Filtering Operations
- **FilterOperation**: Applies predicates to filter rows (`Nivara.Operations.FilterOperation`)
- **SliceOperation**: Extracts row ranges (Take, Skip, Slice) (`Nivara.Operations.SliceOperation`)
- **SelectOperation**: Applies complex selection criteria (`Nivara.Operations.SelectOperation`)

#### Transformation Operations  
- **ProjectionOperation**: Selects and renames columns (`Nivara.Operations.ProjectionOperation`)
- **SortOperation**: Multi-column sorting with null ordering control (`Nivara.Operations.SortOperation`)
- **GroupByOperation**: Groups data by key columns with aggregation support (`Nivara.Operations.GroupByOperation`)

#### Combination Operations
- **JoinOperation**: Inner, left, right, and full outer joins with configurable conflict resolution (`Nivara.Operations.JoinOperation`)
- **ConcatenationOperation**: Vertical and horizontal DataFrame combination (`Nivara.Operations.ConcatenationOperation`)

#### Aggregation Operations
- **AggregationFunction**: Base class for Sum, Count, Mean, Min, Max, Quantile, Median, StdDev, Variance (`Nivara.Operations.AggregationFunction`)
- **Vectorized aggregations**: Automatic SIMD acceleration for numeric types
- **Null-aware processing**: Proper null handling in all aggregation functions

#### Window Functions
- **`Over()` / `WindowSpec` builder** (#162): SQL-style partitioned windows on both `NivaraFrame` (eager) and `QueryFrame` (lazy). `Over()` returns an immutable `WindowSpec` with `PartitionBy(params string[])` and `OrderBy` overloads (ascending / NULLS LAST by default).
- **Rolling windows**: `Sum`, `Mean`, `Min`, `Max` with configurable window size
- **Cumulative windows**: `Sum`, `Max`, `Min`, `Product`, `Count`
- **Shift / Lead**: Look ahead or behind within partitions
- **Rank family**: `RowNumber`, `Rank`, `DenseRank`, `PercentRank` — preserving existing null-order-key semantics
- **Execution**: Partition → sort → compute → scatter via the shared `PartitionedWindowEngine` (`src/Nivara/Tensors/PartitionedWindowEngine.cs`); partition and order keys are validated up front.

#### Conditional Expressions
- **Ternary `?:` support** in the LINQ expression DSL: `frame.Where(row => row.GetValue<int>("x") > 0 ? row.GetValue<double>("a") : row.GetValue<double>("b"))`. The fused expression engine compiles ternaries into straight-line JIT code alongside arithmetic and comparisons.

### Operation Integration

Operations integrate seamlessly with the query system:

1. **Schema Validation**: `TransformSchema()` validates compatibility before execution
2. **Lazy Evaluation**: Operations build query plans in `Nivara.Query.QueryFrame`
3. **Optimization**: Operations participate in query optimization rules
4. **Error Handling**: Structured exceptions with operation context

### Fluent API Integration

Extension methods provide fluent APIs that delegate to core operations:

```csharp
// Extension method delegates to FilterOperation; the predicate receives a typed NivaraRow
var filtered = frame.Where(row => row.GetValue<int>("Age") > 25);

// Extension method delegates to SortOperation  
var sorted = frame.OrderBy("Name").ThenByDescending("Age");

// Extension method delegates to JoinOperation
var joined = left.Join(right, "Id", JoinType.Inner);
```

### Type Erasure in Execution Engine Decision

**Decision**: Introduce a **non-generic execution interface** beneath generic, user-facing APIs.

**Context**: Execution and planning layers must operate on collections of columns with unknown concrete types at runtime.

**Alternatives Considered**:
- Purely generic designs
- Reflection-based dispatch

**Why This Was Chosen**:
- Pure generics cannot be stored or dispatched uniformly
- Reflection proved fragile and difficult to optimize

**Consequences**:
- Slightly more complex abstraction layers
- Clear separation between compile-time and runtime concerns

---

## Frame-Scoped Metrics

`Nivara.Metrics` (`src/Nivara/Metrics/`) provides frame-producing metric operations over predicted/actual column pairs. These are stateless data operations (not pipeline/feature-evaluation state like ML.NET evaluators).

- **APIs:** `NivaraMetrics.ConfusionMatrixFrame`, `NivaraMetrics.PerClassMetricsFrame`, `NivaraMetrics.RegressionSummaryFrame` (plus mergeable accumulators per ADR-009: `ConfusionMatrixAccumulator<TLabel>`, `RegressionAccumulator`).
- **Null semantics:** rows where either column is null are excluded from denominators/counts. Undefined per-class metrics are `null` (not zero). Zero valid pairs throws `ArgumentException`.
- **Diagnostics:** classification counting is recorded as `KernelType.Scalar`; diagnostics are recorded once per finalization (not per chunk).

---

## Diagnostics and Introspection

Nivara includes diagnostic tooling to aid development and optimization:

- Query plan inspection
- Execution path tracing
- Performance diagnostics

### Diagnostics and Introspection Decision

**Decision**: Expose **explicit diagnostics** for query planning and execution.

**Context**: Invisible optimizations make systems hard to trust and tune.

**Alternatives Considered**:
- Minimal diagnostics
- Debug-only internal tracing

**Why This Was Chosen**:
- Users need to understand performance behavior
- Debugging without introspection proved costly

**Consequences**:
- Additional implementation complexity
- Much improved debuggability and trust

Diagnostics are intentionally explicit and opt-in. `QueryFrame` also exposes `LastDiagnostics` / `LastExecutionSummary` after `Collect()`, `CollectAsync()`, or full `AsStream(...)` enumeration.

```csharp
var diagnostics = new Nivara.Diagnostics.ExecutionDiagnostics();

var result = Nivara.Diagnostics.DiagnosticHelper.ExecuteWithDiagnostics(
    diagnostics,
    "ComplexQuery",
    () => /* operation */,
    rowCount);

Console.WriteLine(diagnostics.GenerateReport());
```

---

## File I/O Architecture

### Lazy Data Sources

File-based data sources (CSV, JSON, Parquet) integrate with the query engine:

- Schema inference occurs lazily
- Data is read in chunks (chunk-capable sources implement `IQuerySource` chunked/async reads)
- Filters and projections are pushed down where possible

This enables scalable processing of large files without eager loading. CSV/JSON provide row-oriented chunking; Parquet chunking is row-group aligned.

### Lazy source ownership and release (#1189)

A lazy source owns a single file handle. Release is one-shot through `QuerySourceHandle`
(`src/Nivara/Query/QuerySourceHandle.cs`): disposing any frame in a chain releases the
source for the whole chain, and survivors throw `ObjectDisposedException`.

- **Parquet** holds its reused reader (and so the file stream) until `Dispose()`; its
  stream is opened synchronously, so a dropped scan releases the handle at finalization.
- **CSV / JSON** open their chunk reader lazily. CSV uses a synchronous stream in the
  synchronous read path; JSON always uses `useAsync: true` streams and performs async
  reads, which bind a `ThreadPoolBoundHandle` that finalization alone does *not* unbind —
  an explicit `Dispose()` is required to close the handle.
- **Decision (recorded here, per issue #1189):** `JsonLazySource` and `CsvLazySource`
  carry a finalizer that disposes their reader, so a dropped scan releases within one
  collection cycle. Parquet needs no finalizer (its stream is synchronous and finalizes
  correctly). We do not add a finalizer to Parquet, and we do not keep a
  process-global safety net (removed in #1168): finalizers are a last resort, and here
  they exist only because async I/O binding makes finalization insufficient. Disposing
  the scan you created remains the whole contract; the finalizer is the safety net for
  the forgotten case.

---

## Error Handling Philosophy

Nivara prefers:

- Compile-time errors over runtime errors
- Validation-time errors over execution-time failures
- Explicit exceptions over silent coercion

Many design choices exist solely to surface errors as early as possible.

---

## Testing Strategy Decision

**Decision**: Rely heavily on **property-based testing** for core logic.

**Context**: Traditional unit tests failed to cover edge cases in expression evaluation and optimization.

**Alternatives Considered**:
- Example-based tests only
- Exhaustive hand-written test cases

**Why This Was Chosen**:
- Property-based testing exposed subtle semantic bugs early
- It scales better with system complexity

**Consequences**:
- Steeper learning curve for contributors
- Stronger correctness guarantees


## Automatic Differentiation Engine

Nivara provides a full reverse-mode and forward-mode automatic differentiation (AutoDiff) subsystem as a core component. Moved from Extensions to core in P0–P6, it powers gradient-based optimization and machine learning workloads directly on DataFrame-backed data.

> **For detailed documentation** — operations, modules, optimizers, forward-mode AD, DataFrame integration, and null-handling semantics — see [`docs/AUTODIFF.md`](docs/AUTODIFF.md).

### Summary

```
DataFrame → ReverseGradTensor<T> → Computation Graph (GradNode DAG)
                                        ↓
                                 Backward() pass
                                        ↓
                              Gradients on Parameters
                                        ↓
                           Optimizer.Step() (SGD/Adam/AdamW)
                                        ↓
                                 Updated Parameters
```

**Key components:**
- **`ReverseGradTensor<T>`** / **`ForwardGradTensor<T>`** — autograd tensors for reverse and forward modes
- **`ReverseGradOperations`** / **`ForwardGradOperations`** — static factories of all differentiable operations, fully span-ified (no `NivaraColumn.Data` access; `Span<T>` + `TensorPrimitives` directly)
- **Module system** (`Nn/`) — `Linear`, `Sequential`, `Embedding`, `SparseEmbedding`, `Conv1d`, `Conv2d`, `ConvTranspose2d`, `BatchNorm1d`, `BatchNorm2d`, `LayerNorm`, `DepthwiseSeparableConv2d`, `TransformerBlock`, `MultiheadAttention`, `ConvVAE`, `VAE` (optional conditioning), `TextClassifierModel`, `TokenClassifierModel`, `MaxPool2d`, `AdaptiveAvgPool2d`, `TextTokenizer`, `Sampler`
- **Optimizers** (`Optimizer/`) — `SGD`, `Adam`, `AdamW`, all with `TensorPrimitives` SIMD chains and `ArrayPool`-backed state
- **Training** (`Training/`) — `TrainingLoop`, `DataParallelTrainer`
- **Serialization** (`Serialization/`) — `ModelSerializer` (JSON save/load), `StateDict()` / `LoadStateDict()`

**Type constraint:** AutoDiff tensors and modules are constrained to `IFloatingPointIeee754<T>`, a narrower but more precise bound than the previous `INumber<T>`. This enables `Half`/F16 and BFloat16 runtime validation alongside `float`/`double`. The `TypeValidator` runtime gatekeeper was removed in favor of the compile-time constraint plus a single supported-type check.

**Inference graph isolation:** Graph construction is strictly scoped to `GradientUtils.Grad()`. All operations call `GradientUtils.ShouldTrackGrad()` to decide whether to attach `OpNode` history; `ComputationGraph.AddNode()` has a `Debug.Assert` regression guard, and a dedicated test suite (`InferenceGraphTests`) verifies that plain forward calls never build a graph.

**Null handling:** Per [ADR-001](docs/adr/001-autodiff-nonnullable-domain.md), AutoDiff is a non-nullable domain — null boundary enforced at `NivaraColumn<T>` → `ReverseGradTensor<T>` conversion. Null-handling branches have been removed from hot paths (`AccumulateGradient`, `BroadcastGradient`, KL/sample ops, `AdamW`) for single-path SIMD execution via `TensorPrimitives`.

**BCE backward fix:** `BCEWithLogitsLoss` backward was rewritten from a multi-op decomposition (Relu + Abs + SoftPlus) to a single fused `OpNode<T>` computing `sigmoid(x) - z` directly. The original decomposition produced incorrect gradients at x=0 where Relu and Abs subgradients are both 0. Forward values unchanged. `LeakyRelu` default slope corrected from 0 to 0.01.

### Convolution Kernel Strategy

Nivara's convolution layers use specialized kernels optimized for common cases while maintaining full autograd correctness.

#### Conv2d: Tiled im2col → Dot

The `Conv2d<T>` kernel follows a tiled im2col pipeline: gather input patches into contiguous buffers, then use `TensorPrimitives.Dot` per output channel. Key optimizations:

- **PatchLocation lookup table**: `PatchLocation` struct precomputes `(Batch, OH, OW)` per-tile, eliminating 4 integer divisions per position from all hot loops
- **ConvForward1x1**: bypasses im2col entirely for 1×1 kernels (stride=1, padding=0). Gathers input channels into pooled buffer, then `Dot` per output channel
- **InputGrad specializations**: `InputGrad1x1` (direct MultiplyAdd), `InputGrad3x3` (bounds-checked 9-tap scatter), `InputGradGeneric` (nested loops) — eliminates im2col for the backward input path
- **Span access via TryGetSpan**: `NivaraColumn.TryGetSpan` returns a true zero-copy read-only view over the backing array when the column has no nulls, and returns `false` when a null mask is present (callers take the explicit-fill path). `AsTensorView()` exposes a lazy zero-copy `Tensor<T>` view for unmanaged element types
- **Grouped convolution**: `groups` parameter splits input/output channels. For `groups=1` (common path), zero overhead — full buffers passed directly. For `groups>1`, gather/scatter per group with NCHW layout

#### Conv1d: 1D im2col → Dot

The `Conv1d<T>` kernel mirrors Conv2d's approach in 1D: tiled `Im2Col1DTile` materializes contiguous channel-major patches, `TensorPrimitives.Dot` per output channel. Specialized `Conv1dForward1x1` path skips im2col for 1×1 kernels. Weight grad uses im2col + `TensorPrimitives.MultiplyAdd`; input grad is a direct scatter loop. Weight layout is PyTorch-compatible `[outChannels, inChannels, kernelSize]`. Kaiming-Uniform initialization.

#### ConvTranspose2d: Direct Scatter

`ConvTranspose2d<T>` uses a direct scatter kernel (`Col2ImForward`) rather than im2col. The forward pass scatters input values across the output grid, while backward uses `ConvTransposeInputGradKernel` (scatter with stride check) and `ConvTransposeWeightGradKernel` (reduction over spatial dimensions). No grouped convolution support.

#### BatchNorm/LayerNorm: Fused Span Kernels

`BatchNormKernel<T>` and `LayerNormKernel<T>` use `TensorPrimitives` for forward and backward — single `OpNode` per call with no expanded tensors. LayerNorm uses `TensorPrimitives.Dot` for SIMD-accelerated sum-of-squares. Both accept `Span<T>`/`ReadOnlySpan<T>` for composability with grouped slicing.

#### RMSNormKernel: Shared Per-Row Normalization

`RMSNormKernel<T>` consolidates the duplicated `PerRowRMSNorm` forward and backward logic into a single shared kernel used by `ReverseGradOperations.PerRowRMSNorm` and `TransformerBlock`. Its backward gradient is SIMD-accelerated via `TensorPrimitives.Dot`. `PerRowLayerNorm` delegates to `LayerNormKernel<T>`.

### Cross-Framework Validation (NivaraTorch)

Nivara's AutoDiff correctness is validated against PyTorch via the `NivaraTorch` test suite (`tests/Nivara.Tests/NivaraTorch/`) — **101 functional tests** asserting forward and backward values against tensors produced by `gen_reference.py`. Layer fixtures cover 21+ layer types (Linear, Conv1d/2d, BatchNorm1d/2d, LayerNorm, Embedding, TransformerBlock, MultiheadAttention, GELU, pooling, etc.) and are regenerated on demand from Python. A cross-framework parity exercise trained an identical 3-layer MLP in both frameworks and measured **<0.04% relative loss-curve divergence over 50 epochs** (see `samples/README.md`).

### Model Interop (SafeTensors)

Core SafeTensors format I/O lives in `Nivara.IO` (`SafeTensorsReader` / `SafeTensorsWriter`, `src/Nivara/IO/`). `Nivara.AI.SafeTensorsLoader` (`src/Nivara/AI/SafeTensorsLoader.cs`) is a thin read/metadata helper over the reader. Extensions add model-specific loading/composition (`StateDictLoader`, GGUF readers/decoders, PEFT/LoRA adapter IO, merged-model export) used by BERT/ModernBERT/EmbeddingGemma2/Llama/Qwen paths and samples.

---

## Testing Strategy

**Decision**: Rely heavily on **property-based testing** for core logic.

**Rationale**: Traditional unit tests failed to cover edge cases in expression evaluation and optimization. Property-based testing exposed subtle semantic bugs early and scales better with system complexity.

**Implementation**:
- Property-based tests for all core operations
- Invariant checking across transformations
- Randomized input generation with edge case coverage
- Performance regression detection through benchmarking

---

## Extension Architecture

### Promoted extension pieces (v1.5+)

- **Silk (OpenCL GPU backend)** — `src/Nivara.Extensions/Silk/` (`namespace Nivara.Silk`): `SilkRuntime`, `SilkLauncher` (internal typed dispatch), `SilkKernels` (internal), `WeightLayout` (`Transposed`/`QkvPacked`/`Req`), runners/sessions. Silk is the only shipped GPU path; ILGPU remains historical reference in `tests/Nivara.GpuProbe` and `tests/Nivara.GpuProbe/ILGPU.md`. See [docs/SILK.md](docs/SILK.md).
- **AI / model layer** — `src/Nivara.Extensions/AI/` (`namespace Nivara.AI`):
  - **BERT-family / encoder models:** `BertModel`, `ModernBertModel`, `EmbeddingGemma2*` CPU stack, tokenizers (`Gpt2BpeTokenizer`, `EmbeddingGemma2Tokenizer`), `StateDictLoader`, GPU seam (`GpuSeam.cs` / `BertEncoderGpuTypes.cs`, training seam).
  - **Laya head stack:** `LayaHeadModel`, `LayaHeadScoring`, `LayaPromptBuilder`, `LayaCalibration` (+ aliases).
  - **GGUF / Qwen / Llama loading:** `GgufReader`, `GgufTensorDecoder`, `GgufQwenModelReader`, Llama/LoRA extensions.
  - **LoRA/PEFT adapters:** adapter bundles/config/IO (Nivara + PEFT formats), CPU applier, merged-model exporter.
  - **Decision/space utilities:** VDM decision client/choice heads/metadata, SpaceOps and vector-data helpers.
- **Embeddings convention** — `NivaraEmbeddingExtensions`: `float[]` column ↔ flat `E0..E{n-1}` frame convention, Microsoft.Extensions.AI conversion in both directions, caller-supplied null policies. See [docs/EMBEDDINGS.md](docs/EMBEDDINGS.md).
- **ONNX interop** — `src/Nivara.Extensions/Onnx/`, consumed by NivaraInference/NivaraClassifier for parity checking.

### Arrow boundary (ADR-007)

- Opt-in zero-copy via `ArrowConversionOptions.UseZeroCopy`. Export aliases flat primitive column buffers; null-bearing columns rebuild the validity bitmap. Import aliases a null-free flat primitive values buffer or throws. A native IPC buffer that `ArrowBuffer.Retain` cannot keep alive is copied into an owned buffer and recorded as `copied`, not `alias`. Parquet still copies. Buffer-level `ArrowValidityMask` helper exists and is unit-tested; import uses it to reject a null-bearing bitmap rather than alias it.

### Modular Design

Core Nivara runtime remains focused and lightweight:
- Essential DataFrame operations in core library
- Optional features in `Nivara.Extensions` package
- Clear separation of concerns
- Minimal dependencies in core package

### Extension Points

- **Custom aggregation functions** through base class extension
- **Custom data sources** via interface implementation
- **Custom execution strategies** through strategy pattern
- **Custom optimization rules** via rule registration

---

This architecture enables Nivara to provide high performance and type safety while maintaining clear separation of concerns and extensibility for future enhancements.

---

## Appendix: Quick Reference — Architecture Decisions

This appendix summarizes key architecture decisions in concise form. See the relevant sections above for detailed rationale.

### Storage & Vectorization

- **Storage strategy**: Single `ColumnStorage<T>` for all types (sole-owner `T[]` + optional `bool[]` null mask); vectorization decided by `KernelSelector` at runtime, never by the storage class.
  - Rationale: one storage path simplifies span/slice semantics; generic static constraints are limiting (CS0080); runtime dispatch is more flexible.
- **Vectorization detection**: Use factory-level checks (`IsVectorizable<T>()`) plus `KernelSelector` heuristics.
  - Rationale: kernel selection is orthogonal to storage; `KernelSelector` centralizes vectorization decisions.
- **Null semantics**: Explicit boolean masks, never NaN-based.
  - Rationale: predictable across all types; NaN only works reliably for IEEE floats.
- **Comparisons**: Return `NivaraColumn<bool>` with SQL-like null propagation (null compared to anything → null).
  - Rationale: avoids surprising booleans, aligns with common DB semantics.

### Series & Column Design

- **Series indexing**: Both position-based (`this[int]`) and label-based (`this[object]`) indexers. Boxed ints route to label indexer.
  - Rationale: preserves both semantics while allowing explicit disambiguation.
- **Kernel selection**: Centralize in a single `DetermineKernelType()` method checking vectorizability, hardware acceleration, and size threshold.

### Query Engine & Optimization

- **Query engine**: Keep query-planning types (`IQueryOperation<T>`, `IQuerySource`, `QueryPlan`) internal; expose the supported query contract through `NivaraFrame`/`QueryFrame` and public diagnostics APIs (ADR-011, #1529). `IQuerySource` also defines optional chunked/async read capability for streaming. Use immutable `Schema` and internal immutable `QueryPlan` objects.
- **Query optimization**: Rule-based engine with conservative approach.
  - `OptimizationRule` base class with priority system.
  - Operation type strings for dispatch when internal details inaccessible.
  - Visitor pattern for plan analysis and transformation.
  - Comprehensive statistics tracking and reporting.
- **Optimization safety rules**:
  - Do not change semantics to achieve performance.
  - If uncertain, skip the optimization for that path.
- **Immutable plans**: `QueryPlan` is immutable; optimization passes produce a new `QueryPlan`.
- **Always validate schema transformations**; if optimization fails, fall back to original plan.
- **Use expression analysis (visitor)** to discover referenced columns for column elimination and predicate pushdown.

### DataFrame Operations

- **Pattern**: Implement as internal `IQueryOperation` with schema validation in `TransformSchema` phase.
- **Concatenation**: Configurable mismatch handling (`Error`, `FillWithNulls`) for vertical; always `Error` for horizontal.
- **Joins**: Hash-based with composite keys, exclude nulls from matching, coalesce join keys for outer joins.
- **Sorting**: Sort indices first, then reorder columns; explicit null ordering (`NullsFirst`/`NullsLast`).
- **Grouping**: Dedicated composite key class with proper equality/hashing; handle nulls explicitly.
- **Window functions**: `Over()` / `WindowSpec` builder for SQL-style partitioned windows. Immutable spec with `PartitionBy` / `OrderBy`. Execution via `PartitionedWindowEngine`: partition → sort → compute → scatter. Supports rolling, cumulative, shift/lead, and rank family.
- **Conditional expressions**: Ternary `?:` in the LINQ DSL, compiled alongside arithmetic and comparisons by the fused expression engine.
- **Fluent API**: Extension methods over core operations. `Where()` predicates receive a typed `NivaraRow` (readonly struct with `GetValue<T>`/`TryGetValue<T>`/`IsNull` accessors). Clear execution semantics: immediate on DataFrame, lazy via `AsQueryFrame()`.

### Streaming API

- **Public API**: `QueryFrame.AsStream(...)` yields one `NivaraFrame` per source chunk via `IAsyncEnumerable<T>` (chunk-size and `NivaraExecutionContext` overloads). `NivaraQuery<T>.AsStream`/`CollectAsync` passthrough.
- **Lazy factories**: `Csv.ScanAsQueryFrame`, `Json.ScanAsQueryFrame`, `NivaraParquetReader.ScanAsQueryFrame` open streaming directly from files.
- **Streamable plans**: Filter, Select, Slice, SelectRows process each chunk independently. Non-streamable boundaries (Sort, GroupBy, Join, windows) fall back to merged frame.
- **Chunk size / budget**: Honored by row-oriented sources; advisory (row-group aligned) for Parquet. Derived from memory budget when unset; context overload makes budget/`ChunkSize`/`BudgetEnforcement` reachable (ADR-006).
- **Contract**: Full details in `docs/STREAMING.md`.

### Fused Expression Engine

- **SIMD backend**: `FusedExpressionEvaluator` compiles `ColumnExpression` AST to cached delegates over typed leaf arrays — no intermediate columns, no boxing. JIT auto-vectorizes for numeric leaves.
- **Null handling**: Null masks OR'd from leaf masks in a separate pass; comparisons produce masked-false at nulls.
- **Fallback**: `FusedKernel` node-tree interpreter for expressions that cannot compile to delegates. No boxed fallback — non-fusible expressions throw.
- **Chunked evaluation**: Per-chunk in streaming mode for memory-bounded execution.

### Execution & Error Handling

- **Execution strategies**: Pluggable strategy pattern (lazy, eager, streaming, parallel) via `IExecutionStrategy` + `ExecutionStrategyBase` base class eliminating boilerplate.
  - All four strategies are fully implemented (Parallel and Streaming are no longer no-ops).
  - Parallel execution uses dedicated interfaces (`IParallelSortOperation`, `IParallelGroupByOperation`, `IParallelJoinOperation`, `IParallelConcatenationOperation`) for type-safe dispatch.
  - Streaming execution processes data in chunks using memory budget, falling back to lazy for full-data operations (Sort, GroupBy, Join).
  - Cost estimation with operation-specific weights.
  - Async-first design with sync wrappers.
  - Intelligent parallel execution heuristics.
- **Diagnostics integration**: `ExecutionDiagnostics` is wired into the execution pipeline. `NivaraExecutionContext.ExecutionDiagnostics` enables per-execution tracking. `ExecutionEngine.LastDiagnostics` provides post-execution access.
- **Operation types**: Use `OperationType` constants class instead of magic strings across all operations.
- **Error handling**: Structured exception hierarchy with query context.
  - Include failed plan and operation references in exceptions.
  - Specific exception types for common failure modes.

### Target Framework

- **.NET 11** with latest C# features, matching the `net11.0` target of `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj`.
  - Rationale: leverage latest performance improvements; `System.Numerics.Tensors` 11.x requires modern .NET.

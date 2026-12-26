# Plan: chunk-wise column kernels, only where the baseline misses

Branch: `khurram/2078`. Issue #2078. The probe already ran once in Release on this machine (2026-12-26, runtime 11.0.1, X64). Do not re-run it to refresh the decision numbers. Those ratios are the pre-kernel record.

## GitHub issues log

- #2078 — chunk-wise kernels only where the uncached baseline clears 1.15. This plan.
- #1093 — slice-allocation pooling. Out of scope. Do not pool slice allocations here.

As each task executes, if deferred work or a concern falls outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

`ChunkedColumn<T>` preserves chunk boundaries through `Slice` and concat. Compute does not, but not in the way the issue text assumed for every operation.

Scalar arithmetic and scalar comparisons (`Add(T)`, `EqualTo(T)`, `GreaterThan(T)`, `LessThan(T)`) read `storage.Data.Span`. On a `ChunkedColumn<T>` that calls `EnsureMaterialized()`, copies one contiguous `T[]` (and a mask when any chunk has nulls), caches it, then runs `NumericKernelDispatcher`. The second call finds the cache. Uncached ratios are about 2×. Cached scalar ratios sit at 0.90–1.04 and do not justify a kernel.

Column-vs-column does not take that path. `applyElementwiseBinary` and `applyElementwiseCompare` use spans only when both storages are `ColumnStorage<T>`. A `ChunkedColumn<T>` falls through to an indexer loop over the whole column, every call, including the cached second call. `EnsureMaterialized` is not consulted unless the path also reads `NullMask`. That is why null-free column cells are 15–28× and stay expensive when cached, and why null-bearing column add is about 4× (the flat side is also paying a scalar mask walk). The only `IColumnStorage<T>` implementations are `ColumnStorage<T>` and `ChunkedColumn<T>`, so that fallback is the chunked path.

The fix is not "materialize, then call the flat kernel." That still copies, and it fails the `IsMaterialized == false` acceptance check. The fix is a loop of the existing dispatcher delegate over chunk spans, writing a flat result, never touching `Data`, `AsSpan`, `NullMask`, or `NullMaskMemory` on the parent.

## Decision record

Command (already run, do not repeat for the decision):

```
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --chunked-baseline
```

Runtime 11.0.1, X64, 1,000,000 rows, 30 interleaved rounds, noise band ±3% (`ChunkedColumnProbe.NoiseBand`). Ratio above 1 means chunked is slower. A kernel is justified only when the **uncached** median ratio is greater than 1.15 at 8 chunks or at 64 chunks. Cached ratios do not justify a kernel. Pure-slice cells are #1093.

Uncached median ratio (chunked / flat):

| Cell | 2 chunks | 8 | 64 | Kernel |
| --- | ---: | ---: | ---: | --- |
| scalar add | 1.972 | 2.034 | 2.013 | yes |
| column add | 14.892 | 22.362 | 27.965 | yes |
| equals scalar | 1.924 | 2.273 | 2.255 | yes |
| equals column | 14.169 | 15.754 | 18.907 | yes |
| greater-than scalar | 1.777 | 2.263 | 2.031 | yes |
| greater-than column | 14.750 | 16.588 | 16.216 | yes |
| less-than scalar | 1.860 | 2.207 | 2.090 | yes |
| less-than column | 14.773 | 16.410 | 19.811 | yes |
| scalar add with nulls | 2.219 | 2.067 | 2.142 | yes (same scalar-add kernel) |
| column add with nulls | 2.965 | 4.109 | 4.303 | yes (same column-add kernel) |

Slice-then-add is the same scalar-add path after `Slice` (8 chunks 2.168, 64 chunks 2.264; with nulls 2.160 and 2.306). Covered by the scalar-add kernel. Do not pool slices.

Not measured, so they stay on `EnsureMaterialized`: multiply, subtract, divide, not-equal, greater-than-or-equal, less-than-or-equal, scalar-left subtract/divide, aggregations, indexers, `TryGetReadOnlyTensorSpan`.

## Policy

- Gate only inside the eight qualifying methods: `Add(T)`, `Add(NivaraColumn<T>)`, `EqualTo` scalar and column, `GreaterThan` scalar and column, `LessThan` scalar and column. `operator +` already forwards to `Add`.
- Do not put the branch in `applyScalarOp`, `applyElementwiseBinary`, or `applyElementwiseCompare`. Those also serve the unmeasured operations.
- Take the chunk-wise path only when the operand storage is `ChunkedColumn<T>` and `IsVectorizable` is true. Non-vectorizable types stay on the existing scalar loop.
- For a binary op, either operand being `ChunkedColumn<T>` is enough. A flat other side is one span sliced by offset, not a copy.
- Chunk boundaries are not aligned in general. Walk with a dual cursor. Each step takes `min(left remaining, right remaining)`.
- Call the existing `*TensorPrimitive` delegates, which already call `NumericKernelDispatcher`. Do not hand-roll SIMD. Do not redesign the dispatcher. Do not rent a scratch span: the kernel accepts a chunk slice.
- Read `ChunkedColumn.HasNulls` (field-backed), never `NullMask` / `NullMaskMemory` / `Data` / `AsSpan` on the parent. Per-chunk `ColumnStorage.Data.Span` and `NullMask` are zero-copy and do not materialize the parent.
- Arithmetic still computes values at null positions. Comparisons force `false` there. Binary mask is OR. A null-free chunk contributes zeros to a result mask that exists because some other chunk has nulls.
- Result is a flat `ColumnStorage<T>` / `ColumnStorage<bool>`, same construction as the flat fast path (`new ColumnStorage<T>(result, resultNullMask)`). Do not return a `ChunkedColumn`.
- Record the same `OperationDiagnostics` the vectorized method records today. `determineKernelType()` only looks at length and `IsVectorizable`.
- Do not change `EnsureMaterialized`, the indexer, `TryGetReadOnlyTensorSpan`, concat coalescing (ADR-010), or Arrow/Parquet.
- No new public API. No timing assertion in NUnit. No comments except corrections of sentences that would become false, and the README decision record.
- `docs/TODO.md` is excluded from the doc scan. The README edit is under `tests/`, not `docs/*.md`. DocsCoveragePins should not move. Re-check at G2.

## Proposed changes

### Chunk-wise walkers

Private methods on `NivaraColumn<T>`, called only from the eight methods:

```csharp
NivaraColumn<T> applyChunkedScalar(ChunkedColumn<T> chunked, string operationName, Action<ReadOnlySpan<T>, Span<T>> fill)
NivaraColumn<T> applyChunkedBinary(NivaraColumn<T> other, string operationName, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<T>> kernel)
NivaraColumn<bool> applyChunkedScalarCompare(ChunkedColumn<T> chunked, string operationName, Action<ReadOnlySpan<T>, Span<bool>> fill)
NivaraColumn<bool> applyChunkedCompare(NivaraColumn<T> other, string operationName, Action<ReadOnlySpan<T>, ReadOnlySpan<T>, Span<bool>> kernel)
```

Scalar loop: walk `chunked.ChunkStorages`, pass `chunk.Data.Span` to `fill`, write `result.AsSpan(offset, length)`. If `chunked.HasNulls`, allocate a `bool[]` and copy each chunk's `NullMask` when its length is greater than 0.

Binary loop: resolve each side to either a `ChunkedColumn<T>` cursor or a flat `ColumnStorage<T>` span. Advance by the overlap. OR masks per overlap. Comparisons then write `false` where the overlap mask is true.

Gate sketch:

```csharp
public NivaraColumn<T> Add(T scalar)
{
    ObjectDisposedException.ThrowIf(disposed, this);
    validateTypeSupportsOperation("arithmetic");
    if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
        return applyChunkedScalar(chunked, "ScalarAddition", (span, destination) => addTensorPrimitive(span, scalar, destination));
    return addVectorized(scalar);
}
```

Column `Add` gates on either storage being `ChunkedColumn<T>` (and both vectorizable) before `addVectorized`. Comparison methods gate before their vectorized/scalar split, and only when the vectorized path would have been taken.

### Tests

Under `tests/Nivara.Tests/Storage/ChunkedColumnOperationTests.cs`. No `[TestCase]`. No `[Category("Performance")]`.

One test per added kernel, named from `ChunkedColumn_Add_DoesNotMaterialize_MatchesFlat`:

- Hold the `ChunkedColumn<T>` via `NivaraColumn.Storage`.
- Run the operation twice. `IsMaterialized` is false after both calls.
- Values and mask are bit-identical to the same operation on a flat column, including a null in one chunk only. Comparisons are `false` at null.
- Column kernels also use misaligned chunk lengths (for example 2+3 versus 4+1).
- Result storage is `ColumnStorage<T>` / `ColumnStorage<bool>`, not `ChunkedColumn<T>`.

Correct the now-false summaries on `ChunkedColumn<T>`, `ChunkedColumnOperationTests`, and the no-assertion comment in `ChunkedColumnPerformanceTests` that says the contiguous copy is the recorded design. Do not change that test's behavior.

### README

Under the existing `--chunked-baseline` bullet in `tests/Nivara.PerformanceTests/README.md`, record the table, runtime, date, the 1.15 rule, which eight operations got a kernel, and that the unmeasured operations did not. State that pure-slice stays with #1093. These numbers are the pre-kernel decision record, not a live invariant.

## Blast radius

- Callers of `Add`, `EqualTo`, `GreaterThan`, and `LessThan` on a `ChunkedColumn<T>` operand. Flat `ColumnStorage<T>` callers stay on the existing helpers.
- `applyScalarOp` / `applyElementwiseBinary` / `applyElementwiseCompare` are not edited, so multiply, subtract, divide, and the unmeasured comparisons are unchanged.
- `EnsureMaterialized` callers (`Data`, `AsSpan`, `NullMask`, `NullMaskMemory`) are unchanged. Indexers and `TryGetReadOnlyTensorSpan` are unchanged.
- Downstream of a chunked add is a new flat column, same as today. No public signature change. No `PublicAPI` or package-validation edit.
- Tests that cover this: `ChunkedColumnOperationTests`, `ChunkedColumnTests`, `ChunkedColumnPerformanceTests` (no timing assertion; comment only). Query and Arrow paths do not call these methods on chunked storage as part of this change.

## Verification

- `dotnet build src/Nivara/Nivara.csproj -c Release` after the kernel commit.
- `dotnet format Nivara.slnx whitespace` on touched files before each commit.
- Targeted tests, already authorised by the human for this issue's test plan: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Storage.ChunkedColumn&Category!=Performance"`.
- At G2, re-check DocsCoveragePins. Expect no movement: no new `docs/*.md`, no new citation, README is under `tests/`.
- Do not run the full suite. Do not re-run `--chunked-baseline`. Do not run Qwen, Silk, or `release/run-benchmarks.cmd`.

## Planned commits

1. `docs: plan chunk-wise column kernels in TODO.md` — this file.
2. `Route qualifying chunked arithmetic through per-chunk spans` — the eight gates, the walkers, and the value tests.
3. `Record the chunked-baseline decision` — README ratios plus the now-false summary corrections, if they were not already in commit 2.
4. `docs: remove TODO.md — plan executed` — after G2.

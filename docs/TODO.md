# Plan: extend chunk-wise kernels to the unmeasured siblings

Branch: `khurram/2078`. Update PR #2089. Do not open a follow-up issue. The human asked to close this gap on the existing branch.

## GitHub issues log

- #2078 — chunk-wise kernels for the operations whose uncached ratio cleared 1.15. Landed for Add, EqualTo, GreaterThan, and LessThan. This plan extends the same rule to the siblings that were left on the slow path.
- #1093 — slice-allocation pooling. Still out of scope. Do not pool slice allocations.

As each task executes, if deferred work falls outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.

## Problem

PR #2089 gates only the eight operations the 2026-12-26 probe measured. The remaining arithmetic and comparison methods use the same two slow paths:

- Scalar `Multiply`, `Subtract`, `Divide`, `SubtractFrom`, and `DivideBy` call `applyScalarOp`, which reads `storage.Data.Span` and therefore `EnsureMaterialized`. That is the path whose uncached scalar-add ratio was 2.013–2.034.
- Column `Multiply`, `Subtract`, and `Divide` call `applyElementwiseBinary`. A `ChunkedColumn<T>` is not a `ColumnStorage<T>`, so they take the indexer copy on every call. That is the path whose uncached column-add ratio was 22.362 at 8 chunks and 27.965 at 64.
- Scalar `NotEqualTo`, `GreaterThanOrEqual`, and `LessThanOrEqual` read `storage.Data.Span`, the same materialise as scalar `EqualTo` / `GreaterThan` / `LessThan` (uncached 2.031–2.273).
- Column `NotEqualTo`, `GreaterThanOrEqual`, and `LessThanOrEqual` call `applyElementwiseCompare`, the same indexer fallback as column `EqualTo` / `GreaterThan` / `LessThan` (uncached 15.754–19.811).

`SubtractFrom` and `DivideBy` were not in the spoken gap, but `operator -` and `operator /` with the scalar on the left call them. Leaving those two on `EnsureMaterialized` would make `1 - column` copy while `column - 1` does not. They are in scope.

## Decision rule

Same rule as #2078. Do not add a kernel for an operation whose own uncached median ratio is not greater than 1.15 at 8 or 64 chunks. The shared-path argument is the hypothesis, not the decision. Add uncached null-free cells to the existing `--chunked-baseline` probe and run it once, in Release, in the foreground, before gating anything.

```
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --chunked-baseline
```

Do not re-interpret the 2026-12-26 table. Record the new cells beside it. Cached, null, slice, and pure-slice cells are not repeated: those questions were already answered for these two paths, and #1093 still owns slice pooling.

If a cell does not clear 1.15, leave that operation on the old path and say so in the README. Do not open another issue to decide later.

## Policy

- Reuse `applyChunkedScalar`, `applyChunkedScalarCompare`, `applyChunkedBinary`, `applyChunkedCompare`, and `canApplyChunked`. Do not add a second walker. Do not edit `applyScalarOp`, `applyElementwiseBinary`, or `applyElementwiseCompare`.
- Gate only inside the public method, after the existing validation, and only when `IsVectorizable` is true.
- Record diagnostics only where the current vectorized method records them: `ScalarMultiplication`, `ScalarDivision`, `ScalarSubtraction`, `ScalarSubtractionFrom`, `ScalarDivisionBy`. Column multiply/subtract/divide and the comparison siblings do not record today. Do not add records.
- Result stays a flat `ColumnStorage<T>` / `ColumnStorage<bool>`. Do not call `EnsureMaterialized`. Do not hand-roll SIMD.
- `SubtractFrom` uses `subtractFromTensorPrimitive`. `DivideBy` uses `divideByTensorPrimitive`. Those delegates already accept a chunk span.
- No new public API. No timing assertion. No slice pooling.

## Proposed changes

### Probe cells

In `ChunkedColumnProbe.BuildCells`, after the existing less-than column cells and before the null-bearing cells, add uncached null-free cells:

- scalar multiply, column multiply
- scalar subtract, column subtract
- scalar divide, column divide
- not-equal scalar, not-equal column
- greater-than-or-equal scalar, greater-than-or-equal column
- less-than-or-equal scalar, less-than-or-equal column

Use the same 1,000,000-row `int` data and the same 2/8/64 chunk counts. Divide by 2, not by a data value, so the flat and chunked kernels stay defined. Compare with `NotEqualTo(1)`, `GreaterThanOrEqual(1)`, and `LessThanOrEqual(1)`.

### Gates

Mirror the existing `Add` / `EqualTo` gates.

```csharp
if (storage is ChunkedColumn<T> chunked && storage.IsVectorizable)
{
    recordKernel("ScalarMultiplication", HasNulls);
    return applyChunkedScalar(chunked, (span, destination) => multiplyTensorPrimitive(span, scalar, destination));
}
```

Column form: `if (canApplyChunked(other)) return applyChunkedBinary(other, multiplyTensorPrimitive);` with no diagnostic. Comparisons use `applyChunkedScalarCompare` / `applyChunkedCompare` and the existing `*TensorPrimitive` method group.

### Tests

Extend `ChunkedColumnOperationTests` with one test per added kernel, using `Pair` and `AssertMatches`. Each test runs the operation twice, asserts `IsMaterialized` is still false, and matches the flat operand including a null in one chunk. Column tests use misaligned lengths. `Add` and `EqualTo` already pin chunked-plus-flat; one column sibling (`Multiply`) repeats that shape so the reused walker stays pinned for a non-add opcode. Comparisons assert false at the null.

### Record

Append the new uncached ratios to the `--chunked-baseline` decision record. Update the `ChunkedColumn<T>` summary, the operation-test summary, `CHANGELOG.md`, and the PR body. Correct the sentence that says the unmeasured operations still materialise, listing only any operation that failed the 1.15 rule.

## Blast radius

- Callers of the newly gated methods on a `ChunkedColumn<T>` operand. Flat callers stay on the existing helpers.
- `applyScalarOp` and the two element-wise helpers are not edited, so a non-vectorizable operand and any operation that fails 1.15 stay on `EnsureMaterialized`.
- No public signature change. No `PublicAPI` edit. DocsCoveragePins should not move: no new `docs/*.md` and no new citation. Re-check at G2.
- Tests: `ChunkedColumnOperationTests`. The existing eight tests must stay green.

## Verification

- Run the extended probe once before gating. Foreground, Release. This is the measurement the gap requires. It is not Qwen, Silk, or `release/run-benchmarks.cmd`.
- `dotnet build src/Nivara/Nivara.csproj -c Release` after the gates.
- `dotnet format Nivara.slnx whitespace` before each code commit.
- Targeted tests, already authorised for this PR: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Storage.ChunkedColumn&Category!=Performance"` and `FullyQualifiedName~Nivara.Tests.Docs.DocsCoverageTests`.
- Do not run the full suite.

## Planned commits

1. `docs: plan sibling chunked kernels in TODO.md` — this file.
2. `Measure the unmeasured chunked arithmetic siblings` — probe cells only, then the run.
3. `Route the qualifying sibling operations through per-chunk spans` — gates and tests. Skip this commit's kernels for any cell that does not clear 1.15.
4. `Record the sibling chunked-baseline ratios` — README, summaries, CHANGELOG.
5. `docs: remove TODO.md — plan executed` — after G2. Then push and update PR #2089.

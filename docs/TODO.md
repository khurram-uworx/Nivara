# Plan: Issue #1300 — Expand `TryGetReadOnlyTensorSpan` to chunked columns

## Problem

Issue #1300 (khurram-uworx/Nivara): follow-up to AISTACK Phase 5 (#107/#1290). `TryGetReadOnlyTensorSpan` is delivered for flat, contiguous, null-free, unmanaged columns (`NivaraColumn<T>`, `NivaraSeries<T>`, `ColumnStorage<T>`) and returns a zero-copy `ReadOnlyTensorSpan<T>` view. `ChunkedColumn<T>` currently returns `false` unconditionally (and `TryGetSpan` returns `false`), forcing the copy path for chunked columns.

Goal: when a chunked column is already materialised to a single contiguous buffer (coalesced) and is null-free + unmanaged, return a no-copy `ReadOnlyTensorSpan<T>` view. Non-contiguous/multi-chunk/not-materialised, null-bearing, or reference/contains-reference cases return `false` (copy path). Do not materialise to satisfy the request (would copy).

## Constraints / decisions (from issue)

- Immutability preserved: only `ReadOnlyTensorSpan<T>`, never a writable span.
- Conservative contract: return `false` on any doubt (layout, nulls, reference types, non-contiguous chunks).
- No change to public null semantics (ADR-001).
- "Single chunk or coalesced" contiguous case: a single-chunk `ChunkedColumn` cannot exist (factory collapses to `ColumnStorage<T>`); the meaningful supported case is an already-materialised contiguous buffer (`materializedData != null`).
- Adjacent-chunk contiguity without materialisation is NOT provable safely (backing-array identity/offset of `ColumnStorage<T>` are private; no internal accessor). Treat as `false` (conservative) — satisfies acceptance and avoids unsafe guessing.

## Proposed changes

1. **`src/Nivara/Storage/ChunkedColumn.cs`** — `TryGetReadOnlyTensorSpan` (currently lines ~225-230):
   - Keep disposed guard.
   - Return `false` if `hasNulls`.
   - Return `false` if `RuntimeHelpers.IsReferenceOrContainsReferences<T>()`.
   - Read `materializedData` via `Volatile.Read`; if `null` (not materialised / no contiguous buffer) return `false` (no copy).
   - Defensive empty case: if `data.Length == 0` return `true` with default span (mirrors `ColumnStorage`; cannot happen by invariant but safe).
   - Otherwise return `true` with `Tensor.AsReadOnlyTensorSpan(data, new ReadOnlySpan<nint>(new nint[] { data.Length }))` (zero-copy view over the materialised buffer; same pattern as `TensorInteropExtensions`).
   - No materialisation, no caching change required (the buffer is already the single contiguous copy).

2. **Tests** (update existing + add cases):
   - `tests/Nivara.Tests/Storage/ChunkedColumnTests.cs`: replace `TryGetReadOnlyTensorSpan_AlwaysReturnsFalse` with cases covering:
     - not-materialised multi-chunk, null-free, unmanaged => `false` and remains not materialised (no copy/materialisation side effect).
     - materialised (coalesced) + null-free + unmanaged => `true`, correct length/values, and parity with copy path (values equal element-by-element copy).
     - materialised but null-bearing => `false`.
     - reference-type chunked (`string`) => `false`.
     - disposed => throws `ObjectDisposedException`.
   - `tests/Nivara.Tests/NivaraColumnTests.cs`: replace placeholder `TryGetReadOnlyTensorSpan_ChunkedColumn_ReturnsFalse` with a real chunked-column case proving the column/series delegation path works (chunked column built via public API path that yields chunked storage, or storage-level through known construction) and parity. (Keep it honest: only assert what the public surface can observe.)

3. **Docs/coverage pins**: no new `docs/*.md` file, no citation changes, no ADR change expected. After implementation, review branch changes and revise `DocsCoveragePins` only if required (per user instruction).

## Blast radius

- Code: `src/Nivara/Storage/ChunkedColumn.cs` (single method body). No public API signature change; `IColumnStorage<T>` is internal. `NivaraColumn<T>.TryGetReadOnlyTensorSpan` / `NivaraSeries<T>.TryGetReadOnlyTensorSpan` / `TensorInteropExtensions.TryGetReadOnlyTensorSpan` already delegate — no changes needed.
- Callers: grep shows no production callers branching on this beyond the delegating public methods; behavior widens from `false` to `true` only for the proven-safe materialised/null-free/unmanaged case.
- Tests: two existing tests encode the old unconditional-`false` behavior and must be updated; new tests added in same test classes.
- Risk: low. No null-semantics change, no materialisation side effect, no writable span exposure.

## Verification

- Ask before running tests (skill rule) — but user explicitly requested running the PR test plan; still run targeted tests first.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~ChunkedColumnTests|FullyQualifiedName~NivaraColumnTests.TryGetReadOnlyTensorSpan"` (and any directly affected names).
- Build/format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push; `dotnet build Nivara.slnx -c Release`.
- Confirm no DocsCoveragePins change needed (review diff; only touch if required).

## Planned commits

1. `docs: plan issue #1300 TryGetReadOnlyTensorSpan for chunked columns`
2. `Expand TryGetReadOnlyTensorSpan for materialized chunked columns` (code + tests, one logical unit)

## GitHub issues log

- (none yet) — create immediately via `gh issue create --repo khurram-uworx/Nivara` if deferred work/concern found during execution; record number here. Do not rely on memory.

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately and record its number in this log.

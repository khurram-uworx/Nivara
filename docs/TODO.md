# Issue #2080 — opt-in zero-copy Arrow import

`ArrowConversionOptions.UseZeroCopy = true` on `FromArrowTable` / `FromArrowArray` aliases a null-free flat primitive values buffer for the column's lifetime, or throws. It never silently copies.

## GitHub issues log

Follow-ups found during this work are recorded here and raised with the human before filing. Do not file speculative issues from this plan.

- (none yet)

## Decisions already cleared

Do not reopen these.

- Opt-in only. `UseZeroCopy` false keeps today's copying import, including the bulk-copy path.
- Engage only for unmanaged fixed-width `T` in the export set (`byte`, `sbyte`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `float`, `double`, `Half`); no nulls; little-endian host; `ArrayData.Offset * sizeof(T)` is the start and the values buffer holds exactly the slice; the slice is element-aligned.
- Null-bearing, `bool`, `string`, `char`, dates, decimals, dictionaries, lists, and structs throw `UnsupportedTypeException`. Do not fall back to copy.
- Multi-chunk without `PreserveChunkStructure` throws. Do not flatten aliased buffers.
- Do not change sole-owner `ColumnStorage<T>`. Do not pin. Do not alias a validity bitmap. Do not implement Parquet zero-copy.
- Leased storage lives in `Nivara.Extensions` and holds a retained `ArrowBuffer`. Core stays dependency-free.
- Multi-chunk uses a sibling holder. Do not widen `ChunkedColumn` / `Chunk`.
- System.Buffers: a private `MemoryManager<T>` is the typed `Memory<T>` because `MemoryMarshal.Cast` has only span overloads. `MemoryPool<T>` and Community Toolkit `MemoryOwner<T>` are not used. `Pin` throws. No finalizer.

## Problem

Export zero-copy is real (`CreateZeroCopyPrimitive` / `UnmanagedMemoryManager`). Import ignores `UseZeroCopy` and always materializes via `FillChunk` / `OwnedStorage`. `ArrowBuffer.Retain()` is the lease. Nivara storage is a sole-owner `T[]`. `ColumnStorage.Dispose` does not free that array, so an external buffer cannot be substituted without a second `IColumnStorage<T>` that holds the lease and releases it on dispose.

`ArrowBuffer` (Apache.Arrow 23.0.0) exposes `Retain()`, `Dispose()`, and `Memory` as `ReadOnlyMemory<byte>`. It does not expose `IMemoryOwner<byte>`. `MemoryMarshal.Cast` does not accept `Memory<T>` or `ReadOnlyMemory<T>`. `IColumnStorage<T>.Data` returns `ReadOnlyMemory<T>`, and kernels call `storage.Data.Span`.

## Proposed changes

### 1. Private leased storage in Extensions

`src/Nivara.Extensions/IO/LeasedArrowColumnStorage.cs` (name may match surrounding style).

- Internal `IColumnStorage<T>` where `T : unmanaged`. Constructed only on this path.
- Nested `MemoryManager<T>` holds one retained `ArrowBuffer`. `Dispose(bool)` releases that buffer exactly once. No finalizer.
- `GetSpan` returns `MemoryMarshal.Cast<byte, T>` over the retained byte span, sliced to the element window. `CreateMemory(start, length)` is `Data`.
- `Pin` throws `NotSupportedException`. `TryGetArray` returns false.
- `AsSpan` / `TryGetSpan` succeed and stay valid until dispose. `AsWritableSpan` throws `InvalidOperationException`. `TryGetHashCodes` returns false.
- `HasNulls` is false. `NullMask` is empty. `NullMaskMemory` is null.
- `Slice` shares the same manager and adjusts the window. Slice dispose does not release the lease. A shared disposed flag makes later reads throw `ObjectDisposedException`. Document that this is stricter than `ColumnStorage.Slice`, whose dispose does not free the array: the consumer must not outlive the owner.
- Tensor cache field is nulled on dispose. Do not copy into a `T[]` to host a `Tensor<T>`. If the tensor-api probe shows no zero-copy constructor over a non-`T[]` memory, `TryGetReadOnlyTensorSpan` returns false.

### 2. Sibling chunk holder

Same assembly, internal `IColumnStorage<T>`. Used only when `UseZeroCopy` and `PreserveChunkStructure` and the column has more than one non-empty chunk. One leased storage per chunk. Construction does not flatten. Indexer reads the owning chunk. `Data` / `AsSpan` may materialize a contiguous copy on first request, matching `ChunkedColumn`, but that copy is not the storage. `AsWritableSpan` throws. Dispose disposes each lease once.

`ColumnFilterHelper` chunk walk currently drops a storage that is neither `ColumnStorage<T>` nor `ChunkedColumn<T>` when any input is chunked. Add an else throw so a leased column concatenated with a chunked column fails loudly. Flat concat of leased columns already falls through to the copy path.

### 3. Import branch

Consult `UseZeroCopy` before `FillChunk`. `false` is today's path, including bulk copy.

`true` aliases or throws. Conditions that fail throw. Do not copy.

- Reuse `IsBulkEligible<T>` and `IsRawPrimitiveType<T>`.
- Little-endian required.
- No nulls: absent validity buffer, or a bitmap that is all valid. Any null throws `UnsupportedTypeException` naming the column and containing `null-bearing`.
- Values buffer length is exactly `(Offset + Length) * sizeof(T)`. A longer buffer throws. It does not alias a prefix.
- Element-aligned. Reuse `IsElementAligned`. No children, no dictionary.
- Ineligible types throw `UnsupportedTypeException`.
- More than one chunk without `PreserveChunkStructure` throws.
- Empty length stays on today's empty `ColumnStorage` path. There is no values buffer to retain.
- `Retain()` every values buffer before the reader or source table leaves the method.

`UnsupportedTypeException` already escapes both methods. Retention failures throw `NivaraIOException` with `OperationContext` `ArrowInterop.FromArrowTable` or `ArrowInterop.FromArrowArray`. The per-column catch in `FromArrowTable` wraps anything that is not `UnsupportedTypeException` as `DataCorruptionException`, and `DataCorruptionException` extends `NivaraIOException`. Rethrow a retention `NivaraIOException` before that wrap. Do not change how other failures become `DataCorruptionException`.

### 4. Diagnostics

On a successful alias, `DiagnosticsTracker.RecordOperation` with the existing `OperationDiagnostics`. `OperationType` is the import method name. `KernelUsed` is `Scalar`. `HadNulls` is false. `Notes` contains `alias`, the retained chunk count, and `null-free`. One record per column.

### 5. Docs

- `ArrowConversionOptions.UseZeroCopy`: drop the export-only sentence. State alias-or-throw, null-free only, multi-chunk requires `PreserveChunkStructure`.
- `docs/plan/ARROW-IMPORT-ZEROCOPY-OWNERSHIP.md`: status line only, from "Design only" to a pointer at the PR. No new `File.cs::Symbol` citations.
- Correct prose that still says import copies, with no new citations: `GETTING-STARTED.md`, `ARCHITECTURE.md`, the known-issues line in `AGENTS.md`, the "export only so far" line in `docs/plan/ARROW-ROADMAP.md`.

No public type or signature change. No `PublicAPI` update.

### 6. Tests

`tests/Nivara.Tests/IO/ArrowZeroCopyTests.cs`. NUnit 4. No `[TestCase]`.

- Null-free aligned `int`, `float`, and `Half`: mutate the source `byte[]` after import and read the new value through the column.
- Column still reads after `ArrowStreamReader` dispose.
- Custom `MemoryManager<byte>` that zeros on dispose: import, dispose the source `ArrowBuffer`, column still has the original values. Dispose the column, reads throw, a second dispose is safe, and the manager's dispose count is one.
- Slice shares the lease: a write to the source is visible through the slice, and disposing the slice does not release the parent's lease. Disposing the parent makes the slice unreadable.
- Null-bearing, string, and multi-chunk without `PreserveChunkStructure` throw `UnsupportedTypeException` and do not return a column.
- Multi-chunk with `PreserveChunkStructure` keeps one lease per chunk. Diagnostics notes contain `alias`, the chunk count, and `null-free`.
- Invert `ArrowBulkImportTests.FromArrowTable_UseZeroCopyTrue_DoesNotAliasValuesBuffer` and `FromArrowArray_UseZeroCopyTrue_DoesNotAliasValuesBuffer`. Do not leave both claims.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the concluding commit.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Arrow"`. Ask was granted for the PR test plan.
- If `docs/` prose changes move a pin, revise `DocsCoveragePins` in the same change and extend the arithmetic comment. No new citations are planned, so the citation pins should not move. `docs/TODO.md` is excluded from the document scan.

## Planned commits

1. `docs: plan Arrow import zero-copy in TODO.md`
2. `docs: record G1 grounding for Arrow import zero-copy` if grounding adds a note the plan commit does not already carry
3. Add the leased storage and sibling holder
4. Wire `FromArrowTable` / `FromArrowArray` and the concat guard
5. Update XML docs and the ownership-note status line
6. Correct reader-facing prose that still says import copies
7. Add and invert tests
8. Fix-up commits only if review or tests find a gap
9. `docs: remove TODO.md — plan executed` after G2 clears

## Blast radius

- New internal types in `src/Nivara.Extensions/IO/`. No public API. `Nivara.Extensions` already has `InternalsVisibleTo` for `Nivara.Tests`.
- `ArrowInterop.FromArrowTable` / `FromArrowArray` gain a branch. `UseZeroCopy` false is unchanged.
- `ColumnFilterHelper` concat else-branch throws instead of dropping an unknown storage. Today that branch is unreachable because only `ColumnStorage<T>` and `ChunkedColumn<T>` exist. After this change it is reachable only for a leased column mixed with a chunked column.
- `CreateZeroCopyPrimitive` still requires `ColumnStorage<T>`. Zero-copy re-export of a leased column still throws. Export tests stay green.
- Imported multi-chunk columns are not `ChunkedColumn<T>`. A later `ToArrowTable` with `PreserveChunkStructure` will not see those boundaries.
- Downstream readers of `storage.Data.Span` (`NivaraColumn` arithmetic, fused evaluator) see the aliased span. `AsWritableSpan` throws, so in-place writers that require a writable span fail loudly instead of copying.
- Tests: `ArrowZeroCopyTests`, `ArrowBulkImportTests`. Filter `FullyQualifiedName~Arrow` is the acceptance run.

## G1 grounding

Cleared with the decisions above. Microsoft Learn: `IMemoryOwner<T>` is single-owner, dispose or transfer, no finalizer; `MemoryManager<T>` is the type that backs `Memory<T>` with something other than a `T[]`; `MemoryPool<T>` rents a different buffer. Runtime source: `MemoryMarshal.Cast` is span-only; `AsMemory` does not change `T` and must not be written. `dotnet run -c Release --project tests/Nivara.SimdProbe -- tensor-api` (runtime 11.0.1) shows `Tensor<T>` has no `Span`/`Memory`/`AsSpan`, and the constructors used in this repo take a `T[]`. `TryGetReadOnlyTensorSpan` returns false. No new decision.

## Out of scope

Parquet zero-copy, dictionary and variable-binary import, chunk-wise kernels, aliasing null-bearing columns, a public storage plug-in, changing `ColumnStorage.Dispose`, pinning, and zero-copy re-export of a leased column.

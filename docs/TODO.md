# Plan: bulk-copy flat primitive Arrow import (#2077)

Branch: `khurram/2077`, off `main` (`e4fe14db`).

## GitHub issues log

- #2077 — bulk-copy flat primitive Arrow import (this plan).
- Deferred, not filed. The human asked to approve follow-ups before any new issue is opened:
  - `FromArrowArray<T>` still walks `ExtractValueFromArrowArray` per element. Out of scope for #2077.
  - `docs/plan/ARROW-REVIEW.md` still says import materialises element by element. That sentence becomes stale once this lands. The closed roadmap is not a backlog; do not edit it as one.

As each task executes, if deferred work appears, record it here. Do not open a GitHub issue until the human oks it.

## Problem

`ArrowInterop.FromArrowTable` still materialises flat primitive columns element by element. `ConvertArrowColumnToNivaraColumnTyped<T>` fills a `T[]` by calling `ExtractValueFromArrowArray<T>` per index. For `int`, the value-type switch then ignores that array and calls `ConvertArrowColumnToNivaraColumnInt`, which walks the column again and builds an `int?[]` before `NivaraColumn.CreateFromNullable`. Validity is already buffer-level through `ArrowValidityMask.ToNullMask`. The values path is the remaining cost.

This is a copy into Nivara-owned storage. It is not zero-copy. `ArrowConversionOptions.UseZeroCopy` stays export-only. Do not flip it, and do not advertise this path as zero-copy. Aliasing belongs to #2080.

## Policy (fixed by the issue; no new decision)

- Eligible types match export zero-copy: `byte`, `sbyte`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `float`, `double`, `Half`.
- `bool` stays off this path. Arrow packs bool values as bits.
- `string`, `char`, dates, decimals, dictionaries, lists, structs, `nint`, and `nuint` stay on the existing element path.
- Little-endian host only for the cast. If `BitConverter.IsLittleEndian` is false, keep the element path. Do not throw.
- Apply `ArrayData.Offset` in elements before the cast. The cast starts at `offset * sizeof(T)` in the values buffer.
- Null slots in the owned array are `default(T)`. Do not leave Arrow's undefined null slots in the owned array.
- `PreserveChunkStructure` uses the same bulk copy per chunk, then `ChunkedColumn<T>.FromChunkStorages`. It still copies. It does not alias.
- An ineligible type, a short buffer, a misaligned buffer, or a non-raw-primitive array never throws from this change. It keeps today's copying path.
- Do not add a memory-backed / leased storage type.
- Do not change the default of `PreserveChunkStructure` (false). `FromArrowTable_DefaultOption_FlattensToColumnStorage` must stay true.
- Do not touch Parquet or Arrow export.
- `FromArrowArray<T>` is out of scope.

## Proposed changes

### 1. Internal bulk-copy helper

In `src/Nivara.Extensions/IO/ArrowInterop.cs`, add an internal helper the tests can call. The importer is not `unmanaged`-constrained (`string` shares it), so a type switch casts the owned `T[]` to the concrete array and calls a constrained helper. That cast is a reference cast, not a copy.

```csharp
internal static bool TryCopyPrimitiveValues<T>(IArrowArray array, Span<T> destination) where T : unmanaged
```

Returns false, and does not throw, unless all of these hold:

- `BitConverter.IsLittleEndian`.
- `array.Data.DataType.TypeId` is the raw primitive for `T` (`Int32Type` / `ArrowTypeId.Int32` for `int`, `HalfFloatType` for `Half`, and the matching id for the other nine). Key this off `DataType` plus the values buffer, not `is Int32Array`.
- `Buffers` has a values buffer at index 1 (validity stays at index 0; that matches `CreateZeroCopyPrimitive`).
- `(long)array.Data.Offset * sizeof(T)` plus `destination.Length * sizeof(T)` fits in that buffer. Check with `long` so the multiply cannot overflow `int` before the comparison.
- The cast start is aligned to `sizeof(T)`. `offset * sizeof(T)` preserves alignment of the buffer start, so check the buffer start (or the sliced start; they agree). `byte` / `sbyte` always pass.

On success, slice the values `ReadOnlySpan<byte>`, `MemoryMarshal.Cast<byte, T>()`, and `CopyTo` the destination. Do not scrub nulls inside the helper. The caller owns the mask.

Microsoft Learn (`MemoryMarshal.Cast`, .NET 11): the cast is supported only on platforms that allow misaligned access, or when the block is aligned by other means. It throws `ArgumentException` only when `T` contains managed references, and `OverflowException` if the recast length would exceed `int.MaxValue`. It does not throw on a misaligned x64 span. The alignment check is ours, before `Cast`, so a misaligned buffer falls through instead of depending on the platform. `Half` is a 2-byte primitive (`BitConverter.GetBytes(Half)` returns length 2); confirm with a one-file probe before writing the `Half` arm.

### 2. Both import branches

`ConvertArrowColumnToNivaraColumnTyped<T>` (lines 1241–1356):

- Flatten path: one owned `T[]`. Copy each chunk straight into `owned.AsSpan(destOffset, chunkLength)`. One copy per values buffer, not a second concat.
- Preserve path (`PreserveChunkStructure && chunkCount > 1`): the same helper per non-empty chunk, then `ChunkedColumn<T>.FromChunkStorages`. Do not change the one-chunk collapse.
- Keep `ArrowValidityMask.ToNullMask(validity, chunk.Data.Offset, mask)`. Do not reintroduce a per-element validity loop.
- After a successful copy, write `default(T)` where the mask bit is set. Arrow null slots are undefined; today's `new T[]` left them as `default(T)`, and tensor views depend on that.
- An empty validity buffer means all-valid (`ToNullMask` clears). Allocate no mask. A present bitmap that decodes to all-false is also dropped. Do not trust `NullCount` (`-1` means unknown).
- Wrap with `ColumnStorageFactory.CreateFromOwnedArray`. Do not use `Create(span, mask)` — that copies again via `ToArray()`.
- If the helper returns false, keep the existing element loop. Eligible types that fall through still go through `CreateFromOwnedArray`. They must not re-enter the `T?[]` switch.

### 3. Delete the second `int` walk

`ConvertArrowColumnToNivaraColumnInt` has one caller: the value-type switch at line 1323. Remove the eleven eligible arms from that switch and delete the method. `CreateNullableColumn<T>` stays for `bool`, `DateTime`, `nint`, `nuint`, `char`, `DateOnly`, `TimeOnly`, `Guid`, `DateTimeOffset`, and `TimeSpan`. `ExtractValueFromArrowArray<T>` stays for those types and for the eligible fallback.

`Column` (`Apache.Arrow` 23) accepts `IList<IArrowArray>`, so a test double whose `Data` is a real `Int32Type` `ArrayData` can go through `FromArrowTable`. `ExtractValueFromArrowArray` only handles concrete Arrow classes, so a fallback throws `UnsupportedTypeException`. That is the "no `GetValue`" pin.

## Blast radius

- `src/Nivara.Extensions/IO/ArrowInterop.cs` — `FromArrowTable` → `ConvertArrowColumnToNivaraColumn` → `ConvertArrowColumnToNivaraColumnTyped<T>`. Export (`ToArrowTable`, `CreateZeroCopyArrowArray`) is not on this path.
- `ArrowValidityMask.ToNullMask` — call only. Do not redesign.
- `ColumnStorageFactory.CreateFromOwnedArray` — already visible to `Nivara.Extensions` (`InternalsVisibleTo`). No signature change.
- `ChunkedColumn<T>.FromChunkStorages` — already the preserve-path constructor. No signature change.
- Public surface: no signature change. `UseZeroCopy` docs and behaviour stay. Package validation should not move.
- `FromArrowArray<T>` is a separate element walk and is not changed. Existing series tests must stay green because that path is untouched.
- Tests that cover the changed path: `ArrowInteropTests`, `ArrowValidityInteropTests`, `ArrowExtendedDomainRoundTripTests` (`RoundTrip_HalfColumn_PreservesValuesAndNulls`), `ChunkedArrowRoundTripTests` (`FromArrowTable_DefaultOption_FlattensToColumnStorage` must stay true), `ArrowZeroCopyTests` (must still pass unchanged), `ArrowInteropBufferValidityTests`.
- `docs/TODO.md` is excluded from the snippet/citation scan (`DocSnippetExtractor.ScanExcludedDocuments`). Adding it does not move `DocsCoveragePins`. No reader-facing doc citation is added, so the pins should not move. Re-check at G2.

Relationship index was empty when this plan was written (indexing stuck at 95%). The single caller of `ConvertArrowColumnToNivaraColumnInt` was confirmed by reading the method, not by the call graph. Re-check with code-memory during G1; if a second caller appears, stop and amend.

## Verification

Ask before `dotnet test` unless the human has already authorised the run. The human authorised the post-PR Arrow filter; still ask if a run is needed before that point and the authorisation does not cover it.

- `dotnet build Nivara.slnx -c Release` after the implementation commit.
- `dotnet format Nivara.slnx whitespace` on the touched files before the implementation commit.
- After the PR exists: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Arrow"`.
- Do not start the full suite unprompted.

## Tests

New fixture `tests/Nivara.Tests/IO/ArrowBulkImportTests.cs`. NUnit 4. Names are `Method_Scenario_ExpectedBehavior`. No `[TestCase]`.

- Null-free, all-null, mixed, non-zero `ArrayData.Offset`, and multi-chunk imports match the pre-change values and null masks, including `Half`. Null slots are `default(T)` even when the Arrow buffer holds a sentinel. The column indexer returns the stored slot, so this is observable.
- An all-null column with a short values buffer still imports through the fallback and does not throw.
- `PreserveChunkStructure: true` keeps one Nivara chunk per non-empty Arrow array for a multi-chunk column. Values and nulls match the flatten path.
- `UseZeroCopy: true` on `FromArrowTable` still copies: mutate the Arrow buffer after import and the column must not change.
- `string`, `bool`, and `DateTime` still import and round-trip.
- Helper pins: offset copy, short buffer returns false, misaligned buffer returns false, wrong `DataType` returns false. A custom `IArrowArray` whose `Data` is a real int values buffer, and whose value accessor throws, must import successfully.
- `int` does not allocate `int?[]`: assert `ConvertArrowColumnToNivaraColumnInt` is gone, and add a `[Category("Performance")]` bound on `GC.GetAllocatedBytesForCurrentThread` for a large null-free `int` import. Allocation tests need that category.

## Planned commits

1. `docs: plan bulk-copy Arrow import in TODO.md` — this file.
2. `Copy flat primitive Arrow values in one buffer pass` — helper, both import branches, delete the `int?[]` walk, tests.

A fix commit is added only if review or the Arrow filter finds a real gap. Do not bundle an unrelated doc-claim edit into these commits.

## Grounding note

G1 runs after this commit and before implementation. Official .NET 11 docs already read: `MemoryMarshal.Cast<TFrom,TTo>(ReadOnlySpan<TFrom>)` reinterprets bytes and is endian-sensitive; misaligned use is unsupported unless the platform allows it; `BitConverter.IsLittleEndian` is the host check; `BitConverter.GetBytes(Half)` is a 2-byte conversion. A compile probe must still prove `MemoryMarshal.Cast<byte, Half>` round-trips before the `Half` arm is written. If that probe fails, stop and amend this plan rather than relaxing the `Half` acceptance criterion.

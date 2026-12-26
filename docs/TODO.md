# Close the zero-copy import gaps on PR #2095

Continue on `khurram/2080`. Do not file GitHub issues.

## GitHub issues log

- (none — the human asked to fix these on this branch instead of filing them)

## Gaps

1. Arrow 23 `ArrowStreamReader` uses `NativeMemoryManager` behind a handle-less `ArrowBuffer`. `Retain()` does not keep that manager alive. Copy the exact logical slice into a `byte[]` we own, lease that copy, and record diagnostics as `copied` rather than `alias`. The column must still read after the reader is disposed. A `byte[]` buffer that is longer than the slice still throws. Do not alias a prefix.
2. Zero-copy re-export of a leased column. `CreateZeroCopyPrimitive` must share the leased values buffer, not require `ColumnStorage<T>`.
3. `PreserveChunkStructure` export must see `LeasedArrowChunkStorage<T>` and emit one array per chunk.
4. Drop the `ReadOnlyMemory<byte>._object` reflection. Use `MemoryMarshal.TryGetArray` and `TryGetMemoryManager`. Arrow 23 has no public "Retain leases this buffer" API, so the private `_handle` field remains the discriminator for a custom `IMemoryOwner<byte>` lease. That is the path the retain-missing test proves.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Arrow"`
- Docs pin fixture if prose changes. No new `File.cs::Symbol` citations.

## G1

`MemoryMarshal.TryGetArray` and `TryGetMemoryManager<T, TManager>` are public (runtime `MemoryMarshal.cs`). `NativeMemoryManager` is public in `Apache.Arrow.Memory`. No new decision: the human asked for the owned copy of unleasable native buffers, re-export, and chunk export.

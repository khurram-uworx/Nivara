# Cover public SilkRuntime download round-trips (#2050 follow-up)

Branch: `khurram/2050`. Update existing PR #2057. Do not open a new issue. Do not change product code.

## GitHub issues log

- [x] #2050 — internal `DownloadSByte` / `DownloadByte` contract (already on this branch).
- No new issue. The human asked to close the public-download gap on this branch instead of filing it.

## Problem

`SilkRuntime.Download`, `DownloadInt`, and `DownloadUshort` are public and have production callers (analytics, weight export, trainers). None has a dedicated round-trip. They are only exercised as a side effect of kernel results, which do not pin the sign bit or the high bit.

`DownloadBFloat16` is the same gap. It is a `MemoryMarshal.Cast` over `DownloadUshort`, and production export uses it (`SilkBertWeights.ExportCore`, `SilkLayaHeadWeights.ExportCore`, `SilkLoraDecodeOps.MergeTransposedWeightBf16`). Leaving it out recreates the gap one method over. It is in scope for that reason.

Zero-count reads and forced OpenCL error paths stay out of scope. They are driver-sensitive and were not the gap the human asked to close.

## Proposed changes

Add tests to `tests/Nivara.Tests/Gpu/SilkRuntimeTests.cs`. Same GPU skip as the existing tests (`SilkTestGuards.IgnoreIfNoGpu`). No production change.

- `Download_RoundTripPreservesBits`: upload floats whose bits include `-0`, a negative, `+0`, and a NaN payload. Assert `BitConverter.SingleToInt32Bits`, not `Is.EqualTo` (`-0` compares equal to `+0`, and NaN compares unequal to itself).
- `DownloadInt_RoundTripSignBoundary`: `int.MinValue`, `-1`, `0`, `1`, `int.MaxValue`. `Is.EqualTo` is exact for `int`.
- `DownloadUshort_RoundTripHighBit`: `0`, `1`, `0x8000`, `0xFFFF`. `Is.EqualTo`.
- `DownloadBFloat16_RoundTripMatchesUshortBits`: build values with `BitConverter.UInt16BitsToBFloat16` for `0x0000`, `0x8000`, `0x3F80`, `0xFF80`. Upload through `Upload(ReadOnlySpan<BFloat16>)`. Assert `DownloadBFloat16` bits via `BitConverter.BFloat16ToUInt16Bits`, and assert `DownloadUshort` on the same buffer returns those bits. That is the signed-storage / unsigned-read sibling of the byte test.

Allocation: `Allocate` for floats, `AllocateBytes(count * sizeof(int))` for ints, `AllocateUshort` / `AllocateBFloat16` for the narrow buffers. `Release` in a `finally`.

A private skip helper is fine if it keeps the new tests from copying the construct/skip block. Do not restyle the two existing tests unless the helper replaces that block cleanly.

## Blast radius

- Test file only: `tests/Nivara.Tests/Gpu/SilkRuntimeTests.cs`.
- Symbols called, not changed: `Download`, `DownloadInt`, `DownloadUshort`, `DownloadBFloat16`, the matching `Upload` overloads, `Allocate` / `AllocateBytes` / `AllocateUshort` / `AllocateBFloat16`, `Release`.
- Downstream production callers are unaffected.
- No docs, citations, ADR, or public API change. `docs/TODO.md` is scan-excluded. `DocsCoveragePins` does not move.

## Verification

- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkRuntimeTests"`
- Full suite not run. The human asked to update PR #2057, so the targeted run is the PR test plan.

## Planned commits

1. `docs: plan public Silk download round-trips in TODO.md`
2. `Cover SilkRuntime float, int, ushort, and BFloat16 download round-trips`
3. `docs: remove TODO.md — plan executed` after G2.

## Reminder

Deferred work outside this plan is reported to the human, not filed, unless it is a real defect found while executing.

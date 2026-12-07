# Plan: Issue #1725 — evaluate memory-mapped/file-backed optimizations for Nvz/Npz readers

## Problem

Issue #1725 asks to evaluate whether the memory-mapped/file-backed span approach used by `SafeTensorsReader.WithMappedFile<TResult>` is useful for:

- **Nvz** (reads manifest + blocks via streams; sometimes buffered). Identify hot paths where mapping payload sections may help.
- **Npz** (ZIP/`ZipArchive` over streams). Note tradeoffs; unlikely drop-in fit.
- Whether a shared abstraction is worth it (likely not for Npz/Zip; maybe narrow cases for Nvz).

Constraints from the issue: evaluation/follow-up only; record conclusions; avoid speculative refactors without measurements.

## Grounding / evidence (G1)

- Reference pattern: `src/Nivara/IO/SafeTensorsReader.cs::WithMappedFile<TResult>` maps the whole file read-only, acquires a pointer, passes `ReadOnlySpan<byte>` over the real file length (rejects >2 GB). `Read<T>` slices per tensor from the mapped span (no full-file `byte[]`, no per-tensor seek/read).
- Nvz format/path: `NivaraNvzReader.Read/ReadAsync` (`src/Nivara/IO/NivaraNvzReader.cs`) reads manifest then block-by-block via `NvzFormat.ReadBlock/ReadBlockAsync` (`src/Nivara/IO/NvzFormat.cs`), which seeks, allocates a stored `byte[]`, reads exactly, verifies CRC over the span/bytes, then `Decompress` (for `none` returns a copy; for brotli decompresses). Non-seekable streams are fully buffered first. `NvzLazySource` (`src/Nivara/IO/NvzLazySource.cs`) reopens the file and re-reads/re-validates the manifest on every `Execute`/`ReadChunk`/async variant (scan hot path). Default Nvz compression is Brotli (`NivaraWriteOptions.Compression`).
- Npz path: `NivaraNpzReader` (`src/Nivara/IO/NivaraNpzReader.cs`) reads via `ZipArchive` over streams; each column is a deflated `.npy` entry (`NivaraNpzWriter` creates entries with `CompressionLevel.Optimal`). Payload bytes are read exactly then decoded element-wise; null masks are separate entries.
- Related span-based block read exists: `NivaraArtifactFormat.ReadBlock(ReadOnlySpan<byte> payload, ...)` (`src/Nivara/AutoDiff/Serialization/NivaraArtifactFormat.cs`) slices/validates/decompresses from an in-memory payload span (used by ModelSerializer/LoraAdapterIO) — a different acquisition model than Nvz stream-seek.
- microsoft-learn grounding: memory-mapped files (`MemoryMappedFile.CreateFromFile`, `CreateViewAccessor`, `SafeMemoryMappedViewHandle.AcquirePointer`) are appropriate for random-access reads over file-backed data; the view/span lifetime must outlive reads and the mapped length/capacity must be handled carefully (SafeTensors already uses the file-length pattern). Not a fit for non-seekable streams or compressed ZIP entry payloads that require decompression streams.

## Proposed changes

1. **No production refactor** (issue requires measurements before speculative refactor). Record conclusions based on code evidence + measurements.
2. **Add a reusable measurement harness** in `tests/Nivara.PerformanceTests` (follows existing `--safetensors-mmap` pattern):
   - New `NvzReadBenchmark.cs` with a `--nvz-read [<temp-dir>]` mode.
   - Generates representative frames (numeric + string + nullable columns, multiple row groups) and writes `.nvz` in `none` and `brotli` compression, plus `.npz`.
   - Measures (alternating, warmed): full `LoadNivara` (file path), lazy `ScanNivaraAsQueryFrame` + chunked `ReadChunk` over all row groups (reports per-chunk reopen/manifest cost), and `LoadNpz`. Reports per-round ms and managed-heap high-water (GC sampler, same style as `SafeTensorsLoadBenchmark`).
   - Wire in `Program.cs` args/help and document in `tests/Nivara.PerformanceTests/README.md`.
3. **Run the benchmark** (Release) and capture numbers for the issue/PR record.
4. **Record conclusions on issue #1725** (gh comment) covering Nvz fit/limits, Npz non-fit/tradeoffs, shared-abstraction verdict, and next measurement-backed step.

## Blast radius

- New: `tests/Nivara.PerformanceTests/NvzReadBenchmark.cs`.
- Edited: `tests/Nivara.PerformanceTests/Program.cs`, `tests/Nivara.PerformanceTests/README.md` (add mode).
- No `src/` changes, no public API changes, no docs citation changes, no DocsCoveragePins impact expected.

## Verification

- `dotnet format Nivara.slnx whitespace` before commits.
- `dotnet build tests/Nivara.PerformanceTests/Nivara.PerformanceTests.csproj -c Release` (harness compiles).
- Run `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --nvz-read` (explicitly requested by user) to capture measurements.
- Targeted regression sanity (no src changes, but confirm): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NvzRoundTrip|FullyQualifiedName~NvzScanAndCorruption|FullyQualifiedName~NpzRoundTrip"` (ask/explicit confirmation as per user request).
- Review docs coverage pins only if docs changed (none planned).

## Planned commits

1. `docs: plan #1725 nvz/npz mmap evaluation in TODO.md`
2. `test: add nvz/npz read benchmark harness for #1725`
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1725 — Evaluate memory-mapped/file-backed optimizations for Nvz/Npz readers (this task; record conclusions on issue)

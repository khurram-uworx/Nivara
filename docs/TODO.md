# Plan: IO P4 — .nvr v1 frame writer/reader + lazy scan (#1690)

Branch: `khurram/1690` (confirmed by human). Base: `main`.
Issue: #1690 (OPEN, milestone 1.5.7). Blocker #1689 (P0 spec) is **CLOSED** and locked in `docs/plan/IO.md` §4 (P0 LOCKED 2026-12-07).

## Problem

Nivara has Parquet/Arrow/CSV/JSON interop but no Nivara-native durable frame format. Parquet is a foreign type system and had a nullable-value-type null issue (#1695, fixed in P1). A canonical `.nvr` frame format provides exact schema/null/type round-trip, BCL-only persistence, and a Nivara-semantic path for large frames.

#1690 asks for: `.nvr` v1 writer/reader (sync + async + stream), options, schema validation, required v1 types, null masks, strings, chunked row groups, per-column compression (BCL-only), `ScanNivaraAsQueryFrame` (lazy, schema validated early, scan errors with source/operation context), tests, and docs/code-example entry if public API is added.

## Grounding (G1)

- **Spec authority:** `docs/plan/IO.md` §4.0–4.2, §4.5, §4.6, §9 (locked). No re-litigation.
- **BCL (microsoft-learn MCP, verified):** `System.Buffers.Binary.BinaryPrimitives` LE read/write (`ReadUInt64LittleEndian`/etc., .NET 11); `System.IO.Stream.ReadExactly(Span<byte>)` / `ReadExactly(byte[],int,int)` (throws EndOfStreamException) available; `System.IO.Compression.BrotliStream` read/write/decompress available. These cover envelope/offset/block I/O and brotli compression.
- **CRC32C:** `System.IO.Hashing.Crc32` is a NuGet package (NOT in-box) — P0 §4.1 locks: implement a small internal CRC32C (table-driven, Castagnoli 0x1EDC6F41) in the owning core IO component with test vectors; no third-party dep. I will place it internal in Extensions.IO (owning frame component) with known test vectors.
- **Codebase navigation (code-memory MCP):** confirmed existing patterns to mirror:
  - `Nivara.IO.NivaraFrameIOExtensions` (`src/Nivara.Extensions/IO/NivaraFrameIOExtensions.cs`) — Parquet fluent API (arg validation + delegate). New Nivara methods added here (P0-locked names/placement).
  - `Nivara.IO.NivaraParquetReader` (`src/Nivara.Extensions/IO/NivaraParquetReader.cs`) — static reader home with `ScanAsQueryFrame` => `new QueryFrame(new ParquetLazySource(...))`; read/scan/stream patterns.
  - `Nivara.IO.ParquetLazySource` (`src/Nivara.Extensions/IO/ParquetDataSource.cs`) — `IQuerySource` lazy source: `Lazy<Schema>`, `IsLazy`, `CanReadInChunks`, `ReadChunk/ReadChunkAsync` map to row groups, EOF => empty dict, `ObjectDisposedException.ThrowIf`, context-rich errors (`DataSourceException`/NivaraIOException), disposal.
  - `Nivara.IO.Json.ScanAsQueryFrame` (`src/Nivara/IO/JsonExtensions.cs`) — public scan surface + dispose/handle contract documented.
  - `Nivara.IO.ArrowValidityMask` (`src/Nivara.Extensions/IO/ArrowValidityMask.cs`) — reference for bit-packed LSB-first validity, `1=valid` polarity (Arrow). `.nvr` uses same on-disk polarity; conversion is boundary-only (core stays ADR-007 byte-wise `true=null`).
  - `IQuerySource` (`src/Nivara/Query/IQueryInterfaces.cs`) — chunking contract (`ReadChunk`/`ReadChunkAsync`, empty chunk at EOF terminates `ToAsyncEnumerable`).
  - `ColumnStorage<T>` (`src/Nivara/Storage/ColumnStorage.cs`) — `AsSpan()`, `NullMask`/`NullMaskMemory`/`HasNulls`/`Length`/`Slice`; `ColumnStorageFactory.CreateFromOwnedArray<T>`; `NivaraColumn<T>.Create*` (`CreateFromOwnedArray`, `CreateFromOwnedArrays`, `CreateFromSpans`, `Create`, `CreateFromNullable`).
  - `Nivara.IO.TypeMapper` (`src/Nivara.Extensions/IO/TypeMapper.cs`) — type-mapping reference (Arrow/Parquet oriented); `.nvr` gets its own P0-locked type-code map (spec table is authority).
  - Core IO exceptions: `NivaraIOException`, `DataSchemaValidationException`, `DataCorruptionException`, `UnsupportedTypeException` (`src/Nivara/IO/IOExceptions.cs`).

## Proposed changes (with shape)

### 1) Options (Extensions.IO, P0-locked names/placement)
- `src/Nivara.Extensions/IO/NivaraWriteOptions.cs` (`NivaraWriteOptions`)
  - `Compression` (enum/string mapped to `none|brotli`; default brotli), `CompressionLevel` (`System.IO.Compression.CompressionLevel`, default `SmallestSize` per P0), `RowGroupRows` (int, default 10000), `ChecksumOnWrite` (bool, default true). Validate >0 row group rows.
- `src/Nivara.Extensions/IO/NivaraReadOptions.cs` (`NivaraReadOptions`)
  - `VerifyChecksums` (bool, default true), `SelectedColumns` (`IReadOnlyList<string>?`, optional).

### 2) Format internals (Extensions.IO, BCL-only)
- `src/Nivara.Extensions/IO/NvrFormat.cs` (internal)
  - constants: magic/format kind version (`format="nivara"`, `kind="frame"`, version 1), default row group 10000.
  - `NvrCompression` enum/value mapping (`none`, `brotli`).
  - type-code map: CLR type <-> locked typeCode string (v1 set per §4.2 table) + encode/decode helpers; reject unsupported with `UnsupportedTypeException` (actionable suggestions).
  - manifest POCOs for JSON (System.Text.Json): `NvrManifest` (format,kind,version,createdBy?,rowCount,rowGroups,columns), `NvrColumnDef`, `NvrRowGroupDef`, `NvrRowGroupColumnDef`, `NvrBlockRef` (offset,length,encoding,compression,checksum). Strict validation on read.
  - CRC32C (Castagnoli) internal implementation (table-driven) + hex encode/decode (lowercase). No package.
  - validity packing helpers for `.nvr` boundary (bit-packed LSB-first, 1=valid,0=null; absent when no nulls; writer must not emit all-valid). Can reuse/parallel ArrowValidityMask logic but keep `.nvr` semantics explicit.
  - block read/write helpers: read exact bytes, verify length/checksum, decompress (none/brotli) before use; write block (optional compress) + checksum over stored bytes.

### 3) Writer
- `src/Nivara.Extensions/IO/NivaraNvrWriter.cs` (static, public/internal as needed; public API is via extensions)
  - `WriteNivara`/`WriteNivaraAsync` for file+stream.
  - Validate args/options/schema (supported type codes, row counts consistent, non-UTC DateTime rejected on write per spec, selected option values valid).
  - Build row groups (default 10000, last shorter). For each column chunk: encode value block per type; encode validity block only when nullable AND has null (convert ADR-007 null mask -> 1=valid bitmap); strings => offsets (`u32` when total < 4GiB else `u64`, monotonic, sentinel) + UTF-8 bytes; null string rows => validity null and length 0.
  - Deterministic fixed-width null slots: zero-fill.
  - Per-block compression/checksum per options; manifest JSON (UTF-8) + u64le headerLength + payload.
  - Sync wrappers or direct sync; async honors CancellationToken.

### 4) Reader / Scan
- `src/Nivara.Extensions/IO/NivaraNvrReader.cs` (static)
  - `ReadNivara`/`ReadNivaraAsync` (file/stream) + `ScanNivaraAsQueryFrame(string filePath, NivaraReadOptions? options = null)`.
  - Read header (u64le length), manifest JSON; validate envelope (format/kind/version/required fields/offsets/lengths/checksums/type codes) with actionable fail-fast errors including format/kind/version when known.
  - Reconstruct `Schema` (ordered). Apply `SelectedColumns` (validate names exist? fail clearly) for projection.
  - Eager read: read all row groups, decode blocks (verify checksum -> decompress -> decode), assemble columns/frames.
  - Scan: `ScanNivaraAsQueryFrame` returns `new QueryFrame(new NvrLazySource(...))` (mirrors Parquet).

- `src/Nivara.Extensions/IO/NvrLazySource.cs` (sealed, `IQuerySource`)
  - Validates manifest/schema early in constructor/factory (before streaming). Stores file path + manifest + options.
  - `IsLazy=true`, `CanReadInChunks=true`, `EstimatedRowCount` from manifest.
  - Chunk index maps to row group index (like Parquet); `chunkSize` advisory (row-group granularity). EOF/out-of-range => empty dict.
  - Read row group on demand (only selected columns), verify checksum before decompress/use, decode to `IColumn`s; errors wrapped with source/path + operation context (`NivaraIOException`/`DataSourceException` as appropriate; preserve scan-error context per issue/AGENTS).
  - Disposal: dispose held file/stream resources; `ObjectDisposedException.ThrowIf` guards.

### 5) Public extensions (P0-locked)
- Modify `src/Nivara.Extensions/IO/NivaraFrameIOExtensions.cs` to add:
  - `SaveNivara(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null)`
  - `SaveNivaraAsync(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)`
  - `SaveNivaraToStream(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null)`
  - `SaveNivaraToStreamAsync(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)`
  - `LoadNivara(string filePath, NivaraReadOptions? options = null)` / `LoadNivaraAsync(...)`
  - `LoadNivaraFromStream(Stream stream, NivaraReadOptions? options = null)` / `LoadNivaraFromStreamAsync(...)`
  (match existing arg validation style; XML docs.)

### 6) Tests (`tests/Nivara.Tests/IO/`)
- `NvrRoundTripTests.cs` (or focused files) covering:
  - round-trip per supported dtype (all locked type codes) preserves schema, column order, row count, values, null masks.
  - nullable value types (including the case called out by AGENTS/plan) — mixed null/non-null, all-null, no-null.
  - strings (null != empty, unicode), DateTime UTC + non-UTC write rejected, DateTimeOffset, decimal, Guid, char, Half, TimeSpan.
  - empty frame / zero-row, single row, sliced columns, chunked/multi-row-group frames.
  - sync/async/stream overloads; async honors cancellation.
  - ScanNivaraAsQueryFrame lazy/scan behavior, schema validated early, selectedColumns projection, scan errors include source/operation context, handle released on dispose (mirror ScanAsQueryFrameHandleTests pattern).
  - corrupt/invalid: bad magic/header, unsupported version/kind, bad checksum, truncated block, invalid offsets/lengths, unsupported type code, malformed manifest, non-monotonic offsets, null string with non-zero length.
  - deterministic: no all-valid validity block emitted.

### 7) Docs
- Update `docs/AGENT-CODE-EXAMPLES.md` if public API added (yes). Add Nivara frame save/load/scan example.
- Check `DocsCoveragePins` / citation counts only if docs/citations change; AGENT-CODE-EXAMPLES is in docs (gated?) so snippet gate applies.

## Blast radius

- **New files (Extensions.IO):** `NivaraWriteOptions.cs`, `NivaraReadOptions.cs`, `NvrFormat.cs` (internals: manifest/type/CRC/validity/block helpers), `NivaraNvrWriter.cs`, `NivaraNvrReader.cs`, `NvrLazySource.cs` (names may be consolidated if cleaner, but keep responsibilities separated). All BCL-only.
- **Modified files:** `src/Nivara.Extensions/IO/NivaraFrameIOExtensions.cs` (add Save/Load Nivara methods; existing Parquet/Arrow methods untouched). Possibly `docs/AGENT-CODE-EXAMPLES.md` (example). `docs/TODO.md` (this plan; removed at G2).
- **No core type/behavior changes expected.** Uses existing `NivaraFrame`, `IColumn`/`NivaraColumn<T>`, `ColumnStorage<T>`, `ColumnStorageFactory`, `Schema`, `QueryFrame`, `IQuerySource`, IO exceptions.
- **No Parquet/Arrow/CSV/JSON behavior changes.**
- **Downstream dependents:** only new API consumers. Existing tests unaffected.
- **Tests covering area:** `tests/Nivara.Tests/IO/*` (Parquet/Arrow/CSV/JSON/ScanAsQueryFrameHandleTests/LazyDataSourceTests) remain green; new NVR tests added.

## Verification steps

- (Ask before running) targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.IO.Nvr"`
- (Ask before running) relevant IO regressions if needed: `--filter "FullyQualifiedName~Nivara.Tests.IO.Parquet|FullyQualifiedName~Nivara.Tests.IO.ScanAsQueryFrameHandleTests|FullyQualifiedName~LazyDataSourceTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- If docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running) and review DocsCoveragePins arithmetic.
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits (logical units)

1. `docs: plan NVR v1 frame format in TODO.md` (this file)
2. `feat(io): add NVR format options and internal format primitives` (options + type codes + manifest model + CRC32C + validity/block helpers) — includes unit-level tests for CRC/validity/type mapping as needed.
3. `feat(io): add NVR frame writer` (writer + extension Save* methods) — with round-trip/write tests.
4. `feat(io): add NVR frame reader and lazy scan` (reader + ScanNivaraAsQueryFrame + lazy source + extension Load*/scan) — with read/scan/corrupt tests.
5. `docs: add NVR IO example` (AGENT-CODE-EXAMPLES + pin adjustments if required)
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commits may be split/merged if a smaller logical boundary is clearer; each will be verified before commit.)

## GitHub issues log

- [ ] (none yet) — create issues immediately if deferred work/concerns discovered during execution.

## G1 decision/red-flag check

- No unresolved spec decision: #1689/P0 is locked; P1 complete.
- Placement/name: follow P0 §4.5 (Extensions.IO, `NivaraFrameIOExtensions` + `NivaraNvrReader`/reader static home for `ScanNivaraAsQueryFrame` mirroring `NivaraParquetReader`). This is consistent with P0.
- CRC32C location: P0 says "owning core IO component"; placing internal implementation in Extensions.IO keeps it near the frame format and avoids core churn. No new package. If reviewer prefers core, move is trivial (internal). 
- Options surface matches P0 exactly (no extra `ValidateSchema` option added; schema is always validated per P0 fail-fast rules).
- `SelectedColumns` read/scan behavior: P0 states "selectedColumns? optional" in options; implementation will project columns (and validate requested names) — consistent with Parquet reader options.
- Red flag to watch: DateTime Kind handling (spec requires reject non-UTC on write; read materializes UTC). Will enforce.
- Red flag to watch: null-mask polarity inversion is boundary-critical (core true=null; disk 1=valid). Tests will pin.
- No assumption requiring human decision identified before implementation. Blast radius is limited to new IO files + one extension class + tests/docs.

## Deferred-work reminder

As each task executes, if I find deferred work or a concern (outside this plan), I will create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. I will not hold it in memory.

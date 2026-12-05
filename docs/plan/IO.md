# Nivara I/O & Serialization Plan (frames, weights, models)

**Status:** proposal (discussion captured 2026-12-05) · **Scope:** durable serialization for `NivaraFrame` and for AutoDiff model/weight/checkpoint state; interop formats (NPZ, SafeTensors, Arrow/Parquet) and VectorData integration. **Related:** `docs/ARROW.md` (if present), `docs/SAFETENSORS.md`, `docs/AUTODIFF.md`, `docs/STREAMING.md`, `docs/adr/001-autodiff-nonnullable-domain.md`, `docs/adr/007-byte-wise-null-mask-fast-path.md`, `docs/adr/012-native-training-mixed-precision-contract.md`, AGENTS.md “Known Issues & Follow-ups”.

This plan answers: *how should Nivara persist frames and trained weights/networks with a proper, versioned, compressed format that preserves Nivara semantics?*

## 1. Problem / current state

The type is `NivaraFrame` (`src/Nivara/NivaraFrame.cs`). I/O today is split by the repo rule (core dependency-free; third-party deps in `Nivara.Extensions`):

| Surface | What exists | Notes |
| --- | --- | --- |
| Frame / tabular | Parquet read/write + lazy scan (`src/Nivara.Extensions/IO/NivaraParquetReader.cs`, `NivaraParquetWriter.cs`, `Parquet*Options.cs`, `NivaraFrameIOExtensions.cs`); Arrow interop (`ArrowInterop.cs`, export-only zero-copy opt-in); CSV (`Csv*`, Extensions); JSON (`src/Nivara/IO/Json*`, core/BCL) | Parquet is ecosystem interop, not Nivara-native. AGENTS tracks: “Parquet round-trip: nullable value type null preservation may degrade — investigate (high priority).” Type mapping/null-mask/row-group semantics are foreign-format constraints. |
| Weights / training | `ModelSerializer` (`src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`) = versioned JSON + base64 binary payloads (`nivara-training-v1`) for model state, checkpoints, optimizer state, mixed-master/native roles (`Checkpoint.cs`); `LoraAdapterSerializer` similar JSON | Portable but makeshift for large tensors: base64 ~33% expansion, whole JSON DOM in memory, no compression, no mmap/streaming, bespoke per-serializer shape. |
| Weight interop | `SafeTensorsLoader` (`src/Nivara.Extensions/AI/SafeTensorsLoader.cs`) is read-only (memory-mapped, per-tensor on-demand, dtype translation) | No SafeTensors writer; no general Nivara tensor-bundle writer. |
| Other | ML.NET `SaveModel` / Silk adapter bundles / custom paths | Ad hoc, not a unified persistence story. |

Gaps: no Nivara-native frame format; no compressed binary round-trip that preserves Nivara null/schema semantics; no efficient binary checkpoint/weight container; no SafeTensors write path.

## 2. Goals / non-goals

### Goals
- A **canonical, versioned, self-describing** Nivara frame format with exact round-trip of Nivara semantics (schema, column order, types, null masks, row count).
- **Columnar, contiguous, zero-copy-friendly** layout aligned with `ColumnStorage<T>` (`T[]` + optional null mask) and unmanaged block copy (`MemoryMarshal`) where safe.
- **Compression** (per-column/block) with BCL codecs; no mandatory third-party dependency for the canonical format.
- **Large-data support**: chunked/row-grouped blocks, streaming write/read, and lazy scan (`ScanAsQueryFrame`) consistent with existing lazy I/O.
- A **proper weight/model persistence** path: binary (no base64 JSON bloat), supports `StateDict`, checkpoints (epoch/loss/optimizer state), and mixed-precision/native-role metadata (ADR-012 / `Checkpoint<T>`).
- Clear **interop** story: keep Parquet/Arrow/CSV/JSON; add NPZ and SafeTensors where they fit.

### Non-goals (v1)
- Pickle-like arbitrary object graph serialization or executable payloads.
- Replacing Parquet/Arrow for ecosystem interchange.
- Making VectorData a storage format for frames/weights (see §4.5).
- Memory-mapped compressed format in v1 (compression and mmap are in tension; pick one per mode).

## 3. Constraints / invariants (from codebase)

- **Dependency rule:** core stays dependency-free; third-party dependencies in `Nivara.Extensions` (AGENTS). BCL `System.IO.Compression` (Brotli/Deflate/GZip/ZLib/Zstandard on .NET 11) is acceptable in core.
- **Null semantics:** Nivara uses explicit null masks (ADR-001/007). Byte-wise `ReadOnlySpan<bool>` is canonical in core; bit-packed validity is a boundary encoding. On-disk format must round-trip nulls exactly (including the known Parquet nullable-value-type case).
- **Type system:** `ColumnStorageFactory.IsVectorizable<T>()` / `TypeMapper` define supported scalars. Unsupported types must fail with clear errors (same posture as Arrow/Parquet).
- **Immutability:** deserialized columns/frames follow normal Nivara immutability/ownership rules; no writable view over immutable storage.
- **Streaming:** align with `NivaraExecutionContext`/chunked execution model (`docs/STREAMING.md`); lazy sources validate schema early and surface scan errors with context (AGENTS I/O guidance).
- **Public surface:** keep small; add public APIs only for real consumers; XML docs required for public APIs (AGENTS).

## 4. Options considered

### 4.1 NumPy `.npz` (suggested)
- **What it is:** ZIP of `.npy` entries (header + raw typed array bytes). Implementable with BCL `ZipArchive`.
- **Pros:** simple; Python/NumPy interop; natural for numeric arrays/tensors; ZIP compression available.
- **Cons as canonical NivaraFrame format:** no standard frame schema (names/order/type-nullability metadata) beyond entry names; null masks are non-standard (needs sidecar convention such as `col.__nullmask`); .NET strings do not map cleanly to NumPy unicode/bytes dtypes; no row-group/chunk semantics; NumPy-dtype-centric, not Nivara-type-centric.
- **Verdict:** good **interop** format (numeric frames/tensors, “take this to NumPy”); not sufficient as the canonical Nivara frame format.

### 4.2 Native Nivara container (proposed canonical) — `.nvr` (name TBD)
- **What it is:** versioned binary container: magic + header/manifest + column blocks (values + optional validity) + optional footer/checksum.
- **Pros:** exact Nivara semantics; per-column compression; chunked row groups; fast unmanaged block path; BCL-only; versioned/evolvable.
- **Cons:** Nivara-specific (no ecosystem reader by itself); requires a small spec and conformance tests.
- **Verdict:** **primary** frame format.

### 4.3 Arrow IPC / Feather
- Standardized columnar interop; already adjacent via Arrow. Still a foreign type system and Extension dependency; does not replace a Nivara-semantic native format.
- **Verdict:** keep as interop (existing). Not canonical.

### 4.4 Parquet
- Keep for analytics/ecosystem interchange and lazy scan. Fix known nullable-value-type round-trip issue separately.
- **Verdict:** keep, but not the only durable format.

### 4.5 Microsoft.Extensions.VectorData (“Vector Data Store”) (considered; confirmed via microsoft-learn MCP)
- **What it is (per Microsoft Learn):** `Microsoft.Extensions.VectorData.Abstractions` provides a unified abstraction for vector stores (`VectorStore` / `VectorStoreCollection<TKey,TRecord>`) with CRUD + vector/hybrid search over record collections; providers back Qdrant/Redis/InMemory/etc. It is used for semantic search / RAG storage, not as a file serialization format.
- **Fit:** a **downstream integration/sink** for embedding rows (Nivara already has Microsoft.Extensions.AI embedding glue in `src/Nivara.Extensions/AI/NivaraEmbeddingExtensions.cs` and the `docs/EMBEDDINGS.md` convention). Useful follow-up: map frame rows to a vector-store record collection.
- **Verdict:** **not** the frame/weight persistence format; track as optional integration (Phase 4).

### 4.6 SafeTensors (weights interop)
- Simple, safe, mmap-friendly tensor container widely used by HuggingFace. Nivara already reads it (`SafeTensorsLoader.Read*`).
- **Fit:** excellent for dense tensor/weight interop; does not model frame null masks/mixed tabular schema/optimizer metadata by itself.
- **Verdict:** add **SafeTensors writer** and use SafeTensors as the tensor-payload option for checkpoints/weight bundles where appropriate.

## 5. Recommendation (layered)

Separate three surfaces (one roadmap, phased delivery):

1. **Canonical frame format (`.nvr`, BCL-only).** Native NivaraFrame persistence with exact semantics.
2. **Interop formats.** NPZ import/export (numeric/tensor-friendly, documented limits) and SafeTensors write for weights.
3. **Model/weight/checkpoint format.** Binary, versioned checkpoint built on a tensor payload (SafeTensors or Nivara tensor bundle) + small manifest for metadata/roles/optimizer state; replace JSON+base64 as the default write path while keeping read compatibility.

“Network” structure remains code; persist **config + state dict (+ optimizer state)**, not object graphs.

## 6. Proposed `.nvr` v1 sketch (frame format)

> Name/extension provisional (`.nvr` or `.nivara`); finalize in P0 spec.

### Container layout (logical)
- **Header:** magic (`NVR1` or similar), format version, flags, row count, column count, chunk/row-group count, manifest offset/length.
- **Manifest (self-describing):** ordered columns: name, type code, nullable flag, logical length, encoding/compression, value-block offset/length, validity-block offset/length, optional per-column metadata.
- **Data blocks:** per chunk, per column: compressed (or raw) values buffer; optional validity buffer. Unmanaged numeric/bool types stored as little-endian raw elements; strings as length-prefixed UTF-8 (offsets + bytes) with nulls via validity.
- **Footer (optional):** checksum/hash, manifest copy for robust reads.

### Encoding details
- **Endianness:** little-endian (explicit).
- **Null mask on disk:** bit-packed validity (0 = null / 1 = valid, or Arrow-style; pick one and document) with byte-wise materialization in memory (consistent with ADR-007 boundary-packing note). Round-trip must be exact.
- **Compression:** per-column block; default `Zstd` or `Brotli` (decide in P0; both BCL on .NET 11), option `None` for mmap-friendly mode later. Expose an options enum similar to `ParquetCompression` but BCL-backed.
- **Chunking:** row groups (default aligned to existing chunk/streaming defaults where sensible) to support streaming read/write and large frames.
- **Types (v1 target):** primitives supported by `TypeMapper`/storage (`bool`, `sbyte`, `byte`, `short`, `ushort`, `int`, `uint`, `long`, `ulong`, `float`, `double`, `decimal`, `DateTime`/`DateTimeOffset` as decided, `Guid`, `char` as decided, `string`) plus Half/BFloat16 where Nivara scalar support exists. Unknown/unsupported types => clear `UnsupportedTypeException`/IO exception with name and type.

### API shape (mirrors existing I/O)
- `frame.SaveNivara(path, options?)` / `NivaraFrame.LoadNivara(path, options?)` (or `ToNivara`/`ReadNivara`; finalize naming with existing conventions).
- Async + stream overloads; cancellation token for async.
- `NivaraFrame.ScanNivaraAsQueryFrame(path, options?)` returning lazy `QueryFrame` (schema validated early; data read on collect/stream; scan errors carry context).
- Options: compression, compression level, chunk/row-group rows, validate schema, checksum.

### Placement
- Prefer `src/Nivara/IO/` for the BCL-only format (analogous to JSON). Convenience extension methods in `Nivara.Extensions/IO` only if they add dependency-based behavior. Keep third-party deps out.

## 7. Weights / network / checkpoint direction

### 7.1 State dict remains the contract
`Module<T>.StateDict()` / `LoadStateDict()` (and optimizer `StateDict`) remain the in-memory boundary. Serialization formats are representations of that boundary.

### 7.2 SafeTensors writer (interop)
- Add write capability next to `SafeTensorsLoader` (same assembly/namespace area in `Nivara.Extensions/AI`).
- Support writing named tensors + shapes + dtypes; memory-efficient streaming write where possible.
- Enables HF/Python interop and gives a standard tensor payload for model weights.

### 7.3 Binary checkpoint format (canonical for Nivara training)
Replace JSON+base64 default with a binary, versioned format (proposal: `nivara-checkpoint-v2`):

- **Manifest (small JSON or binary):** format/kind/version, model dtype, epoch/loss/metadata, parameter entries (name, role, requiresGrad, shape, dtype, payload ref), optimizer-state entries (name, dtype, length, payload ref), mixed-master/native linkage per `Checkpoint<T>` / ADR-012.
- **Payload:** tensor bytes stored as SafeTensors blob(s) or an embedded Nivara tensor-bundle section (contiguous typed arrays, optionally compressed). No base64.
- **Compatibility:** keep reading `nivara-training-v1` JSON; write v2 by default once stable. Validate kind/version/dtype/role/length strictly (existing validation posture).
- **LoRA:** `LoraAdapterSerializer` uses the same mechanism (adapter A/B tensors + manifest metadata: base model id, targets, rank, alpha).

### 7.4 Network/config
- No runtime graph serialization. Persist module config/constructor args as explicit config (where needed) plus state dict. For existing model families (BERT/ModernBERT/Laya/Llama/Qwen/SmolLM), keep their established load paths; add write/export where missing.

## 8. Phased plan

### P0 — Spec & decisions
- Finalize format name/extension, magic/versioning policy, and compatibility rules.
- Decide v1 type matrix (map to `TypeMapper`/supported Nivara scalars) and null-mask disk encoding.
- Decide compression default/enum (BCL codecs), chunk/row-group default, checksum policy.
- Decide placement (`Nivara.IO` core vs Extensions) per dependency rule.
- Decide checkpoint v2 container (SafeTensors payload + manifest vs native tensor bundle).

**Exit criteria:** short spec in this doc (or ADR) with byte-level layout, type codes, and API names.

### P1 — Canonical frame format (`.nvr`) v1
- Implement writer/reader (sync + async + stream), options, and schema validation.
- Support required v1 types, null masks, strings, chunked blocks, per-column compression.
- Implement `ScanNivaraAsQueryFrame` lazy source (early schema validation, contextual scan errors).
- Tests: round-trip per dtype, nulls (including nullable value types), empty frame, sliced columns, chunked columns, large frame streaming, invalid/corrupt header, unsupported type, deterministic schema/order.
- Docs: new `docs/` page (only if promoted to top-level docs; otherwise keep under plan until implemented) and AGENT-CODE-EXAMPLES entry if API becomes public.

**Exit criteria:** exact round-trip beats the Parquet nullable-value-type case; no new deps; passes format/whitespace gates.

### P2 — NPZ interop
- Export/import `.npz` for numeric (and selected non-numeric) columns/tensors via BCL `ZipArchive`.
- Define null-mask sidecar convention and metadata entry (`__schema__`/manifest JSON) for names/order/types.
- Document unsupported/lossy cases (strings, nested/complex, non-little-endian inputs).
- Tests: NumPy-compatible shape/dtype/name round-trip for numeric cases; null-mask convention round-trip.

**Exit criteria:** numeric frame can move Nivara -> NumPy -> Nivara with documented fidelity.

### P3 — Weights/checkpoints
- Add SafeTensors writer in `Nivara.Extensions/AI` (complement `SafeTensorsLoader`).
- Implement checkpoint v2 (binary payload + manifest) for `ModelSerializer` / `Checkpoint<T>`; keep v1 JSON read path.
- Migrate `LoraAdapterSerializer` to same mechanism.
- Tests: state-dict round-trip, optimizer state round-trip, mixed-master/native-role round-trip (ADR-012 cases), large tensor save/load, backward-read of v1.

**Exit criteria:** large-model checkpoint is binary/compressed (no base64), round-trips all existing checkpoint fields.

### P4 — VectorData integration (optional, separate)
- Add adapter mapping Nivara embedding-frame rows to `Microsoft.Extensions.VectorData` record collections (using Microsoft.Extensions.AI/VectorData abstractions already relevant to the ecosystem).
- Treat as integration (sink/source), not persistence format. Depends on `docs/EMBEDDINGS.md` convention.

**Exit criteria:** example showing frame -> vector collection upsert/search with no new persistence format invented.

## 9. Risks / open questions

- **Strings/binary payloads:** need an efficient, safe encoding (length-prefixed UTF-8 + offsets) and limits.
- **DateTime/decimal/Guid semantics:** confirm canonical encoding (ticks/offset/kind, decimal layout, GUID bytes) and cross-platform determinism.
- **Null-mask encoding:** bit-packed on disk is smaller; byte-wise is simpler. ADR-007 already allows packing at boundary — define one canonical disk encoding.
- **Compression vs mmap:** compressed blocks are compact but not mmap-friendly; an uncompressed mode may be needed for large read-only datasets (v2).
- **Checksums:** per-block vs whole-file; balance corruption detection and write cost.
- **Schema evolution:** additive columns/metadata should be skippable by older readers where safe; version gate breaking changes.
- **Public API naming:** align with existing `ToParquet/ReadParquet/ScanAsQueryFrame` and AutoDiff `Save/Load` patterns without widening surface unnecessarily.
- **Parquet bug:** keep tracking/fixing nullable value type null preservation independently; native format must not inherit it.
- **Back-compat:** v1 JSON checkpoint read path retained until consumers migrate.

## 10. Suggested next step

Start with **P0**: write the `.nvr` v1 byte-level spec (header fields, type codes, null-mask encoding, chunk layout, compression enum) and the checkpoint v2 manifest schema, then implement **P1** (frame format) first because it unblocks the Parquet limitation with a Nivara-semantic path and exercises the core column/null-mask machinery. P3 can proceed in parallel once the tensor-payload decision is made (SafeTensors writer is independently useful).

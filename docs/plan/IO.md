# Nivara I/O & Serialization Plan (frames, weights, models)

**Status:** P0 spec LOCKED (2026-12-07, #1689; `khurram/1689`) · **Scope:** one cohesive, versioned serialization system for Nivara frame data and for AutoDiff/model/adapter/checkpoint state, plus interop (SafeTensors/Arrow/Parquet/CSV/JSON/optional NPZ). **Related:** `docs/SAFETENSORS.md`, `docs/AUTODIFF.md`, `docs/LORA.md`, `docs/STREAMING.md`, `docs/EMBEDDINGS.md`, `docs/adr/001-autodiff-nonnullable-domain.md`, `docs/adr/007-byte-wise-null-mask-fast-path.md`, `docs/adr/012-native-training-mixed-precision-contract.md`, AGENTS.md “Known Issues & Follow-ups”. **GitHub issues:** #1689 (P0 spec), #1695 (P1 Parquet null fix), #1692 (P2 SafeTensors writer), #1693 (P3 model artifact + LoRA load/merge/save), #1690 (P4 .nvz frame format), #1691/#1694 (P5 optional interop/export).

**Implementation amendments (2026-12-07, #1690, owner decision):**
- **Frame placement:** the `.nvz` frame format is BCL-only (no third-party packages), so it lives in the core `Nivara` package (`src/Nivara/IO/`, namespace `Nivara.IO`) rather than `Nivara.Extensions.IO`. Public method names remain as locked (`SaveNivara`/`LoadNivara`/`ScanNivaraAsQueryFrame`, `NivaraWriteOptions`/`NivaraReadOptions`). This supersedes §4.5's frame placement line for P4; keep Extensions as the home only for third-party-backed formats.
- **Canonical extension:** `.nvz` (Nivara zipped/compressed block payload; analogy to NumPy `.npz` naming). The envelope is **not** a ZIP archive — it is the locked Nivara manifest+payload envelope with per-block compression. Content is identified by envelope+manifest, not extension.
- **Compression APIs:** on .NET 11, prefer BCL streamless span APIs where practical (`BrotliEncoder.TryCompress`/`BrotliDecoder.TryDecompress`, `BrotliEncoder.GetMaxCompressedLength`; also Deflate/ZLib/GZip encoder/decoder span APIs exist). `BrotliStream` remains acceptable/correct. Keep compression choice BCL-only (`none|brotli` for v1).

**Implementation amendments (2026-12-09, owner decision, khurram/io review):**
- **NVZ magic kept:** `.nvz` files begin with ASCII magic `"NIVARA"` (6 bytes) followed by the §4.1 envelope (`[u64le headerLength][UTF-8 JSON manifest][payload]`). Actual NVZ layout is `[ASCII "NIVARA" (6 bytes)][u64le headerLength][UTF-8 JSON manifest][payload]`; payload `offset` values are relative to the start of the payload region (`6 + 8 + headerLength`). This supersedes §4.1's offset formula for NVZ only; `NivaraArtifactFormat` checkpoint/LoRA/merged-model artifacts keep the no-magic §4.1 envelope as implemented.
- **SafeTensors in core:** `SafeTensorsReader`/`SafeTensorsWriter` live in core `Nivara.IO` and `SafeTensorsLoader` remains a thin wrapper in core `Nivara.AI` (BCL-only, strengthens core I/O). This supersedes §4.5 SafeTensors placement ("`Nivara.Extensions.AI`") for this implementation; dependency rule remains satisfied (no third-party deps).

This plan is the single I/O roadmap. It solves two real problems together:

1. **Use a fine-tuned model later in .NET.** A LoRA SFT run produces a `nivara-lora-sft-adapters-v1` adapter bundle (`lora-adapter.json`) that is consumed today by NivaraChat (CPU: apply + optional merge; Silk/iGPU: runtime apply, no merge, no silent CPU fallback). The consumption/load surface is split (Silk loader in `Nivara.Extensions/Silk`; CPU loader is sample-local in `samples/Nivara.Samples.Chat.Helpers.LoraAdapterLoader`) and the artifact is JSON+base64. The plan makes the adapter/model artifact a stable, binary, loadable-by-CPU-and-Silk Nivara artifact, with a merge/save path and an interop export path.
2. **Persist frames and training state with Nivara semantics.** Frame I/O relies on foreign formats (Parquet has a known nullable-value-type null round-trip bug); training/checkpoint persistence is JSON+base64 (`nivara-training-v1`) with whole-DOM reads and no compression. The plan provides a proper, versioned, compressed, streamable format for frames and for checkpoints.

## 1. Current state (evidence)

Type is `NivaraFrame` (`src/Nivara/NivaraFrame.cs`). Rule: core dependency-free; third-party deps in `Nivara.Extensions`.

| Surface | What exists | Gap |
| --- | --- | --- |
| Frame / tabular | Parquet read/write + lazy scan (`src/Nivara.Extensions/IO/*Parquet*`, `NivaraFrameIOExtensions.cs`); Arrow interop (`ArrowInterop.cs`, export-only zero-copy opt-in); CSV (`Csv*`, Extensions); JSON (`src/Nivara/IO/Json*`, core/BCL) | No Nivara-native frame format. Parquet is interop, not Nivara-semantic. AGENTS: “Parquet round-trip: nullable value type null preservation may degrade — investigate (high priority).” |
| Training/checkpoint | `ModelSerializer` (`src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`) = versioned JSON + base64 (`nivara-training-v1`) for model state, checkpoints, optimizer state, mixed-master/native roles (`Checkpoint.cs`, ADR-012) | Portable but makeshift for large tensors: base64 ~33% expansion, whole JSON DOM in memory, no compression, no mmap/streaming. |
| LoRA adapter | `LoraAdapterSerializer` (single-adapter `nivara-lora-adapter-v1`); SFT bundle `LoraSftAdapterBundle` (`nivara-lora-sft-adapters-v1`, `src/Nivara.Extensions/Silk/LoraSftAdapterBundle.cs`) | SFT bundle is JSON+base64. Two formats by design; no binary/interop-export story. |
| LoRA consumption | CPU: `samples/Nivara.Samples/Chat/Helpers/LoraAdapterLoader.cs` (sample-local) + `LlamaForCausalLM.AttachLora/MergeAllAdapters`. Silk: `src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs` + `SilkQwenGpuRunner`/`SilkSmolLMGpuRunner`/session `LoadAdapterBundle`. NivaraChat wires both (`--adapter`, CPU `--merge-adapter`, Silk merge rejected) | CPU loader is not a supported app API; load/merge/save contract is not unified across backends. |
| Weight interop | `SafeTensorsLoader` (`src/Nivara.Extensions/AI/SafeTensorsLoader.cs`) read-only, memory-mapped, on-demand | No SafeTensors writer; no export path for Nivara weights/adapters. |
| Other | ML.NET `SaveModel`, ad hoc paths | Not a unified persistence story. |

## 2. Goals / non-goals

### Goals
- **One cohesive system:** a shared versioned envelope/manifest used by all Nivara-owned binary artifacts (frames, tensor bundles, checkpoints, adapters).
- **Solve LoRA “use later in .NET”:** a stable adapter/model artifact that loads on CPU and Silk through a supported (non-sample-local) API; CPU merge + save; optional SafeTensors/PEFT-compatible export.
- **Canonical frame format:** exact Nivara-semantic round-trip (schema, column order, dtypes, null masks, row count), columnar/contiguous, per-block compression, chunked row-groups, streaming/lazy scan.
- **Efficient weight/checkpoint format:** binary tensor payload (no base64), versioned, supports state dict, optimizer state, mixed-master/native roles (ADR-012), and LoRA metadata.
- **Interop preserved:** keep Parquet/Arrow/CSV/JSON; add SafeTensors writer; NPZ as optional numeric interop.
- **BCL-only canonical path:** no mandatory third-party dependency for Nivara-owned formats (BCL `System.IO.Compression`/`System.Text.Json`/`System.Buffers.Binary`/`System.Security.Cryptography` only). Third-party deps remain in Extensions.

### Non-goals (v1)
- Pickle-like arbitrary object graph serialization or executable payloads.
- Replacing Parquet/Arrow for ecosystem interchange.
- Making VectorData a storage format (it is a vector-store abstraction; at most a separate sink/source integration later).
- Memory-mapped *compressed* format in v1 (compression and mmap are in tension; `None` compression keeps the payload mmap-friendly as a follow-up).
- Universal PEFT/llama.cpp/GGUF compatibility guarantee; export is explicitly scoped/mapped.
- **Backward compatibility with legacy JSON+base64 artifacts** (`nivara-training-v1`, `nivara-lora-adapter-v1`, `nivara-lora-sft-adapters-v1`). Low adoption; correction first. Migration, if ever needed, is an out-of-band converter (not runtime compat code).

## 3. Constraints / invariants

- **Dependency rule:** core dependency-free; third-party in `Nivara.Extensions` (AGENTS). BCL compression/JSON/binary primitives/crypto are acceptable in core.
- **Null semantics:** explicit null masks (ADR-001/007). Byte-wise `ReadOnlySpan<bool>` is canonical in core (`true = null`, absent when no nulls). On-disk round-trip must be exact (including the Parquet nullable-value-type case).
- **Type system:** `ColumnStorageFactory.IsVectorizable<T>()` / `TypeMapper` define supported scalars. Unsupported types fail with clear errors.
- **Immutability:** deserialized columns/frames follow normal ownership/immutability; no writable view over immutable storage.
- **Streaming:** align with `NivaraExecutionContext`/chunked execution (`docs/STREAMING.md`). Lazy sources validate schema early and surface scan errors with source/operation context.
- **Public surface:** small; add `public` only for real consumers; XML docs required (AGENTS). Prefer promoting the existing CPU/Silk loader contract over inventing parallel APIs.
- **No silent fallback:** device-specific paths (Silk) fail clearly; no silent CPU fallback (existing LoRA/Silk rule). No silent compat fallback.

## 4. P0 locked decisions (normative, #1689)

> These decisions are the P0 gate. P1-P5 implement them; do not re-litigate without a new ADR/issue. Grounding: .NET BCL (`BinaryPrimitives` little-endian, `System.Text.Json` manifests, `BrotliStream`, `RandomAccess`/`MemoryMappedFile`, `FileStream`/`ReadExactly` patterns) and industry formats (SafeTensors header+manifest+payload; Arrow/Parquet columnar/validity conventions); codebase evidence (`ModelSerializer`, `LoraAdapterSerializer`, `LoraSftAdapterBundle`, `SilkLoraAdapterLoader`, sample-local `LoraAdapterLoader`, `SafeTensorsLoader`, `NivaraFrameIOExtensions`/`NivaraParquetReader.ScanAsQueryFrame`, `TypeMapper`, ADR-007/ADR-012).

### 4.0 Versioning / compatibility (LOCKED)

- **No backward compatibility.** No v1-read/v2-write, no runtime reader for legacy JSON+base64 formats (`nivara-training-v1`, `nivara-lora-adapter-v1`, `nivara-lora-sft-adapters-v1`). One canonical format per artifact kind.
- **Versioning:** `version` is an integer in the manifest, starting at `1`. Any breaking layout/semantic change bumps `version`.
- **Reader behavior (fail-fast):** accept only supported `format`/`kind`/`version`; reject unknown magic, unknown kind, unsupported version, malformed JSON, missing required fields, invalid offsets/lengths/checksums, or ambiguous metadata with an actionable error that names `format`, `kind`, `version` (when known), and the reason. No silent fallback, no best-effort parse.
- **Migration:** out-of-band converter only if ever needed; never runtime compat code.

### 4.1 Shared envelope (LOCKED)

All Nivara-owned binary artifacts use the same envelope (SafeTensors-shaped, .NET/BCL-friendly):

```
[u64le headerLength][UTF-8 JSON manifest (headerLength bytes)][payload region]
```

- **Endianness:** little-endian for all fixed-width numeric fields (locked). Manifest is UTF-8 JSON.
- **Manifest (common):** `format` = `"nivara"`, `kind` = `"frame" | "tensor_bundle" | "checkpoint" | "lora_adapter" | "merged_model"`, `version` = `1`, optional `createdBy` (string), plus kind-specific fields. Unknown optional fields may be ignored only when explicitly documented as optional; unknown required fields / unsupported enum values / ambiguous state = error.
- **Payload blocks:** contiguous bytes referenced by manifest entries. A block ref is `{ "offset": <u64>, "length": <u64>, "encoding": "<dtype/encoding>", "compression": "none|brotli", "checksum": "<lowercase-hex-crc32c>" }`. `offset` is relative to the start of the payload region (byte 8 + headerLength). `length` is the stored (possibly compressed) byte length.
- **Integrity:** per-block CRC32C (Castagnoli) over the stored block bytes (after compression, i.e. exactly the bytes on disk). Manifest stores lowercase hex. Reader verifies checksum before decompressing/using a block; verification may be configurable only as an explicit, measured trusted-read option (default: verify).
- **Checksum implementation (dependency rule):** `System.IO.Hashing.Crc32` is a NuGet package (not in-box) — do not add a new core package. P0 locks the rule: implement a small internal CRC32C (table-driven) in the owning core IO component (or share one internal implementation) with test vectors; no third-party dep. (If a future in-box BCL type lands, swap internally.)
- **Compression:** per block, BCL-only. `compression` = `none` | `brotli`. Default for persisted artifacts: `brotli` (CompressionLevel configurable; default `SmallestSize` for cold artifacts, `Fastest` allowed). `none` required for debug and for future mmap-friendly payloads. No third-party codecs.
- **Alignment/padding:** no hidden padding requirements beyond what block offsets/lengths declare; writers may align blocks to 8 bytes for convenience (not required by v1). Readers rely on offsets/lengths, not alignment guesses.

### 4.2 Frame artifact (`.nvz`, `kind="frame"`) (LOCKED)

- **File extension:** `.nvz` (canonical). Content is identified by envelope+manifest, not extension. The file is not a ZIP archive; it uses the Nivara envelope with per-block compression.
- **Manifest fields:** `rowCount` (u64), `rowGroups` (array), `columns` (ordered array). Column order is semantic.
  - `columns[]`: `{ "name": string, "typeCode": string, "nullable": bool }`.
  - `rowGroups[]`: `{ "rowCount": u64, "columns": { "<name>": { "valueBlock": <blockRef>, "validityBlock": <blockRef|null>, "offsetsBlock": <blockRef|null>, "valueCount": <u64> } } }`. `valueCount == rowCount` for fixed-width/struct columns; for string columns it equals rowCount (offsets has rowCount+1 entries).
- **Row groups:** default 10,000 rows per row group (aligned with `AsStream`/streaming defaults; configurable via options). Row groups are independently readable/decodable. Last row group may be shorter.
- **Type codes (v1, locked):** `bool`, `int8`, `uint8`, `int16`, `uint16`, `int32`, `uint32`, `int64`, `uint64`, `float16`, `float32`, `float64`, `decimal128`, `datetime64utc`, `datetimeoffset`, `duration64`, `guid`, `char16`, `string_utf8`. Unknown/unsupported = error. (Maps 1:1 to Nivara supported scalars / `TypeMapper` surface; extend by adding new codes + version/bump rules as needed.)

| typeCode | CLR | On-disk encoding (little-endian) |
| --- | --- | --- |
| `bool` | `bool` | 1 byte per value (`0x00` = false, `0x01` = true) |
| `int8`/`uint8` | `sbyte`/`byte` | 1 byte |
| `int16`/`uint16` | `short`/`ushort` | 2 bytes LE |
| `int32`/`uint32` | `int`/`uint` | 4 bytes LE |
| `int64`/`uint64` | `long`/`ulong` | 8 bytes LE |
| `float16` | `Half` | IEEE 754 binary16, 2 bytes LE |
| `float32` | `float` | IEEE 754 binary32, 4 bytes LE |
| `float64` | `double` | IEEE 754 binary64, 8 bytes LE |
| `decimal128` | `decimal` | 16 bytes: four `int32` LE values in `decimal.GetBits()` order (`lo, mid, hi, flags`) |
| `datetime64utc` | `DateTime` | `int64` LE UTC ticks (`DateTime.Ticks`); writer requires/persists UTC (`Kind==Utc`). Reader materializes `DateTime.SpecifyKind(ticks, Utc)` and rejects non-UTC source on write. |
| `datetimeoffset` | `DateTimeOffset` | 10 bytes: `int64` LE UTC ticks + `int16` LE offset minutes |
| `duration64` | `TimeSpan` | `int64` LE ticks |
| `guid` | `Guid` | 16 bytes in .NET `Guid` span layout (`Guid.TryWriteBytes` / `new Guid(ReadOnlySpan<byte>)`) |
| `char16` | `char` | `uint16` LE UTF-16 code unit |
| `string_utf8` | `string` | `offsetsBlock` + `valueBlock` (see below) |

- **String encoding:** UTF-8 bytes in `valueBlock`; `offsetsBlock` is `u32` LE (`rowCount + 1` entries) for row groups where total byte length < 4 GiB, else `u64` LE (writer chooses; manifest/entry encoding declares `offsets_u32` or `offsets_u64`). Offsets are monotonically non-decreasing, `offsets[0] == 0`, `offsets[n] == valueBlockLength`. Value for row `i` is bytes `[offsets[i], offsets[i+1])`. **Null is not empty string:** null rows are marked by validity and their span length must be 0.
- **Validity (LOCKED, industry-aligned):** bit-packed, LSB-first within each byte, one bit per logical value, **`1 = valid, 0 = null`** (Arrow/Parquet polarity). A validity block is present only when the column chunk is nullable AND contains at least one null; otherwise `validityBlock` is `null`/absent (meaning all valid). On read, absent validity => no nulls. Writer must not emit an all-valid validity block. Core in-memory keeps ADR-007 (`true = null`, byte-wise `bool[]`, absent when no nulls); conversion happens at the `.nvz` boundary.
- **Null semantics:** round-trip exact. Null mask membership is preserved independent of data bytes; for fixed-width null slots writer should write zero-filled bytes (deterministic), reader must ignore value bytes where null.
- **Scan/lazy:** `ScanNivaraAsQueryFrame` reads manifest, validates schema early, then streams row groups/selected columns on demand. Scan errors include source/path and operation context. No full-file materialization required.

### 4.3 Tensor bundle (`kind="tensor_bundle"`) (LOCKED)

- **Purpose:** named tensor payload for interop/internal reuse.
- **Manifest:** `tensors[]` entries: `{ "name": string, "dtype": string, "shape": [int...], "block": <blockRef>, "role"?: string }`. Dtype codes reuse the scalar code set where applicable (`float32`, `float16`, `bfloat16` as `bfloat16`, `int64`, etc.); shape is row-major logical shape.
- **Payload:** raw contiguous little-endian tensor elements, row-major, no base64. Compression per block allowed (`none` default for mmap-friendly bundles).
- **Interop:** SafeTensors is the external interchange format (P2 adds writer). Nivara-native tensor bundle uses the Nivara envelope (one format to audit).

### 4.4 Model artifact (`kind="checkpoint" | "lora_adapter" | "merged_model"`) (LOCKED)

One envelope, kind-discriminated manifest. No base64. No pickle/object graphs. Config is explicit fields / embedded JSON, never executable.

#### 4.4.1 Checkpoint (`kind="checkpoint"`)

Manifest (v1) aligns with ADR-012:
- `modelDType` (string), `epoch` (int, optional), `loss` (number, optional), `metadata` (object, optional).
- `parameters[]`: `{ "name", "role" ("parameter"|"trainableMixedMaster"|"nativeWeight"), "requiresGrad" (bool), "dtype", "shape": [int...], "block": <blockRef>, "native"?: { "dtype", "shape": [int...], "block": <blockRef>, "requiresGrad"?: bool } }`.
- `optimizerState[]`: `{ "name", "dtype", "shape": [int...], "block": <blockRef> }` (shape/length explicit; no ambiguous scalar arrays).
- Rules: master (F32) is authoritative for trainable native params per ADR-012; native storage, when present, must be consistent with master at save time. Loader rejects malformed/ambiguous/missing required metadata with actionable errors. No legacy checkpoint-format read.

#### 4.4.2 LoRA adapter (`kind="lora_adapter"`) — canonical (replaces split JSON formats)

- `baseModelId` (string), `rank` (int > 0), `alpha` (number > 0, finite), `targets` (ordered string array, canonical names), `template`? (string), `trainableParams`? (int), `metadata`? (object).
- `slots[]` (ordered): `{ "index" (int), "layer" (int), "target" (string), "inFeatures" (int), "outFeatures" (int), "a": { "dtype","shape":[in,rank],"block":<blockRef> }, "b": { "dtype","shape":[rank,out],"block":<blockRef> } }`.
- Tensor data is raw binary blocks (dtype declared; v1 writers emit `float32`; readers validate declared dtype/shape/length). No base64.
- Validation (shared rule for CPU and Silk loaders): format/kind/version; rank/alpha/targets; slot count/order/index; per-slot target/layer/shape/data-length; no missing blocks. Mismatches fail with actionable errors.
- This is the single canonical LoRA artifact for P3+ (supersedes `nivara-lora-adapter-v1` and `nivara-lora-sft-adapters-v1`).

#### 4.4.3 Merged model (`kind="merged_model"`)

- `baseModelId`/config identity (explicit fields), `modelDType`, `metadata`?, and `tensors[]` (tensor bundle entries) representing merged weights. CPU merge+save produces this (or SafeTensors export); Silk merge remains unsupported until explicitly implemented.

### 4.5 Public API names / placement (LOCKED)

Small, .NET-idiomatic, consistent with existing Nivara I/O. Public APIs require XML docs. No sample-local ownership of supported contracts.

#### Frame (core `Nivara` / `Nivara.IO`, BCL-only) *(amended 2026-12-07 for #1690: BCL-only => core; see top amendment)*
- `NivaraFrameIOExtensions`:
  - `SaveNivara(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null)`
  - `SaveNivaraAsync(this NivaraFrame frame, string filePath, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)`
  - `SaveNivaraToStream(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null)`
  - `SaveNivaraToStreamAsync(this NivaraFrame frame, Stream stream, NivaraWriteOptions? options = null, CancellationToken cancellationToken = default)`
  - `LoadNivara(string filePath, NivaraReadOptions? options = null)` / `LoadNivaraAsync(...)`
  - `LoadNivaraFromStream(Stream stream, NivaraReadOptions? options = null)` / `LoadNivaraFromStreamAsync(...)`
- `NivaraFrameReader` (or existing reader static home; one canonical location) / extension parity:
  - `ScanNivaraAsQueryFrame(string filePath, NivaraReadOptions? options = null)` (lazy; mirrors `NivaraParquetReader.ScanAsQueryFrame`).
- Options: `NivaraWriteOptions` (compression, compressionLevel, rowGroupRows default 10000, checksumOnWrite default true), `NivaraReadOptions` (verifyChecksums default true, selectedColumns? optional).

#### SafeTensors writer (`Nivara.Extensions.AI`)
- New `SafeTensorsWriter` (static, sibling to `SafeTensorsLoader`): `Write(string path, IReadOnlyDictionary<string, TensorData> tensors, IReadOnlyDictionary<string,string>? metadata = null)` + stream/async overloads as needed. `SafeTensorsLoader` remains read-only/mmap.

#### Checkpoint (`src/Nivara/AutoDiff/Serialization`, core)
- `ModelSerializer` keeps its name and primary methods: `Save<T>`, `Load<T>`, `SaveCheckpoint<T>`, `LoadCheckpoint<T>`. Implementation/format moves to canonical binary v1 (no JSON+base64, no legacy read). Any JSON text helpers retained only if justified by real use; otherwise removed (P3).

#### LoRA adapter (supported, promoted)
- Artifact/IO/validation: `LoraAdapterBundle` (manifest model) + `LoraAdapterIO.Save/Load/Validate` in `Nivara.Extensions.AI` (BCL-only; usable by apps and NivaraChat). Single source of truth for target parsing and shape/rank/alpha/count/slot validation.
- CPU apply/merge: promoted public API (no sample-local ownership). P3 locks the exact type/assembly after confirming `LlamaForCausalLM` ownership boundary; contract: load bundle -> validate against model/targets -> attach/apply (and optionally merge) -> save merged model. The sample-local `LoraAdapterLoader` is removed/replaced by this API.
- Silk: `SilkLoraAdapterLoader` / session `LoadAdapterBundle` consume the same canonical bundle + validation rules (or delegate to shared validation). Merge-on-Silk remains explicitly unsupported until implemented.

### 4.6 v1 scope lock (LOCKED)

- **v1 (must):** Nivara-native adapter/model artifact load/apply/merge/save for .NET apps (CPU+Silk) + SafeTensors weight/tensor writer for interop. Frame `.nvz`/scan as P4. Parquet nullable-value-type null fix as P1.
- **P5 (deferred, not v1 acceptance):** PEFT-compatible adapter export (scoped mapping), NPZ numeric interop, VectorData sink/source integration. PEFT export is limited to Llama-family projection naming/layout Nivara supports; non-goals documented.

## 5. The “use later in .NET” contract (problem-solution)

| Need | Solution |
| --- | --- |
| Load fine-tuned adapter in my .NET app (CPU) | Supported public API to load canonical `LoraAdapterBundle` into `LlamaForCausalLM` (attach A/B by validated targets/rank/alpha/shapes). NivaraChat becomes a consumer. |
| Load fine-tuned adapter on Silk/iGPU | Same canonical bundle consumed by Silk load path with identical validation semantics. No silent CPU fallback; merge-on-Silk remains explicitly unsupported until implemented. |
| Bake for deployment (CPU) | Merge + save merged model artifact (and/or SafeTensors weights) so inference needs no adapter. |
| Evaluate base vs adapted | Existing `ft-eval` path continues; updated to canonical artifact (no legacy compat). |
| Use with Microsoft.Extensions.AI / Agent Framework / Semantic Kernel | Load + (optionally merge) + wrap as `IChatClient` (existing NivaraChat pattern). The plan does not invent a new agent API; it makes the model/adapter loading step supported and portable. |
| Use outside Nivara runtimes | SafeTensors writer (weights) and optional PEFT-compatible adapter export (scoped mapping, P5) provide the escape hatch. Nivara-native artifact remains the canonical lossless format. |
| Ship artifact | Base checkpoint/config + adapter artifact (or merged artifact). Manifest records base model id, rank/alpha/targets, dtype/storage, and format version. |

**Supported documented scope (v1):** Qwen2.5-0.5B-Instruct / SmolLM-135M-Instruct Llama-family paths already covered by NivaraChat/NivaraFineTuning; other configs only when validated.

## 6. Interop (kept)

- **Parquet/Arrow/CSV/JSON:** retained. Parquet nullable-value-type null round-trip fixed (P1, high priority).
- **SafeTensors:** add writer; keep mmap read. Primary weight interop.
- **NPZ (optional, numeric, P5):** BCL `ZipArchive` of `.npy` entries for numeric frames/tensors. Define sidecar convention for null mask (`<col>.__nullmask__`) and `__schema__.json` (names/order/type codes/nullability). Document lossy/unsupported cases (strings/decimal/complex). Interop only, not canonical.
- **VectorData:** not a persistence format. Optional follow-up adapter: map embedding frame rows (`docs/EMBEDDINGS.md` convention) to `Microsoft.Extensions.VectorData` collections for RAG/search scenarios. Separate from IO format deliverables.

## 7. Phased plan (cohesive, ordered by value)

### P0 — Lock decisions (spec, no ambiguous TBDs left) (#1689) — LOCKED
- Locked by section 4 of this document (envelope, versioning/no-compat, checksums, compression, frame layout/type/validity/row-groups, tensor/checkpoint/adapter/merged schemas, API names/placement, v1 scope).

**Exit criteria:** one reviewable in-repo spec with byte/field-level decisions and API names; no “decide later” for v1 fields. (Met by this document.)

### P1 — Fix Parquet nullable round-trip (high priority bug) (#1695) — complete
- Investigated nullable value-type null preservation across `NivaraParquetWriter`/`NivaraParquetReader`/`ParquetLazySource` (same reconstruction path). Basic nullable scalar round-trips (`int?/double?/DateTime?/long?/float?/bool?/decimal?/byte?/short?/uint?/ulong?/ushort?/sbyte?`) preserved null masks and values on the current code; no source fix required.
- Added regression coverage in `tests/Nivara.Tests/IO/ParquetNullableValueTypeRoundTripTests.cs` (mixed null/non-null, all-null, no-null, reference-type nulls, non-nullable, streaming scan path).

**Exit criteria (met):** Parquet round-trip preserves nullable value-type nulls; no regression (Parquet tests: 101 passed, 0 failed, Release).

### P2 — SafeTensors writer + tensor payload primitives (#1692)
- Implement `SafeTensorsWriter` (streaming where possible) next to `SafeTensorsLoader` in `Nivara.Extensions/AI`.
- Shared tensor manifest/entry validation helpers (name/shape/dtype/length/role).

**Exit criteria:** write+read round-trip for supported dtypes/shapes; HF-compatible file readable by existing loader/Python.

### P3 — Model artifact v1 + supported LoRA load/merge/save (primary ecosystem value) (#1693)
- Binary checkpoint v1 (canonical envelope/manifest) as `ModelSerializer` default; **no legacy JSON+base64 read compat**.
- Binary LoRA adapter v1 canonical bundle (section 4.4.2) as default; **no legacy JSON+base64 read compat**.
- Promote CPU adapter load/apply/merge to supported public API; keep/align Silk loader over same artifact/validation rules.
- Add CPU merge+save path for merged model artifact (and/or SafeTensors export of merged weights).
- NivaraChat/NivaraFineTuning consume the supported API (remove sample-local ownership of the contract).

**Exit criteria:** base+adapter bundle loads in CPU and Silk via supported APIs; CPU merge+save produces runnable merged model; no base64; LoRA “use later in .NET app” documented with one canonical path.

### P4 — Canonical frame format (`.nvz`) (#1690)
- Implement writer/reader (sync+async+stream), chunked row-groups, per-column compression, validity packing (`1=valid`), type-code encodings per section 4.2.
- Implement `ScanNivaraAsQueryFrame`.
- Round-trip tests per dtype, nulls (incl. nullable value types), empty/sliced/chunked/large frames, corrupt input, unsupported type.

**Exit criteria:** exact semantic round-trip; lazy scan works; no new deps; preserves nullable-value-type nulls.

### P5 — Export/interop polish (optional but planned) (#1691 NPZ, #1694 VectorData)
- PEFT-compatible adapter export (scoped mapping, documented limits).
- NPZ numeric interop (BCL zip, null-mask/schema convention).
- VectorData sink/source adapter for embedding frames (separate integration, not format).

**Exit criteria:** each deliverable has explicit scope + fidelity contract + tests.

## 8. Testing / acceptance

- **Frame:** round-trip per dtype, null masks (all-null/all-valid/mixed), nullable value types, empty frame, sliced columns, chunked columns, large streaming, schema/order preservation, invalid magic/version/checksum, unsupported type errors.
- **Checkpoint/model artifact:** state-dict round-trip, optimizer round-trip, mixed-master/native-role round-trip (ADR-012), large tensor save/load, corrupted-manifest rejection, fail-fast on unknown/malformed version/kind/metadata.
- **LoRA:** canonical bundle round-trip; CPU load/apply; CPU merge+save+reload; Silk load parity/validation; rank/alpha/target/shape/count mismatch errors; base-vs-adapted behavior unchanged.
- **SafeTensors:** Nivara write -> Nivara read; Nivara write -> existing loader read; dtype/shape fidelity.
- **Interop:** Parquet nullable-value-type regression test; NPZ numeric round-trip (if implemented).
- **Gates:** follow repo test/format/snippet rules (AGENTS). Targeted tests during work; full filtered suite only when asked.

## 9. Open questions (P0 resolution)

| Question | P0 resolution |
| --- | --- |
| Payload choice for model artifacts | **Locked:** Nivara-native raw tensor blocks in the Nivara envelope (one format to audit) for canonical artifacts; SafeTensors writer (P2) for interop/export. No embedded SafeTensors-as-payload requirement inside `.nvm`/checkpoint. |
| String/binary encoding | **Locked:** UTF-8 bytes + `u32` offsets (`u64` when >=4GiB) + validity; null != empty; offsets monotonic with end sentinel. |
| DateTime/decimal/Guid/char/Half canonical encoding | **Locked:** see section 4.2 table (UTC ticks; ticks+offset-minutes; 4xInt32 GetBits LE; .NET Guid span layout; UTF-16 u16; IEEE754 binary16). |
| Validity on disk | **Locked:** bit-packed, LSB-first, `1=valid, 0=null`; absent only when no nulls (writer must not emit all-valid mask). |
| Compression default | **Locked:** per-block `brotli` default (BCL), `none` allowed; level configurable. |
| Checksums | **Locked:** per-block CRC32C over stored block bytes, lowercase hex in manifest; verify on read by default. Internal implementation (no new core package). |
| Schema evolution | **Locked:** additive optional manifest fields ok only when documented; unknown required fields / unknown kind/version / ambiguous metadata = fail-fast error. No compat shims. |
| Public API placement | **Locked (contract):** frame in Extensions.IO (`NivaraFrameIOExtensions`/reader scan); SafeTensors writer in Extensions.AI; checkpoint `ModelSerializer` stays core; LoRA artifact+validation in Extensions.AI with shared CPU/Silk validation and promoted CPU apply/merge (P3 confirms exact type boundary relative to `LlamaForCausalLM` ownership). No sample-local supported API. |
| PEFT export fidelity | **Locked (deferred):** P5 only; limited to Llama-family projection naming/layout Nivara supports; explicit non-goals. |

## 10. Bottom line

The deliverable is not “a new format”. It is a single Nivara serialization system: **fix Parquet nulls + SafeTensors write + binary checkpoint/adapter artifacts with a supported CPU/Silk load-merge-save path + Nivara-native `.nvz` frames + optional numeric interop**. The first milestone that proves value is P1-P3: a fine-tuned adapter saved as a compact canonical artifact that any .NET app can load (CPU or Silk), merge for CPU deployment, or export via SafeTensors — without copying sample-local code. **No legacy JSON+base64 compat** (low adoption, correction first).

## References

- #1689 / #1690 / #1691 / #1692 / #1693 / #1694 / #1695
- [ADR-001: AutoDiff is a Non-Nullable Domain](../adr/001-autodiff-nonnullable-domain.md)
- [ADR-007: The Byte-Wise `Span<bool>` Null Mask Is the Canonical Validity Fast Path](../adr/007-byte-wise-null-mask-fast-path.md)
- [ADR-012: Native training mixed-precision contract](../adr/012-native-training-mixed-precision-contract.md)
- .NET (microsoft-learn): `System.Buffers.Binary.BinaryPrimitives` (little-endian), `System.IO.MemoryMappedFiles.MemoryMappedFile`, `System.IO.RandomAccess`, `System.Text.Json`, `System.IO.Compression.BrotliStream`
- Industry: SafeTensors (header+JSON+contiguous tensor bytes), Apache Arrow validity/columnar conventions, Parquet (interop)

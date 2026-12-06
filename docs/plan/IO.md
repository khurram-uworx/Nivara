# Nivara I/O & Serialization Plan (frames, weights, models)

**Status:** proposal (updated 2026-12-05) · **Scope:** one cohesive, versioned serialization system for Nivara frame data and for AutoDiff/model/adapter/checkpoint state, plus interop (SafeTensors/Arrow/Parquet/CSV/JSON/optional NPZ). **Related:** `docs/SAFETENSORS.md`, `docs/AUTODIFF.md`, `docs/LORA.md`, `docs/STREAMING.md`, `docs/EMBEDDINGS.md`, `docs/adr/001-autodiff-nonnullable-domain.md`, `docs/adr/007-byte-wise-null-mask-fast-path.md`, `docs/adr/012-native-training-mixed-precision-contract.md`, AGENTS.md “Known Issues & Follow-ups”. **GitHub issues:** #1689 (P0 spec), #1695 (P1 Parquet null fix), #1692 (P2 SafeTensors writer), #1693 (P3 model artifact + LoRA load/merge/save), #1690 (P4 .nvr frame format), #1691/#1694 (P5 optional interop/export).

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
- **BCL-only canonical path:** no mandatory third-party dependency for Nivara-owned formats (BCL `System.IO.Compression`/`System.Formats` only). Third-party deps remain in Extensions.

### Non-goals (v1)
- Pickle-like arbitrary object graph serialization or executable payloads.
- Replacing Parquet/Arrow for ecosystem interchange.
- Making VectorData a storage format (it is a vector-store abstraction; at most a separate sink/source integration later).
- Memory-mapped *compressed* format in v1 (compression and mmap are in tension; offer uncompressed/raw mode as a follow-up).
- Universal PEFT/llama.cpp/GGUF compatibility guarantee; export is explicitly scoped/mapped.

## 3. Constraints / invariants

- **Dependency rule:** core dependency-free; third-party in `Nivara.Extensions` (AGENTS). BCL compression is acceptable in core.
- **Null semantics:** explicit null masks (ADR-001/007). Byte-wise `ReadOnlySpan<bool>` is canonical in core; bit-packed validity is a boundary encoding. On-disk round-trip must be exact (including the Parquet nullable-value-type case).
- **Type system:** `ColumnStorageFactory.IsVectorizable<T>()` / `TypeMapper` define supported scalars. Unsupported types fail with clear errors.
- **Immutability:** deserialized columns/frames follow normal ownership/immutability; no writable view over immutable storage.
- **Streaming:** align with `NivaraExecutionContext`/chunked execution (`docs/STREAMING.md`). Lazy sources validate schema early and surface scan errors with source/operation context.
- **Public surface:** small; add `public` only for real consumers; XML docs required (AGENTS). Prefer promoting the existing CPU/Silk loader contract over inventing parallel APIs.
- **No silent fallback:** device-specific paths (Silk) fail clearly; no silent CPU fallback (existing LoRA/Silk rule).

## 4. Cohesive design: one envelope, three artifact kinds

All Nivara-owned binary artifacts use the same container contract.

### 4.1 Shared envelope (normative for Nivara-owned binary formats)

- **Header:** magic (`NVR1` for frame, `NVC1` for checkpoint/model artifact — or a single magic + kind byte; decide in P0, but one scheme), format version, kind, flags, endianness marker (little-endian fixed), manifest offset/length, payload offset/length.
- **Manifest:** small UTF-8 JSON (human-inspectable, versioned) describing kind-specific metadata and payload entries. Manifest is the compatibility surface; unknown optional fields are ignored by newer readers only when safe, breaking changes bump version.
- **Payload blocks:** typed binary blocks referenced by manifest entries (offset/length/dtype/shape/encoding/compression/checksum). No base64.
- **Integrity:** CRC32C (or similar BCL-available checksum) per block and/or whole-payload footer checksum (P0 locks choice).
- **Compression:** per block, BCL codec enum (`None`, `Brotli`, `Zstd`/`Deflate` as available/supported — P0 locks default). Default compressed; `None` allowed for debug/mmap-future.

### 4.2 Artifact kind A — Frame (`.nvr`, canonical)

- **Purpose:** durable NivaraFrame snapshot with exact Nivara semantics.
- **Manifest:** row count, row-group/chunk count, ordered columns (name, type code, nullable, logical length, value block ref, validity block ref, encoding).
- **Values:** contiguous little-endian raw elements for unmanaged scalars; strings as UTF-8 bytes + int32 offsets (plus validity). Decimal/DateTime/DateTimeOffset/Guid/char/Half encodings locked in P0 against `TypeMapper`/existing Arrow/Parquet mappings.
- **Validity:** bit-packed on disk (1 = valid, 0 = null; P0 locks polarity/bit order) with byte-wise `bool[]` in memory (ADR-007 boundary). Exact round-trip.
- **Chunking:** row groups (default aligned to streaming/chunk default; configurable). Enables streaming write/read and lazy scan.
- **API (mirrors existing I/O):** `SaveNivara`/`LoadNivara` (path/stream, sync+async), `ScanNivaraAsQueryFrame` (lazy, schema validated early, contextual scan errors). Options: compression, level, row-group rows, checksum validation.
- **Placement:** `src/Nivara/IO/` (BCL-only). Convenience extensions in `Nivara.Extensions/IO` only if dependency-based.

### 4.3 Artifact kind B — Tensor/weight bundle

- **Purpose:** named tensor payload reusable by checkpoints/adapters and by interop.
- **Native form:** manifest entries {name, dtype, shape, role/flags, block ref}; payload = raw typed arrays (optionally compressed). Used inside model artifacts.
- **Interop form:** SafeTensors (`.safetensors`) read/write in `Nivara.Extensions/AI` alongside `SafeTensorsLoader`. SafeTensors is the preferred external tensor interchange (HF ecosystem, mmap-friendly).
- **Rule:** Nivara-owned model artifacts may embed a SafeTensors payload or a native tensor payload; P0 locks one (prefer SafeTensors payload for interop unless a measured blocker exists).

### 4.4 Artifact kind C — Model artifact (checkpoint / adapter / merged model)

One manifest schema with `kind = checkpoint | lora_adapter | merged_model` (extensible).

- **Checkpoint (replaces JSON+base64 default):** manifest carries format/kind/version, model dtype, epoch, loss, metadata; parameter entries (name, role, requiresGrad, shape, dtype, payload ref); optimizer-state entries (name, dtype, length/shape, payload ref); mixed-master/native linkage per `Checkpoint<T>` / ADR-012 (master/native role, logical parameter name, dtype pair). Payload = tensor bundle.
- **LoRA adapter:** manifest carries base model id/name, format version, rank, alpha, targets, layer/slot mapping, tensor entries (A/B per slot, shapes, dtype). Payload = tensor bundle. Replaces JSON+base64 as default write; reads `nivara-lora-sft-adapters-v1` and (where applicable) `nivara-lora-adapter-v1`.
- **Merged model:** manifest carries base/config identity + merged tensor set (or delta-applied result) metadata; payload = weights. Enables CPU merge+save deployment artifact.
- **Config:** model structure is code/config, not an object graph. Persist config references/values needed to reload (model family/config json path or embedded config blob) as explicit manifest fields.

## 5. The “use later in .NET” contract (problem-solution)

This is a first-class acceptance target, not an afterthought.

| Need | Solution |
| --- | --- |
| Load fine-tuned adapter in my .NET app (CPU) | Supported public API (core/Extensions as appropriate, not sample-local) to load adapter artifact into `LlamaForCausalLM` (attach A/B by validated targets/rank/alpha/shapes). NivaraChat becomes a consumer. |
| Load fine-tuned adapter on Silk/iGPU | Same artifact consumed by Silk load path (`SilkLoraAdapterLoader`/session/runner) with identical validation semantics. No silent CPU fallback; merge-on-Silk remains explicitly unsupported until implemented. |
| Bake for deployment (CPU) | `Merge`/`MergeAllAdapters` + save merged model artifact (and/or SafeTensors weights) so inference needs no adapter. |
| Evaluate base vs adapted | Existing `ft-eval` path continues; reads both v1 and v2 artifacts. |
| Use with Microsoft.Extensions.AI / Agent Framework / Semantic Kernel | Load + (optionally merge) + wrap as `IChatClient` (existing NivaraChat pattern). The plan does not invent a new agent API; it makes the model/adapter loading step supported and portable. |
| Use outside Nivara runtimes | SafeTensors writer (weights) and optional PEFT-compatible adapter export (scoped mapping) provide the escape hatch. Nivara-native artifact remains the canonical lossless format. |
| Ship artifact | Base checkpoint/config + adapter artifact (or merged artifact). Manifest records base model id, rank/alpha/targets, dtype/storage, and format version. |

**Supported documented scope (v1):** Qwen2.5-0.5B-Instruct / SmolLM-135M-Instruct Llama-family paths already covered by NivaraChat/NivaraFineTuning; other configs only when validated.

## 6. Interop (kept)

- **Parquet/Arrow/CSV/JSON:** retained. Parquet nullable-value-type null round-trip fixed (P0-work item, high priority).
- **SafeTensors:** add writer; keep mmap read. Primary weight interop.
- **NPZ (optional, numeric):** BCL `ZipArchive` of `.npy` entries for numeric frames/tensors. Define sidecar convention for null mask (`<col>.__nullmask__`) and `__schema__.json` (names/order/type codes/nullability). Document lossy/unsupported cases (strings/decimal/complex). Interop only, not canonical.
- **VectorData:** not a persistence format. Optional follow-up adapter: map embedding frame rows (`docs/EMBEDDINGS.md` convention) to `Microsoft.Extensions.VectorData` collections for RAG/search scenarios. Separate from IO format deliverables.

## 7. Phased plan (cohesive, ordered by value)

### P0 — Lock decisions (spec, no ambiguous TBDs left) (#1689)
- Container: single envelope scheme (magic/kind/version), manifest JSON schema v1, checksum, endianness.
- Compression: default + allowed codecs (BCL-only), per-block.
- Frame: type-code matrix (from `TypeMapper`/supported scalars), validity bit encoding/polarity, string/decimal/DateTime/Guid encoding, row-group default, API names.
- Model artifact: checkpoint manifest schema (fields/roles/optimizer/native-master), adapter manifest schema, payload choice (SafeTensors payload vs native tensor bundle; default recommendation = SafeTensors payload for tensor data + JSON manifest envelope, unless blocked).
- Compatibility: v1-read/v2-write rules, version bump rules.
- Public API placement/naming (core vs Extensions; promoted loader location).
- **v1 scope lock (use-later-in-.NET):** v1 success = Nivara-native adapter/model artifact load/apply/merge/save for .NET apps (CPU+Silk) + SafeTensors weight/tensor writer for interop. **PEFT-compatible adapter export is P5 (scoped mapping, not v1 acceptance).**

**Exit criteria:** one short spec section (this doc or ADR) with byte/field-level decisions and API names; no “decide later” for v1 fields.

### P1 — Fix Parquet nullable round-trip (high priority bug) (#1695) — complete
- Investigated nullable value-type null preservation across `NivaraParquetWriter`/`NivaraParquetReader`/`ParquetLazySource` (same reconstruction path). Basic nullable scalar round-trips (`int?/double?/DateTime?/long?/float?/bool?/decimal?/byte?/short?/uint?/ulong?/ushort?/sbyte?`) preserved null masks and values on the current code; no source fix required.
- Added regression coverage in `tests/Nivara.Tests/IO/ParquetNullableValueTypeRoundTripTests.cs` (mixed null/non-null, all-null, no-null, reference-type nulls, non-nullable, streaming scan path).

**Exit criteria (met):** Parquet round-trip preserves nullable value-type nulls; no regression (Parquet tests: 101 passed, 0 failed, Release).

### P2 — SafeTensors writer + tensor payload primitives (#1692)
- Implement SafeTensors write (streaming where possible) next to `SafeTensorsLoader` in `Nivara.Extensions/AI`.
- Shared tensor manifest/entry validation helpers (name/shape/dtype/length/role).

**Exit criteria:** write+read round-trip for supported dtypes/shapes; HF-compatible file readable by existing loader/Python.

### P3 — Model artifact v2 + supported LoRA load/merge/save (primary ecosystem value) (#1693)
- Binary checkpoint v2 default write; keep `nivara-training-v1` read.
- Binary LoRA adapter v2 default write; keep `nivara-lora-sft-adapters-v1` (and relevant v1 adapter) read.
- Promote CPU adapter load/apply/merge to supported API; keep/align Silk loader over same artifact/validation rules.
- Add CPU merge+save path for merged model artifact (and/or SafeTensors export of merged weights).
- NivaraChat/NivaraFineTuning consume the supported API (remove sample-local ownership of the contract).

**Exit criteria:** base+adapter bundle loads in CPU and Silk via supported APIs; CPU merge+save produces runnable merged model; v1 bundles/checkpoints still load; no base64 in v2 default writes; LoRA “use later in .NET app” documented with one canonical path.

### P4 — Canonical frame format (`.nvr`) (#1690)
- Implement writer/reader (sync+async+stream), chunked row-groups, per-column compression, validity packing, string/decimal/datetime encoding.
- Implement `ScanNivaraAsQueryFrame`.
- Round-trip tests per dtype, nulls (incl. nullable value types), empty/sliced/chunked/large frames, corrupt input, unsupported type.

**Exit criteria:** exact semantic round-trip; lazy scan works; no new deps; beats the Parquet nullable-value-type case for Nivara-native persistence.

### P5 — Export/interop polish (optional but planned) (#1691 NPZ, #1694 VectorData)
- PEFT-compatible adapter export (scoped mapping, documented limits).
- NPZ numeric interop (BCL zip, null-mask/schema convention).
- VectorData sink/source adapter for embedding frames (separate integration, not format).

**Exit criteria:** each deliverable has explicit scope + fidelity contract + tests.

## 8. Testing / acceptance

- **Frame:** round-trip per dtype, null masks (all-null/all-valid/mixed), nullable value types, empty frame, sliced columns, chunked columns, large streaming, schema/order preservation, invalid magic/version/checksum, unsupported type errors.
- **Checkpoint/model artifact:** state-dict round-trip, optimizer round-trip, mixed-master/native-role round-trip (ADR-012), v1 JSON read compat, v2 binary no-base64, large tensor save/load, corrupted-manifest rejection.
- **LoRA:** v1 SFT bundle read compat; v2 round-trip; CPU load/apply; CPU merge+save+reload; Silk load parity/validation; rank/alpha/target/shape/count mismatch errors; base-vs-adapted behavior unchanged.
- **SafeTensors:** Nivara write -> Nivara read; Nivara write -> existing loader read; dtype/shape fidelity.
- **Interop:** Parquet nullable-value-type regression test; NPZ numeric round-trip (if implemented).
- **Gates:** follow repo test/format/snippet rules (AGENTS). Targeted tests during work; full filtered suite only when asked.

## 9. Risks / open questions (to close in P0)

- **Payload choice for model artifacts:** embed SafeTensors vs native tensor block. (Recommendation: SafeTensors payload for maximum interop; manifest/envelope provides Nivara metadata.)
- **String/binary encoding:** UTF-8 + int32 offsets; max sizes; empty vs null.
- **DateTime/decimal/Guid/char/Half canonical encoding:** lock one deterministic representation.
- **Validity on disk:** bit-packed polarity/bit order; define once.
- **Compression default:** Brotli vs Zstd availability/perf tradeoff on .NET 11/BCL; expose option.
- **Checksums:** per-block CRC32C + footer hash (recommended) vs whole-file only.
- **Schema evolution:** additive optional manifest fields ok; unknown required fields/version mismatch = clear error.
- **Public API placement:** promoted LoRA loader/merge belongs where both NivaraChat and external apps can use it without taking sample-only deps; confirm assembly boundary (`Nivara.Extensions/AI` or a dedicated model-io type) while respecting dependency rule.
- **PEFT export fidelity:** limited to Llama-family projection naming/layout Nivara supports; document non-goals.

## 10. Bottom line

The deliverable is not “a new format”. It is a single Nivara serialization system: **fix Parquet nulls + SafeTensors write + binary checkpoint/adapter artifacts with a supported CPU/Silk load-merge-save path + Nivara-native `.nvr` frames + optional numeric interop**. The first milestone that proves value is P1-P3: a fine-tuned adapter saved as a compact v2 artifact that any .NET app can load (CPU or Silk), merge for CPU deployment, or export via SafeTensors — without copying sample-local code.

# TODO: #1689 IO P0 spec lock (envelope, manifests, API placement)

## Problem

#1689 is the P0 decision gate for `docs/plan/IO.md`. The plan still contains unresolved/contradictory decisions (v1-read/v2-write compat, "keep v1 read", dual-format) that conflict with the project direction: low adoption, **backward compatibility is not a concern**; **correction first, perf second**; follow industry in general and .NET community in specific. P1-P5 are blocked until the spec is locked.

## Direction (from owner, 2026-12-07)

- No backward compatibility. No dual-read/dual-write.
- Correction first; perf second (common-sense, no gratuitous slowness).
- Follow industry (.NET/BCL patterns, SafeTensors/Arrow/Parquet conventions where relevant).

## Proposed changes

Update `docs/plan/IO.md` in place (authoritative P0 spec) to:

1. **Lock compat stance**: one canonical versioned format per artifact kind (v1), no legacy read compat, no base64 payloads, fail-fast on unknown/malformed (`format/kind/version/why`), out-of-band migration only if ever needed. Remove/replace all v1-read/v2-write / "keep nivara-training-v1 / nivara-lora-sft-adapters-v1 read" / "v1 bundles/checkpoints still load" language.
2. **Lock envelope**: SafeTensors-shaped envelope (`u64le headerLength` + UTF-8 JSON manifest + contiguous payload), little-endian only, `BinaryPrimitives`/`System.Text.Json`/`RandomAccess` friendly. Manifest: `format`, `kind` (`frame|tensor_bundle|checkpoint|lora_adapter|merged_model`), `version` (1), `createdBy?`, kind fields. Block refs `{offset,length,encoding,compression,checksum}` (payload-relative, 64-bit).
3. **Lock checksum/compression**: per-block CRC32C (integrity); implementation must respect core dependency-free rule (`System.IO.Hashing` is a NuGet package, not in-box - prefer small internal CRC32C in core or isolate to Extensions; P0 records choice). Compression per-block BCL-only: default `Brotli`, `None` allowed; level configurable.
4. **Lock frame (.nvr, kind=frame)**: columnar row-groups (default 10,000 rows, aligned with streaming default), manifest carries `rowCount`, `rowGroups[]`, ordered `columns[]` (`name`,`typeCode`,`nullable`). Type matrix locked to Nivara-supported scalars (bool,i8/u8/i16/u16/i32/u32/i64/u64,f16,f32,f64,decimal,dateTime,dateTimeOffset,timeSpan/guid/char/string as supported) with canonical little-endian encodings: numerics raw LE; bool 0/1 byte; decimal = 4xInt32 `decimal.GetBits` LE; DateTime = UTC ticks `int64` (persist UTC ticks, Kind=UTC; on read require UTC); DateTimeOffset = `int64` UTC ticks + `int16` offset-minutes; Guid = 16-byte .NET layout; char = UTF-16 `u16`; string = UTF-8 bytes + `u32` offsets + validity (null != empty). Validity bit-packed LSB-first, one bit/value, **`1 = valid, 0 = null`** (Arrow/Parquet industry polarity) - converted at `.nvr` boundary; core in-memory stays `true=null` per ADR-007.
5. **Lock model artifact schemas**: checkpoint (`kind=checkpoint`) manifest per ADR-012 (format/kind/version, modelDType, epoch, loss, metadata, parameters[name,role,requiresGrad,shape,dtype,blockRef], optimizerState[name,dtype,shape/length,blockRef], native/master linkage); lora adapter (`kind=lora_adapter`) canonical multi-adapter schema (baseModelId, rank, alpha, targets, slots[layer,target,name,aShape,bShape,aBlock,bBlock,dtype], metadata); merged model (`kind=merged_model`) config identity + merged weight tensors. Tensor payload = Nivara-native raw tensor blocks in the same envelope (one format to audit) + SafeTensors writer for interop/export (P2). No base64, no embedded object graphs.
6. **Lock public API names/placement**:
   - Frame (Extensions.IO, mirrors Parquet): `NivaraFrameIOExtensions.SaveNivara/SaveNivaraAsync/SaveNivaraToStream/SaveNivaraToStreamAsync`, `LoadNivara/LoadNivaraAsync/LoadNivaraFromStream/LoadNivaraFromStreamAsync`; scan `NivaraFrameReader.ScanNivaraAsQueryFrame` (or colocated with reader; single canonical location) mirroring `NivaraParquetReader.ScanAsQueryFrame`.
   - SafeTensors writer (Extensions.AI): `SafeTensorsWriter` static (sibling to `SafeTensorsLoader`) with `Write`/`WriteAsync` overloads; reader unchanged.
   - Checkpoint (core `Nivara.AutoDiff.Serialization`): `ModelSerializer` keeps name/surface (`Save/Load/SaveCheckpoint/LoadCheckpoint`) but binary v1 format (replaces JSON+base64). JSON text helpers removed/replaced only as needed; no compat.
   - LoRA (supported, non-sample-local): canonical artifact `LoraAdapterBundle` + `LoraAdapterIO` (save/load/validate) in Extensions.AI (owns artifact + target validation); Silk uses same artifact/validation; CPU apply/merge promoted to supported public API (P3 to confirm exact type location relative to `LlamaForCausalLM` ownership) - P0 locks the contract/placement rule: one shared validation/format, no sample-local ownership.
7. **Lock v1 scope**: Nivara-native adapter/model artifact load/apply/merge/save for .NET apps (CPU+Silk) + SafeTensors writer for interop = v1. PEFT-compatible adapter export = P5 (scoped mapping, not v1 acceptance).
8. **Resolve/record open questions** (section 9 of IO.md): payload choice, string encoding, datetime/decimal/guid/char, validity polarity, compression default, checksums, schema evolution, API placement, PEFT scope - all resolved or explicitly deferred with v2 note.

## Grounding (G1)

- Codebase (code-memory): confirmed `ModelSerializer` (public, core, JSON+base64 `nivara-training-v1`), `LoraAdapterSerializer` (internal, core), `LoraSftAdapterBundle` (public, Silk, JSON+base64 `nivara-lora-sft-adapters-v1`), `SilkLoraAdapterLoader` (public, Silk), sample-local CPU `LoraAdapterLoader` (samples/Chat/Helpers), `SafeTensorsLoader` (public, Extensions.AI, read-only mmap), `NivaraFrameIOExtensions` (Extensions.IO, Parquet/Arrow), `NivaraParquetReader.ScanAsQueryFrame` / `CsvExtensions.ScanAsQueryFrame`, `TypeMapper` (internal, Extensions.IO), ADR-007 (byte-wise `true=null` in-memory; bit-packed at Arrow boundary), ADR-012 (no legacy checkpoint compat required).
- .NET (microsoft-learn): `BinaryPrimitives` LE primitives for binary headers/fields; `MemoryMappedFile`/`RandomAccess` for large/offset reads; `System.Text.Json` for manifests; `BrotliStream`/`ZipArchive` BCL; `FileStream`/stream ReadExactly patterns. SafeTensors-shaped envelope aligns with industry (HF) and .NET primitives.
- Blast radius: **docs-only** (`docs/plan/IO.md`). No code, no public API, no tests affected functionally. Risk: wording inconsistency if any compat language remains.

## Verification

- `git diff -- docs/plan/IO.md` review for stale compat language.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (pre-PR gate).
- Targeted docs gate (required when docs change): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- If the docs gate reveals pin/count drift (unlikely: no new doc/ADR/citation), update `DocsCoveragePins` with arithmetic in the same commit.

## Planned commits

1. `docs: plan #1689 IO P0 spec lock in TODO.md`
2. `docs: lock IO P0 serialization spec and drop compat baggage`

## GitHub issues log

- (none created during this task)

## Blast radius

- `docs/plan/IO.md` only. Referenced by #1689/#1690-#1695. No source symbol/citation changes, no new ADR file, no AGENTS ADR-index change, no DocsCoveragePins change expected.

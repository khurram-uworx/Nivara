# TODO: IO P3 — Model artifact v1 and supported LoRA load/merge/save (CPU + Silk) (#1693)

## Problem

Issue #1693 (open, blocker #1689 closed, #1692 closed). P0 spec is locked in `docs/plan/IO.md` (sections 4.0/4.1/4.4/4.5/4.6). Today model persistence is split and sample-local:

- `ModelSerializer` (`src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`) — JSON+base64 `nivara-training-v1` checkpoint/model state (whole-DOM, base64 tensors, optimizer state, ADR-012 mixed-master/native roles). No envelope, no CRC, no compression.
- `LoraAdapterSerializer` (core) — single-adapter JSON+base64 `nivara-lora-adapter-v1`.
- `LoraSftAdapterBundle` (`src/Nivara.Extensions/Silk/LoraSftAdapterBundle.cs`) — multi-adapter JSON+base64 `nivara-lora-sft-adapters-v1` (SFT/CPU+Silk shared shape today).
- CPU consumption is sample-local (`samples/Nivara.Samples/Chat/Helpers/LoraAdapterLoader.cs`); Silk consumption is `SilkLoraAdapterLoader` in Extensions.Silk. NivaraChat/NivaraFineTuning wire these directly. No supported CPU merge+save merged-model artifact.

Need: one canonical binary Nivara-native artifact system (checkpoint + LoRA adapter + merged model) and a supported CPU/Silk load-apply-merge-save path usable by .NET apps (no sample-local contract owner).

## Spec decisions (P0 locked) that govern this work

- No backward compat / no legacy JSON read. Version starts at 1; fail fast on unknown/malformed format/kind/version/metadata/checksum. (Issue text mentions "v2 + keep v1 read" — stale vs locked P0; this plan follows P0.)
- Shared envelope (§4.1): `[u64le headerLength][UTF-8 JSON manifest][payload]`, LE, `format="nivara"`, per-block CRC32C (lowercase hex) over stored bytes (after compression), internal CRC32C impl (no new core package), compression `none|brotli` (BCL only).
- Checkpoint manifest (§4.4.1): `modelDType`, epoch/loss/metadata, `parameters[]` (name, role parameter|trainableMixedMaster|nativeWeight, requiresGrad, dtype, shape, block, optional native {dtype,shape,block,requiresGrad}), `optimizerState[]` (name,dtype,shape,block). Master authoritative for trainable mixed; native consistent at save.
- LoRA adapter manifest (§4.4.2): `baseModelId`, `rank`, `alpha`, `targets` (ordered string array), `template?`, `trainableParams?`, `metadata?`, `slots[]` ordered (index,layer,target,inFeatures,outFeatures,a{dtype,shape,block},b{dtype,shape,block}). v1 writer emits float32; reader validates declared dtype/shape/length. Single canonical format.
- Merged model manifest (§4.4.3): base/config identity, modelDType, metadata, `tensors[]` (tensor bundle entries) for merged weights.
- API placement (§4.5): `ModelSerializer` keeps name/methods in core, moves to canonical binary v1. `LoraAdapterBundle` (manifest model) + `LoraAdapterIO.Save/Load/Validate` in `Nivara.Extensions.AI` (BCL-only), single source of truth for target parsing and shape/rank/alpha/count/slot validation. CPU apply/merge promoted to supported public API (P3 locks exact type/assembly after confirming `LlamaForCausalLM` ownership boundary). Silk loader/session consume same canonical bundle+validation. Merge-on-Silk explicitly unsupported.
- User confirmation (this session): no shipped version, breakage acceptable; no v1 compat / no v2 naming concern; deliver value with adequate tests/correctness.

## Proposed changes

### 1. Shared binary envelope + CRC32C (core, internal)
- Add internal `NivaraBinaryEnvelope` / `NivaraArtifactIO` helpers in `src/Nivara/AutoDiff/Serialization/` (or `src/Nivara/IO/` internal) for: manifest+payload read/write, block refs, LE primitives, CRC32C (table-driven, internal), block compression via BCL (`BrotliEncoder/Decoder.TryCompress/TryDecompress` or BrotliStream; `none` supported). No new package.
- Manifest model: format/kind/version/createdBy + kind-specific payload. Fail-fast validator with actionable errors naming format/kind/version/reason.
- Keep implementation small and testable (round-trip + corrupt checksum/version/kind/offset/length tests).

### 2. Checkpoint v1 binary (core, `ModelSerializer`)
- Rework `ModelSerializer` to write/read canonical checkpoint/model artifacts (kinds `checkpoint` and `model_state`/`model`? — follow P0: checkpoint is §4.4.1; model-state save/load currently used by API; keep behavior but binary). 
- Encode parameters/optimizer/native as raw blocks (dtype/shape from manifest; values as contiguous LE bytes; no base64). Support float32/float64/half/bfloat16 consistent with existing `IsSupportedDType`.
- Preserve `Save/Load/SaveCheckpoint/LoadCheckpoint` signatures/behavior (including `EpochResult<T>` overload) but binary format. Remove JSON DTO/base64 path. Keep validation semantics (dtype/shape/role/native/master consistency) mapped to new manifest.
- Keep `Checkpoint<T>`, `ParameterData<T>`, `NativeParameterData` as the in-memory result types (adapt as needed; breaking allowed).

### 3. Canonical LoRA adapter bundle + IO (Extensions.AI)
- Add `LoraAdapterBundle` (manifest/slots model) + `LoraAdapterIO` static class in `src/Nivara.Extensions/AI/` (namespace `Nivara.AI`): `Save`, `Load`, `Validate` (and shared parse helpers). Canonical string target parsing (`q,k,v,o,gate,up,down,ffn`, normalized, single source of truth). Validation covers format/kind/version, rank>0, alpha finite>0, targets, slot count/order/index, target/layer/shape/data-length, missing blocks.
- Writer emits float32 A/B blocks (v1) with raw LE bytes; reader validates declared dtype/shape/length and returns float32 arrays (or typed data) for consumption.
- Add `LoraAdapterTargetParser`/methods (or on `LoraAdapterIO`) used by both CPU and Silk paths.

### 4. Supported CPU apply/merge/save API (Extensions.AI)
- Add supported CPU API (no sample-local ownership) that applies a validated canonical bundle to LoRA adapters. Contract: load bundle -> validate -> apply to attached `LoRALinear<TModel,TWeight>` adapters (and optional merge) -> save merged model.
- Concrete shape (to lock in impl, mindful of LlamaForCausalLM living in samples): 
  - `LoraAdapterIO.Load(path)` / `Save(path,bundle)` / `Validate(...)`
  - `LoraCpuApplier.Apply<TModel,TWeight>(IReadOnlyList<LoRALinear<TModel,TWeight>> adapters, LoraAdapterBundle bundle)` (validates per-slot against adapter shapes/rank/alpha; copies A/B; requiresGrad true). Works for NivaraChat after `model.AttachLora(...)`.
  - `LoraCpuApplier.Merge<TModel,TWeight>(IReadOnlyList<LoRALinear<TModel,TWeight>> adapters)` (or call Merge on each) and/or guidance to `MergeAllAdapters()`.
  - `LoraCpuApplier.SaveMergedModel<TModel,TWeight>(Module<TModel> model, string path, MergedModelMetadata metadata)` / or `ModelSerializer.SaveMergedModel...` depending on boundary; simplest: save merged weights as `merged_model` via ModelSerializer/ModelArtifactIO.
- Retire `samples/Nivara.Samples/Chat/Helpers/LoraAdapterLoader.cs` as contract owner (remove file; update sample/Chat to use supported API).

### 5. Silk alignment
- Update `SilkLoraAdapterLoader` to consume `LoraAdapterBundle` (or delegate validation to `LoraAdapterIO` shared rules) and keep Silk-specific `ExpectedSlot`/shape mapping. Keep merge-on-Silk unsupported.
- Update `LoraSftAdapterBundle` references: replace with canonical `LoraAdapterBundle`/`LoraAdapterIO` (move/rename). `SilkLlamaLoRATrainer.SaveAdapterBundle` writes canonical bundle.
- Silk session/runner `LoadAdapterBundle` keeps behavior but reads canonical bundle.

### 6. Merged model artifact
- Add merged-model save/load support (kind `merged_model`, §4.4.3) in core serializer/artifact IO. CPU merge+save produces runnable merged artifact; reload works via `ModelSerializer.Load`/new `LoadMergedModel` as appropriate.
- Do not implement Silk merge.

### 7. Consumer migration
- NivaraChat `QwenMode`/`SmollmMode`: use supported `LoraAdapterIO.Load` + canonical target parsing + `LoraCpuApplier.Apply` (CPU) and updated Silk `LoadAdapterBundle` (Silk). Keep `--adapter` / `--merge-adapter` semantics; CPU merge uses adapter.Merge / model.MergeAllAdapters after apply.
- NivaraFineTuning `WorklogLoraSftTrainer` / `Program.cs`: save/load canonical bundle via `LoraAdapterIO`; remove embedded base64 adapter save logic / align checkpoint path if it uses ModelSerializer.
- Update tests expecting old JSON formats/names.

### 8. Docs
- Update `docs/AUTODIFF.md` (serialization/checkpoint format + API examples), `docs/LORA.md` (canonical adapter artifact, load/apply/merge/save, CPU+Silk), and `docs/SAFETENSORS.md` only if needed. Add one canonical "use later in .NET" path.
- Mark `docs/plan/IO.md` P3 status note only if appropriate (small).

## Files likely involved

- `src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`, `Checkpoint.cs`, `LoraAdapterSerializer.cs` (remove/replace)
- `src/Nivara/AutoDiff/Serialization/` (new envelope/manifest/block helpers)
- `src/Nivara.Extensions/AI/LoraAdapterBundle.cs` (new), `LoraAdapterIO.cs` (new), `LoraCpuApplier.cs` (new)
- `src/Nivara.Extensions/Silk/LoraSftAdapterBundle.cs` (remove/replace), `SilkLoraAdapterLoader.cs`, `SilkLlamaLoRATrainer.cs`, Silk sessions/runners LoadAdapterBundle
- `samples/Nivara.Samples/Chat/Helpers/LoraAdapterLoader.cs` (remove)
- `samples/Nivara.Samples/LlamaForCausalLM.cs` (only if needed for merge/save convenience; prefer no)
- `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`
- `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`, `WorklogLoraTrainingCheckpoint.cs`, `Program.cs`
- `tests/Nivara.Tests/AutoDiff/SerializationTests.cs`
- `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs` (move/replace)
- `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs`
- new tests for envelope/checksum/corrupt/round-trip/merged model
- docs: `docs/AUTODIFF.md`, `docs/LORA.md`

## Verification

- Ask before running `dotnet test` / long-running commands.
- Targeted tests first: serialization tests, LoRA loader/applier tests (CPU+Silk validation), NivaraChat LoraAdapterLoaderTests replacement, fine-tuning tests touching bundle.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits/PR.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs changed (and re-pin DocsCoveragePins counts if citation/doc counts move).
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits (logical units)

1. `docs: plan IO P3 model artifact and LoRA load/merge/save (#1693)`
2. `feat: add binary artifact envelope and checkpoint v1 serializer`
3. `feat: add canonical LoRA adapter bundle IO and CPU applier`
4. `refactor: migrate Silk/Chat/FineTuning to canonical LoRA artifact API`
5. `feat: add merged model save/load path and CPU merge flow`
6. `test: cover artifact round-trips and LoRA load/merge validation`
7. `docs: document canonical model artifact and LoRA .NET usage`
8. (if needed) `test: repin docs coverage counts` / fixes from review
9. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Commits may be split/merged to keep each logical and green; tests may land with their feature commit.)

## Blast radius

- **Core serialization** (`ModelSerializer`, `Checkpoint*`, `LoraAdapterSerializer`): affects all checkpoint save/load callers and ADR-012 mixed-native checkpoint tests; high correctness risk (format/endianness/shape/dtype). Existing `SerializationTests` + Qwen/SmolLM native checkpoint tests are guards.
- **LoRA bundle type move/rename** (`LoraSftAdapterBundle` in `Nivara.Extensions.Silk` -> canonical bundle in `Nivara.Extensions.AI`): breaks Silk public API/type name; acceptable per user instruction and AGENTS breaking-change rule (will need PackageValidation/compat suppression handling if surfaced). Touches Silk loader/trainer/session, NivaraFineTuning, NivaraChat, tests.
- **Sample-local loader removal**: sample/chat compile surface; NivaraChat tests that reference `Nivara.Samples.Chat.Helpers.LoraAdapterLoader` must move to supported API.
- **NivaraChat/FineTuning**: CLI behavior preserved (`--adapter`, `--merge-adapter`), but load path changes.
- **No Silk merge behavior change** (still unsupported). No silent CPU fallback.

## GitHub issues log

- [ ] (none yet) — create immediately if deferred work/concern found during execution.

## G1 grounding / decision points (to resolve before implementation)

- Confirm envelope/block/manifest encoding matches P0 §4.1/4.4 exactly (CRC32C over stored bytes, offsets relative to payload start, LE, block dtype names).
- Confirm model-state (non-checkpoint) save/load kind/name under P0 (P0 defines checkpoint/lora_adapter/merged_model/tensor_bundle/frame kinds; `ModelSerializer.Save/Load` is existing API — may map to `checkpoint`-like or `tensor_bundle`/`merged_model` style; must be decided cleanly and documented).
- Confirm CPU apply/merge supported API shape given `LlamaForCausalLM` lives in samples (use adapter-list API in Extensions.AI; do not take sample model type).
- Confirm target parsing canonical home (Extensions.AI) and compatibility with Silk/sample target name forms (`q,k,v,o,gate,up,down,ffn`).
- Confirm DocsCoveragePins / gated docs impact once docs/snippets change.

<!-- G1: grounded against docs/plan/IO.md (P0 locked), ADR-012, code-memory symbols, and current source. Decisions above must be cleared before coding. -->

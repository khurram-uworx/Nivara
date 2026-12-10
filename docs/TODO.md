# TODO: Issue #1777 — GGUF LoRA adapter import/export + stale plan cleanup

## Problem

Issue #1777 (`khurram-uworx/Nivara`, OPEN): add GGUF LoRA adapter import/export (llama.cpp ecosystem) as a scoped, explicit-format interop path, separate from PEFT alignment. Also remove stale `docs/plan/IO-LORA-LENS.md` (Batches 1-3 / P0-P4 delivered; remaining actionable item is this deferred GGUF interop).

Constraints from issue/user:
- No false "works with every GGUF/llama.cpp adapter" claim; define supported matrix before implementation.
- No silent quantization/shape misapplication; fail loudly on unsupported cases.
- Preserve existing PEFT/canonical adapter behavior.
- No new third-party dependency. Placement: can go in Nivara if no new dep, otherwise Nivara.Extensions.
- Housekeeping: remove `docs/plan/IO-LORA-LENS.md` once nothing left to salvage.

## Grounding (G1) — before implementation

Sources (official / primary):
- GGUF spec (ggml-org/ggml `docs/gguf.md`, v3): little-endian binary container; header `magic="GGUF"(0x46554747 LE), version(uint32), tensor_count(uint64), metadata_kv_count(uint64)`; KV types include STRING/UINT32/INT32/FLOAT32/FLOAT64/BOOL/ARRAY/...; tensor info = name(string) + n_dims(uint32) + dims(uint64[n], ggml ne order) + type(uint32 ggml_type) + offset(uint64, relative to tensor data start); tensor-data section aligned to `general.alignment` (default 32).
- llama.cpp `convert_lora_to_gguf.py` / `llama-adapter.cpp` (behavioral contract, from web sources): adapter metadata `general.type="adapter"`, `adapter.type="lora"`, `adapter.lora.alpha` (float32). Tensor names `<base_name>.lora_a` / `<base_name>.lora_b` (lowercase) where base_name is the GGUF base tensor name (e.g. `blk.0.attn_q.weight`). Pairing by base name; missing half => error; unexpected suffixes rejected (norm tensors may be skipped by llama.cpp, but we reject unsupported targets loudly for our scoped contract). Shape (normal linear): lora_a ne=[in_features, rank], lora_b ne=[rank, out_features] (ggml ne; row-major logical [rank,in] / [out,rank], same as PEFT A/B). token_embd has special transpose case — OUT OF SCOPE (rejected).
- Existing in-repo patterns: `src/Nivara.IO/SafeTensorsReader.cs`+`SafeTensorsWriter.cs` (core, no deps, binary container read/write), `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` (adapter import/export mapping to `LoraAdapterArtifact`, transpose rule, loud validation), `src/Nivara.Extensions/AI/LoraAdapterIO.cs` (canonical `.nva`, `LoadAuto`), `src/Nivara.Extensions/AI/LoraTargetMapping.cs` (canonical/PEFT/Silk target mapping), `src/Nivara.Extensions/AI/LoraCpuApplier.cs`.

Decisions / supported matrix (to be confirmed by G1 review before coding):
- **Format:** GGUF v3 little-endian LoRA adapter files only (`.gguf`). Read accepts v2/v3? (prefer v3 write; read v2+v3 if struct-identical for needed fields — confirm; default to v3 only if uncertain). Reject non-little-endian / wrong magic / unsupported version.
- **Required metadata:** `general.type == "adapter"` (string), `adapter.type == "lora"` (string), `adapter.lora.alpha` present and finite (float32/float64 accepted on read; written as float32). `general.architecture` read if present (string) and preserved as metadata for round-trip; NOT used to accept unsupported layouts.
- **Supported targets (Llama-family GGUF base names only):** `blk.{i}.attn_q.weight`->q, `blk.{i}.attn_k.weight`->k, `blk.{i}.attn_v.weight`->v, `blk.{i}.attn_output.weight`->o, `blk.{i}.ffn_gate.weight`->gate, `blk.{i}.ffn_up.weight`->up, `blk.{i}.ffn_down.weight`->down. Same canonical target set as PEFT path. Any other tensor/base name (token_embd, norms, experts/MoE, unknown projections, LoRA-plus extras) => loud `NotSupportedException/InvalidOperationException` naming the tensor.
- **Tensor types:** F32 (ggml_type 0), F16 (1), BF16 (30) accepted on read (converted to float32 like SafeTensorsReader does); export writes F32 by default with optional F16/BF16 (mirror PeftLoraWeightDType? or a GGUF-specific enum) — keep explicit.
- **Shape/transpose:** identical to PEFT: GGUF lora_a ne=[in,rank] / logical [rank,in] -> Nivara A [in,rank] (transpose). lora_b ne=[rank,out] / logical [out,rank] -> Nivara B [rank,out]. Validated against rank and inferred in/out features. No silent mismatch.
- **No quantized adapter tensors** (Q4_*, IQ*, etc.) — reject loudly.
- **No new deps.** Implementation in `Nivara.Extensions/AI` (adapter-domain mapping), matching `PeftLoraAdapterIO`. GGUF container read/write is a small internal helper (private/static) inside the Extensions assembly; no new public generic GGUF API in core.
- **LoadAuto integration:** extend `LoraAdapterIO.LoadAuto` to detect GGUF magic / `.gguf` extension for existing files and dispatch to GGUF loader. Preserve existing `.nva` / PEFT dir / adapter_config.json behavior.

## Blast radius

- New: `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` (public static IO, + internal GGUF container helpers). Possible small internal helper type in same file/namespace.
- Edit: `src/Nivara.Extensions/AI/LoraAdapterIO.cs` (`LoadAuto` GGUF detection only; no change to Save/Load/Validate behavior).
- Tests (new): `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` (round-trip, transpose equivalence, metadata, validation/rejection cases, LoadAuto dispatch).
- Docs/plan cleanup: delete `docs/plan/IO-LORA-LENS.md` (stale per issue #1777) — docs count/pins check required.
- No change to canonical `.nva` format, no change to PeftLoraAdapterIO, no change to LoRA math/merge/apply, no change to Silk runtime.

Downstream callers of `LoraAdapterIO.LoadAuto` gain GGUF support (NivaraChat `--adapter` already routes through LoadAuto/PEFT path — confirm). Existing callers unaffected.

## Planned commits

1. `docs: plan #1777 GGUF LoRA adapter interop in TODO.md` (this file)
2. `feat: add GGUF LoRA adapter import/export` (GgufLoraAdapterIO + LoadAuto detection + tests)
3. `docs: remove stale IO-LORA-LENS plan` (delete `docs/plan/IO-LORA-LENS.md` after reviews/confirming nothing left to salvage) — may be combined only if trivial; prefer separate.
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Verification

- Ask before running `dotnet test` / long-running commands.
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufLoraAdapterIO|FullyQualifiedName~PeftLoraAdapterIO|FullyQualifiedName~LoRALinearTests|FullyQualifiedName~LoraAdapterLoaderTests|FullyQualifiedName~Nivara.Tests.Silk.PeftLoraAdapterInteropTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- `EveryGatedBlock_CompilesWithoutErrors` / docs gates if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm DocsCoveragePins if any top-level `docs/*.md` added/removed (plan file is under `docs/plan/`, not top-level).

## GitHub issues log

- [ ] #1777 — this issue (GGUF adapter import/export + stale plan cleanup). No new deferred issues yet; create immediately if discovered during execution.

## Review notes / gates

- G1: ground format mapping (GGUF ne/shape/transpose, metadata keys, supported types) against spec + llama.cpp behavior before coding. Escalate any ambiguity (version acceptance, alpha type, arch handling) to human.
- G2: branch review as a whole + against this TODO before deleting TODO. Ensure no silent unsupported-case acceptance, no PEFT/canonical regression, transpose round-trip pinned.

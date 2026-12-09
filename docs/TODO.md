# Plan: PEFT LoRA adapter interop (HF safetensors) (#1763)

## Problem

Issue #1763 asks for Hugging Face PEFT LoRA adapter interoperability so Nivara can consume (and optionally export) the industry-standard adapter layout:

- `adapter_config.json` (base model name, `r`, `lora_alpha`, `target_modules`, `peft_type=LORA`, bias/task type, ...)
- `adapter_model.safetensors` (preferred; `adapter_model.bin` out of scope)

Nivara already has a canonical LoRA adapter artifact (`lora_adapter` v1 `.nva`, `Nivara.AI.LoraAdapterIO` / `LoraAdapterBundle`) and CPU/Silk load/apply paths. Missing piece is PEFT-format import (and export nice-to-have) mapped to Nivara targets for Llama-family models.

## Grounding / constraints (G1)

- No new third-party dependencies. Use `System.Text.Json` + existing `Nivara.IO.SafeTensorsReader`/`SafeTensorsWriter` (core) and existing `LoraAdapterIO`/`LoraAdapterBundle` (Extensions).
- Placement: `src/Nivara.Extensions/AI/` (`namespace Nivara.AI`), consistent with existing LoRA artifact IO; core stays dependency-free. (User confirmed.)
- Supported path: CPU apply required at minimum; Silk support/verification required (user confirmed). Silk consumes the canonical `LoraAdapterArtifact` via `SilkLoraAdapterLoader`/runners, so a correct PEFT->canonical import is the shared path.
- Fail fast with clear errors (no silent partial load) on rank/alpha/target/shape/count/format mismatches, mirroring `LoraAdapterIO` validation.

## Supported PEFT subset (v1, explicit)

- Files: `adapter_config.json` + `adapter_model.safetensors` in the same adapter directory. `adapter_model.bin` NOT supported (clear error).
- `peft_type` must be `LORA` (case-insensitive). `bias` must be `none` or absent (reject `all`/`lora_only` explicitly; Nivara LoRA has no bias terms).
- Config fields used: `r` (rank), `lora_alpha` (alpha; accept `alpha` alias if present), `target_modules` (list), `base_model_name_or_path` (optional, carried as `BaseModelId` when present). `modules_to_save` (non-empty) rejected (unsupported). Unknown/unneeded fields ignored unless they imply unsupported behavior.
- Targets (Llama-family): `q_proj->q`, `k_proj->k`, `v_proj->v`, `o_proj->o`, `gate_proj->gate`, `up_proj->up`, `down_proj->down`; canonical names (`q,k,v,o,gate,up,down,ffn`) also accepted. Unknown targets rejected.
- Tensor key pattern (Llama-family PEFT): `...layers.{layer}.{self_attn|mlp}.{proj}.lora_{A|B}.weight` (tolerate common `base_model.model.` prefix variants by parsing from the right; reject unmapped/ambiguous lora tensors in supported families).
- Dtype: load as float (SafeTensorsReader supports F32/F16/BF16/I32/I64); stored into canonical artifact as float32 (same as existing `LoraAdapterIO`).

## Key semantics / correctness risk

- **A/B orientation (must be proven):** PEFT uses `lora_A.weight` shape `[r, in_features]`, `lora_B.weight` shape `[out_features, r]` (delta `scale * B @ A` in PEFT weight orientation). Nivara uses A `[in, r]`, B `[r, out]` with forward `base(x) + (alpha/r) * ((x@A)@B)`. Import MUST transpose (`[r,in] -> [in,r]`, `[out,r] -> [r,out]`) and validate inferred in/out/rank. Numeric equivalence test required.
- **Deterministic slot order:** layer ascending; within layer canonical projection order Q,K,V,O,Gate,Up,Down filtered to selected targets — matches `LlamaForCausalLM.AttachLora` and `SilkLoraAdapterLoader.BuildExpectedSlots`/trainer enumeration. No silent partial load; missing/extra/duplicate slots rejected.

## Proposed changes

1. **`src/Nivara.Extensions/AI/PeftLoraAdapterConfig.cs` (or similar small DTO)**
   - Config DTO for deserializing `adapter_config.json` (r, lora_alpha/alpha, target_modules, base_model_name_or_path, peft_type, bias, modules_to_save, task_type).
2. **`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs`**
   - `Load(string adapterDirectory)` / `Load(string configPath, string weightsPath)` -> `LoraAdapterArtifact`.
   - Parse+validate config; read safetensors; map keys to (layer,target,A/B); validate completeness/consistency (every selected target per layer, consistent layer indices 0..N-1 contiguous, matching ranks/features, no extras/duplicates); transpose A/B to Nivara layout; build manifest+slots in deterministic order; call `LoraAdapterIO.Validate` before returning.
   - `Save(string adapterDirectory, LoraAdapterArtifact artifact)` (nice-to-have): write `adapter_config.json` + `adapter_model.safetensors` from a canonical artifact (inverse transpose, PEFT key names, deterministic). Supported subset only.
   - Clear error messages naming offending field/tensor.
3. **Public API surface**
   - New public types/methods in Extensions require `PublicAPI.Unshipped.txt` updates and build validation. No new deps.
4. **Tests**
   - `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs`: config parse valid/invalid (peft_type, bias, missing/invalid rank/alpha/targets, modules_to_save, unknown target); target/key mapping; transpose+numeric equivalence (synthetic fixture) proving A/B orientation; import-then-apply via `LoraCpuApplier` onto `LoRALinear` matches reference; rejects shape/rank/alpha/target/base-model/layer mismatch/missing/extra tensor with clear errors.
   - Silk verification: `tests/Nivara.Tests/Silk/PeftLoraAdapterInteropTests.cs` asserting imported artifact validates with `SilkLoraAdapterLoader.BuildExpectedSlots`/`ValidateAndParse` for q,v and FFN-inclusive target sets and expected order/shapes. (Deterministic wiring proof; Silk consumes canonical artifact.)
5. **Docs**
   - `docs/LORA.md`: add "PEFT (Hugging Face) adapter interop" section (supported subset, mapping, A/B transpose convention, CPU apply example, Silk load note, unsupported cases). Keep claims honest.

## Blast radius

- New files in `src/Nivara.Extensions/AI/` (additive). No behavior change to existing `LoraAdapterIO`/`LoraCpuApplier`/Silk loader except reuse.
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` updated for new public API.
- Tests additive.
- Docs: `docs/LORA.md` updated (docs tests/snippet gate affected by docs namespace change; citation/pin review required before PR).
- No core changes, no dependency changes.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapter|FullyQualifiedName~LoRALinearTests|FullyQualifiedName~SilkLoraAdapterLoaderTests"` (ask before running full suite).
- Docs gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Pack validation for Extensions if public API changes.

## Planned commits

1. `docs: plan PEFT LoRA adapter interop in TODO.md` (this file)
2. `feat: add PEFT LoRA adapter import/export for Llama-family models`
3. `test: cover PEFT LoRA adapter mapping and validation`
4. `docs: document PEFT LoRA adapter interop`
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] (none yet) — record any deferred/follow-up issues discovered during execution immediately.

## G1 grounding notes

- Confirmed no existing PEFT naming in codebase (`adapter_model.safetensors/peft_type/lora_A.weight` = no matches). 
- PEFT A/B convention to prove by numeric test: A `[r,in]`, B `[out,r]` (HF PEFT LoRA). Import transposes to Nivara A `[in,r]`, B `[r,out]`.
- Silk path verified by validating imported artifact against `SilkLoraAdapterLoader.BuildExpectedSlots/ValidateAndParse` and existing bundle load contracts (deterministic, no GPU required for wiring proof).
- Human confirmed: CPU + Silk support/verification; placement in Nivara.Extensions. Export included as nice-to-have if small.

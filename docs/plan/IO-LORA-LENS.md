# LoRA ecosystem alignment (IO lens)

*Captured: 2026-12-06. Context: analysis of Nivara's current LoRA implementation and what "industrial alignment" / ecosystem participation should mean (export/import, vendor usage).*

## Current state (grounded)

- **Core adapter math** is standard LoRA: `LoRALinear<T>` / `LoRALinear<TModel,TWeight>` (`src/Nivara/AutoDiff/Nn/LoRALinear.cs`) wraps a frozen `Linear` as `y = base(x) + (alpha/r) * ((x @ A) @ B)`, with `A: [in, r]` (Kaiming) and `B: [r, out]` (zero) so step-0 == base; `Merge()` folds `scale * A@B` into the base weight. Aliases `A/B/LoraA/LoraB/AdapterA/AdapterB` exist.
- **Two Nivara-native formats (intentional, not interchangeable):**
  - `nivara-lora-adapter-v1` (`src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs`, `internal`): single adapter, JSON+base64, tensors named `A`/`B` with shapes `[in,r]`/`[r,out]`, metadata `{format,type,version,baseModelId,rank,alpha,targets}`.
  - `nivara-lora-sft-adapters-v1` (`src/Nivara.Extensions/Silk/LoraSftAdapterBundle.cs`, `public`): multi-adapter bundle (one entry per layer×target), JSON+base64 per entry (`a`/`b`, `aShape`/`bShape`, index/layer/target), shared by CPU+Silk SFT/train/eval and by NivaraChat `--adapter`.
- **Consumption is split:** CPU load/apply is sample-local (`samples/Nivara.Samples/Chat/Helpers/LoraAdapterLoader.cs` → `LlamaForCausalLM.AttachLora` + copy A/B); Silk has its own loader/validation (`src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs`) and runtime apply; NivaraChat wires both (`--adapter`; CPU also `--merge-adapter`; Silk merge is explicitly unsupported/no fallback). NivaraInference does not expose adapter flags.
- **Model/target mapping (Llama-family):** `LlamaForCausalLM.AttachLora` (`samples/Nivara.Samples/LlamaForCausalLM.cs`) targets `Q/K/V/O` -> `self_attn.{q,k,v,o}_proj` and `FFN` -> `mlp.{gate,up,down}_proj` per layer; loader reads HF-style keys `model.layers.{i}.self_attn.q_proj.weight` etc. (so the base model is already HF-Llama-family-aligned).
- **Ecosystem hooks that already exist:** SafeTensors *reader* (memory-mapped, `src/Nivara.Extensions/AI/SafeTensorsLoader.cs`); `docs/plan/IO.md` already defines the roadmap (P2 SafeTensors writer, P3 supported binary adapter/model artifact + promoted load/merge/save, P5 “PEFT-compatible adapter export (scoped mapping, documented limits)”). No SafeTensors writer, no PEFT import/export, no promoted (non-sample-local) CPU loader API today.

## What “industrial LoRA ecosystem” alignment means (de facto)

The lingua franca is Hugging Face PEFT adapter format (consumed by PEFT/Transformers, vLLM, TGI, many converters/tools; llama.cpp uses its own GGUF-adapter path, but PEFT->GGUF conversion is common):

- **Files:** `adapter_config.json` + `adapter_model.safetensors` (preferred; `.bin` also seen). (HF PEFT checkpoint docs: https://huggingface.co/docs/peft/developer_guides/checkpoint)
- **Config (minimum):** `peft_type: "LORA"` + `target_modules` (for known arches can be inferred, but for portability we should write them). **Write these too for real interop:** `r`, `lora_alpha`, `lora_dropout` (0.0 for us), `bias` ("none"), `task_type` (e.g. `"CAUSAL_LM"`), `base_model_name_or_path`, `inference_mode` (true for exported inference adapter), `modules_to_save` (null/[]), and `fan_in_fan_out` (false for our Linear). (See PEFT `LoraConfig` / docs; e.g. https://huggingface.co/docs/peft/package_reference/lora, config schema in `peft`.)
- **Tensor naming:** PEFT state dict keys look like `base_model.model.<module_path>.lora_A.weight` / `.lora_B.weight` (adapter name stripped on save; `default` implied). For a Llama-family causal LM the module path is `model.layers.{i}.self_attn.q_proj` / `k_proj` / `v_proj` / `o_proj` / `mlp.gate_proj` / `up_proj` / `down_proj` (matches our loader’s HF key layout minus the `weight` suffix).
- **Tensor semantics/shapes:** PEFT LoRA linear stores `lora_A.weight` as `[r, in]` and `lora_B.weight` as `[out, r]` (row-major nn.Linear convention); delta is `B(A(x)) * (alpha/r)`.
- **Nivara <-> PEFT mapping (important, because our layout differs):** Nivara stores `A` as `[in, r]`, `B` as `[r, out]` and computes `x @ A @ B`. This is the transpose of PEFT’s matrices:
  - PEFT `lora_A.weight [r, in]`  == transpose(Nivara `A [in, r]`)
  - PEFT `lora_B.weight [out, r]` == transpose(Nivara `B [r, out]`)
  - scaling is the same (`alpha/r`; we don’t support rsLoRA/DoRA/etc., so `use_rslora=false`).
  Target-module name mapping (our flag -> HF module suffix): `q->q_proj, k->k_proj, v->v_proj, o->o_proj, gate->gate_proj, up->up_proj, down->down_proj` (`ffn` expands to gate/up/down).

## Gaps (why we’re not “participating” yet)

1. **No PEFT-format import/export** (the main ecosystem blocker).
2. **No SafeTensors writer** (export depends on it; IO plan P2).
3. **No supported, non-sample-local load/merge/save API** for the common “.NET app uses my fine-tuned adapter” case (IO plan P3); CPU load is duplicated/sample-owned.
4. **Nivara-native formats are JSON+base64** (large/slow) and two-shape’d; no single canonical binary artifact (IO plan P3/P0).
5. **Metadata insufficient for round-tripping interop:** SFT bundle lacks full base-model identity/config linkage and per-entry module-path provenance beyond index/target/layer (and CPU bundle sometimes omits layer/target); no explicit `task_type`, `bias`, dropout/rsLoRA/DoRA semantics (we only support the plain case).
6. **Scope boundary not expressed as a contract:** only Llama-family (Qwen/SmolLM proven) is real; `fan_in_fan_out`, modules_to_save, embedding/adaption-prompt, quantized/adapters variants, and non-Llama naming are not supported—but that’s fine if declared.

## What we should do (recommended, prioritized; aligns with `docs/plan/IO.md`)

**P0/A — Define the LoRA interop contract (small, decision-closing).**
- Declare supported scope: *plain LoRA, bias=none, no dropout/rsLoRA/DoRA/VeRA, no modules_to_save, Llama-family modules (`q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`) for Qwen2.5/SmolLM-shaped configs we test*. Everything else = clear “not supported” error.
- Freeze a canonical module-path mapping (table above) and the Nivara<->PEFT transpose rule.
- Pick the Nivara-native canonical going forward (IO plan P3): binary v2 artifact as default write; keep v1/SFT-v1 read.

**P1/B — P2 dependency: SafeTensors writer** (`Nivara.Extensions/AI`, next to loader). Required for PEFT `adapter_model.safetensors` and for weight export.

**P2/C — PEFT export (the “participate in ecosystem” deliverable, scoped).**
- API (placement per P0/IO plan boundary, but likely `Nivara.Extensions/AI` or a model-io type; *not* sample-local): e.g. export an attached/loaded adapter set to a directory/file pair (`adapter_config.json`, `adapter_model.safetensors`).
- Emit `adapter_config.json` with at least: `peft_type`, `task_type="CAUSAL_LM"`, `base_model_name_or_path` (caller-supplied), `r`, `lora_alpha`, `lora_dropout=0.0`, `bias="none"`, `target_modules` (HF names like `["q_proj","v_proj"]` derived from targets), `fan_in_fan_out=false`, `modules_to_save=[]/null`, `inference_mode=true`, plus `revision:null`/`use_rslora:false` as honest defaults.
- Emit safetensors tensors with PEFT keys `base_model.model.model.layers.{i}.{attn|mlp}.{proj}.lora_{A|B}.weight` and **transposed-to-PEFT** shapes/dtypes (float16/bfloat16/float32 as selected; default float16 is common, but follow the model/explicit option). Validate rank/alpha/target coverage matches the attached adapters.
- Round-trip guarantee (definition of done): export -> load back into Nivara (our importer) == identical A/B numerically; and export is readable by PEFT-style key/layout (verifiable with a small Python/PEFT or structural check in tests). Document “scoped to supported Llama-family modules”.

**P3/D — PEFT import (lets .NET users consume the ecosystem).**
- Read `adapter_config.json` + `adapter_model.safetensors` (using existing SafeTensors reader). Validate: `peft_type==LORA`, supported `bias/rsLoRA/DoRA/dropout/modules_to_save` = defaults/none, target_modules mappable, shapes match `[r,in]`/`[out,r]`.
- Map to Nivara by transposing back to `[in,r]`/`[r,out]` and attaching to `LlamaForCausalLM` (or to the Silk runner slot map) by layer+module path. Return/produce the same in-memory adapter objects our runtime uses.
- Clear errors on unsupported config (don’t silently misapply).

**P4/E — Promote the “use later in .NET” native path (IO plan P3, ecosystem-adjacent).**
- Move CPU load/apply/merge behind a supported public API (core/Extensions, not `samples/*`); unify validation with `SilkLoraAdapterLoader` rules; keep `nivara-lora-sft-adapters-v1` read, add binary v2 default write. This is what makes .NET consumption first-class independent of Python.

**P5/F — Secondary interop (only after P2/C).**
- GGUF adapter export/import is a separate format/ecosystem (llama.cpp) with different naming/quantization rules; treat as its own scoped follow-up, not part of “PEFT alignment”.
- “Merge + export merged base weights as SafeTensors” (for serving stacks that don’t take adapters) — pairs naturally with P3/E merge+save.

## Concrete risks / things to get right

- **Transpose direction is easy to get wrong** (PEFT A is `[r,in]`, ours `[in,r]`; PEFT B `[out,r]`, ours `[r,out]`) — lock with a golden round-trip test.
- **Key prefix varies across PEFT versions/wrappers** (`base_model.model.model.layers...` for LlamaForCausalLM is common, but be robust on import by matching the `.<module_path>.lora_A.weight` suffix; emit the canonical form on export).
- **Only plain LoRA**: reject/ignore-none `use_dora`, `use_rslora`, non-zero dropout semantics on load (dropout is train-time only but config should be honest), non-`none` bias, `modules_to_save`, `lora_embedding_*`.
- **Dtype/quantization**: export float weights; do not claim quantized-LoRA/QLoRA adapter compatibility.
- **Provenance**: carry `base_model_name_or_path`/base-model-id through bundle->export so the exported adapter is self-describing.
- **Keep guardrails**: no silent CPU fallback on Silk paths; no false “works with every PEFT model” claim—document supported matrix (Qwen2.5-0.5B / SmolLM-135M, Llama-family targets listed).

## Net recommendation

The practical “industrial alignment” slice is **SafeTensors writer + PEFT adapter export/import (scoped, well-mapped) + promoted native load/merge/save**. That makes Nivara-trained adapters usable in the HF/PEFT/vLLM world and makes external PEFT adapters usable in .NET/Nivara, which is the real ecosystem participation point. This aligns with `docs/plan/IO.md` (P2/P3/P5) and should be executed with the IO plan's contract-first discipline (no ambiguous v1 fields; clear supported scope; read-compat for existing bundles).
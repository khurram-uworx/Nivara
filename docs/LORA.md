# LoRA fine-tuning for small language models (SLMs)

> **Role:** Stable public guide for Nivara's LoRA SLM fine-tuning showcase. This is the single LoRA doc; implementation history lives in git history and linked issues/PRs.

This document describes the LoRA SLM fine-tuning showcase: a generic, Llama-family
causal-LM LoRA path that runs on CPU (reference) and Silk/OpenCL (iGPU), with a
behavioral/domain-adaptation scenario (worklog -> structured `LogTime`).

## Status

- **CPU reference path:** implemented and tested (unit tests + trainer tests).
- **Silk/iGPU path:** implemented (`SilkLlamaLoRATrainer`) for training and evaluation on Qwen2.5-0.5B-Instruct and SmolLM-135M-Instruct workflows (per this guide), with canonical `lora_adapter` artifact semantics (`Nivara.AI.LoraAdapterIO`).
- **PEFT interop:** import/export of Hugging Face PEFT LoRA adapters (`adapter_config.json` + `adapter_model.safetensors`) for supported Llama-family targets via `Nivara.AI.PeftLoraAdapterIO` (converts to/from the canonical `lora_adapter` artifact). See [PEFT (Hugging Face) adapter interop](#peft-hugging-face-adapter-interop).
- **Silk `ft-eval`:** `--mode ft-eval --silk` evaluates Qwen/SmolLM causal-LM LoRA adapters on Silk/OpenCL with base-vs-adapted reporting; missing OpenCL/device errors clearly with **no silent CPU fallback**.
- **Silk `ft-lora`:** `--mode ft-lora --silk` runs Silk training; reports include loss/val-loss and generation-eval parity reporting with the CPU path (see release certification section below).
- **NivaraChat (Qwen/SmolLM, Silk):** `--adapter <path>` loads a canonical LoRA adapter artifact into Silk inference sessions; `--merge-adapter --silk` is supported via native Silk runtime-buffer merge (`LoadAdapterBundle` + `MergeLoadedAdapter`; no whole-model CPU materialization). INT8/INT4 quantized base weights are not supported for merge (fail loudly; use runtime `--adapter`). CPU paths support `--adapter` and `--merge-adapter`.
- See [Release certification / claim boundary](#release-certification--claim-boundary) for what is release-certified vs best-effort and required evidence.

## Release certification / claim boundary

This section defines **release certification** criteria for Silk Qwen/SmolLM LoRA workflows and aligns claims with `docs/SILK-PARITY.md` status labels.

- **Claim labels (aligned with SILK-PARITY):** **Supported (release claim)** means evidence-backed parity/certification criteria below are satisfied and documented. **Supported (best-effort / documented limits)** means the feature works in practice but has limits, hardware/driver assumptions, or evidence gaps preventing a blanket release claim. **Not supported (by design)** means intentionally excluded. **TBD** means not yet assessed.
- **Current status (honest):** For Qwen/SmolLM LoRA workflows listed below, Nivara provides **implemented, best-effort** behavior with recorded evidence. A **release-certified** claim is **not** made beyond the criteria satisfied by that evidence; where criteria are not met, use best-effort wording.

### Scope (supported checkpoints/configs and workflows)

- **Checkpoints/configs (documented):** Qwen2.5-0.5B-Instruct (`--template qwen`) and SmolLM-135M-Instruct (`--template smollm`) as exercised in this guide and parity tests. Other Llama-family checkpoints are out of scope unless separately documented.
- **Workflows in scope:**
  - **Training/eval CLI (Silk):** `ft-lora --silk` (Silk training) and `ft-eval --silk` (Silk evaluation) in `samples/NivaraFineTuning` (Qwen/SmolLM). Silk requires an available OpenCL device; failures are **clear and immediate** (no silent CPU fallback).
  - **Inference adapter consumption (Silk, NivaraChat):** `--adapter <path>` on `--qwen`/`--smollm` with `--silk` loads a canonical `lora_adapter` artifact into the Silk session (via `SilkLoraAdapterLoader` / runner integration). `--merge-adapter --silk` merges the loaded adapter into Silk runtime weight buffers natively (`MergeLoadedAdapter`; no whole-model CPU materialization). INT8/INT4 quantized base weights are not supported for merge (fail loudly). CPU paths support both `--adapter` and `--merge-adapter`.
  - **NivaraInference (smollm/qwen, parity scope):** Exposes `--adapter <path>` / `--merge-adapter <path>` for supported `smollm`/`qwen` inference modes (same artifact inputs as NivaraChat: canonical `.nva`, PEFT adapter directory, or `.gguf` via `LoraAdapterIO.LoadAuto`). Supported modes: smollm default/benchmark/generate/profile; qwen default/tools/benchmark/profile/`--plain`. Rejected with clear errors: other models, `smollm ab`, `--synthetic-weights`, and `qwen distill`. CPU apply/merge requires float compute (`--precision f32` or `native`); bf16/fp16 CPU compute is rejected. `--merge-adapter --silk` merges into Silk runtime weight buffers natively (`LoadAdapterBundle` + `MergeLoadedAdapter`; no whole-model CPU materialization). INT8/INT4 quantized base weights are not supported for merge (fail loudly). No silent CPU fallback during inference. If both flags are set, `--merge-adapter` wins (warning).

### Evidence required for a “release-certified parity” claim (Qwen/SmolLM Silk LoRA)

A release-certified claim (per SILK-PARITY **Supported (release claim)**) requires, at minimum:

- **Automated tests (evidence recorded in-repo; CI budget policy):**  
  - **CI-safe (no GPU, no weights):** `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs` and `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs` for bundle loading/validation behavior (CPU-side contract tests; relevant to interop). These run under the normal CI filter.
  - **GPU-gated synthetic parity (dev machine only, excluded from CI):** `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (`[Category("Gpu")]`): synthetic parity for forward logits/last-token behavior in scope, prompt-masked CE loss, LoRA gradients, and 1-step TrainStep/Adam weight parity, plus adapter bundle round-trip/load interop checks as exercised by these tests. `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` (`[Category("Gpu")]`) and `tests/Nivara.Tests/Gpu/SilkGemmGemvLoraTests.cs` (`[Category("Gpu")]`) for LoRA decode/fusion and GEMV/GEMM+LoRA kernel parity evidence.
  - **Device-specific real-checkpoint smoke (dev machine only, never CI):** `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` includes real-checkpoint forward+loss smoke tests marked `[Explicit, Category("Gpu")]` (Qwen2.5-0.5B-Instruct, SmolLM-135M-Instruct scenarios as written). These require a local checkpoint and OpenCL device; they skip with a clear reason when prerequisites are missing. Results are evidence for the recorded device/config only and do **not** constitute portable release certification. **No weights tests and no GPU tests run on CI.**
- **Tolerances/rules (current recorded baselines):** As documented in [Parity, evidence, and guardrails](#parity-evidence-and-guardrails) (synthetic GPU-gated parity tolerances A–E; any widening requires documented rationale). Certification claims must not relax these without an explicit, reviewed rationale.
- **Hardware/driver assumptions:** OpenCL-capable GPU/iGPU with a working driver/runtime for the test environment. GPU-gated tests are skipped or fail per environment capability; evidence is not universal across vendors/drivers.
- **Behavioral guardrails (must hold):** No silent CPU fallback for `--silk` paths in FineTuning (OpenCL required or clear error). For `--merge-adapter --silk` in NivaraChat/Inference, merge is performed natively in the Silk runtime by folding the loaded LoRA delta into runtime weight buffers (`MergeLoadedAdapter`); no whole-model CPU materialization and no silent CPU fallback during inference. INT8/INT4 quantized base weights are not supported for merge (fail loudly). Adapter artifact format is canonical `lora_adapter` v1 (`Nivara.AI.LoraAdapterIO`); CPU↔Silk interop is governed by shared validation (rank/alpha/count/shapes/target slots) as implemented.

### What is “release-certified” vs “device-specific smoke” (explicit)

- **Release-certified (only when criteria above are satisfied):** A documented statement that Qwen/SmolLM Silk LoRA train/eval and Silk inference adapter-load (`--adapter`) behavior meet the listed automated evidence, tolerances, supported configs, and guardrails for the stated scope. This repository **does not** currently assert blanket release certification for real-checkpoint multi-device coverage beyond recorded runs.
- **Device-specific smoke / best-effort:** Runs on a particular machine/driver (including `[Explicit]` real-checkpoint smokes) demonstrate behavior on that configuration but are **not** portable certification. Ongoing gaps (additional CI/GPU evidence, broader device matrix, formal release evidence capture) are tracked via the parity matrix and linked issues (e.g. `#1569`, `#1566`).

### Artifact format and interop (consistency)

- **Canonical `lora_adapter` v1** (`Nivara.AI.LoraAdapterIO` / `LoraAdapterBundle`): single binary artifact format (envelope + manifest + raw tensor blocks) used by CPU and Silk trainers and consumed by CPU/Silk inference loaders for Qwen/SmolLM where supported. Loaders validate format/kind/version, rank/alpha/count/shapes/target expectations; invalid or mismatched artifacts fail fast.
- Legacy JSON adapter formats (`nivara-lora-sft-adapters-v1`, `nivara-lora-adapter-v1`) are superseded; they are not read by the canonical loader. Use the canonical `lora_adapter` v1 artifact.

## End-to-end runbook

### Prerequisites

- .NET 11 SDK (repo-pinned; see `Directory.Build.props` / csproj files).
- A Llama-family causal-LM checkpoint in `samples/data/...` (Qwen2.5-0.5B-Instruct headline;
  SmolLM-135M-Instruct for genericity verification).
- Worklog seed data: `samples/data/worklog/train.jsonl`, `samples/data/worklog/test.jsonl`.
  Generate deterministic data if needed:

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-generate ^
  --out-dir samples/data/worklog --seed 42 --max-examples 450 --force
```

### Train (CPU reference)

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --train-data samples/data/worklog/train.jsonl ^
  --val-data samples/data/worklog/test.jsonl ^
  --template qwen --epochs 1 --max-examples 32 --max-len 256 ^
  --rank 8 --alpha 16 --targets q,v --seed 42 --out-dir out/worklog-lora
```

### Native training (Tier A) vs native-weight inference

- **Native-weight inference** keeps weights in a narrow storage dtype (for example BF16/F16) and runs compute in F32/widened paths. It is an inference/memory path, not training.
- **Tier A native training** (ADR-012) keeps trainable native weights as authoritative F32/TModel masters with F32 optimizer state; native `TWeight` storage is synced at defined boundaries (post-optimizer-step default). Tier A is a memory/storage contract, not narrow-compute BF16/Half training. **Tier B narrow-compute training is deferred/unsupported.**

For a CPU proving-ground smoke (tiny/synthetic fixtures, no model download), see `tests/Nivara.Tests/AutoDiff/NativeTrainingProvingGroundTests.cs`. For the cross-dtype capability matrix and API semantics, see [AUTODIFF.md](AUTODIFF.md#native-training-tier-a-mixed-precision).

The CPU LoRA SFT trainer also supports additive training-checkpoint resume:

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --train-data samples/data/worklog/train.jsonl ^
  --val-data samples/data/worklog/test.jsonl ^
  --template qwen --epochs 1 --rank 8 --alpha 16 --targets q,v --seed 42 ^
  --out-dir out/worklog-lora --training-checkpoint out/worklog-lora/training_checkpoint.json

dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --train-data samples/data/worklog/train.jsonl ^
  --val-data samples/data/worklog/test.jsonl ^
  --template qwen --epochs 1 --rank 8 --alpha 16 --targets q,v --seed 42 ^
  --out-dir out/worklog-lora --training-checkpoint out/worklog-lora/training_checkpoint.json ^
  --resume-from-checkpoint out/worklog-lora/training_checkpoint.json
```

### Train (Silk/iGPU)

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora --silk ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --train-data samples/data/worklog/train.jsonl ^
  --val-data samples/data/worklog/test.jsonl ^
  --template qwen --epochs 1 --max-examples 4 --max-len 128 ^
  --rank 4 --alpha 8 --lr 2e-4 --out-dir out/worklog-lora-silk --log-every 1 --seed 42
```

Silk requires an available OpenCL device. The command fails clearly if OpenCL is unavailable; it
does not fall back to CPU.

### Evaluate (CPU or Silk)

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --test-data samples/data/worklog/test.jsonl ^
  --adapter out/worklog-lora/lora-adapter.nva --template qwen
```

For Silk evaluation, add `--silk` (no CPU fallback):

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-eval --silk ^
  --model-dir samples/data/qwen2.5-0.5b-instruct ^
  --test-data samples/data/worklog/test.jsonl ^
  --adapter out/worklog-lora/lora-adapter.nva --template qwen
```

### Generic SmolLM verification

```bat
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora ^
  --model-dir samples/data/smollm-135m-instruct ^
  --train-data samples/data/worklog/train.jsonl ^
  --val-data samples/data/worklog/test.jsonl ^
  --template smollm --epochs 1 --max-examples 8 --max-len 128 ^
  --rank 4 --alpha 8 --targets q,v --seed 42 --out-dir out/worklog-lora-smollm
```

### NivaraChat adapter consumption

- CPU path: `--adapter <path>` / `--merge-adapter <path>` load a bundle into Qwen/SmolLM before
  prompting. Rank, alpha, and targets are read from the bundle header.
- Silk inference supports `--adapter <path>` for Qwen/SmolLM bundle consumption. `--merge-adapter`
  with `--silk` errors clearly (no silent fallback).

### Expected artifacts

- Adapter artifact: canonical `lora_adapter` v1 binary (`.nva`), saved/loaded via `Nivara.AI.LoraAdapterIO`.
- Optional training checkpoint: canonical `checkpoint` v1 binary artifact (`.nva`) when checkpointing is used by the training flow.
- Run reports: `ft-lora-report.json` / `ft-eval-report.json` plus Markdown companions, with
  device, params, losses/eval metrics, elapsed, adapter path + SHA256, and parity status.

## Design decisions and scope

- **D1 - FT scenario:** Worklog / company-assistant behavioral SFT (Nivara-native deterministic
  synthetic data). Natural-language worklog -> structured `LogTime` (`ticket`, `hours`, `date`).
  Conventions: standard office day = 8h; "all day"/"full day" = 8h (not 24h); "half day" = 4h;
  explicit durations used as stated; multi-ticket -> separate tool calls/records; ambiguous/non-worklog
  -> clarification. Eval reports before/after base vs LoRA-adapted metrics: valid structure, ticket,
  hours, date, multi-ticket, clarification/abstention, convention accuracy.
- **D2a - Silk/CPU parity, no compromise:** Real Silk causal-LM LoRA training for Qwen2.5-0.5B on
  iGPU with CPU/Silk parity required for release readiness. CPU-first or Silk-first execution is
  allowed; end state requires parity. No false iGPU claim.
- **D3 - Layering:** `LoRALinear`/adapter serializer and the reference Llama-family model (`LlamaForCausalLM`) stay in core; artifact/string attach extensions and adapter I/O stay in `Nivara.Extensions`; SFT dataset/training CLI in
  `samples/NivaraFineTuning`; shared helpers only when clearly reusable in `samples/Nivara.Samples`.
- **D4 - Data provenance:** Deterministic synthetic generator, no LLM required, seeded, provenance
  metadata/hash, refuse overwrite without `--force`. Maintainer-owned seed data lives under
  `samples/data/worklog/`.
- **D5 - Model scope:** Generic over Llama-family causal LMs (`LlamaForCausalLM<TModel,TWeight>`).
  Headline: Qwen2.5-0.5B-Instruct. SmolLM verifies genericity.

## Adapter format

- **Canonical `lora_adapter` v1** - multi-slot adapter artifact, one entry per (layer, target)
  (`Nivara.AI.LoraAdapterIO` / `Nivara.AI.LoraAdapterBundle`), shared by CPU and Silk trainers/loaders.
  Binary envelope + manifest + raw tensor blocks (no JSON/base64 tensor payloads). Loaders validate
  rank/alpha/count/shapes/targets and fail fast on mismatch.
- Legacy JSON formats (`nivara-lora-sft-adapters-v1`, `nivara-lora-adapter-v1`) are superseded; they are not read by the canonical loader. Use the canonical `lora_adapter` v1 artifact.

## PEFT (Hugging Face) adapter interop

Nivara can import (and export) the common Hugging Face PEFT LoRA adapter layout for supported
Llama-family models (`Nivara.AI.PeftLoraAdapterIO`).

- Input/export files: `adapter_config.json` + `adapter_model.safetensors` (same directory). `adapter_model.bin` is not supported.

**Supported subset (fail-fast):**

- `peft_type`: `LORA` (or absent). `bias`: `none` (or absent). `modules_to_save` must be empty/absent.
- Required config fields: `r` (> 0), `lora_alpha` (or `alpha`, > 0, finite), `target_modules`.
- Target modules (Llama-family): `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
  (canonical `q/k/v/o/gate/up/down` also accepted). Unknown/ambiguous targets are rejected.
- **Canonical manifest target-list rule:** `manifest.Targets` must be a distinct set in canonical order (`q, k, v, o, gate, up, down`, then `ffn` only when present). Duplicates and out-of-canonical-order target lists are rejected by `LoraAdapterIO.Save`/`Validate`/`Load` with an error that names the duplicate or shows the expected/canonical order. PEFT/GGUF interop produces the same canonical target list as a direct `.nva` save for the same logical adapter.
- **Partial FFN is preserved by interop:** PEFT, canonical `.nva`, and GGUF import/export accept any combination of `gate_proj`/`up_proj`/`down_proj` (canonical `gate`/`up`/`down`), and PEFT adapters round-trip without requiring the full trio. The reference model represents FFN LoRA as an atomic gate+up+down unit, so `LlamaForCausalLM.AttachLora` and `LoraMergedModelExporter` (which uses the same attach path) reject partial FFN with a clear message. Partial-FFN adapters remain usable through paths that support per-projection targets (for example the Silk adapter loader), or by supplying the full trio when attaching to the reference model.
- Tensor keys (Llama-family PEFT): `...layers.{L}.{self_attn|mlp}.{proj}.lora_{A|B}.weight`.
  Layers must be contiguous starting at 0; every selected target must be present per layer; extra/unmapped
  LoRA tensors are rejected (no silent partial load).
- Dtypes readable by `Nivara.IO.SafeTensorsReader` (F32/F16/BF16); imported tensors are stored as float32 in the canonical artifact.
- **Provenance contract:** if `base_model_name_or_path` is missing/empty, PEFT import defaults the canonical base model id to `"unknown"` for compatibility with real-world adapters. For strict provenance enforcement, load with `PeftLoraAdapterIO.Load(..., requireBaseModelNameOrPath: true)` (or validate `expectedBaseModelId` at apply/load time). Export writes the artifact's `BaseModelId` as `base_model_name_or_path`.
- Unsafe/unsupported config values are rejected (no silent misapply): `fan_in_fan_out=true` and `use_rslora=true`. `fan_in_fan_out=false`/omitted and `use_rslora=false`/omitted are accepted. Non-zero `lora_dropout` is accepted and ignored for inference (training-time only; no effect at inference); `lora_dropout=0`/omitted are also accepted.

**Mapping / orientation:**

- PEFT A is `[r, in]` and PEFT B is `[out, r]` (delta follows the PEFT LoRA convention). Nivara stores
  A as `[in, r]` and B as `[r, out]` (`delta = (alpha/r) * x @ A @ B`). Import transposes both; export
  transposes back.
- Slot order is deterministic: layer ascending, then `q, k, v, o, gate, up, down` filtered to selected targets
  (matches `LlamaForCausalLM.AttachLora` / Silk expected slots).

### Supported .NET consumption boundary

- **Supported (documented recipe):** consume a canonical Nivara `lora_adapter` v1 artifact (`.nva`) or a Hugging Face PEFT LoRA adapter directory (`adapter_config.json` + `adapter_model.safetensors`, supported subset above) on the **reference** Llama-family model `LlamaForCausalLM<TModel,TWeight>` (`Nivara.AutoDiff.Nn`, core). Proven scope: Qwen2.5-0.5B / SmolLM-135M (this guide and tests). Attach via the `Nivara.AI` extension methods (`AttachLora`), apply with `LoraCpuApplier`, then run on CPU; Silk consumption follows the existing Silk adapter-load/materialization path for supported Qwen/SmolLM runners.
- **Not a general model framework:** attachment is supported for the reference `LlamaForCausalLM` model only. Nivara does not expose a promoted generic "attach adapters to any model" framework API in this scope.
- **Scope contract (explicit):** PEFT/GGUF interop is intentionally hardcoded to Llama-family causal-LM conventions (PEFT `task_type=CAUSAL_LM`, key prefix `base_model.model.model.layers.*`, target vocabulary `q/k/v/o/gate/up/down`, GGUF `blk.{i}.*` Llama-family projection names). Suffix-tolerant import only maps known Llama-family projection names. Broader model families/task types require an explicit extension point (key naming + target/module mapping + task metadata), not ad-hoc widening.
- **NivaraInference CLI parity:** `samples/NivaraInference` exposes `--adapter`/`--merge-adapter` for the same supported smollm/qwen Llama-family/PEFT/canonical scope as NivaraChat (see guardrails above). Unsupported PEFT features/configs fail fast (see supported subset above).

### End-to-end consumption recipe (CPU, reference model)

1. **Load** the adapter (canonical `.nva` or PEFT directory/config auto-detected):

       // using Nivara.AI;
       var artifact = LoraAdapterIO.LoadAuto(adapterPath);

   To load a PEFT directory explicitly:

       var artifact = PeftLoraAdapterIO.Load(adapterDirectory);

2. **Attach** adapters on the supported reference model (`Nivara.AutoDiff.Nn.LlamaForCausalLM<TModel,TWeight>`). Attachment creates adapter modules (it does not load weights). The `Nivara.AI` extension overload reads canonical targets, rank, and alpha from the artifact:

       var adapters = model.AttachLora(artifact);

   Equivalent explicit form (same canonical target names as `artifact.Manifest.Targets`):

       var adapters = model.AttachLora(artifact.Manifest.Targets ?? [], artifact.Manifest.Rank, artifact.Manifest.Alpha);

3. **Apply** adapter weights (validates rank/alpha/count/shapes/targets; fails fast on mismatch):

       LoraCpuApplier.Apply(adapters, artifact);

   Optional validation inputs when you want an explicit base-model/target check:

       LoraCpuApplier.Apply(adapters, artifact, expectedBaseModelId: "Qwen/Qwen2.5-0.5B-Instruct", expectedTargets: artifact.Manifest.Targets);

4. **Run** on CPU using the normal `LlamaForCausalLM` forward/generation path. To bake the adapter into base weights (one-way merge):

       model.MergeAllAdapters();
       // or: LoraCpuApplier.MergeAll(adapters);

**Promoted merge + export merged base weights (SafeTensors):** for the supported Llama-family reference model, `Nivara.AI.LoraMergedModelExporter` provides a one-shot CPU workflow that validates, applies+merges a canonical adapter into a loaded model, and writes merged base weights as SafeTensors (dtype follows the template: `float`, `Half`, or `BFloat16`).

       // model is a loaded LlamaForCausalLM<TModel,TWeight>; template is the actual base checkpoint tensor dict (keys/shapes/dtype).
       var artifact = LoraAdapterIO.LoadAuto(adapterPath);
       LoraMergedModelExporter.SaveMergedSafeTensors(
           model,
           artifact,
           template,
           "merged-model.safetensors",
           expectedBaseModelId: "Qwen/Qwen2.5-0.5B-Instruct",
           expectedTargets: artifact.Manifest.Targets);

   **Template contract:** `template` must be the loaded base checkpoint tensor dictionary (keys, shapes, and non-null payloads matching the base checkpoint); its payload values are not copied into the output because every exported tensor is read from the model. It must contain every model-owned tensor with the exact model shape: `model.embed_tokens.weight`, `model.norm.weight`, every layer's `q/k/v/o_proj.weight`, `gate/up/down_proj.weight`, `input_layernorm.weight`, and `post_attention_layernorm.weight`, plus `q/k/v_proj.bias` only when the model was constructed with `qkvBias: true` (attention output projection never has a bias). `LlamaForCausalLM.ExportToTensorDict` fails with a clear error if a model-owned key is missing, has a mismatched shape or payload length, or the model weight is not loaded/contiguous. Template-only keys are rejected rather than copied through (a zero template payload can no longer corrupt the output); the one exception is `lm_head.weight` on a tied model, which is validated against the embedding shape and derived from the current embedding weights.

   **Embedded provenance metadata:** the merged SafeTensors header includes `__metadata__` entries that identify the source adapter without changing tensor keys or payloads:

   | Metadata key | Value |
   | --- | --- |
   | `nivara.provenance.kind` | `lora_merged` |
   | `nivara.provenance.version` | `1` |
   | `nivara.base_model_id` | adapter manifest base model id |
   | `nivara.adapter.format` / `nivara.adapter.kind` / `nivara.adapter.version` | adapter manifest identity |
   | `nivara.adapter.rank` / `nivara.adapter.alpha` | adapter manifest rank and round-trip float alpha |
   | `nivara.adapter.targets` | adapter targets as a JSON array in canonical manifest order (distinct, `q,k,v,o,gate,up,down`, then `ffn` if present) |
   | `nivara.adapter.content_sha256` | lowercase SHA-256 over canonical adapter content (including canonical target list) |
   | `nivara.adapter.source` | adapter file or directory basename (path overload only; artifact overload omits it) |

   The content hash covers manifest identity (format, kind, version, base model id, rank, alpha, targets) and every slot's index/layer/target/features plus the A/B IEEE-754 float bits, encoded with explicit little-endian integers and domain separation. It excludes free-form manifest metadata, template, trainable parameter count, container encoding, and local paths, so the same logical adapter hashes identically across canonical `.nva`, PEFT, and GGUF float32 containers and across both exporter overloads. The source value is a basename only; full local paths are never embedded. Metadata is informational and unauthenticated (it is read from the file header): readers must not treat it as proof of provenance or a trust boundary.

   **Verify provenance metadata:** use `LoraAdapterProvenance` to recompute the canonical hash or verify a merged file's metadata against a loaded adapter. This is an informational identity check (not tamper-proof), and the hash is defined for canonical float32 adapter content; lossy PEFT/GGUF dtypes may produce a different hash after conversion.

       var artifact = LoraAdapterIO.LoadAuto(adapterPath);
       string hash = LoraAdapterProvenance.ComputeContentSha256(artifact);

       var metadata = SafeTensorsReader.ReadMetadata("merged-model.safetensors");
       if (!LoraAdapterProvenance.TryVerifyMerged(metadata, artifact, out var reason))
           throw new InvalidOperationException($"Merged adapter provenance check failed: {reason}");

   **Validation and mutation semantics:** the exporter validates arguments/dtype support, `expectedBaseModelId`/`expectedTargets` provenance, adapter/model compatibility (slot count, targets, layers, feature shapes), and the template contract *before* mutating the model. The model must have no adapters attached or merged; attachment is single-shot and `AttachLora` rejects overwriting an existing adapter slot, so a repeated export throws instead of merging the delta twice. After validation the helper applies and merges the adapter into the passed model and writes the output; a failure during the final file write leaves the model merged (reload the base model to retry). For Silk, merged export/materialization remains an explicit CPU step (no native in-Silk merge path).

**Silk consumption note:** for supported Qwen/SmolLM Silk runners, load a canonical/PEFT adapter through the existing Silk adapter-load path (`--adapter` in NivaraChat, or `SilkLoraAdapterLoader` / runner integration). `--merge-adapter --silk` merges the loaded adapter into Silk runtime weight buffers natively (`MergeLoadedAdapter`; no whole-model CPU materialization). INT8/INT4 quantized base weights are not supported for merge (fail loudly; use runtime `--adapter` or a non-quantized path). Unsupported artifact/config cases fail clearly.

**Import PEFT -> canonical Nivara artifact (`.nva`):**

    var artifact = PeftLoraAdapterIO.Load(adapterDirectory);
    LoraAdapterIO.Save(
        "lora-adapter.nva",
        artifact.Manifest.BaseModelId ?? "unknown",
        artifact.Manifest.Rank,
        artifact.Manifest.Alpha,
        artifact.Manifest.Targets ?? [],
        artifact.Slots.ToList());

**Export (canonical -> PEFT):**

    PeftLoraAdapterIO.Save(artifact, outputDirectory); // writes adapter_config.json + adapter_model.safetensors (float32 weights)

    // Optional: choose weight dtype (float16 is ecosystem-friendly; float32 is the default/back-compat)
    PeftLoraAdapterIO.Save(artifact, outputDirectory, PeftLoraWeightDType.Float16);

Export writes `inference_mode=true`, `use_rslora=false`, `revision=null`, `lora_dropout=0.0`, `fan_in_fan_out=false`, and `modules_to_save=[]` for explicit, round-trippable config. Weight export supports `Float32` (default), `Float16`, and `BFloat16` (`PeftLoraWeightDType`); F16/BF16 exports are representation-lossy compared to float32 values.

Unsupported/out of scope: `.bin` weights, non-Llama key layouts, bias/modules-to-save, rank-pattern/adapter
composition features.

## GGUF LoRA adapter interop

Nivara can import (and export) LoRA adapters stored as a GGUF file using the Llama-family tensor naming
(`blk.{L}.attn_q.weight.lora_{a|b}`, `k`/`v`/`o`/`gate`/`up`/`down`) through
`Nivara.AI.GgufLoraAdapterIO`.

**Supported tensor dtypes (closed set):** The supported LoRA adapter tensor dtype set is intentionally
closed at `Q4_0` + `Q8_0` plus float types. LoRA adapter tensors are small (`rank × dim`), so
quantizing them buys little in file size/load time but costs fidelity; upstream `convert_lora_to_gguf.py`
defaults to F16/BF16 and only exposes `q8_0`/`q4_0` as `--outtype` choices. K-quants/IQ-quants are
therefore not supported and not planned for LoRA adapters.

| GGML type (id) | Block layout | Status | Notes |
|---|---|---:|---|
| `F32` (0) | 1 element, 4 bytes | supported | Default / lossless. |
| `F16` (1) | 1 element, 2 bytes | supported | Same lossy/lossless behaviour as PEFT export. |
| `BF16` (30) | 1 element, 2 bytes | supported | Same lossy/lossless behaviour as PEFT export. |
| `Q4_0` (2) | 32 elements, 18 bytes (fp16 scale + 16 packed bytes) | supported | Lossy; dequantized to float32 on import, ggml reference quantizer on export. |
| `Q8_0` (8) | 32 elements, 34 bytes (fp16 scale + 32 int8 bytes) | supported | Lossy; dequantized to float32 on import, ggml reference quantizer on export. |
| `Q4_1`, `Q5_0`, `Q5_1`, `Q8_1` (3,6,7,9) | legacy block formats | not supported | Re-export/convert the adapter as `q8_0`/`q4_0` or float (F16/F32/BF16). |
| `Q2_K`–`Q6_K`, `Q8_K` (10–15) and IQ/TQ quants | K-quant / importance-matrix super-blocks | not supported, not planned | Large decode surface for a small payload; re-export/convert the adapter as `q8_0`/`q4_0` or float. |
| `Q4_0_4_4`, `Q4_0_4_8`, `Q4_0_8_8`, `IQ4_NL_*_*` (repacked) | CPU-interleaved runtime packing | not supported (not a storage type) | These are ggml SIMD runtime packing of an unpacked type, not distinct GGUF storage types; use the unpacked storage type (e.g. `Q4_0`) / re-export as `q8_0`/`q4_0` or float. |
| Any other / unknown type id | n/a | not supported | Fail-fast with an actionable conversion hint. |

- **fp16 block-scale underflow (ggml-compatible):** Q4_0/Q8_0 store the per-block scale as fp16. If a
  non-zero block's scale rounds to fp16 zero (tiny LoRA deltas / very small per-block max), export stores
  scale `0` and that block decodes as zeros — same as ggml. `GgufLoraAdapterIO.Save(..., onWarning: ...)`
  can report affected tensors (`underflowBlocks/totalBlocks`); prefer `float32`/`float16`/`bf16` export or
  ensure per-block maxima are representable when fidelity matters.

**Orientation and metadata:**

- GGUF A is logical `[r, in]` and GGUF B is `[out, r]`, matching PEFT. Import transposes both to Nivara's
  `A = [in, r]`, `B = [r, out]`; export transposes back.
- Import validates `general.type=adapter`, `adapter.type=lora`, `adapter.lora.alpha`, and reads
  `general.architecture` (plus `nivara.base_model_id` when present) into manifest metadata.

**Block-alignment constraint (quantized dtypes only):**

- Both adapter dimensions along `ne0` must be multiples of 32: `inFeatures` for `lora_a` and `rank` for
  `lora_b`. In practice this means a quantized GGUF adapter needs `inFeatures` and `rank` divisible by 32
  (16 is rejected, 32/64/... is accepted).
- The rejection is explicit on both paths: export names the offending matrix and layer/target, and import
  reports `ne0` versus the block size.

**Supported subset (fail-fast):**

- Only 2D q/k/v/o/gate/up/down LoRA tensor pairs. Token-embedding, norm, unknown, or unpaired tensors are
  rejected (no silent partial load).
- Unsupported tensor dtypes are rejected with the type name/id and an actionable next step (repacked
  runtime layouts point to the unpacked storage type; K-quants/IQ-quants are reported as not planned for
  LoRA adapters and suggest re-export as `q8_0`/`q4_0` or float; other quantized types suggest
  re-export/conversion to a supported type).
- Missing/invalid metadata, rank or shape mismatches, and truncated/out-of-bounds tensor payloads are
  rejected.

**Reference fixtures:** the Q4_0/Q8_0 codecs are pinned against adapters produced by `gguf-py` - the
package llama.cpp's conversion scripts use - so encode and decode are each compared with a third-party
implementation rather than only with each other. The fixtures and their generator live under
`tests/Nivara.Tests/AutoDiff/Fixtures/Gguf/`; regenerate them with
`python tests/Nivara.Tests/AutoDiff/Fixtures/Gguf/generate_reference_adapter.py`.

## Parity, evidence, and guardrails

### Parity matrix

| Case | What | Evidence |
|---|---|---|
| A | Forward logits / last-token argmax | Synthetic GPU-gated parity; real-checkpoint forward+loss smoke scaffolded `[Explicit, Category("Gpu")]` |
| B | Prompt-masked CE loss (`ignoreIndex=-100`) | Synthetic GPU-gated parity; real-checkpoint forward+loss smoke scaffolded `[Explicit, Category("Gpu")]` |
| C | LoRA grad parity per target | Synthetic GPU-gated parity |
| D | 1-step TrainStep/Adam weight parity | Synthetic GPU-gated parity |
| E | Adapter bundle round-trip + CPU<->Silk interop | Synthetic GPU-gated parity + bundle contract |

Tolerances (local Intel iGPU baseline): forward/loss 1.5e-3/2e-3, grad/weight rel 3e-2/5e-2
(SmolLM 5e-2 where noted). Any widening requires documented rationale in evidence.

Real-checkpoint CPU AutoDiff backward/TrainStep on 0.5B-class models is too slow for routine smoke;
real-checkpoint smoke confirms forward+loss parity on real weights, while grad/step/bundle parity
remains covered by synthetic GPU-gated tests.

### Guardrails

- **No false iGPU claim:** docs/CLI/reporting must keep parity/certification status honest.
- **No silent CPU fallback:** `--silk` paths must run on Silk or fail clearly.
- **Memory report contract:** `--max-memory` and report fields `memoryBudgetBytes` /
  `memoryBudgetMode` record a requested advisory budget only (not measured runtime footprint, not a
  hard runtime cap).
- **Data overwrite:** deterministic generator refuses overwrite without `--force`.

## Engineering notes

- **CPU 0.5B smoke:** first backward on 0.5B-class CPU can be slow; use small `--max-examples` /
  `--max-len` and `--log-every 1` for smoke runs.
- **Device-specific smoke:** Silk smoke numbers (e.g. val loss, elapsed) are evidence for the
  recorded device/config, not portable release certification.
- **Shared adapter artifact:** CPU and Silk trainers share canonical `lora_adapter` v1 artifacts
  (`Nivara.AI.LoraAdapterIO`) so adapters can round-trip between backends.
- **Reports:** ft-lora/ft-eval emit JSON + Markdown reports with device, params, loss/eval metrics,
  adapter path + SHA256, and parity status. Memory budget is advisory only.

## Key files

- `docs/LORA.md` - this stable public guide.
- `samples/data/worklog/` - deterministic seed data (`train.jsonl`, `test.jsonl`, `README.md`).
- `samples/NivaraFineTuning/WorklogSftDataset.cs` - dataset/generator/tokenization.
- `samples/NivaraFineTuning/WorklogSftEvaluator.cs` - eval metrics/parser.
- `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs` - CPU reference trainer.
- `samples/NivaraFineTuning/Program.cs` - `ft-generate`/`ft-lora`/`ft-eval` CLI.
- `samples/NivaraFineTuning/LORA-TUNING.md` - sample-level LoRA SFT guide.
- `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` - Silk D2a trainer.
- `src/Nivara.Extensions/AI/LoraAdapterIO.cs` - canonical LoRA adapter artifact format/validation.
- `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` - GPU-gated parity tests.
- `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs` - supported Llama-family reference model (LoRA attach/merge).
- `src/Nivara.Extensions/AI/LlamaLoraExtensions.cs` - artifact/string-target attach extensions for the reference model.
- `samples/Nivara.Samples/LlamaForCausalLM.cs` - Llama-family config/loading helpers.

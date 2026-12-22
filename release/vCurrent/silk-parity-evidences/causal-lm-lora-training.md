# Causal LM LoRA training Silk parity evidence (staging)

Status: **staging / not a release claim**. Mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1863 (training row promotion contract/evidence scaffolding)
Related (closed context): #1566, #1568, #1569, #1571, #1836

## Claim boundary (explicit)

- Silk surface: `SilkLlamaLoRATrainer` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs`) + `LoraAdapterBundle`/`LoraAdapterIO` (`src/Nivara.Extensions/AI/LoraAdapter*.cs`) + Silk LoRA decode/fusion ops.
- CPU reference: CPU LoRA training/eval per `docs/LORA.md` and `samples/NivaraFineTuning` (`ft-lora`, `ft-eval`); CPU AutoDiff Llama+LoRA reference.
- **Supported contract (best-effort, documented limits):** LoRA SFT train/eval workflow parity for supported Qwen2.5-0.5B-Instruct / SmolLM-135M-Instruct configs; `lora_adapter v1` shared bundle; no silent CPU fallback. Synthetic CPU-reference parity gates exist; real-checkpoint forward+loss smoke exists (explicit, local-only) — **not** real-checkpoint backward/step parity.
- **Not a release claim / no release certification until device/driver evidence bundle is captured.** Real-checkpoint release-certified parity is intentionally not claimed beyond recorded evidence.

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | LoRA SFT `ft-lora` / `ft-eval` (NivaraFineTuning) for supported Qwen2.5-0.5B-Instruct, SmolLM-135M-Instruct configs; adapter load/consumption on Silk inference per docs |
| CPU reference | CPU AutoDiff Llama+LoRA training/eval path (`docs/LORA.md`, NivaraFineTuning) |
| Silk ops | `Forward`/`ForwardLastLogits`/`Project*ToHost`, `BackwardPromptMaskedCrossEntropy`, `EvaluatePromptMaskedCrossEntropyLoss`/`ComputePromptMaskedCrossEntropyLoss`, `TrainStep`, `AdamUpdateLora`, `ZeroLoraGradients`, `SaveAdapterBundle`/`LoadAdapterBundle`, weight/grad download, quantized base upload |
| Dtypes/precision | F32 training path; quantized base-weight load supported as implemented (INT8 synthetic finite-loss test). INT8/INT4 quantized base merge not supported (fail loudly). |
| Checkpoint/export | `lora_adapter v1` bundle (`SaveAdapterBundle`/`LoadAdapterBundle`); base model id/template metadata; merge/runtime-buffer constraints explicit |
| Optimizer | Adam (LoRA params) as implemented (`AdamUpdateLora`, lr/weightDecay/beta1/beta2); prompt-masked cross-entropy objective |
| Known limits | Real-checkpoint backward/step parity not captured (0.5B-class CPU backward/step too slow for explicit smoke — documented in test); GPU-gated; no CI for GPU/weights; no device bundle |

## Evidence (automated GPU-gated + CI-safe)

| Test | Category | What it proves |
|---|---|---|
| `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs` | (default CI) | CI-safe adapter loader contract (no GPU/weights) |
| `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs` | (default CI) | CI-safe loader contract |
| `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` | `Gpu` / `[Explicit,Gpu]` | Synthetic forward/loss/grad/1-step Adam parity vs CPU (Qv, all-targets SmolLM-shape, chunked vocab), eval-loss path, INT8-quantized synthetic finite-loss; **explicit** real-checkpoint Qwen/SmolLM forward+loss smoke (local checkpoint/OpenCL required, skips when missing) |
| `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` | `Gpu` | Decode/fusion parity (training-adjacent/shared LoRA path) |
| `tests/Nivara.Tests/Gpu/SilkGemmGemvLoraTests.cs` | `Gpu` | GEMM/GEMV LoRA kernel parity |

Commands (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmGemvLoraTests" --logger "trx;LogFileName=causal-lm-lora-training.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training
```

Real-checkpoint explicit smokes (human-run, local checkpoints only):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke|FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke"
```

## Canonical metadata (capture template — fill when run)

| Field | Value |
|---|---|
| Matrix row / claim | Causal LM LoRA training (Qwen2.5-0.5B / SmolLM-135M); best-effort (no release claim) |
| Evidence type | CI-safe loader contracts + GPU-gated synthetic parity + explicit real-checkpoint forward/loss smoke (human-run capture required for promotion) |
| Command / filter | (paste exact command) |
| Date / commit / branch |  |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) |  |
| Model/checkpoint provenance | synthetic fixtures; for real-checkpoint smoke record model dir + revision/hash/provenance (local-only, not committed) |
| Config | model/config/rank/alpha/targets/dtype/quant/maxSeqLen/lr/seed |
| Artifacts | `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-training.trx` (+ `.log`) |
| Result |  |
| Limits | Device-specific; not universal certification; real-checkpoint backward/step parity not captured; INT8/INT4 base merge not supported; no CI for GPU/weights |

## Gaps blocking promotion

- No captured device/driver evidence bundle (TRX/log + metadata).
- Real-checkpoint release-certified parity intentionally not claimed; existing real-checkpoint smokes are forward+loss only, explicit, local-only.
- CI never runs GPU gates by design.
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

## Canonical metadata (captured run - #1863, synthetic/shared)

| Field | Value |
|---|---|
| Matrix row / claim | Causal LM LoRA training (Qwen2.5-0.5B / SmolLM-135M); release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | GPU-gated synthetic parity + decode/fusion/GEMV parity (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmGemvLoraTests" --logger "trx;LogFileName=causal-lm-lora-training.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | synthetic fixtures (no real checkpoint) |
| Config | synthetic Llama/SmolLM-shape parity + decode/fusion/GEMV LoRA tests as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-training.trx` |
| Result | **PASS** - 29 passed, 0 failed, 0 skipped, 13 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; synthetic-only (no real-checkpoint backward/step parity) |

## Canonical metadata (captured run - #1863, real-checkpoint forward+loss smoke)

| Field | Value |
|---|---|
| Matrix row / claim | Causal LM LoRA training (Qwen2.5-0.5B / SmolLM-135M); release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | GPU-gated explicit real-checkpoint forward+loss smoke (automated NUnit, local OpenCL + local checkpoints) |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke|FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke" --logger "trx;LogFileName=causal-lm-lora-realcheckpoint-smoke.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | local `samples/data/qwen2.5-0.5b-instruct` and `samples/data/smollm-135m` (not committed; hashes not recorded in this capture) |
| Config | LoRA Q/V forward+loss smoke as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-realcheckpoint-smoke.trx` |
| Result | **PASS** - 2 passed, 0 failed, 0 skipped, 24 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; forward+loss smoke only (no backward/step parity, no full training run); checkpoint provenance hashes not recorded; INT8/INT4 base merge not supported; no CI for GPU/weights |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333, synthetic/shared)

| Field | Value |
|---|---|
| Matrix row / claim | Causal LM LoRA training (Qwen2.5-0.5B / SmolLM-135M); device-matrix evidence captured (2 devices), not universal/cross-hardware |
| Evidence type | GPU-gated synthetic parity + decode/fusion/GEMV parity (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmGemvLoraTests" --logger "trx;LogFileName=causal-lm-lora-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training` (full filter aborted by native crash; rerun split to isolate crash) |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | synthetic fixtures (no real checkpoint) |
| Config | synthetic Llama/SmolLM-shape parity + decode/fusion/GEMV LoRA tests as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-training-intel-iris-xe-31.0.101.5333.trx` (partial, 13 passed before host crash), `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-decode-gemm-intel-iris-xe-31.0.101.5333.trx` (20 passed), `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-parity-excl-crash2-intel-iris-xe-31.0.101.5333.trx` (8 passed) |
| Result | **MIXED (device-specific native crash)** - 28 passed / 0 failed / 0 skipped across captured TRXs for 29-test scope; 1 test (`SilkLlamaLoRATrainerParityTests.ForwardAndTrainStep_SyntheticWeights_Int8Quantized_LossFinite`) crashed test host with native AV `0xC0000005` in `Silk.NET.OpenCL.CL.Finish` during `SilkRuntime.Dispose()` (reproducible on this driver). No parity/training assertion failure observed. |
| Limits | Device-specific native Dispose crash on this Intel Iris Xe driver for INT8-quantized synthetic LoRA test; not universal/cross-hardware certification; synthetic-only (no real-checkpoint backward/step parity) |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333, real-checkpoint forward+loss smoke)

| Field | Value |
|---|---|
| Matrix row / claim | Causal LM LoRA training (Qwen2.5-0.5B / SmolLM-135M); device-matrix evidence captured (2 devices), not universal/cross-hardware |
| Evidence type | GPU-gated explicit real-checkpoint forward+loss smoke (automated NUnit, local OpenCL + local checkpoints) |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_Qwen05B_LoraQv_ForwardLossParitySmoke|FullyQualifiedName~SilkLlamaLoRATrainerParityTests.RealCheckpoint_SmolLM135M_LoraQv_ForwardLossParitySmoke" --logger "trx;LogFileName=causal-lm-lora-realcheckpoint-smoke-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/causal-lm-lora-training` (also per-test TRXs) |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | local `samples/data/qwen2.5-0.5b-instruct` and `samples/data/smollm-135m` (not committed; hashes not recorded in this capture) |
| Config | LoRA Q/V forward+loss smoke as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-realcheckpoint-smoke-intel-iris-xe-31.0.101.5333.trx` (aborted, Qwen crash), `release/vCurrent/silk-parity-evidences/causal-lm-lora-training/causal-lm-lora-realcheckpoint-smollm-intel-iris-xe-31.0.101.5333.trx` (aborted, SmolLM crash) |
| Result | **NOT CAPTURED (device-specific native crash)** - both explicit real-checkpoint smoke tests crashed test host with native AV `0xC0000005` in `Silk.NET.OpenCL.CL.Finish` during `SilkRuntime.Dispose()` before TRX recorded pass/fail outcome (reproducible on this driver). No parity assertion failure observed; no passing real-checkpoint smoke evidence captured on this device. |
| Limits | Device-specific native Dispose crash blocks clean real-checkpoint smoke capture on this Intel Iris Xe driver; forward+loss smoke only (no backward/step parity, no full training run); checkpoint provenance hashes not recorded; INT8/INT4 base merge not supported; no CI for GPU/weights |

## Gaps blocking promotion

- Device-matrix evidence captured (2 devices: Intel(R) Graphics / 32.0.101.8991 / Win 10.0.26300; Intel(R) Iris(R) Xe Graphics / 31.0.101.5333 / Win 11 Pro 10.0.26200). Not universal/cross-hardware certification.
- Real-checkpoint backward/step parity not captured (forward+loss smoke only, explicit, local-only).
- Second device (Intel Iris Xe 31.0.101.5333) exposed reproducible native AV in `SilkRuntime.Dispose()`/`CL.Finish()` for `ForwardAndTrainStep_SyntheticWeights_Int8Quantized_LossFinite` and for both real-checkpoint forward+loss smokes (Qwen/SmolLM crashed before TRX recorded pass/fail). Clean real-checkpoint smoke evidence on this device is not captured; requires follow-up.
- CI never runs GPU gates by design.
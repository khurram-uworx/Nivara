# DistilBERT fine-tuning Silk training parity evidence (staging)

Status: **staging / not a release claim**. Mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1863 (training row promotion contract/evidence scaffolding)
Related (closed context): #1568, #1569, #1571, #1854

## Claim boundary (explicit)

- Silk surface: `SilkDistilBertTrainer` (`src/Nivara.Extensions/Silk/SilkDistilBertTrainer.cs` + `.Bf16.cs`/`.Bf16True.cs`/`.Fp16.cs`).
- CPU reference: `samples/NivaraFineTuning` CPU workflow (`--mode train/eval/predict`, CPU default; Silk via `--silk`/`RunTrainSilk`) and CPU AutoDiff/module reference; semantics per `docs/DISTELBERT.md`.
- **Supported contract (best-effort, documented limits):** workflow-level fine-tuning parity for implemented modes (forward/train/backward/Adam/export/checkpoint) with justified reference GPU-gated parity tests. Dtypes implemented: F32 + BF16-raw/FP16/true-BF16 ctor paths; true-BF16 device behavior varies by device/driver. Claim must name dtype, mode, checkpoint, and device.
- **Not a release claim / no release certification until device/driver evidence bundle is captured.** Do not upgrade `docs/SILK-PARITY*.md` status without captured evidence.

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | NivaraFineTuning DistilBERT/SST-2 `train/eval/predict` (CPU default; Silk `--silk`/`RunTrainSilk`) |
| CPU reference | CPU AutoDiff/module training path + sample workflow; parity compared on same config/seed/weights where tests do so |
| Silk ops | `Forward`, `Train(epochs,batch,seq,lr,weightDecay,seed,callbacks)`, `Backward`/`BackwardChain`, `AdamUpdateAll`, `ExportCheckpoint`/`ExportGradients`, `CreateInferenceRunner` |
| Dtypes/precision | F32; BF16-raw; FP16; true-BF16 (device-dependent) |
| Checkpoint/export | `ExportCheckpoint()` / trainer state export; sample checkpoint flow; release claim requires named checkpoint format/provenance/hash |
| Optimizer | AdamW-style as implemented (`AdamUpdateAll`, lr/weightDecay; trainer beta/eps constants) — parity = CPU-reference match for same config |
| Known limits | GPU-gated only; no CI; true-BF16 device variance; no captured real-checkpoint/device bundle |

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves |
|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkDistilBertTrainerTests.cs` | `Gpu` | F32 forward batch matches CPU DistilBERT; gradients match reverse autograd (batch, head-only frozen subset, top-1-layer frozen subset); train loss decreases; trainableLayerCount clamp/head-trainable invariants |
| `tests/Nivara.Tests/Gpu/SilkDistilBertTrainerBf16ParityTests.cs` | `Gpu` | True-BF16 forward/gradients match F32 trainer reference |
| `tests/Nivara.Tests/Gpu/SilkDistilBertTrainerBf16SmokeTests.cs` | `Gpu` | BF16 checkpoint train smoke (loss decreases) |
| `tests/Nivara.Tests/Gpu/SilkDistilBertTrainerTrueBf16SmokeTests.cs` | `Gpu` | True-BF16 train smoke + F32 export |

Command (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests|FullyQualifiedName~SilkDistilBertTrainerBf16ParityTests|FullyQualifiedName~SilkDistilBertTrainerBf16SmokeTests|FullyQualifiedName~SilkDistilBertTrainerTrueBf16SmokeTests" --logger "trx;LogFileName=distilbert-finetuning.trx" --results-directory release/vCurrent/silk-parity-evidences/distilbert-finetuning
```

## Canonical metadata (capture template — fill when run)

| Field | Value |
|---|---|
| Matrix row / claim | DistilBERT fine-tuning (SST-2 / trainer flows); best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), human-run capture required for promotion |
| Command / filter | (paste exact command) |
| Date / commit / branch |  |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) |  |
| Model/checkpoint provenance | synthetic fixtures (tests) or name checkpoint path+hash/revision if used |
| Config | dtype/mode/batch/seq/epochs/lr/seed/trainableLayerCount |
| Artifacts | `release/vCurrent/silk-parity-evidences/distilbert-finetuning/distilbert-finetuning.trx` (+ `.log`) |
| Result |  |
| Limits | Device-specific; not universal certification; no real-checkpoint release bundle captured; BF16/true-BF16 device variance |

## Gaps blocking promotion

- No captured device/driver evidence bundle (TRX/log + metadata).
- No real-checkpoint training parity evidence captured (synthetic reference gates exist).
- CI never runs GPU gates by design.
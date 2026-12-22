# Laya head training Silk parity evidence (staging)

Status: **staging / not a release claim**. Mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1863 (training row promotion contract/evidence scaffolding)
Related (closed context): #1568, #1569, #1571, #1597

## Claim boundary (explicit)

- Silk surface: `SilkLayaHeadTrainer` (`src/Nivara.Extensions/Silk/SilkLayaHeadTrainer.cs` + `.Bf16.cs`) + `SilkLayaHeadWeights` (`src/Nivara.Extensions/Silk/SilkLayaHeadWeights.cs`).
- CPU reference: `samples/NivaraInference/Laya.Train.cs` (`RunTrain` CPU AutoDiff; `RunTrainGpu` Silk path) and CPU head/model semantics per `docs/DECISION-MODELS.md`.
- **Supported contract (best-effort, documented limits):** head-only training workflow parity (forward/backward/Adam/export) for implemented Laya head, with justified reference GPU-gated parity tests. Dtypes: F32 reference; BF16/FP16/true-BF16 paths exist. Claim must name dtype, checkpoint provenance, and device.
- **Not a release claim / no release certification until device/driver evidence bundle is captured.**

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | Laya head training (head-only forward/backward/Adam/export); sample `NivaraInference laya train` (`RunTrain`/`RunTrainGpu`) |
| CPU reference | CPU AutoDiff Laya decision head (`LayaDecisionHead`) / sample training path |
| Silk ops | `Forward(hidden,type,markerPositions,validLength)`, `Backward(dScorerLogits,dActLogits[,propagateActToShared])`, `AdamUpdateAll(lr,weightDecay)`, `ExportCheckpoint()`, `ExportGradients()`, `ZeroGradients()` |
| Dtypes/precision | F32; true-BF16; narrow BF16/FP16 ctor paths (claim must name exact dtype/storage/compute) |
| Checkpoint/export | `ExportCheckpoint()` / `SilkLayaHeadWeights` export; real-checkpoint provenance required for release claim |
| Optimizer | Adam as implemented (`AdamUpdateAll`, lr/weightDecay) — parity = CPU-reference step/grad/weight match for same inputs/seed |
| Known limits | Head-only (not encoder training); GPU-gated only; no CI; no captured real-checkpoint/device bundle |

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves |
|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerTests.cs` | `Gpu` | Forward logits match CPU head; backward+update+checkpoint reload; training step CPU weights match Silk; joint representation action-gradients flow to shared weights and match CPU |
| `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerBf16ParityTests.cs` | `Gpu` | BF16 parity vs F32/CPU reference (as implemented) |
| `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerBf16SmokeTests.cs` | `Gpu` | BF16 smoke |
| `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerSmokeTests.cs` | `Gpu` | Smoke |

Command (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLayaHeadTrainerTests|FullyQualifiedName~SilkLayaHeadTrainerBf16ParityTests|FullyQualifiedName~SilkLayaHeadTrainerBf16SmokeTests|FullyQualifiedName~SilkLayaHeadTrainerSmokeTests" --logger "trx;LogFileName=laya-head-training.trx" --results-directory release/vCurrent/silk-parity-evidences/laya-head-training
```

## Canonical metadata (capture template — fill when run)

| Field | Value |
|---|---|
| Matrix row / claim | Laya head training; best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), human-run capture required for promotion |
| Command / filter | (paste exact command) |
| Date / commit / branch |  |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) |  |
| Model/checkpoint provenance | synthetic fixtures (tests) or name checkpoint path+hash/revision if used |
| Config | dtype/batch/seq/markers/head config/lr/seed |
| Artifacts | `release/vCurrent/silk-parity-evidences/laya-head-training/laya-head-training.trx` (+ `.log`) |
| Result |  |
| Limits | Device-specific; not universal certification; head-only scope; no captured real-checkpoint/device bundle |

## Gaps blocking promotion

- No captured device/driver evidence bundle (TRX/log + metadata).
- No real-checkpoint training parity evidence captured (synthetic reference gates exist).
- CI never runs GPU gates by design.
# ModernBERT head training Silk parity evidence (staging)

Status: **staging / not a release claim**. Mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1863 (training row promotion contract/evidence scaffolding)
Related (closed context): #1568, #1569, #1571, #1595

## Claim boundary (explicit)

- Silk surface: `SilkModernBertHeadTrainer` (`src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs`) + `SilkModernBertHeadWeights` (`src/Nivara.Extensions/Silk/SilkModernBertHeadWeights.cs`).
- CPU reference: `samples/NivaraInference/ModernBert.TrainHead.cs` (`RunTrainHead`, frozen encoder + CE + AdamW-style reference), `ModernBert.TrainHeadGpu.cs` (`RunTrainHeadGpu*`), CPU AutoDiff `ModernBertClassificationHead<float,float>`.
- **Supported contract (best-effort, documented limits):** head-only training workflow parity (forward/logits, backward+Adam update, checkpoint export/reload) with justified reference GPU-gated parity tests. Encoder is frozen; this is not encoder training parity.
- **Not a release claim / no release certification until device/driver evidence bundle is captured.**

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | ModernBERT head-only training (frozen encoder, classification head step/update/export/reload); sample `modernbert train-head` |
| CPU reference | `ModernBertClassificationHead<float,float>` + CPU reference step (exact GELU derivative + AdamW) as used by tests; sample CPU/GPU train-head paths |
| Silk ops | `Forward(clsVector)`, `Backward(dLogits)`, `AdamUpdate(lr,weightDecay)`, `ZeroGradients()`, `ExportCheckpoint()` |
| Dtypes/precision | F32 parity contract proven. GELU backward uses exact `SilkLauncher.GeluBackward` (CPU ref exact GELU derivative); small tolerance accounts for OpenCL erf/kernel vs .NET float math. |
| Checkpoint/export | `ExportCheckpoint()` for head weights; reload verified by smoke; real-checkpoint provenance required for release claim |
| Optimizer | Adam/AdamW-style as implemented (`AdamUpdate`, lr/weightDecay) — parity = CPU-reference one-step weight match for same inputs/seed |
| Known limits | Head-only; GPU-gated only; no CI; no captured real-checkpoint/device bundle |

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves |
|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkModernBertHeadTrainerTests.cs` | `Gpu` | `Forward_LogitsMatchCpuHead` (max abs diff `< 1e-4f`); `BackwardAndAdamUpdate_ExportCheckpointReloads` (backward+Adam+export keys+reload+weight-change smoke); `TrainingStep_MatchesCpuGeluExactReference` (one-step weight consistency vs CPU exact-GELU+AdamW reference, max abs diff `< 1e-5f`) |

Command (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests" --logger "trx;LogFileName=modernbert-head-training.trx" --results-directory release/vCurrent/silk-parity-evidences/modernbert-head-training
```

## Canonical metadata (capture template — fill when run)

| Field | Value |
|---|---|
| Matrix row / claim | ModernBERT head training; best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), human-run capture required for promotion |
| Command / filter | (paste exact command) |
| Date / commit / branch |  |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) |  |
| Model/checkpoint provenance | synthetic fixtures (tests) or name checkpoint path+hash/revision if used |
| Config | hiddenDim/numClasses/lr/weightDecay/seed |
| Artifacts | `release/vCurrent/silk-parity-evidences/modernbert-head-training/modernbert-head-training.trx` (+ `.log`) |
| Result |  |
| Limits | Device-specific; not universal certification; head-only scope; no captured real-checkpoint/device bundle |

## Gaps blocking promotion

- No captured device/driver evidence bundle (TRX/log + metadata).
- No real-checkpoint training parity evidence captured (synthetic reference gates exist).
- CI never runs GPU gates by design.
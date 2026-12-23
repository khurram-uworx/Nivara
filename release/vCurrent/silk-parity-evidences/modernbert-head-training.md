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

## Canonical metadata (captured run - #1863)

| Field | Value |
|---|---|
| Matrix row / claim | ModernBERT head training; release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests" --logger "trx;LogFileName=modernbert-head-training.trx" --results-directory release/vCurrent/silk-parity-evidences/modernbert-head-training` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | synthetic fixtures (tests); no real checkpoint |
| Config | F32 synthetic head-trainer tests (GeluExact CPU-ref step) as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/modernbert-head-training/modernbert-head-training.trx` |
| Result | **PASS** - 3 passed, 0 failed, 0 skipped, 567 ms (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; head-only scope; no captured real-checkpoint/device bundle |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333)

| Field | Value |
|---|---|
| Matrix row / claim | ModernBERT head training; device-matrix evidence captured (2 devices), not universal/cross-hardware |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests" --logger "trx;LogFileName=modernbert-head-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/modernbert-head-training` |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | synthetic fixtures (tests); no real checkpoint |
| Config | F32 synthetic head-trainer tests (GeluExact CPU-ref step) as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/modernbert-head-training/modernbert-head-training-intel-iris-xe-31.0.101.5333.trx` |
| Result | **PASS** - 3 passed, 0 failed, 0 skipped, 382 ms (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; head-only scope; no captured real-checkpoint/device bundle |

## Gaps blocking promotion

- Device-matrix evidence captured (2 devices: Intel(R) Graphics / 32.0.101.8991 / Win 10.0.26300; Intel(R) Iris(R) Xe Graphics / 31.0.101.5333 / Win 11 Pro 10.0.26200). Not universal/cross-hardware certification.
- No real-checkpoint training parity evidence captured (synthetic justified reference gates exist; gate is satisfied by justified reference per contract).
- CI never runs GPU gates by design.
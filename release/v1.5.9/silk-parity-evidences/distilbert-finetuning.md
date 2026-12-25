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

## Canonical metadata (captured run - #1863)

| Field | Value |
|---|---|
| Matrix row / claim | DistilBERT fine-tuning (SST-2 / trainer flows); release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests|FullyQualifiedName~SilkDistilBertTrainerBf16ParityTests|FullyQualifiedName~SilkDistilBertTrainerBf16SmokeTests|FullyQualifiedName~SilkDistilBertTrainerTrueBf16SmokeTests" --logger "trx;LogFileName=distilbert-finetuning.trx" --results-directory release/vCurrent/silk-parity-evidences/distilbert-finetuning` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | synthetic fixtures (tests); no real checkpoint |
| Config | F32/BF16-raw/FP16/true-BF16 synthetic trainer tests as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/distilbert-finetuning/distilbert-finetuning.trx` |
| Result | **PASS** - 11 passed, 0 failed, 0 skipped, 24 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; no real-checkpoint release bundle captured; BF16/true-BF16 device variance |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333)

| Field | Value |
|---|---|
| Matrix row / claim | DistilBERT fine-tuning (SST-2 / trainer flows); device-matrix evidence captured (2 devices), not universal/cross-hardware |
| Evidence type | GPU-gated synthetic CPU-reference parity + smoke (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkDistilBertTrainerTests|FullyQualifiedName~SilkDistilBertTrainerBf16ParityTests|FullyQualifiedName~SilkDistilBertTrainerBf16SmokeTests|FullyQualifiedName~SilkDistilBertTrainerTrueBf16SmokeTests" --logger "trx;LogFileName=distilbert-finetuning-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/distilbert-finetuning` |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | synthetic fixtures (tests); no real checkpoint |
| Config | F32/BF16-raw/FP16/true-BF16 synthetic trainer tests as defined by test sources (same filter as first device) |
| Artifacts | `release/vCurrent/silk-parity-evidences/distilbert-finetuning/distilbert-finetuning-intel-iris-xe-31.0.101.5333.trx` (partial: 8 passed before host crash), `release/vCurrent/silk-parity-evidences/distilbert-finetuning/distilbert-remaining-intel-iris-xe-31.0.101.5333.trx` (2 passed), `release/vCurrent/silk-parity-evidences/distilbert-finetuning/distilbert-trainablelayercount-intel-iris-xe-31.0.101.5333.trx` (crash repro) |
| Result | **MIXED (device-specific native crash)** - 10 passed / 0 failed / 0 skipped across captured TRXs; 1 test (`SilkDistilBertTrainerTests.TrainableLayerCount_ClampsNegativeAndOversized`) crashed test host with native AV `0xC0000005` in `Silk.NET.OpenCL.CL.Finish` during `SilkRuntime.Dispose()` (reproducible on this driver). No parity/training assertion failure observed. |
| Limits | Device-specific native Dispose crash on this Intel Iris Xe driver; not universal/cross-hardware certification; no real-checkpoint release bundle captured; BF16/true-BF16 device variance; follow-up issue needed for native Dispose crash. |

## Gaps blocking promotion

- Device-matrix evidence captured (2 devices: Intel(R) Graphics / 32.0.101.8991 / Win 10.0.26300; Intel(R) Iris(R) Xe Graphics / 31.0.101.5333 / Win 11 Pro 10.0.26200). Not universal/cross-hardware certification.
- Second device (Intel Iris Xe 31.0.101.5333) exposed a reproducible native AV in `SilkRuntime.Dispose()`/`CL.Finish()` during `TrainableLayerCount_ClampsNegativeAndOversized` (10/11 tests passed, 0 assertion failures); requires follow-up before claiming clean pass on this device.
- No real-checkpoint training parity evidence captured (synthetic justified reference gates exist; gate is satisfied by justified reference per contract).
- CI never runs GPU gates by design.
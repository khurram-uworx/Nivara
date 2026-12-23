# TinyShakespeare training Silk parity evidence (staging)

Status: **staging / not a release claim**. Mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1863 (training row promotion contract/evidence scaffolding)
Related (closed context): #1568, #1569, #1571

## Claim boundary (explicit)

- Silk surface: `SilkTinyShakespeareTrainer` (`src/Nivara.Extensions/Silk/SilkTinyShakespeareTrainer.cs`).
- CPU reference: `samples/NivaraChat/Transformer/TransformerMode.cs` (`Train` CPU, `TrainSilk` Silk) over `BatchedTransformer`/tokenizer path.
- **Supported contract (best-effort, documented limits):** F32 TinyShakespeare causal-transformer training demo workflow with justified CPU-reference parity tests and checkpoint round-trip. Small demo scope.
- **Not a release claim / no release certification until device/driver evidence bundle is captured.**

## CPU-parity contract (must be satisfied for promotion)

| Contract item | Value (source-verified) |
|---|---|
| Modes/workflow | TinyShakespeare causal-transformer training demo (F32): train + save/load round-trip |
| CPU reference | CPU `BatchedTransformer`/TransformerMode training path; tests compare against CPU reference model |
| Silk ops | `Forward`, `Backward(targetTokens,seqLen,scale)`, `ZeroGradients()`, `AdamUpdateAll(lr,weightDecay,beta1,beta2)`, `Train(allTokens,epochs,batchSize,blockSize,lr,beta1,beta2,seed)`, `ExportCheckpoint()`, `ExportGradients()` |
| Dtypes/precision | F32 only (demo scope). |
| Checkpoint/export | `ExportCheckpoint()` / load round-trip; logits+loss match CPU after reload (test-verified). |
| Optimizer | Adam as implemented (`AdamUpdateAll`, lr/weightDecay/beta1/beta2) — CPU-reference step/weight/grad parity |
| Known limits | Small demo scope; F32 only; GPU-gated only; no CI; no captured real-checkpoint/device bundle |

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves |
|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkTinyShakespeareTrainerTests.cs` | `Gpu` | `Forward_MatchesCpu`, `Step_GradientsMatchCpu`, `Step_WeightsMatchCpu`, `SaveLoadRoundTrip_LogitsAndLossMatchCpu` |

Command (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkTinyShakespeareTrainerTests" --logger "trx;LogFileName=tinyshakespeare-training.trx" --results-directory release/vCurrent/silk-parity-evidences/tinyshakespeare-training
```

## Canonical metadata (captured run - #1863)

| Field | Value |
|---|---|
| Matrix row / claim | TinyShakespeare training (F32 demo); release claim (device-scoped, #1863 accepted scope; not universal/cross-hardware) |
| Evidence type | GPU-gated synthetic CPU-reference parity (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkTinyShakespeareTrainerTests" --logger "trx;LogFileName=tinyshakespeare-training.trx" --results-directory release/vCurrent/silk-parity-evidences/tinyshakespeare-training` |
| Date / commit / branch | 2026-12-22T15:59:26Z / `a25dc617a9f0618e6881456ab2e8722ed3b91025` / `khurram/1863` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Windows 10.0.26300 / .NET 11.0.101 / Intel(R) Graphics / driver 32.0.101.8991 (2026-08-24) |
| Model/checkpoint provenance | synthetic/demo data (no real checkpoint contract) |
| Config | F32 synthetic training parity tests as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/tinyshakespeare-training/tinyshakespeare-training.trx` |
| Result | **PASS** - 4 passed, 0 failed, 0 skipped, 1 s (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; F32 demo scope only; no captured device bundle |

## Canonical metadata (captured run - #2012, Intel Iris Xe 31.0.101.5333)

| Field | Value |
|---|---|
| Matrix row / claim | TinyShakespeare training (F32 demo); device-matrix evidence captured (2 devices), not universal/cross-hardware |
| Evidence type | GPU-gated synthetic CPU-reference parity (automated NUnit), local OpenCL capture |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkTinyShakespeareTrainerTests" --logger "trx;LogFileName=tinyshakespeare-training-intel-iris-xe-31.0.101.5333.trx" --results-directory release/vCurrent/silk-parity-evidences/tinyshakespeare-training` |
| Date / commit / branch | 2026-12-23T10:43:50Z / `e81a497fc3b4db8b5397c27fd9cc337b38e6a4c9` / `khurram/2012` |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | Microsoft Windows 11 Pro 10.0.26200 / .NET 11.0.101 / Intel(R) Iris(R) Xe Graphics / driver 31.0.101.5333 (2024-02-21) |
| Model/checkpoint provenance | synthetic/demo data (no real checkpoint contract) |
| Config | F32 synthetic training parity tests as defined by test sources |
| Artifacts | `release/vCurrent/silk-parity-evidences/tinyshakespeare-training/tinyshakespeare-training-intel-iris-xe-31.0.101.5333.trx` |
| Result | **PASS** - 4 passed, 0 failed, 0 skipped, 755 ms (Nivara.Tests.dll net11.0) |
| Limits | Device-specific; not universal certification; F32 demo scope only |

## Gaps blocking promotion

- Device-matrix evidence captured (2 devices: Intel(R) Graphics / 32.0.101.8991 / Win 10.0.26300; Intel(R) Iris(R) Xe Graphics / 31.0.101.5333 / Win 11 Pro 10.0.26200). Not universal/cross-hardware certification.
- F32 demo scope only (explicit limit, not a bug). Any broader claim needs its own contract/evidence.
- CI never runs GPU gates by design.
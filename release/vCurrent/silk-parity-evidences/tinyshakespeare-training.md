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

## Canonical metadata (capture template — fill when run)

| Field | Value |
|---|---|
| Matrix row / claim | TinyShakespeare training (F32 demo); best-effort (no release claim) |
| Evidence type | GPU-gated synthetic CPU-reference parity (automated NUnit), human-run capture required for promotion |
| Command / filter | (paste exact command) |
| Date / commit / branch |  |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) |  |
| Model/checkpoint provenance | synthetic/demo data (no real checkpoint contract) |
| Config | F32; epochs/batch/block/lr/beta1/beta2/seed as run |
| Artifacts | `release/vCurrent/silk-parity-evidences/tinyshakespeare-training/tinyshakespeare-training.trx` (+ `.log`) |
| Result |  |
| Limits | Device-specific; not universal certification; F32 demo scope only; no captured device bundle |

## Gaps blocking promotion

- No captured device/driver evidence bundle (TRX/log + metadata).
- F32 demo scope only (explicit limit, not a bug). Any broader claim needs its own contract/evidence.
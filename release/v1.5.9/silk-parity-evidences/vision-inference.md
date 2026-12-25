# Vision (MobileNetV2 / ResNet18) Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1860 (vision CPU↔Silk numeric model-level parity + model Torch gates)
Related: #1837, #1589, #1567, #1569

## Claim boundary (explicit)

- Surface: `SilkMobileNetV2GpuRunner` / `SilkMobileNetV2Session`, `SilkResNet18GpuRunner` / `SilkResNet18Session` (`src/Nivara.Extensions/Silk/`); NivaraInference CPU+Silk modes `mobilenet_v2`, `resnet18`.
- CPU reference models now live in `samples/Nivara.Samples/MobileNetV2.cs` / `ResNet18.cs` and are shared by the CLI and the test project via `InternalsVisibleTo` (no public package API change).
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`. Bounds are measured on one OpenCL device/checkpoint pair, not universal certification.
- Evidence layers: (1) shared kernel-level Torch parity (`Gpu/SilkVisionTorchParityTests`, 15 tests); (2) real-checkpoint Silk load/forward gate (`Gpu/SilkVisionRealCheckpointEndToEndTests`, #1837); (3) **new numeric model-level gates** (`Gpu/SilkVisionRealCheckpointParityTests`, #1860): CPU↔Silk, CPU↔Torch, Silk↔Torch logits on the same checkpoint and input; (4) `mobilenet_v2 --silk compare` / `resnet18 --silk compare` numeric CLI oracle with a non-zero exit on FAIL.

## Numeric contract (measured 2026-12-19)

All bounds are scaled residuals `max |actual − reference| / (1 + |reference|)` with argmax agreement.

| Comparison | Bound | Measured (MobileNetV2 / ResNet18) | Rationale |
|---|---|---|---|
| CPU ↔ Silk, F32 | 2e-4 | 1.582e-5 / 3.385e-6 | Summation-order allowance for 18/53-layer conv stacks |
| CPU ↔ Silk, BF16 | 0.5 | 0.2472 / 0.0782 | F32→BF16 weight-rounding dominated (CPU ref consumes F32 weights) |
| CPU ↔ Silk, FP16 | 0.05 | 0.0261 / 0.0071 | F32→FP16 weight-rounding dominated |
| CPU ↔ Torch, F32 | 2e-4 | 1.453e-5 / 3.078e-6 | Independent implementation, same weights/input |
| Silk ↔ Torch, F32 | 2e-4 | 1.557e-5 / 2.407e-6 | Independent implementation, same weights/input |

Tolerances are pinned in `samples/Nivara.Samples/VisionParity.cs` and `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs`; re-measure before tightening.

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkVisionTorchParityTests.cs` | `Gpu` | Shared kernel-level Torch parity (Conv2d/BN/ReLU/ReLU6/MaxPool/AdaptiveAvgPool) against `samples/data/torch-comparison/` fixtures | Kernel-level only; not end-to-end model parity |
| `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointEndToEndTests.cs` | `Gpu` | Real-checkpoint Silk load+forward: finite deterministic logits, expected class count (1001/1000) | Local OpenCL + local checkpoint; `Assert.Ignore` when unavailable; not numeric parity |
| `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs` | `Gpu` | 10 numeric gates: CPU↔Silk (F32/BF16/FP16), CPU↔Torch, Silk↔Torch per model; SHA256 provenance printed; pinned checkpoint hash fails loudly on mismatch | Local OpenCL + local checkpoints + committed fixtures; ignored when OpenCL/checkpoint absent; excluded CI/CD/RR |
| `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` | none (CI-safe) | Source-token contract for the vision oracle, tolerance constants, Torch fixtures and generator | No OpenCL, no model files; runs in default CI filter |
| `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` | none (CI-safe) | `--tolerance` value guard + accepted mode dispatch reaches model lookup | Spawns built sample in empty temp dir; no checkpoint |

Commands (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVisionRealCheckpointParityTests|FullyQualifiedName~SilkVisionRealCheckpointEndToEndTests|FullyQualifiedName~SilkVisionTorchParityTests" --logger "trx;LogFileName=vision-parity.trx" --results-directory release/vCurrent/silk-parity-evidences/vision-inference
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~InferenceCliArgumentTests"
```

## CLI numeric oracle (human-run)

```bash
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 --silk compare
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk --precision bf16 compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 --silk --precision fp16 compare
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare --tolerance 1e-3
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 compare   # CPU logits -> samples/data/mobilenet_v2/compare_logits_cs.bin
```

Requires `samples/data/compare_input.bin` (see `samples/NivaraInference/Python/generate_input.py`) and local checkpoints under `samples/data/mobilenet_v2` / `samples/data/resnet18`. The oracle prints maxAbs/maxRel/argmax, Torch-fixture parity when present, and `GATE: PASS|FAIL`; it exits non-zero on FAIL (also verified with an intentionally too-small `--tolerance`).

## Torch fixture provenance

Generated by `python samples/NivaraInference/Python/generate_vision_logits.py` (Python 3.12.10, Torch 2.13.0+cpu, numpy 2.2.1, safetensors 0.8.0, `torch.set_num_threads(1)`).

| Artifact | SHA256 |
|---|---|
| `samples/data/compare_input.bin` | `959b921d813a6acc99c8796b58f712a32c4ff077d4ae89d622233b773c5e56e4` |
| `samples/data/mobilenet_v2/model.safetensors` | `94f61c6902b411e6b730cfe2443c8b2d983a2d50d289c4bd7083e0583ccdfe76` |
| `samples/data/resnet18/model.safetensors` | `1cf00ee468998c23d084361b02cffadabacb5074105564c596b8079f77ecb126` |
| HF model repo revisions | `google/mobilenet_v2_1.0_224@75e607b00aeae1297cc89d026a118bce012f5c5a`, `microsoft/resnet-18@65a5785d9156231087c481e0c7dd33a5ff6f7e3e` |
| `samples/data/torch-comparison/vision_mobilenet_v2_logits.bin` | `48fe81ae5c944ec9b6866c083dde562ba5965dceeca97acf3926a52179d921f0` |
| `samples/data/torch-comparison/vision_resnet18_logits.bin` | `bd52bedc7ed9c93a3468fa9842f007798b036b9692dcb6b5089989477e5b0476` |

Checkpoint source (download commands in `samples/NivaraInference/README.md`): `google/mobilenet_v2_1.0_224` @ `75e607b00aeae1297cc89d026a118bce012f5c5a` (HF model repo sha, last_modified 2023-10-31) and `microsoft/resnet-18` @ `65a5785d9156231087c481e0c7dd33a5ff6f7e3e` (last_modified 2024-04-08), verified via `hf models info` on 2026-12-19. Local `model.safetensors` content SHA256 is pinned above; regenerate the Torch fixture and update the pinned hashes if checkpoints change.

## Canonical metadata (captured run)

| Field | Value |
|---|---|
| Matrix row / claim | Vision: MobileNetV2 / ResNet18; F32 + narrow CPU/Silk/Torch numeric parity; best-effort (no release claim) |
| Evidence type | NUnit GPU-gated vision suite (28 tests: numeric model-level parity + end-to-end + kernel Torch) + CI-safe docs/CLI/contract gates (178 tests) |
| Command / filter | `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVisionRealCheckpointParityTests\|FullyQualifiedName~SilkVisionRealCheckpointEndToEndTests\|FullyQualifiedName~SilkVisionTorchParityTests" --logger "trx;LogFileName=vision-parity.trx" --results-directory release/vCurrent/silk-parity-evidences/vision-inference` |
| Date / commit / branch | 2026-12-19 / `982170ec` / `khurram/1860` |
| Environment (OS/.NET/GPU/OpenCL driver) | Windows 10.0.26300 / .NET 11.0.1 / Intel(R) Graphics / driver 32.0.101.8991 (checked with `dotnet run -c Release --project tests/Nivara.GpuProbe -- silk-runtime`) |
| Model/checkpoint provenance | Local safetensors (SHA256 pinned above; not committed); Torch logits fixtures committed under `samples/data/torch-comparison/` |
| Config | F32 + BF16/FP16 Silk; deterministic NCHW input (1x3x224x224, `samples/data/compare_input.bin`); 1001/1000 classes |
| Artifacts | `release/vCurrent/silk-parity-evidences/vision-inference/vision-parity.trx` (28 passed: 10 numeric gates + 2 end-to-end + 15 kernel-level Torch + 1 other), `vision-parity-contract.trx` (178 passed: docs + CLI gates), legacy `vision-inference.trx` (#1837 e2e gate) |
| Result | **PASS** — 28/28 GPU vision tests and 178/178 CI-safe docs/CLI tests; CLI oracle PASS for F32/BF16/FP16 on both models, FAIL+exit 1 with `--tolerance 1e-9` |
| Limits | Device/checkpoint-specific; GPU gates excluded from CI/CD/RR and ignore when OpenCL/checkpoints absent; no release claim without a versioned bundle; no cross-device/driver coverage |

## Notes

- Captured runs are local device evidence only (not CI, not a release claim).
- Do not upgrade SILK-PARITY status to "Supported (release claim)" without captured device/driver/runtime metadata + passing evidence artifacts and an explicit claim boundary.
- Regenerate the Torch fixtures with `generate_vision_logits.py` whenever a checkpoint changes; the GPU tests fail loudly on a checkpoint-hash mismatch rather than comparing against stale logits.

# Vision (MobileNetV2 / ResNet18) Silk parity evidence (staging)

Status: **staging / not a release claim**. This file is mutable staging under `release/vCurrent/` (promote to `release/vX.Y.Z/` before release cut; versioned release folders are immutable).

Issue: #1837 (Silk parity: vision end-to-end evidence and GPU text classifier claim-boundary hardening)
Related: #1589, #1567, #1569

## Claim boundary (explicit)

- Surface: `SilkMobileNetV2GpuRunner` / `SilkMobileNetV2Session`, `SilkResNet18GpuRunner` / `SilkResNet18Session` (`src/Nivara.Extensions/Silk/`); NivaraInference CPU+Silk modes `mobilenet_v2`, `resnet18`.
- CPU reference models (sample-only): `MobileNetV2` / `ResNet18` in `samples/NivaraInference/` (not referenced by test project).
- **Not a release claim / no release certification.** Status remains `Supported (best-effort / documented limits)` in `docs/SILK-PARITY.md`.
- Evidence is layered (bounded alternative beyond kernel-level checks, #1837): (1) existing shared kernel-level Torch parity (`Gpu/SilkVisionTorchParityTests`, 15 tests, fixtures from `samples/NivaraTorch/gen_reference.py`) proves kernel primitives used by vision models; (2) new GPU-gated real-checkpoint end-to-end Silk load+forward gate (`Gpu/SilkVisionRealCheckpointEndToEndTests`) proves real model.safetensors loads into Silk session and produces finite deterministic logits of expected class count. This is **not** a CPU↔Silk numeric model-level parity gate (CPU reference is sample-only; no automated CPU-vs-Silk logit oracle in tests). CPU-vs-Silk numeric comparison remains a human-run/sample workflow.

## Evidence (automated GPU-gated; not CI)

| Test | Category | What it proves | Boundary |
|---|---|---|---|
| `tests/Nivara.Tests/Gpu/SilkVisionTorchParityTests.cs` | `Gpu` | Shared kernel-level Torch parity (Conv2d/BN/ReLU/ReLU6/MaxPool/AdaptiveAvgPool) against `samples/data/torch-comparison/` fixtures | Kernel-level only; not end-to-end model parity |
| `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointEndToEndTests.cs` | `Gpu` | Real-checkpoint end-to-end Silk load+forward: MobileNetV2/ResNet18 safetensors load, forward produces finite deterministic logits with expected class count (1001/1000) | Local OpenCL + local checkpoint required; `Assert.Ignore` when unavailable; excluded CI/CD/RR; not CPU↔Silk numeric parity |

Commands (local OpenCL machine):

```bash
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVisionTorchParityTests"
dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkVisionRealCheckpointEndToEndTests"
```

## Human-run end-to-end / CPU-vs-Silk numeric comparison (when capturing evidence)

CPU reference (sample, exports logits):

```bash
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 compare
```

Silk forward (sample):

```bash
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 --silk compare
```

Notes: requires `samples/data/compare_input.bin` (see `samples/NivaraInference/Python/generate_input.py`) and local checkpoints under `samples/data/mobilenet_v2` / `samples/data/resnet18`. The compare commands print logits but do not assert CPU-vs-Silk numeric parity automatically; capture/compare outputs manually when producing release evidence.

## Canonical metadata (fill when a run is captured)

| Field | Value |
|---|---|
| Matrix row / claim | Vision: MobileNetV2 / ResNet18; F32 CPU+Silk paths; best-effort (no release claim) |
| Evidence type | NUnit GPU kernel-level Torch parity + NUnit GPU real-checkpoint end-to-end Silk gate + optional human-run sample compare |
| Command / filter | See commands above |
| Date / commit / branch | NOT CAPTURED IN THIS PR |
| Environment (OS/.NET/GPU/OpenCL driver-runtime) | NOT CAPTURED IN THIS PR |
| Model/checkpoint provenance | Local `samples/data/mobilenet_v2/model.safetensors`, `samples/data/resnet18/model.safetensors` (not committed); record source/version/hash when captured |
| Config | F32; deterministic NCHW input (1x3x224x224); default numClasses (MobileNetV2=1001, ResNet18=1000) |
| Artifacts | NOT CAPTURED IN THIS PR (expected: TRX/log under `release/vCurrent/silk-parity-evidences/vision-inference/` when captured) |
| Result | NOT CAPTURED IN THIS PR |
| Limits | Device/checkpoint-specific; not universal certification; no CPU↔Silk numeric model-level automated gate (CPU ref is sample-only); no bf16/fp16 release-claim evidence bundle; no CI gate |

## Notes

- No device/driver artifact was captured in this PR. This manifest standardizes the artifact location/metadata for future captures.
- Do not upgrade SILK-PARITY status to "Supported (release claim)" without captured device/driver/runtime metadata + passing evidence artifacts and an explicit CPU-vs-Silk numeric parity claim boundary.

# Vision models — MobileNetV2, ResNet-18

## Model overview

Two vision classification models:

| Model | Type | Weight size | Tensors | Parameters | Output |
|-------|------|-------------|---------|------------|--------|
| MobileNetV2 | Vision (classification) | 13.5 MB | 262 | 3.4M | 1001 classes |
| ResNet-18 | Vision (classification) | 44.6 MB | 102 | 11.7M | 1000 classes |

**MobileNetV2** — a lightweight classification network built from inverted residual blocks:

- **Stem**: 3×3 conv → BatchNorm → ReLU6
- **16 inverted residual blocks** with expansion/depthwise/project phases
- **Depthwise separable convolutions** (groups = input channels) for 3×3 layers
- **ReLU6** activation via `Clip(Relu(x), 0, 6)`
- **Residual shortcuts** only when `stride == 1 && inChannels == outChannels`
- **Head**: 1×1 conv → global avg pool → 1001-class linear classifier

**ResNet-18** — a standard 18-layer residual network:

- **Stem**: 7×7 conv → BatchNorm → ReLU → 3×3 MaxPool
- **4 stages** with channel progression: 64 → 128 → 256 → 512
- **BasicBlock**: two 3×3 convs with BatchNorm + ReLU, identity shortcut (or 1×1 conv when dimensions change)
- **Head**: global average pooling → 1000-class linear classifier
- **Downsampling** at stage boundaries via strided convolution in the shortcut path

## How this model improved the library

The vision models were the first in the sample. They exercised:

- **`Conv2d<T>`** with asymmetric padding, grouped convs, and the 1×1 fast path — the first real convolution workload.
- **`BatchNorm2d<T>`** with running statistics — every conv → BN block.
- **`MaxPool2d<T>`** with argmax — ResNet-18 stem.
- **`AdaptiveAvgPool2d<T>`** with gradient broadcast — both model heads.
- **Depthwise separable convolutions** (groups = channels) — MobileNetV2 3×3 blocks.

The vision gap is now tracked as issue **#457** (SIMD + row parallelism for the grouped/depthwise conv path). The current `Conv2d.cs` grouped/depthwise path is a 7-deep nested loop (`n → ic → oc → oh → ow → kh → kw`, lines 625–655) with no `Vector<>` and no `Parallel.For`. MobileNetV2 is depthwise-dominated, which is also why ResNet-18's gap is much smaller.

## Library features used

| Capability | Where exercised |
|---|---|
| `Conv2d<T>` with asymmetric padding, grouped convs, 1×1 fast path | All conv layers in both models |
| `BatchNorm2d<T>` with running statistics | Every conv → BN block |
| `MaxPool2d<T>` with argmax | ResNet-18 stem |
| `AdaptiveAvgPool2d<T>` with gradient broadcast | Both model heads |
| `Linear<T>` with MatMul + bias | Classifier heads |
| `Module<T>` tree with `LoadStateDict` | Full model construction |
| Depthwise separable convolutions (groups = channels) | MobileNetV2 3×3 blocks |

## Verification

| Model | Gate | Result |
|-------|------|--------|
| MobileNetV2 | compare vs PyTorch | output match |
| ResNet-18 | compare vs PyTorch | output match |

### Silk numeric parity (#1860)

The CPU reference models (`MobileNetV2`, `ResNet18`) live in `samples/Nivara.Samples` and are shared by the sample CLI and the GPU-gated tests. `tests/Nivara.Tests/Gpu/SilkVisionRealCheckpointParityTests.cs` (`[Category("Gpu")]`, local OpenCL + local checkpoints required) runs both backends on the same F32 safetensors and the committed `samples/data/compare_input.bin`:

| Comparison | Scaled-residual bound (`|a−ref|/(1+|ref|)`) | Notes |
|---|---|---|
| CPU ↔ Silk, F32 | 2e-4 | Summation-order allowance (measured 1.6e-5 MobileNetV2, 3.4e-6 ResNet18) |
| CPU ↔ Silk, BF16 / FP16 | 0.5 / 0.05 | F32→narrow weight-rounding dominated; CPU reference always consumes F32 weights |
| CPU ↔ Torch, F32 | 2e-4 | Against committed PyTorch logits fixtures (measured ≤1.5e-5) |
| Silk ↔ Torch, F32 | 2e-4 | Same fixtures; checkpoint SHA256 pinned per model |

`dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare` (and `resnet18`) runs the shared CPU reference and Silk on that input, prints maxAbs/maxRel/argmax and a `GATE: PASS|FAIL` verdict, reports Torch-fixture parity when present, and exits non-zero on FAIL. Without `--silk`, `mobilenet_v2 compare` / `resnet18 compare` gate CPU logits against the committed Torch fixture (no GPU required). `--tolerance <x>` overrides the per-precision default. Narrow precisions use `--precision bf16|fp16`. These gates are device/checkpoint-specific evidence, not a release claim; see `docs/SILK-PARITY-EVIDENCE.md` and `release/vCurrent/silk-parity-evidences/vision-inference.md`.

## Performance

Release benchmark (last reading) — v1.5.8 inference capture (`release/v1.5.8/nivarainference-cpu.txt`, FRESH per `release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED). Nivara CPU values from that capture; PyTorch/slowdown not rerun in v1.5.8 pytorch-refs (no vision PyTorch artefact) and remain carried in the cross-model README (no cross-session ratio). Machine/session (artefact): .NET 11.0.1 CPU benchmark output in `nivarainference-cpu.txt`; manifest host=Thinkpad (see manifest for compose provenance). No BLAS/GPU rows captured for vision in v1.5.8. v1.5.9 did not rerun vision. The CPU capture was copied to `release/v1.5.9/nivarainference-cpu.txt`. No v1.5.9 ratio was computed.

<!--hidden-start:vision-perf-->
| Model | Input | Nivara CPU | Nivara BLAS | Nivara GPU (Silk) | Notes |
|---|---|---:|---:|---:|---|
| MobileNetV2 | 1x3x224x224 | 539.2 ms | - (conv) | - | v1.5.8 fresh (`nivarainference-cpu.txt`, avg 10 synthetic passes); PyTorch/slowdown carried in README (not rerun v1.5.8) |
| ResNet-18 | 1x3x224x224 | 209.4 ms | - (conv) | - | v1.5.8 fresh (`nivarainference-cpu.txt`, avg 10 synthetic passes); PyTorch/slowdown carried in README (not rerun v1.5.8) |
<!--hidden-end:vision-perf-->

For the full cross-model table (including carried PyTorch/slowdown provenance) see the [NivaraInference README](../samples/NivaraInference/README.md#performance-benchmarks).

### Earlier local comparison (historical, not v1.5.5 release capture)

| Model | PyTorch | Nivara | Slowdown |
|-------|---------|--------|----------|
| MobileNetV2 | 22.4 ms | 731.7 ms | ~33× |
| ResNet-18 | 14.1 ms | 249.4 ms | ~18× |

The vision gap is dominated by convolution kernels (especially depthwise convolutions in MobileNetV2), which use naive nested loops. PyTorch vision is multi-threaded MKL; Nivara's conv kernels are single-threaded naive loops.

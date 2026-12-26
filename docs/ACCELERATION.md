# Acceleration

Nivara's acceleration story is layered: use the .NET BCL for CPU SIMD first, opt into a native CPU BLAS when a workload benefits, and use the Silk.NET/OpenCL GPU backend for supported inference/training paths. This page is the overview; model-specific numbers and benchmark evidence live in the owning model docs.

## CPU acceleration (TensorPrimitives / .NET runtime + BLAS)

- **TensorPrimitives / SIMD (default).** Nivara's hot numeric paths use `System.Numerics.Tensors` (`TensorPrimitives`) and span-first kernels where they are the right fit. Core stays dependency-free and keeps null-mask semantics explicit; TensorPrimitives is the default CPU acceleration surface, not a separate backend to configure. See [TENSORS.md](TENSORS.md).
- **.NET runtime vectorization (AVX-512 / Vector512 where available).** CPU kernels also use runtime/hardware-accelerated vector paths when present. For decode attention (`AttentionKernels.DecodeAttention`), the floating-point V accumulation runs inside the fused online-softmax loop: when `Vector512` is hardware-accelerated it uses 16-lane `Vector512<float>` FMA blocks (with a scalar tail for remaining lanes); otherwise it uses the portable `Vector<float>` path. The generic path keeps the same scalar online update for `Half`/`BFloat16`/other `IFloatingPointIeee754<T>` types. Prefill attention (`BatchedAttention`) remains on the tiled GEMM kernels.
- **Native BLAS (opt-in, `Nivara.Extensions`).** Two seams, chosen explicitly. `NivaraBlas.UseOpenBlas` returns `OpenBlasHostBlas` and also registers host-span providers, so existing dense float/double MatMul can use OpenBLAS. `NivaraBlas.UseClBlast` opens a device-buffer session and does not take that slot. There is no preference switch and no silent fallback. See [BLAS.md](BLAS.md) for the same-host comparison, [../tests/Nivara.SimdProbe/OPENBLAS.md](../tests/Nivara.SimdProbe/OPENBLAS.md) for the historical CPU A/B, and [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md) for the CLBlast harness.

## GPU acceleration (Silk.NET / OpenCL)

The active GPU backend is hand-authored OpenCL C compiled in-process through Silk.NET (`Silk.NET.OpenCL` in `Nivara.Extensions`). ILGPU was an earlier completed backend and is no longer extended; historical notes remain in [../tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md).

- **Code:** `src/Nivara.Extensions/Silk/` (kernels/runtime/launchers/runners/sessions) and the seam in `src/Nivara.Extensions/AI/GpuSeam.cs`. Kernel names are defined by `SilkKernels.cs::SilkKernels` (`KernelNames` / `SubgroupKernelNames`).
- **API/usage:** [SILK.md](SILK.md) (including the public API guide), [SILK-PARITY.md](SILK-PARITY.md), and [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md).
- **CLI surface:** `samples/NivaraInference` exposes `--silk` for supported models/modes. Use `Program.cs` (`SupportedModes` / `SilkModes`) and [SILK.md](SILK.md) as the source of truth for the current mode/precision matrix; do not treat this page as a perf or CLI snapshot.
- **Precision:** F32 is the default. Narrow storage/compute paths exist for selected models (BF16/FP16/native/quantized paths are model- and path-specific). The exact supported combination is defined by the runner/session implementation and the CLI/sample guards; unsupported combinations fail loudly.

## Model coverage and perf evidence

Acceleration support is documented per model. Performance numbers, benchmark tables, and machine-specific measurements belong with the owning model doc (or its linked harness evidence), not here.

| Area | Model/owner doc | Notes |
|---|---|---|
| BERT family (MiniLM, DistilBERT, DistilBERT+SST-2) | [DISTELBERT.md](DISTELBERT.md) | Encoder/classifier inference on CPU and Silk; training-parity notes are also model-owned. |
| ModernBERT-large | [MODERNBERT.md](MODERNBERT.md) | Encoder inference; CPU/Silk compare and benchmark evidence. |
| Laya decision head | [LAYA.md](LAYA.md) | ModernBERT encoder + decision head; CPU/Silk paths. |
| SmolLM-135M | [SMOLLM.md](SMOLLM.md) | Causal LM inference; native BF16 storage / F32 compute default path. |
| Qwen2.5-0.5B-Instruct | [QWEN.md](QWEN.md) | Causal LM inference/tooling/distill paths; quantization/flash-decode knobs are model-specific. |
| Vision (MobileNetV2, ResNet-18) | [VISION.md](VISION.md) | Image classification CPU/Silk paths. |
| Embeddings (EmbeddingGemma2) | [EMBEDDINGS.md](EMBEDDINGS.md), [SILK.md](SILK.md) | Embedding inference path; see parity/evidence docs for claim boundaries. |

For benchmark commands and evidence capture, use the model doc and [../samples/NivaraInference/README.md](../samples/NivaraInference/README.md). Benchmark runs are human-run / explicitly approved (see AGENTS.md); do not poll or run them unprompted.

## Correctness and gates

- Speed claims are only meaningful with a correctness check. Model compares/gates are documented in model docs and [SILK-PARITY.md](SILK-PARITY.md); evidence bundles/manifests are tracked under [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md) and `release/vCurrent/`.
- Kernel-level Silk gates live in `tests/Nivara.PerformanceTests` (`--silk-kernels`). CPU-vs-GPU parity gates are model-specific and may be GPU/checkpoint gated.
- Timing measurements are environment-sensitive. Record machine, power state, driver/runtime, precision, command, and artifact paths with any captured numbers.

## Implementation map (representative)

| Area | Location | Role |
|---|---|---|
| Tensor/CPU SIMD | `System.Numerics.Tensors` usage across core/kernels | Default CPU acceleration primitives. |
| Native BLAS opt-in | `src/Nivara.Extensions/Blas/` | OpenBLAS host session plus CLBlast device session (`NivaraBlas`). |
| GPU seam | `src/Nivara.Extensions/AI/GpuSeam.cs` | Backend-neutral session/runner interfaces and delegates. |
| Silk runtime/kernels | `src/Nivara.Extensions/Silk/SilkRuntime.cs`, `SilkKernels.cs`, `SilkLauncher.cs` | OpenCL runtime, kernel source/dispatch, argument binding. |
| Silk runners/sessions | `src/Nivara.Extensions/Silk/Silk*Runner*.cs`, `Silk*Session.cs` | Model-specific GPU execution (BERT family, ModernBERT/Laya, SmolLM/Qwen, vision, EmbeddingGemma2, trainers). |
| Probe/harness evidence | `tests/Nivara.GpuProbe/`, `tests/Nivara.PerformanceTests/` | Backend probes, gates, and repeatable measurements. |

## Next steps

- Close Silk CPU/GPU parity evidence gaps tracked in [SILK-PARITY.md](SILK-PARITY.md) / [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md), and keep evidence bundles/manifests current under `release/vCurrent/`.
- Keep model/CLI/precision support statements synchronized with `samples/NivaraInference/Program.cs`, [SILK.md](SILK.md), and the owning model docs.
- For CPU perf work, measure first with existing harnesses/probes (`tests/Nivara.SimdProbe`, `tests/Nivara.PerformanceTests`; BLAS evidence in [BLAS.md](BLAS.md) and [../tests/Nivara.SimdProbe/OPENBLAS.md](../tests/Nivara.SimdProbe/OPENBLAS.md)); prefer the opt-in OpenBLAS path where it wins for supported shapes, and only pursue new managed kernels when measurements justify them.
- For Silk perf work, prioritize model-specific hot paths backed by current parity/benchmark evidence (model docs + `release/vCurrent/` artifacts), not historical backend assumptions.

## References

- [SILK.md](SILK.md) — Silk backend implementation and public API guide.
- [SILK-PARITY.md](SILK-PARITY.md) — CPU/Silk parity contract.
- [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md) — evidence map and claim boundaries.
- [BLAS.md](BLAS.md) — opt-in OpenBLAS host session and CLBlast device session.
- [TENSORS.md](TENSORS.md) — tensor/interop positioning.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — probe index.
- [../tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) — historical ILGPU notes.

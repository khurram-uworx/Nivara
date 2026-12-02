# Silk Public API Guide

Short, scenario-oriented guide to the public Silk/OpenCL surface in `Nivara.Extensions` (`Nivara.Silk`). For kernel/runtime internals and implementation detail, see [SILK.md](SILK.md). For parity status, status labels, and intentionally unsupported combinations, see [SILK-PARITY.md](SILK-PARITY.md) (source of truth) and [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md).

> **Contract:** Not listed => not a release claim. Most Silk surfaces are currently **Supported (best-effort / documented limits)** or **TBD** in the parity matrix; do not read this guide as blanket release certification.

## Choosing an entrypoint

| Scenario | Recommended public entrypoint | Ownership / notes |
|---|---|---|
| Causal LM decode/chat (SmolLM) | `SilkSmolLMSession` (`Nivara.Silk`) | Convenience session: creates and owns a `SilkRuntime`; dispose the session. Runners (`SilkSmolLMGpuRunner`) are lower-level/runtime-injected APIs. |
| Causal LM decode/tools/benchmark/distill (Qwen) | `SilkQwenSession` / `SilkQwenGpuRunner` as applicable | Session owns runtime; runner is advanced/runtime-injected. Check matrix for precision/flash-decode/LoRA boundaries. |
| TinyShakespeare inference (F32 demo) | `SilkTinyShakespeareSession` | Session owns runtime. Intentional exceptions: no quant/flash-decode/queue-decode profiling/LoRA adapter/argmax convenience surface (see matrix). |
| Vision single-forward classification (MobileNetV2 / ResNet18) | `SilkMobileNetV2Session`, `SilkResNet18Session` | Canonical convenience entrypoints; sessions own runtime. `SilkMobileNetV2GpuRunner` / `SilkResNet18GpuRunner` are public lower-level runtime-injected APIs for advanced composition. Vision is single-forward image classification by design (no KV cache/decode/LoRA/quant/flash-decode). |
| BERT-family encoder (MiniLM / DistilBERT / DistilBERT+SST-2) | `SilkBertEncoderRunner` (`Nivara.Silk`) with a caller-owned `SilkRuntime`; higher-level seams may exist in `Nivara.AI` | Runner borrows runtime; caller owns device lifetime. Check matrix/docs for supported modes and precision boundaries. |
| ModernBERT encoder | `SilkModernBertGpuRunner` / `IModernBertGpuSession` seam (`Nivara.AI.GpuSeam` open delegates) as exposed | Use the public seam/session interfaces exposed by the model layer; do not depend on internal session types. |
| Laya decision head | `SilkLayaHeadGpuRunner` / `ILayaGpuSession` seam (`Nivara.AI.GpuSeam` open delegates) as exposed | Use the public seam/session interfaces exposed by the model layer; check DECISION-MODELS/SILK-PARITY for training/inference boundaries. |
| GPU text classifiers (F32, best-effort) | `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier` | Public classifier APIs; F32 only; best-effort/documented limits (see matrix row and SILK.md §13b notes). |
| DistilBERT sequence-classification training | `SilkDistilBertTrainer` | Public trainer; GPU/OpenCL required; best-effort/documented limits per matrix. |
| Llama-family causal LM LoRA training (Qwen/SmolLM workflows) | `SilkLlamaLoRATrainer` (+ `LoraSftAdapterBundle` / loader helpers as applicable) | GPU/OpenCL required; shared `nivara-lora-sft-adapters-v1` bundle semantics; see LORA.md and matrix for certification boundaries. |
| ModernBERT head training | `SilkModernBertHeadTrainer` | Best-effort/documented limits; see matrix. |
| Laya head training | `SilkLayaHeadTrainer` | Best-effort/documented limits; see matrix/DECISION-MODELS. |
| TinyShakespeare training | `SilkTinyShakespeareTrainer` | F32 demo scope; best-effort/documented limits. |

When in doubt, prefer the public session/seam/trainer type documented for the model and verify the parity-matrix row before making a release claim.

## `SilkRuntime` ownership and disposal

- **`SilkRuntime` is public and disposable.** It selects an OpenCL GPU, compiles kernels in-process, and owns OpenCL resources. Dispose it when done.
- **Sessions that create a runtime own it.** Session convenience constructors/Open methods that allocate a runtime dispose that runtime on construction failure and on `Dispose()`. Callers should dispose the session, not a runtime they did not create.
- **Runners that receive a runtime do not own it.** Runtime-injected runners borrow the runtime for device operations; the caller owns the runtime lifetime and must dispose it after the runner is no longer in use. This is the same shape as other device-runner seams in the codebase.
- **Dispose order matters.** Dispose runners/sessions that use device buffers before disposing the runtime they depend on. Session wrappers already handle this for their owned runtime.
- **Failure behavior is loud.** Runtime construction fails if no suitable OpenCL GPU is available or if kernel build/initialization fails; it does not silently fall back to CPU. Handle failures explicitly at the application boundary.

## Error behavior and no-silent-fallback rules

- **No OpenCL device / unavailable runtime:** Silk runtime/session construction fails clearly (exception) rather than silently measuring host CPU. Treat this as an environment prerequisite failure.
- **`--silk` CLI/sample paths:** Where docs/matrix state Silk is required for a path, the command fails clearly when OpenCL is unavailable; it must not silently fall back to CPU for that Silk path. Check the specific sample/model row in [SILK-PARITY.md](SILK-PARITY.md).
- **LoRA merge on Silk (NivaraChat):** `--merge-adapter --silk` is not supported and errors clearly (no silent CPU fallback). Silk adapter consumption via `--adapter` is supported only where documented/matrix-marked.
- **Unsupported precision/mode combinations:** Rejected combinations should fail loudly with a clear error (for example fp16 rejection for Qwen/SmolLM where documented, distill F32 constraints, unsupported flash-decode configs). Do not assume silent coercion.
- **Best-effort surfaces:** A clear failure is still possible on unsupported drivers/devices/configurations; best-effort status means behavior is not blanket-certified across hardware.

## Intentionally unsupported / bounded combinations (pointers)

Use [SILK-PARITY.md](SILK-PARITY.md) as the authoritative list. Common intentional boundaries:

- **Vision sessions/runners:** single-forward image classification only. No KV cache, decode loop, LoRA adapter loading, quantized decode, or flash-decode surface.
- **TinyShakespeare session:** small F32 demo/training checkpoint surface; no quant/flash-decode/queue-decode profiling/LoRA adapter/argmax convenience APIs (intentional exceptions per matrix).
- **Qwen/SmolLM precision:** fp16 rejected for Qwen/SmolLM Silk paths where documented (Half range/precision); distill requires widened F32; native/bf16 behavior is model/path-specific (see QWEN/SMOLLM/SILK-PARITY).
- **LoRA on Silk:** Qwen/SmolLM adapter bundle consumption is supported in documented paths; merge-on-Silk is not supported and errors clearly. Release-certified real-checkpoint parity is not blanket-claimed beyond recorded evidence.
- **Training parity:** non-LoRA trainers have explicit best-effort/documented-limits decisions in SILK-PARITY; do not claim release certification without evidence bundle.

## Related docs

- [SILK.md](SILK.md) — implementation deep dive, kernels, runners, sessions, benchmarks.
- [ACCELERATION.md](ACCELERATION.md) — acceleration story and index.
- [SILK-PARITY.md](SILK-PARITY.md) — parity contract, status labels, inference/training/CLI matrices.
- [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md) — tests/gates/evidence map and release-evidence template.
- [LORA.md](LORA.md), [QWEN.md](QWEN.md), [SMOLLM.md](SMOLLM.md), [DISTELBERT.md](DISTELBERT.md), [MODERNBERT.md](MODERNBERT.md), [DECISION-MODELS.md](DECISION-MODELS.md), [HALF-F16.md](HALF-F16.md), [VISION.md](VISION.md) — model/feature-specific docs.

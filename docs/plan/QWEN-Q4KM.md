# Qwen2.5 Q4_K_M (GGUF) on Silk — Plan

## Purpose

Deliver **Q4_K_M GGUF support for Qwen2.5-0.5B-Instruct** as the first GGUF-quantized model path in Nivara, with a Silk/OpenCL decode path that is **measurably better than Ollama** on the locked benchmark (same model, same machine, same prompt protocol).

This document is the execution handoff for the issue set tracked below. Agents working any issue in this plan must read this file first and update the **Handoff** section before handing off.

## Current state (evidence)

- Qwen2.5-0.5B-Instruct is a first-class Silk path (CPU/Silk runners, KV-cache decode, fused decode, tool loop, benchmark protocol): `docs/QWEN.md`, `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`, `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.Bf16.cs`, `src/Nivara.Extensions/Silk/SilkQwenSession.cs`, `samples/NivaraInference/Qwen.cs`.
- Custom INT4 support exists, but it is **not** GGUF Q4_K_M: `SilkWeightQuantization.Int4Block32` (`src/Nivara.Extensions/Silk/SilkWeightQuantization.cs`), `Nivara.AutoDiff.Nn.Int4Block32Quantizer` (`src/Nivara/AutoDiff/Nn/Int4Block32Quantizer.cs`), `SilkInt4Quantizer` (`src/Nivara.Extensions/Silk/SilkInt4Quantizer.cs`), and INT4 OpenCL kernels in `src/Nivara.Extensions/Silk/SilkKernels.cs` (`rms_norm_gemv_int4*`, `gemm_gemv_add_int4*`, `rms_norm_lm_head_int4`, `gemm_int4` family). Qwen/SmolLM runners already wire INT4 block-32.
- GGUF parsing exists only for LoRA adapters (not base models): `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`, tests `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs`, `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterReferenceInteropTests.cs`, fixtures under `tests/Nivara.Tests/AutoDiff/Fixtures/Gguf/` (`q4_0-adapter.gguf`, `q8_0-adapter.gguf`).
- GGUF base-model backend is backlog (#390, "GGUF backend", load-format only). This plan is the concrete first slice of that direction, scoped to Qwen2.5 Q4_K_M.
- Existing measured Qwen baseline (2026-10-17, `docs/QWEN.md`): Silk/OpenCL Intel Graphics F32 device path ~130 ms/token (~7.7 tok/s) median of 3 on the plain 36-token prompt; CPU plain decode ~114.7 ms/token decode-phase. INT8 env path exists (`NIVARA_QUANT_INT8=1`); synthetic quant probe exists (`tests/Nivara.GpuProbe/OpenCl/QwenQuantProbe.cs`).

## What Q4_K_M means (scope anchor)

`Q4_K_M` is a GGUF k-quant model quantization mix. The core tensor type to support is **GGML `Q4_K` (`block_q4_K`)**:

- Super-block = 256 weights, split into 8 sub-blocks of 32.
- Per super-block: `d` (fp16) + `dmin` (fp16) + 12 bytes packed 6-bit sub-block scales/mins + 128 bytes 4-bit quants = 144 bytes / 256 weights.
- `Q4_K_M` models also contain other tensor types (commonly `Q6_K` and some `F16`/`F32`/`Q5_K` depending on the artifact). The v1 loader must support the tensor types actually present in the target Qwen2.5-0.5B-Instruct Q4_K_M GGUF.

This is **different** from Nivara's existing `Int4Block32` (symmetric block-32, F32 scale per 32, 2 nibbles/byte, no mins/super-block). Do not conflate them.

## Goal and "better than Ollama" gate

### Target

- **Model:** Qwen2.5-0.5B-Instruct, GGUF `Q4_K_M` (same family users run in Ollama).
- **Primary runtime:** Silk/OpenCL on Intel iGPU (the existing Qwen Silk target).
- **First deliverable:** end-to-end load + correct inference from a GGUF Q4_K_M file, then native Q4_K Silk kernels fast enough to beat Ollama.

### Benchmark gate (must be recorded before claiming "better than Ollama")

- **Same machine:** the bench box used for Qwen Silk numbers (record CPU/GPU/driver/.NET/OpenCL device; see `docs/QWEN.md` environment table style).
- **Same model artifact:** exact GGUF filename + SHA256 + source.
- **Same workload:** plain-prompt Qwen benchmark protocol from `docs/QWEN.md` ("Benchmark commands for agents (human-run, too slow for agents)"), median of 3 timed runs, Release build. Record prefill ms, decode ms/token, tok/s, total ms, generated token count, and memory note.
- **Ollama baseline:** same model/artifact class and prompt/token budget, human-run on same machine; record Ollama version + exact command + output.
- **Pass criterion (primary):** Nivara Silk Q4_K_M decode tok/s >= Ollama decode tok/s on the locked workload. Secondary: no worse memory, coherent/correct output (greedy bit-parity with Ollama is not required across quant/runtime stacks).
- **Benchmark execution rule:** benchmarks are human-run only (AGENTS.md). Agent prepares commands and reads `data\qwen-bench\` / `release/vCurrent/` outputs after human confirmation.

## Decisions / assumptions (default unless changed by Task 1)

- **D1 (kernel strategy):** Native Q4_K dequant-in-kernel on Silk is the target for the perf goal. Dequant-to-F32/BF16 at load is allowed only as a correctness/reference fallback, not the perf claim.
- **D2 (UX v1):** Accept an explicit GGUF path (e.g. `--gguf <file>` / model-dir containing GGUF) while reusing existing HF tokenizer/config files where needed; fully self-contained GGUF-tokenizer extraction is a follow-up unless trivial.
- **D3 (type scope):** Support tensor types actually present in the chosen Qwen2.5-0.5B-Instruct Q4_K_M file (expected Q4_K plus a small set such as Q6_K/F16/F32; confirm in Task 1). Unsupported types fail loudly with tensor name/type.
- **D4 (correctness):** Q4_K block decode must match reference vectors (llama.cpp/gguf-py-derived). End-to-end greedy parity is asserted against a CPU reference load of the same GGUF (and/or existing BF16 reference) with an explicit tolerance appropriate for quantization.
- **D5 (no silent fallback):** GGUF/Q4_K selection is explicit. Missing file, unsupported tensor type, unsupported quant mode, or device capability issue => clear error.

## Work breakdown

### Task 1 — Lock artifact, tensor-type inventory, and Ollama baseline (decision gate)
**Goal:** Make the target concrete and measurable.
**Scope:**
- Pick the exact Qwen2.5-0.5B-Instruct Q4_K_M GGUF artifact (filename, source, SHA256); record in this doc.
- Inventory tensor types/shapes/names present and identify which are Q4_K vs other k-quants vs F16/F32.
- Capture Ollama baseline (human-run) on the locked machine/workload; record command/version/result.
- Confirm D1-D5 or record deviations.
**Acceptance:** This doc contains the artifact identity, tensor-type inventory, baseline table/placeholder filled with real numbers (or a clearly marked human-run pending slot with exact command), and confirmed decisions.
**Depends on:** none. **Blocks:** Tasks 2-8.

### Task 2 — GGUF base-model reader infrastructure
**Goal:** Reusable GGUF v3 reader for base-model tensors/metadata without regressing LoRA GGUF.
**Scope:**
- Factor shared GGUF primitives (header/metadata/tensor-info/string/value parsing, alignment) from `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs` into an internal reader/utility suitable for base models (or add a sibling reader) under `Nivara.Extensions/AI` or `Nivara/IO` as appropriate.
- Support GGUF v3, little-endian, tensor data offsets/alignment.
- Keep LoRA adapter load/save behavior unchanged.
**Acceptance:** Existing GGUF LoRA tests pass unchanged; new unit tests cover base-model header/metadata/tensor-directory parsing (using a small fixture or constructed GGUF).
**Likely files:** `src/Nivara.Extensions/AI/GgufLoraAdapterIO.cs`, new `*Gguf*Reader*.cs`, `tests/Nivara.Tests/AutoDiff/GgufLoraAdapterIOTests.cs` (regression), new GGUF reader tests.

### Task 3 — Q4_K (and required companion type) dequant + Qwen tensor mapping
**Goal:** Turn GGUF Q4_K_M tensors into Nivara/Qwen tensor dicts with correct numerics.
**Scope:**
- Implement `Q4_K` block decode (super-block 256) to F32; implement any companion tensor types required by the target artifact (from Task 1 inventory).
- Add reference-vector tests (golden values) for Q4_K decode (and companions as needed). Prefer small deterministic fixtures; cite source of vectors.
- Map GGUF tensor names/metadata (`qwen2.*`/general fields) to the existing Qwen/Llama loader tensor names and `LlamaConfig` (`LlamaLoader`, `LlamaConfig` expectations).
- Define unsupported-type error behavior (clear, names tensor + type).
**Acceptance:** Unit tests prove block-decode correctness against reference vectors; mapping produces the expected Qwen tensor keys/shapes for the target model; unsupported type fails loudly.
**Likely files:** new GGUF tensor decode/type files, `src/Nivara/AutoDiff/Nn/LlamaConfig.cs` / loader-related code or a GGUF Qwen loader in Extensions/Samples as appropriate, tests.

### Task 4 — CPU end-to-end GGUF Q4_K_M load + inference path
**Goal:** Correct Qwen2.5 Q4_K_M inference on CPU from GGUF.
**Scope:**
- Add an explicit GGUF load path for Qwen (`--gguf <path>` or equivalent) in `samples/NivaraInference` (and minimal API surface as needed).
- Reuse existing tokenizer path per D2 (HF tokenizer dir) unless Task 1 decides otherwise.
- CPU run uses existing `LlamaForCausalLM` after dequantized load.
- Add a smoke/parity test gated on local artifact presence (skip with reason when absent) or a synthetic/fixture-based test where feasible.
**Acceptance:** Human can run a documented command to load the target GGUF and generate coherent output on CPU; tests/guards pass; no regression to existing safetensors/native paths.
**Likely files:** `samples/NivaraInference/Qwen.cs`, `samples/NivaraInference/Program.cs` (arg parsing), loader/config helpers, docs note.

### Task 5 — Silk Q4_K weight storage + buffer plumbing (Qwen)
**Goal:** Represent Q4_K weights on device for the Qwen runner.
**Scope:**
- Extend Silk weight quantization/config to carry native Q4_K blocks (separate from `Int4Block32`); keep naming explicit.
- Upload packed Q4_K super-blocks + scales/mins layout expected by kernels; handle per-tensor row strides/block counts.
- Plumb selection through `SilkQwenSession` / `SilkQwenGpuRunner` constructors and `NivaraInference` CLI selection (explicit, no silent fallback).
- Keep BF16/F16/INT8/INT4Block32 paths working.
**Acceptance:** Qwen Silk session can be constructed with Q4_K-backed weights (even before optimized kernels land, a dequant fallback or limited kernel path may be used internally only if clearly marked non-perf); existing quantization modes unaffected; build/tests pass.
**Likely files:** `src/Nivara.Extensions/Silk/SilkWeightQuantization.cs`, `SilkQwenSession.cs`, `SilkQwenGpuRunner*.cs`, `SilkLauncher.cs` (later), tests.

### Task 6 — Silk Q4_K decode GEMV kernels (hot path)
**Goal:** Fast native Q4_K decode on Silk.
**Scope:**
- Implement OpenCL Q4_K decode kernels mirroring the INT4 family: fused `rms_norm_gemv_q4k` (+ rope variant as needed), `gemm_gemv_add_q4k`, `rms_norm_lm_head_q4k`, and subgroup variants only where justified/consistent with existing policy.
- Prioritize cached-decode hot path (GEMV) over prefill GEMM.
- Add kernel-level correctness tests vs CPU Q4_K dequant reference (tolerance/bit behavior documented; follow SILK parity policy for subgroup accumulation-order differences).
- Wire Qwen cached decode to use Q4_K kernels.
**Acceptance:** Kernel tests pass (GPU-gated); Qwen Silk decode runs end-to-end on Q4_K weights; profile shows Q4_K GEMV kernels on hot path.
**Likely files:** `src/Nivara.Extensions/Silk/SilkKernels.cs`, `SilkLauncher.cs`, `SilkQwenGpuRunner.cs`, GPU tests under `tests/Nivara.Tests/`.

### Task 7 — Silk Q4_K prefill GEMM + end-to-end integration
**Goal:** Complete Q4_K Silk path (prefill + decode) for Qwen2.5.
**Scope:**
- Implement Q4_K prefill GEMM kernel(s) needed by Qwen runner (or a clearly bounded dequant-then-existing-GEMM path if measured acceptable; prefer native for consistency).
- End-to-end Qwen Silk run from GGUF Q4_K_M file: load -> session -> prefill -> cached decode.
- Add/extend synthetic parity test (fixed seed/shape) and real-checkpoint smoke gate (skipped when artifact absent).
**Acceptance:** `qwen --silk --gguf <...>` (or agreed CLI) generates correct/coherent output; parity tests pass on supported device; CPU fallback/reference path remains for comparison.
**Likely files:** `SilkKernels.cs`, `SilkLauncher.cs`, `SilkQwenGpuRunner.cs`, `samples/NivaraInference/Qwen.cs`/`Program.cs`, tests.

### Task 8 — Perf/profile loop, Ollama-beat evidence, and docs
**Goal:** Prove (or honestly report) "better than Ollama" and document the supported surface.
**Scope:**
- Prepare human-run benchmark command block (QWEN.md protocol) for Nivara Q4_K_M Silk and capture instructions for Ollama baseline.
- Profile with existing Silk decode profile (`qwen --synthetic-weights --silk profile` / real checkpoint profile) and apply targeted optimizations (fused kernels, layout/coalescing, subgroup K-split where measured win, dequant vectorization).
- Record results in `release/vCurrent/` (staging) and summarize in `docs/QWEN.md` / this plan; update `docs/SILK.md` and `docs/SILK-PARITY.md` status row (best-effort unless certification criteria satisfied).
- Confirm no-benchmark-by-agent rule followed; evidence is human-run.
**Acceptance:** This doc's Tracking/Handoff updated with measured numbers; docs state support/limits precisely; claim "better than Ollama" only if gate passes, otherwise report delta and next bottleneck.
**Likely files:** `docs/QWEN.md`, `docs/SILK.md`, `docs/SILK-PARITY.md`, `docs/plan/QWEN-Q4KM.md`, `release/vCurrent/*` (human-run artifacts).

## Coordination notes

- **Decision gate:** Task 1 blocks all implementation.
- **Parallelizable after Task 1/2:** Task 3 (decode/mapping) and GGUF reader tests can proceed with Task 2 interface stabilized; Task 5 plumbing can start after Task 3 defines weight representation.
- **Sequential hot path:** Task 6 depends on Task 5; Task 7 depends on Task 6.
- **Task 8 is human-run gated** for benchmarks (AGENTS.md). Agent may only prepare commands and read outputs after confirmation.
- **Shared hot files (merge-conflict risk):** `SilkKernels.cs`, `SilkLauncher.cs`, `SilkQwenGpuRunner*.cs`, `SilkQwenSession.cs`, `samples/NivaraInference/Qwen.cs`, `samples/NivaraInference/Program.cs`, `docs/QWEN.md`.
- **Do not break:** existing BF16/F32/INT8/INT4Block32 Qwen paths; GGUF LoRA adapter load/save.

## Suggested agent handout batches

### Batch A — decision + foundation
- Task 1 (decision gate)
- Task 2 (reader infra)

### Batch B — correctness path
- Task 3 (Q4_K decode + mapping)
- Task 4 (CPU end-to-end GGUF load)

### Batch C — Silk native path
- Task 5 (device buffer/plumbing)
- Task 6 (decode GEMV kernels)
- Task 7 (prefill + e2e integration)

### Batch D — evidence + docs
- Task 8 (human-run bench/profile + docs)

## Tracking

Status legend: `todo` | `in-progress` | `blocked` | `done` | `dropped`

| Task | Issue | Status | Owner | Notes |
|---|---:|---|---|---|
| Task 1 — Lock artifact/inventory/Ollama baseline | #1811 | todo |  | decision gate |
| Task 2 — GGUF base-model reader infrastructure | #1812 | todo |  | keep LoRA GGUF green |
| Task 3 — Q4_K decode + Qwen tensor mapping | #1813 | todo |  | reference vectors required |
| Task 4 — CPU end-to-end GGUF Q4_K_M load | #1814 | todo |  | correctness first |
| Task 5 — Silk Q4_K weight storage/plumbing | #1815 | todo |  | explicit selection, no fallback |
| Task 6 — Silk Q4_K decode GEMV kernels | #1816 | todo |  | hot path |
| Task 7 — Silk Q4_K prefill GEMM + e2e | #1817 | todo |  |  |
| Task 8 — Perf/Ollama-beat evidence + docs | #1818 | todo |  | benchmarks human-run only |

## Handoff

Update this section before ending a session or handing off an issue.

### Latest handoff (2026-12-12, planning session)

- **Done:** Created `docs/plan/QWEN-Q4KM.md` and created GitHub issues #1811-#1818 (Tasks 1-8). Tracking section updated with issue numbers.
- **Decisions made:** Defaults D1-D5 proposed (native Q4_K kernels target; explicit `--gguf` UX v1; type scope = types present in target artifact; reference-vector correctness; no silent fallback). Awaiting confirmation/adjustment via Task 1 / user.
- **Artifacts/commands:** No benchmarks run (planning only). Benchmark commands are defined in `docs/QWEN.md` and must be human-run. Issues created via `gh issue create --repo khurram-uworx/Nivara`.
- **Open risks/blockers:** Target GGUF artifact/hash not yet locked; Ollama baseline not yet captured; exact tensor-type mix for the chosen Q4_K_M file unknown until Task 1.
- **Next recommended step:** Execute Task 1 (#1811) — lock Qwen2.5-0.5B-Instruct Q4_K_M artifact (source+SHA256), inventory tensor types, capture human-run Ollama baseline, confirm D1-D5. Then proceed with Task 2 (#1812).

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

## Locked target (Task 1, 2026-12-12)

### Artifact identity (Ollama-sourced, no copy)

- **Ollama model tag:** `qwen2.5:0.5b` (pulled via `ollama pull qwen2.5:0.5b`, Ollama 0.40.22)
- **GGUF source/model:** Qwen2.5 0.5B Instruct (Q4_K_M mix), `general.architecture=qwen2`, `general.name=Qwen2.5 0.5B Instruct`, `general.base_model.0.repo_url=https://huggingface.co/Qwen/Qwen2.5-0.5B`
- **GGUF blob (local, universal path):** `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`
- **Ollama manifest:** `%USERPROFILE%\.ollama\models\manifests\registry.ollama.ai\library\qwen2.5\0.5b` (model layer mediaType `application/vnd.ollama.image.model`, digest `sha256:c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`)
- **Size:** 397,807,936 bytes (397,808 KB)
- **SHA256:** `C5396E06AF294BD101B30DCE59131A76D2B773E76950ACC870EDA801D3AB0515` (matches Ollama blob digest)
- **GGUF:** version 3, little-endian, tensor_count=290, kv_count=34, `general.file_type=15` (Q4_K_M), `general.quantization_version=2`

Verification command (human-run): `Get-FileHash "$env:USERPROFILE\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" -Algorithm SHA256`

### GGUF metadata (locked)

| Key | Value |
|---|---|
| architecture | `qwen2` |
| block_count | 24 |
| embedding_length | 896 |
| feed_forward_length | 4864 |
| attention.head_count | 14 |
| attention.head_count_kv | 2 |
| attention.layer_norm_rms_epsilon | 9.999999974752427e-07 |
| rope.freq_base | 1000000.0 |
| context_length | 32768 |
| vocab (tokenizer.ggml.tokens) | 151936 |
| tokenizer.ggml.model | gpt2 |
| tokenizer.ggml.pre | qwen2 |
| bos/eos/pad token_id | 151643 / 151645 / 151643 |
| add_bos_token | false |
| chat_template | present (Qwen2.5 `<|im_start|>` / tools template) |

### Tensor-type inventory (locked)

Total tensors: **290**.

| GGML type | Count | Tensors (summary) |
|---:|---:|---|
| `Q4_K` | 12 | `blk.{2,11,12,14,15,17,18,20,22,23,*}.ffn_down.weight` (12 of 24 layers) — shape `[4864, 896]` |
| `Q5_0` | 132 | `attn_q/k/v/output.weight` + `ffn_gate/up.weight` across layers (q/k/v/out/gate/up pattern) — shapes include `[896,896]`, `[896,128]`, `[896,4864]` |
| `Q6_K` | 12 | remaining `blk.*.ffn_down.weight` (12 of 24 layers) — shape `[4864, 896]` |
| `Q8_0` | 13 | `token_embd.weight` `[896,151936]` + selected `blk.*.attn_v.weight` (12 layers) — shape `[896,128]` |
| `F32` | 121 | all `attn_norm.weight`/`ffn_norm.weight` `[896]` + `attn_q/k/v.bias` per layer (24*5 = 120) + `output_norm.weight` `[896]` |

Notes:
- This is a **mixed-quant Q4_K_M** artifact: not all weights are Q4_K. D3 is confirmed: v1 must support **Q4_K, Q5_0, Q6_K, Q8_0, F32** as present in this file. (F16/BF16 not present here but are low-risk generic decodes if encountered.)
- Tensor naming is GGUF-style (`token_embd.weight`, `blk.N.*`, `output_norm.weight`) and must be mapped to Nivara/HF-style names expected by `LlamaLoader` (Task 3).
- `output.weight` (LM head) is not present as a separate tensor in the inventory above (tied embeddings / token_embd used) — confirm during Task 3/4 load.

## Goal and "better than Ollama" gate

### Target

- **Model:** Qwen2.5-0.5B-Instruct, GGUF `Q4_K_M` (same family users run in Ollama). Locked artifact above.
- **Primary runtime:** Silk/OpenCL on Intel iGPU (the existing Qwen Silk target).
- **First deliverable:** end-to-end load + correct inference from the locked GGUF Q4_K_M file, then native Q4_K Silk kernels fast enough to beat Ollama.

### Benchmark gate (must be recorded before claiming "better than Ollama")

- **Same machine:** the bench box used for Qwen Silk numbers (record CPU/GPU/driver/.NET/OpenCL device; see `docs/QWEN.md` environment table style).
- **Same model artifact:** exact GGUF filename + SHA256 + source (locked above).
- **Same workload:** plain-prompt Qwen benchmark protocol from `docs/QWEN.md` ("Benchmark commands for agents (human-run, too slow for agents)"), median of 3 timed runs, Release build. Record prefill ms, decode ms/token, tok/s, total ms, generated token count, and memory note.
- **Ollama baseline:** same model/artifact and prompt/token budget, human-run on same machine; record Ollama version + exact command + output.
- **Pass criterion (primary):** Nivara Silk Q4_K_M decode tok/s >= Ollama decode tok/s on the locked workload. Secondary: no worse memory, coherent/correct output (greedy bit-parity with Ollama is not required across quant/runtime stacks).
- **Benchmark execution rule:** benchmarks are human-run only (AGENTS.md). Agent prepares commands and reads `data\qwen-bench\` / `release/vCurrent/` outputs after human confirmation.

### Ollama baseline (captured 2026-12-12, quick API probe)

Environment:
- CPU: Intel(R) Core(TM) Ultra 7 255H
- GPU: Intel(R) Graphics
- RAM: 14.9 GB
- OS: Microsoft Windows NT 10.0.26300.0
- .NET: 11.0.101
- Ollama: 0.40.22 (`ollama version`)

Command/probe:
- `ollama pull qwen2.5:0.5b`
- Ollama API `POST http://localhost:11434/api/generate` with `{"model":"qwen2.5:0.5b","prompt":"What is the capital of France?","stream":false,"options":{"temperature":0,"num_predict":32}}`
- Prompt eval count: 36 tokens (matches Qwen plain prompt token count used in docs).

3 warm runs (after initial load):

| Run | total ms | load ms | prompt eval ms | prompt tok/s | eval count | eval ms | eval tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 267.2 | 33.8 | 26.3 | 1368.51 | 8 | 181.0 | 44.19 |
| 2 | 260.5 | 46.7 | 24.0 | 1499.50 | 8 | 168.4 | 47.52 |
| 3 | 206.9 | 17.9 | 23.9 | 1504.83 | 8 | 156.0 | 51.28 |

Median (run 2 by eval tok/s): **47.52 tok/s decode**, 168.4 ms eval for 8 tokens, 24.0 ms prompt eval (36 tokens), 260.5 ms total.

Notes:
- This is a quick warm Ollama API baseline, not the full `docs/QWEN.md` Nivara benchmark harness. It establishes the order-of-magnitude bar on this machine.
- For the final "better than Ollama" claim, Task 8 must capture a locked human-run comparison using the agreed protocol (same prompt/cap/output shape) and record it in `release/vCurrent/`.

## Decisions / assumptions (confirmed Task 1)

- **D1 (kernel strategy): CONFIRMED.** Native Q4_K/Q5_0/Q6_K dequant-in-kernel on Silk is the target for the perf goal. Dequant-to-F32/BF16 at load is allowed only as a correctness/reference fallback, not the perf claim.
- **D2 (UX v1): CONFIRMED (default).** Accept an explicit GGUF path (e.g. `--gguf <file>` / model-dir containing GGUF) while reusing existing HF tokenizer/config files where needed; fully self-contained GGUF-tokenizer extraction is a follow-up unless trivial. (GGUF does contain tokenizer/chat_template metadata - useful later.)
- **D3 (type scope): CONFIRMED for this artifact.** v1 must support tensor types actually present in the locked Qwen2.5-0.5B-Instruct Q4_K_M file: **Q4_K, Q5_0, Q6_K, Q8_0, F32**. Unsupported types fail loudly with tensor name/type.
- **D4 (correctness): CONFIRMED.** Q4_K/Q5_0/Q6_K/Q8_0 block decode must match reference vectors (llama.cpp/gguf-py-derived). End-to-end greedy parity is asserted against a CPU reference load of the same GGUF (and/or existing BF16 reference) with an explicit tolerance appropriate for quantization.
- **D5 (no silent fallback): CONFIRMED.** GGUF/Q4_K selection is explicit. Missing file, unsupported tensor type, unsupported quant mode, or device capability issue => clear error.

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
- Implement OpenCL Q4_K decode kernels mirroring the INT4 family where applicable: fused `rms_norm_gemv_q4k` (and rope/fused variants as needed), `gemm_gemv_add_q4k`, `rms_norm_lm_head_q4k`.
- Add subgroup variants only when justified and consistent with SILK subgroup/parity policy.
- Wire Qwen cached decode to use Q4_K kernels.
- Add GPU-gated correctness tests vs CPU Q4_K dequant reference; document tolerance/accumulation-order policy.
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
| Task 1 — Lock artifact/inventory/Ollama baseline | #1811 | done |  | artifact/inventory/baseline locked 2026-12-12 (Ollama qwen2.5:0.5b Q4_K_M blob) |
| Task 2 — GGUF base-model reader infrastructure | #1812 | todo |  | keep LoRA GGUF green |
| Task 3 — Q4_K decode + Qwen tensor mapping | #1813 | todo |  | reference vectors required; types: Q4_K,Q5_0,Q6_K,Q8_0,F32 |
| Task 4 — CPU end-to-end GGUF Q4_K_M load | #1814 | todo |  | correctness first |
| Task 5 — Silk Q4_K weight storage/plumbing | #1815 | todo |  | explicit selection, no fallback |
| Task 6 — Silk Q4_K decode GEMV kernels | #1816 | todo |  | hot path (GEMV kernels/dispatch present in code; keep status until Task 6 acceptance is verified) |
| Task 7 — Silk Q4_K prefill GEMM + e2e | #1817 | in-progress | khurram/1817 | native prefill GEMM kernels + e2e wiring/tests/docs landed on branch; GPU runtime smoke pending on OpenCL machine/artifact |
| Task 8 — Perf/Ollama-beat evidence + docs | #1818 | todo |  | benchmarks human-run only |
| Follow-up — GGUF decode QKV norm+proj optimization | #1879 | done | khurram/1879 | merged PR #1880; subgroup Q5_0/Q8_0 QKV rope + mixed QK+V dispatch reduction |
| Follow-up - GGUF decode MLP phase optimization | #1881 | done | khurram/1881 | gate/up vs down MLP profile split + locked-artifact evidence (PR #1883) |
| Follow-up - GGUF MLP gate/up memory-traffic evaluation | #1884 | done | khurram/1884 | Q5_0 lane-constant hoist; parity green; 3-run A/B neutral (Gate+up/Down 1.921 vs 1.923 baseline), no selective win (PR #1885) |
| Follow-up - stronger Q5_0 gate/up dequant/layout evaluation | #1886 | done | khurram/1886 | cooperative attempt reverted (parity divergence); locked-shape case kept; issue closed |
| Follow-up - validate Q5_0 subgroup broadcast/shuffle or predecode layout | #1889 | done | khurram/1889 | probe passed on locked Intel iGPU (sgSize=16, intel-only); issue closed |
| Follow-up - sgSize-generic Q5_0 gate/up header decode | #1892 | done | khurram/1892 | parity green; header share kept (Gate+up/Down 1.955 to 1.204). Do not retry the Q4_K/Q6_K K stride (Down 9.852/8.982/5.888 to 11.832/12.361/8.435 ms/token). No Ollama claim |

## Handoff

Update this section before ending a session or handing off an issue.

### Latest handoff (2026-12-26, khurram/1892 - #1892 sgSize-generic Q5_0 gate/up header decode)

- **Done:** Retried the cooperative header decode in `rms_norm_gemv_swiglu_q5_0_subgroup`. Subgroup lane 0 loads `d` and `qh` and shares them with `sub_group_broadcast` (KHR) or `intel_sub_group_shuffle` (intel-only). K walks `elem = sgLocal; elem < 32; elem += sgSize`. Q5_0/Q8_0 GEMV, rope, and GEMV-add kernels use the same stride and pass `elem` as the block lane. Q4_K/Q6_K keep the `sgLocal` index: a first A/B with that stride made Down slower in every interleaved pair, so it was reverted before the keep decision. Header sharing was not copied. Rope column ownership is unchanged. Dispatch shape unchanged. No public API change. No non-GGUF path change. #2088 is addressed for the Q5_0/Q8_0 kernels listed there. No new issue.
- **Measured (2026-12-26, locked artifact, Release, sequential interleaved A/B, human-approved agent run):** blob `sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`, Intel Graphics OpenCL 32.0.101.8991. Before binary is the pre-change kernel. After binary is the kept candidate (header share + Q5_0/Q8_0 stride; Q4_K/Q6_K left on the old sgLocal index). Logs: `release/vCurrent/qwen-bench/ab2/`. Dispatches unchanged on every profile: 945 (135.00/token), MLP 48.00 (24 gate+up + 24 down).
  - Profile pairs, ms/token, Gate+up / Down / MLP / Attention, wall tok/s: (15.356/7.854/23.210/3.187, 13.52) vs (9.819/8.238/18.057/3.303, 13.75); (11.102/5.882/16.984/2.400, 16.77) vs (8.918/7.406/16.324/3.001, 16.92); (15.281/7.584/22.865/3.044, 13.69) vs (7.284/5.443/12.728/2.193, 20.12).
  - Gate+up/Down: before 1.955, 1.888, 2.015 (median 1.955); after 1.192, 1.204, 1.338 (median 1.204). MLP/Attention median 7.28 to 5.47. Gate improved in every pair, including the pair where Attention and Down both rose.
  - Benchmark tok/s, 7 tokens, interleaved: before 16.33, 14.16, 16.67 (median 16.33, 61.2 ms/token); after 16.03, 14.68, 20.08 (median 16.03, 62.4 ms/token). Wall median is flat. The keep signal is the phase ratio, not wall tok/s. After benches are `gguf_silk_bench_1.txt` through `gguf_silk_bench_3.txt`. The pre-existing `gguf_silk_profile.txt` is the #1889 sanity capture and was not overwritten.
- **Readout:** Selective gate+up and MLP improvement against an unchanged phase, dispatches unchanged. Header share stays. No "better than Ollama" claim.
- **Tests (2026-12-26, local, Release):** subgroup + rope filter after the Q4_K/Q6_K revert => Passed 17, Failed 0, Skipped 0. Earlier full targeted filter before that revert => Passed 63, Failed 0. Docs filter => Passed 67. DocsCoveragePins unchanged.
- **Do not retry the Q4_K/Q6_K K stride.** `gemm_gemv_add_q4_k_subgroup` and `gemm_gemv_add_q6_k_subgroup` stay on `k = (blk << 5) + sgLocal`. Do not wrap those loops in `elem = sgLocal; elem < 32; elem += sgSize`. Measured 2026-12-26 on the locked iGPU (OpenCL 32.0.101.8991), interleaved against the old index. Down got worse in every pair. This is a negative result, not an open experiment. Logs: `release/vCurrent/qwen-bench/baseline/gguf_silk_profile_1.txt` through `_3.txt` (before) and `release/vCurrent/qwen-bench/gguf_silk_profile_1.txt` through `_3.txt` (with the stride).

  | Pair | Down before (ms/token) | Down after (ms/token) | Change | Gate+up before | Gate+up after |
  |---:|---:|---:|---:|---:|---:|
  | 1 | 9.852 | 11.832 | +20% | 17.555 | 10.478 |
  | 2 | 8.982 | 12.361 | +38% | 17.386 | 10.893 |
  | 3 | 5.888 | 8.435 | +43% | 10.781 | 7.496 |

  Dispatches stayed 945 (135.00/token) and MLP 48.00 (24 + 24). The Gate+up drop in that same A/B is not a reason to retry: those after runs also had the header share, and Down still lost. Leave the two down kernels on `sgLocal`.
- **Open risks/blockers:** Wall tok/s did not move. Q4_K/Q6_K still assume `sgSize == 32` for the K index; the stride that would fix that is the negative result above, so it stays out. Rope column mapping still duplicates a 16-lane write. No Ollama claim.
- **Next recommended step:** None for this kernel. Do not copy the header broadcast to other kernels without a new measured A/B. Do not retry the Q4_K/Q6_K stride.

### Previous handoff (2026-12-14, khurram/1889 - #1889 Q5_0 subgroup broadcast/shuffle semantics probe)

- **Done:** Added a minimal OpenCL subgroup semantics probe for the #1886/#1889 cooperative Q5_0 gate/up question (`SilkKernels.SubgroupBroadcastShuffleProbe` / `subgroup_broadcast_shuffle_probe`, `SILK_SUBGROUPS`, registered in `SubgroupKernelNames`; launcher `SilkLauncher.SubgroupBroadcastShuffleProbe`; GPU test `SilkSubgroupBroadcastShuffleProbeTests`). The probe simulates the reverted pattern: only subgroup-lane-0 holds a representative Q5_0 block header (`d` float, `qh` uint) while other lanes start with poison values, then every lane records broadcast and (when `SILK_SUBGROUP_INTEL`) `intel_sub_group_shuffle` results for local-size-32 workgroup shape.
- **Probe result (locked benchmark machine, 2026-12-14):** PASS on `Intel(R) Graphics | OpenCL driver 32.0.101.8991 | Intel(R) Corporation` (same locked machine/artifact used by prior Qwen profiles). Observed `subgroupSize=16`, `intel=True`, `khr=False`. `intel_sub_group_shuffle(float/uint, 0)` correctly shared lane-0 header within 16-lane subgroups for all 32 work-items. `sub_group_broadcast` is not available on this intel-only-subgroups driver; the intel-only fallback uses `intel_sub_group_shuffle` (also validated). This means primitive semantics are OK on the locked driver.
- **Implication for #1886:** the prior ~0.36 divergence is unlikely to be "broadcast/shuffle broken on this driver". A likely cause is an implementation shape bug in the reverted attempt (e.g. assuming sgSize==32 when the driver reports sgSize==16, or not accounting for 2 subgroups per 32-lane workgroup). Any cooperative-decode retry must handle sgSize=16/32 generically (as existing subgroup kernels do) and revalidate against the locked-shape parity case.
- **Tests (2026-12-14, local, Release):** `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release` succeeded. `dotnet test ... --filter "FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkSubgroupBroadcastShuffleProbeTests"` => Passed 4, Failed 0 (catalog 3 + probe 1 on locked GPU). `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Docs"` => Passed 66, Failed 0.
- **Profile sanity (human-approved agent run, locked artifact, single run, not median benchmark):** `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf <locked-blob> --silk profile` => Generated 7 tokens in 0.53s (**13.29 tok/s**, 75.38 ms/token). No decode-math changes; this is only a post-fix sanity run (not the #1889 acceptance A/B).
- **Decision gate (per #1889):** primitives are valid on locked driver. Next step is to retry cooperative Q5_0 gate/up header decode behind existing parity gates, but implementation must be sgSize-generic (16/32) and must pass locked-shape parity (`RmsNormGemvSwiGluQ5_0Subgroup_LockedShape_MatchesBaseAndReference`) plus GGUF/subgroup/decode-attention/oproj-fused/lora-fusion/QKV/MLP tests, then human-run locked 3x sequential profile showing selective gate/up+MLP win with dispatch counts unchanged (48.00/token, 24/24).
- **Open risks/blockers:** cooperative decode not retried in this PR (probe only). No "better than Ollama" claim.
- **Next recommended step:** implement sgSize-generic cooperative header decode for Q5_0 gate/up subgroup kernel; validate on locked driver with the existing parity + locked-shape case before any profile claim.

### Previous handoff (2026-12-14, khurram/1886 - #1886 stronger Q5_0 gate/up dequant/layout evaluation)

- **Done:** Evaluated the #1886 stronger in-kernel cooperative-decode option for Q5_0 gate/up (`rms_norm_gemv_swiglu_q5_0_subgroup`): attempted to have lane 0 read per-block `d`/`qh` and share via subgroup broadcast/shuffle (`sub_group_broadcast` and `intel_sub_group_shuffle`) while keeping decode math/dispatch shape unchanged. On this machine's OpenCL runtime the broadcast/shuffle path compiled but produced incorrect gate/up outputs (subgroup vs base/reference diverged by ~0.36, outside the established 5e-3 reference / 1e-4 base tolerances); other Q5_0 subgroup kernels remained green. The cooperative-decode kernel change was reverted (no runtime behavior change shipped). Added a locked-shape synthetic parity case `RmsNormGemvSwiGluQ5_0Subgroup_LockedShape_MatchesBaseAndReference` (`aCols=896`, `interCols=256`) in `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs`.
- **Measured (2026-12-14, locked artifact, Release, sequential 3-run profile; human-approved agent run, same kernel as #1884/no cooperative-decode change landed):** `release/vCurrent/issue1886_profile_after_1..3.txt`. Runs: (41.13 ms/tok, MLP 21.825, Gate+up 14.401, Down 7.423, ratio 1.940, 24.32 tok/s), (38.54, 21.605, 14.221, 7.384, 1.926, 25.95), (39.25, 21.362, 14.032, 7.330, 1.914, 25.47). Median: profiled 39.25 ms/tok, MLP 21.605, Gate+up 14.221, Down 7.384, Gate+up/Down 1.926, 25.47 tok/s; dispatches unchanged 945 (135.00/token), MLP 48.00 (gate+up 24.00, down 24.00). vs #1884 median (15.219/7.926/23.134/1.921/24.92): ratio unchanged/no selective gate/up win; small overall delta within iGPU variance. 
- **Tests (2026-12-14, Release, local):** `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock|FullyQualifiedName~SilkRuntimeLifecycleTests"` => Passed 56, Failed 0, Skipped 0. `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Docs"` => Passed 66, Failed 0.
- **Open risks/blockers:** Selective Q5_0 gate/up win not demonstrated. Broadcast/shuffle behavior needs validation on the locked benchmark driver (minimal probe) before retrying cooperative decode; current runtime behavior is a blocker for that specific approach. No "better than Ollama" claim.
- **Next recommended step:** (1) Run a tiny OpenCL probe on the locked benchmark machine to confirm `sub_group_broadcast`/`intel_sub_group_shuffle` semantics for float/uint in this kernel shape; if valid, retry cooperative header decode. (2) Otherwise evaluate Q5_0 gate/up predecode/repack layout behind parity + explicit device-memory accounting (higher risk; ~137 MB raw Q5_0 gate/up for this model, avoid dual raw+repacked unless justified).

### Previous handoff (2026-12-14, khurram/1884 - #1884 GGUF MLP gate/up memory-traffic evaluation)

- **Done:** Implemented a conservative memory/dequant micro-optimization in the Q5_0 GGUF gate/up subgroup kernel (`src/Nivara.Extensions/Silk/SilkKernels.cs`): hoisted per-lane nibble/high-bit selection constants out of the block loop and shared a precomputed block-decode helper (`read_q5_0_block_precomp`) used by `rms_norm_gemv_swiglu_q5_0_subgroup`. Decode math is unchanged; dispatch shape unchanged (still 1 fused gate/up + 1 down+residual per layer, 24 layers). No public API changes, no non-GGUF path changes, no GGUF LoRA path changes.
- **Measured (human-run, sequential, 3 after runs, locked artifact; agent did not run benchmarks):** locked blob `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (`qwen --gguf <blob> --silk profile`, `release/vCurrent/issue1884_profile_after*.txt`). Baseline #1881 (`release/vCurrent/issue1881_baseline_profile.txt`): Gate+up 17.368 ms/token, Down 9.033 ms/token, MLP 26.401 ms/token, Gate+up/Down 1.923, 48.00 MLP dispatches/token. After median (3 runs): Gate+up 15.219, Down 7.926, MLP 23.134, profiled 40.12 ms/token, Gate+up/Down 1.921, 24.92 tok/s; dispatches unchanged 945 kernels (135.00/token), MLP 48.00/token.
- **Readout:** Faster overall but Gate+up/Down ratio stayed ~1.92 and all phases moved proportionally, indicating iGPU clock/thermal variance rather than a selective gate/up win from this micro-optimization. No dispatch/correctness regression; measurable-improvement acceptance not demonstrated.
- **Tests (2026-12-14, Release, local):** `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock"` => Passed 53, Failed 0, Skipped 0.
- **Open risks/blockers:** No selective gate/up win shown. No "better than Ollama" claim.
- **Next recommended step:** Stronger Q5_0 dequant/layout experiment (block-layout/predecode or deeper decode restructuring) behind measured A/B + parity gates (#1886).

### Previous handoff (2026-12-14, khurram/1881 - #1881 GGUF decode MLP phase profile/evaluation)

- **Done:** Added GGUF decode MLP sub-phase instrumentation in `SilkQwenGpuRunner.DecodeCachedCore` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`): gate/up (`RmsNormGemvSwiGluQuant`, fused RMSNorm+GEMV+SwiGLU) and down (`GemmGemvAddQuant`, GEMV+residual add) are timed/counted separately under profiling. `SilkDecodeProfile` (`src/Nivara.Extensions/Silk/SilkDecodeProfile.cs`) exposes `MlpGateUpMs`/`MlpDownMs` and `MlpGateUpKernelDispatches`/`MlpDownKernelDispatches`; profile output prints the split and `GetMlpDispatchSummary()` in `samples/NivaraInference/Qwen.cs` and `samples/NivaraInference/Program.cs`. Public API updated (`src/Nivara.Extensions/PublicAPI.Unshipped.txt`). Non-GGUF `SilkLoraDecodeOps.MlpBlock` path unchanged.
- **Measured (2026-12-14, locked artifact, Release, single machine, AC power; agent-run with explicit user approval, sequential):** locked blob `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (`qwen --gguf <blob> --silk profile`, `release/vCurrent/issue1881_baseline_profile.txt`). Profile (7 tokens, 945 dispatches, 135.00/token, 46.91 ms/token profiled): MLP 26.401 ms/token (56.3% of profiled total) = Gate+up (SwiGLU) 17.368 ms/token (65.8% of MLP) + Down proj 9.033 ms/token (34.2% of MLP). MLP dispatch evidence: 48.00 kernels/token (gate+up 24.00, down 24.00) = 1 fused gate/up + 1 down+residual per layer × 24 layers; no separate rotary/extra dispatch inside MLP.
- **Evaluation:** MLP is already dispatch-minimal on the GGUF decode path (2 dispatches/layer). Gate+up dominates as expected (two Q5_0 GEMVs + RMSNorm + SwiGLU vs one Q4_K/Q6_K GEMV + residual add), consistent with the ~2:1 weight-read/bandwidth ratio. A whole-MLP single-dispatch fusion would require global synchronization/single-workgroup execution (bad iGPU utilization) or atomics and would risk parity; no safe dispatch-reduction path identified. Existing subgroup GEMV/GEMV-add kernels remain the active paths for Q4_K/Q5_0/Q6_K/Q8_0.
- **Tests:** targeted Release filter `SilkQwenGguf|SilkGgufSubgroupGemvTests|SilkRmsNormGemvGgufRopeTests|SilkDecodeAttentionParityTests|SilkDecodeOprojFusedTests|SilkLoraDecodeFusionParityTests|SilkKernelsCatalogTests|SilkMlpBlock` => Passed 56, Failed 0.
- **Artifacts/commands:** `release/vCurrent/issue1881_baseline_profile.txt` (local). Reproduce: `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release` then `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf <locked-blob> --silk profile`.
- **Open risks/blockers:** No controlled interleaved before/after A/B (this run is post-instrumentation baseline; iGPU-clock sensitive). Absolute tok/s lower than #1879 report in some runs but per-phase/dispatch evidence is the stable signal. No "better than Ollama" claim.
- **Next recommended step:** If further MLP speed is needed, target memory traffic (e.g. Q5_0 gate/up weight layout/dequant efficiency) behind a measured A/B and parity gate; current evidence does not justify a risky fusion.

### Previous handoff (2026-12-14, khurram/1879 — #1879 GGUF decode QKV norm+proj optimization)

- **Done:** Added subgroup K-split GGUF RMSNorm+GEMV+RoPE kernels for Q5_0/Q8_0 (`SilkKernels.cs::RmsNormGemvQ5_0SubgroupRope` / `RmsNormGemvQ8_0SubgroupRope`, `SILK_SUBGROUPS`, registered in `SubgroupKernelNames`) with capability/alignment-gated launchers falling back to base rope kernels (`SilkLauncher.cs::RmsNormGemvQ5_0SubgroupRope` / `RmsNormGemvQ8_0SubgroupRope`). `SilkQwenGpuRunner.TryRmsNormGemvQkvRope` now uses subgroup rope for uniform Q5_0/Q8_0 QKV and, for mixed Q/K/V where Q and K share a supported rope type, fuses QK rope + projects V separately (2 dispatches, no separate rotary) instead of the 3-GEMV + rotary fallback. `RmsNormGemvQuant` groups contiguous same-type slots to reduce fallback dispatches. Decode profiling now reports QKV dispatch evidence (`QKV dispatches/token`, fused-rope/fallback layer counts, rotary dispatches/token) in `Qwen`/`Program` profile output; `SilkRuntime` keeps an internal opt-in per-kernel dispatch capture for profiling windows.
- **Measured (2026-12-14, locked artifact, Release, single machine; agent-run with explicit user approval, sequential, captured under `release/vCurrent/`):** locked blob `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (`qwen --gguf <blob> --silk profile` then 3x `... benchmark`). Profile (7 tokens, 945 dispatches, 135.00/token): QKV norm+proj 4.511 ms/token (31.58 ms, 11.6% of profiled 38.96 ms/token), Rotary 0.029 ms/token, Cache copy 0.889, Attention 2.968, O proj 2.316, MLP 20.721, Final norm+LM head 6.982, Argmax 0.137. QKV dispatch evidence: kernels=36.00/token (fused-rope layers/token=24.00, fallback layers/token=0.00, rotary dispatches/token=0.00) — matches 12 uniform Q5_0 layers * 1 fused dispatch + 12 mixed Q5_0/Q5_0/Q8_0 layers * (1 fused QK rope + 1 V GEMV) = 36. Plain median-of-3: 17.79 tok/s (56.2 ms/token, 7 tokens); runs 15.21 / 17.79 / 20.04 tok/s.
- **Comparison (directional, not controlled A/B):** prior #1877 profile on same locked artifact reported QKV 38.294 ms/token (44.9%), Rotary 0.336, 1113 dispatches (159/token), plain median 8.84 tok/s. This run shows QKV/MLP ratio 0.218 (4.51/20.72) vs 1.35 before (38.29/28.37) and dispatches/token 135 vs 159; absolute tok/s improved but remains sensitive to iGPU clock/thermal state, so use the per-phase ratio/dispatch evidence as the stable signal.
- **Artifacts/commands:** `release/vCurrent/issue1879_profile.txt`, `release/vCurrent/issue1879_plain_1.txt`, `release/vCurrent/issue1879_plain_2.txt`, `release/vCurrent/issue1879_plain_3.txt` (local evidence). Reproduce: `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release` then `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf <locked-blob> --silk profile` and `benchmark` (3x, sequential).
- **Open risks/blockers:** No controlled interleaved before/after A/B on this machine; absolute tok/s is iGPU-clock sensitive. Q4_K/Q6_K still use base (non-subgroup) rope kernels (not present in this artifact’s QKV slots). Subgroup kernels are capability/alignment gated with base fallback.
- **Next recommended step:** MLP is now dominant (~53% of profiled). Revisit MLP GEMV path (Q5_0 gate/up + Q4_K/Q6_K down) with the same dispatch/profile evidence discipline; keep QKV parity gates green.

### Previous handoff (2026-12-14, khurram/1877 — #1877 Attention+O split + O-proj subgroup)

### Previous handoff (2026-12-14, khurram/1843 — Stage 1)

- **Done:** Stage 1 subgroup K-split GEMV kernels for the GGUF hot path, plus a latent session bug found while measuring. New kernels in `SilkKernels.cs` (under `SILK_SUBGROUPS`, registered in `SubgroupKernelNames`) with launchers in `SilkLauncher.cs`, each capability/alignment gated with a base-kernel fallback: `rms_norm_lm_head_q8_0_subgroup`, `rms_norm_gemv_swiglu_q5_0_subgroup`, `gemm_gemv_add_q4_k_subgroup`, `gemm_gemv_add_q6_k_subgroup`, and (second pass) `rms_norm_gemv_{q8_0,q5_0}_subgroup` for the mixed-type QKV projection. The k-quant readers walk a flat 32-element block index with shifts rather than nesting super-block/sub-block loops; the nested form returned wrong results on the Intel iGPU.
- **Root-cause bug fixed:** the GGUF session constructor called `new SilkRuntime(enableQueueProfiling)` positionally against `SilkRuntime(bool enableSubgroups = true, bool enableQueueProfiling = false)`, binding the (always-false) profiling flag to `enableSubgroups`. Every GGUF session had run with subgroup kernels force-disabled, so no subgroup kernel — existing or new — was ever dispatched. Forwarding the flag by name unlocked the whole Stage 1; a real-checkpoint test asserts a GGUF session reports the device's subgroup capability while profiling stays off (fails on the positional call, passes when forwarded by name).
- **Measured (2026-12-14, locked artifact, Release, single machine; agent-run with human approval):**
  - Constructor fix alone: GGUF Q4_K_M plain decode median-of-3 **444 ms/token** (was ~1366); profiled **355 ms/token** (was 1509). Final norm+LM head 691.82 → 11.95 ms/token (~58x), MLP 567.52 → 49.74 (~11x).
  - QKV subgroup (interleaved A/B, three pairs): QKV cost relative to the unchanged MLP phase fell from ~3.5x to ~1.5x, i.e. **~2.3x faster** on the QKV phase. Absolute decode wall-time on this iGPU drifts ~2x run-to-run from clock throttling (all phases scale together), so per-phase ratios against an untouched phase are the stable signal; plain A/B was 2.18 s → 1.79 s for 7 tokens (~18%, directional, 4/5 pairs).
  - Residual profile order: Attention+O ~34% > QKV ~30% > MLP ~24%. Output text unchanged ("The capital of France is Paris."). Ollama gate (~47 tok/s eval) is still far ahead; a full QWEN.md median-of-3 harness run is still required for any "better than Ollama" claim.
- **Artifacts/commands:** `data\qwen-bench\stage0_*`, `stage1_*` (pre-fix), `stage1b_*`, `stage1c_*` (`stage1c_ab_plain.txt`, `stage1c_ab_profile.txt` are the interleaved A/B). These are local only: `data\qwen-bench` is the transient output directory the QWEN.md command block deletes before every run and is not tracked, so the figures live in this document and are regenerated by re-running that block. Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkKernelsCatalog|FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests"` => Passed 23, Failed 0. A stale `NivaraInference.dll`/`Nivara.Extensions.dll` can silently invalidate a profile run — verify the rebuilt DLL contains the literal kernel name before trusting output. Note that `Copy-Item` preserves the source timestamp, so restoring a file from a temp copy can leave it older than the last build and an incremental build will skip it (measured: the sample binary kept the previous dispatch); force a rebuild or touch the file after restoring.
- **Also in this branch:** `qwen --gguf <path> profile` (CPU) now rejects instead of silently running the benchmark, because only the GGUF Silk path has per-phase decode buckets; pinned by `Gguf_CpuProfile_Rejected`.
- **Open risks/blockers:** No formal "better than Ollama" claim yet; needs the human-run QWEN.md protocol on the locked artifact. Measurement noise on the iGPU is large, so the QWEN.md median-of-3 (or interleaved A/B normalised by an untouched phase) is the gate, not a single run.
- **Next recommended step:** Attention/O-proj (~34% of profiled decode): the `DecodeGqaAttention` dot loop and the O-proj GEMV. The mixed-type QKV+RoPE fusion (#1875) is now lower value — the per-slot QKV GEMV is K-split, so fusing saves a dispatch, not the dominant work.

### Previous handoff (2026-12-14, khurram/1843 — Stage 0)

- **Done:** Stage 0 of #1843. `SilkQwenGpuRunner.ForwardCached` and `ForwardCachedArgmax` now share a single `DecodeCachedCore` body that writes into the persistent `logitsBuf` and carries the per-phase decode profiling. GGUF `ForwardCachedArgmax` no longer takes the CPU-argmax shortcut (full-vocabulary download + host scan); it uses the same device-side `ArgMaxPartial` reduction as the native path. `ForwardCached` no longer allocates/releases a logits buffer per token. Added a GGUF `profile` CLI path (`qwen --gguf <path> --silk profile` now enables `ProfilingEnabled` and prints `SilkDecodeProfile`). Tests: synthetic device-argmax vs full-logits parity (exact) and per-phase profiling attribution.
- **Stage 0 measurement (2026-12-14, locked artifact, Release, single-machine):**
  - BF16 safeTensors Silk benchmark (plain prompt, 3-run median): **1557 ms / 7 tokens = 222 ms/token (~4.5 tok/s)**; runs 222/219/268 ms/token.
  - GGUF Q4_K_M Silk benchmark (plain prompt, single run): **9560 ms / 7 tokens = 1366 ms/token (~0.73 tok/s)**.
  - GGUF Q4_K_M decoded profile (`--silk profile`): **1509.41 ms/token**, 1113 dispatches (159/token), 336 queue copies, 7 tokens.
  - Phase split (ms/token, share of profile): Final norm+LM head **691.82 (45.8%)**; MLP **567.52 (37.6%)**; QKV norm+proj 149.01 (9.9%); Attention+O proj 60.30 (4.0%); Cache copy 18.85 (1.2%); Embed 17.97 (1.2%); Rotary 2.35 (0.2%); Argmax 1.60 (0.1%). LM head + MLP = **83.4%** of decode.
  - Interpretation: the gap is not a host readback problem. Device argmax costs 1.6 ms/token; the scalar GGUF GEMV kernels behind the Q8_0 tied LM head and the Q5_0 gate/up + Q4_K down MLP are the bottleneck. The Q8_0 LM head reads ~145 MB/token in 692 ms (~210 MB/s effective), and the MLP reads ~8.5 MB/token in 568 ms (~15 MB/s), both orders of magnitude below device bandwidth. The QKV phase runs three tiny GEMVs per layer (24 layers = 72 dispatches, ~1.3 MB of weights in 149 ms).
  - Ollama gate for reference: 44–51 tok/s eval (8 tokens), i.e. currently ~60x ahead of GGUF Silk.
- **Decisions made (revised by the profile):** Stage 1 priority is the **Q8_0 LM head GEMV** (45.8%) and then the **Q5_0/Q4_K MLP GEMVs** (37.6%); these need subgroup K-split + vectorized dequant, mirroring the ~2x non-GGUF subgroup gain. The mixed-type QKV+RoPE fusion (#1875) only touches the 9.9% QKV phase (plus 0.2% Rotary) and is therefore *deprioritized*, not part of the Stage 1 perf gate. The locked file is dominated by Q5_0 (132 tensors) and Q8_0 (`token_embd` tied LM head), not Q4_K, so Stage 1 must not be scoped to Q4_K alone.
- **Artifacts/commands:** Targeted tests (Release, this machine has OpenCL): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGguf"` => Passed 13, Failed 0. Measured artefacts (local, untracked): `data\qwen-bench\stage0_silk_plain.txt`, `stage0_gguf_q4km_plain.txt`, `stage0_gguf_q4km_profile.txt` (agent-run with human approval). Note: a first run of the benchmark/profile block used a stale `NivaraInference.dll` that predated the Stage 0 profile route, so those numbers were discarded.
- **Open risks/blockers:** No Stage 0 perf claim — the device-argmax/logits-reuse change removes a per-token ~608 KB readback (now 1.6 ms/token) but cannot move an 83% GEMV-dominated profile; run-to-run variance is large (GGUF single runs 6.33 s / 8.87 s / 9.56 s for 7 tokens), so Stage 1 must be judged with a median-of-3 on the locked artifact. Also note `silk_plain.txt` prints the literal `Device: session.DeviceDescription` (pre-existing formatting bug, unrelated to #1843).
- **Next recommended step:** Implement subgroup K-split GGUF GEMV kernels in `SilkKernels.cs`/`SilkLauncher.cs` with `SubgroupKernelNames` registration and a base fallback, in this order: `rms_norm_lm_head_q8_0` (45.8%), `rms_norm_gemv_swiglu_q5_0` + `gemm_gemv_add_q4k` (37.6%), then `rms_norm_gemv_*` for QKV. Re-profile after each kernel lands and keep the locked-artifact median-of-3 as the gate.

### Previous handoff (2026-12-13, khurram/1817)

- **Done:** Task 7 implementation started/landed on branch `khurram/1817` (issue #1817). Added native GGUF quant prefill GEMM kernels for Q4_K/Q5_0/Q6_K/Q8_0 in `SilkKernels.cs` + launcher dispatch in `SilkLauncher.cs`, and wired `SilkQwenGpuRunner` GGUF prefill to use native quant GEMM with decomposed epilogues (bias/rope/swiglu/residual) for Q4K mode. Made fallback explicit: `SilkQwenSession.UsesF32PrefillFallback` + CLI note in `samples/NivaraInference/Qwen.cs`; updated stale `OpenGgufQ4K` remark; removed dead `ThrowIfQ4KExecutionNotImplemented()`; guarded full `Forward()` for quantized-embedding GGUF mode with clear `NotSupportedException`. Added GPU-gated synthetic mixed-type end-to-end parity test (Q4_K/Q5_0/Q6_K/Q8_0/F32, fixed shape/seed) and real-checkpoint smoke gate (skips with explicit reason when locked Ollama blob missing). Updated `docs/QWEN.md` to document `--gguf --silk`.
- **Decisions made:** Prefill uses native quant GEMM kernels for supported GGUF types; dequantized F32 projection copies remain as bounded explicit fallback for unsupported types (and are still materialized today). No silent fallback; LoRA on GGUF quant prefill/decode remains explicitly unsupported.
- **Artifacts/commands:** Targeted tests (Release): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests|FullyQualifiedName~GgufTensorDecoderTests|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufLoraAdapterIOTests"` => Passed 35, Skipped 7, Failed 0. GPU tests skipped in this environment because OpenCL/Silk runtime unavailable. Agreed CLI command (human-run on machine with model + OpenCL): `dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`
- **Open risks/blockers:** GPU runtime execution was not validated here (OpenCL unavailable). Real-checkpoint smoke/benchmark still needs human-run on the locked machine with the locked GGUF artifact. Native prefill GEMM kernels are implemented but not GPU-executed in this session; verify correctness/perf on device.
- **Next recommended step:** On OpenCL-capable machine, run the new GPU-gated synthetic parity test and the real-checkpoint smoke gate; then run the human benchmark protocol (Task 8) before claiming "better than Ollama".

### Previous handoff (2026-12-12, khurram/1811)

- **Done:** Task 1 locked. Pulled `qwen2.5:0.5b` via Ollama 0.40.22 (Q4_K_M). Identified GGUF blob at `%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515` (SHA256 matches digest, 397,807,936 bytes). Inventoried GGUF (v3, 290 tensors, 34 KV): types present = Q4_K(12), Q5_0(132), Q6_K(12), Q8_0(13), F32(121); qwen2 arch 24L/896/4864/14h/2kv/rope 1e6/ctx 32768/vocab 151936. Captured quick Ollama API baseline (3 warm runs, plain prompt "What is the capital of France?", 36 prompt tokens, temp 0, num_predict 32): median 47.52 tok/s decode (168.4 ms / 8 tok), 24.0 ms prompt eval.
- **Decisions made:** D1-D5 confirmed. D3 narrowed to actual artifact types (Q4_K,Q5_0,Q6_K,Q8_0,F32). D2 keeps explicit `--gguf` + HF tokenizer dir default; GGUF tokenizer metadata exists as follow-up.
- **Artifacts/commands:** Inventory via temp Python GGUF parser (`%TEMP%\gguf_inventory.py` -> `%TEMP%\qwen25-05b-gguf-inventory.json`, local-only). Baseline via `ollama pull qwen2.5:0.5b` + `POST /api/generate`. No Nivara benchmark run (human-run rule for formal gate; Task 8).
- **Open risks/blockers:** This is a quick API baseline, not the full QWEN.md median-of-3 harness protocol; Task 8 must capture locked Nivara-vs-Ollama evidence. LM head tensor naming/tied-embedding behavior must be confirmed during Task 3/4. Q5_0 (not Q5_K) is present - decoder must support Q5_0.
- **Next recommended step:** Start Task 2 (#1812) GGUF reader infrastructure (factor container parsing from `GgufLoraAdapterIO`, keep LoRA tests green), then Task 3 (#1813) block decoders + Qwen tensor mapping for Q4_K/Q5_0/Q6_K/Q8_0/F32.

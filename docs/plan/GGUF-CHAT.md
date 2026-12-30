# GGUF Local Chat (Llama.cpp-like Showcase) — Plan

## Purpose

Deliver a **llama.cpp-like local chat experience** in NivaraChat as a sample/showcase: point at a local model and chat (interactive REPL or single-shot), with an intentionally limited but explicit supported feature set.

This is not "support every GGUF". The rule is compiler-like: if a model uses only capabilities Nivara implements, load and run it; if it uses an unsupported capability, fail loudly with the exact reason.

## Current state (2026-04-20)

- NivaraChat has local chat loops for `--smollm chat` and `--qwen chat` (streaming REPL / single-shot), but base-model loading is HF safetensors directory only (`model.safetensors` + `config.json` + tokenizer files) via `SafeTensorsLoader` + `LlamaConfig` + `Gpt2BpeTokenizer` + `LlamaLoader`.
- NivaraChat accepts GGUF only as LoRA adapter input (`--adapter` / `--merge-adapter`), not as a base model.
- `src/Nivara.Extensions/AI` already contains GGUF building blocks: `GgufReader`, `GgufTensorDecoder`, and `GgufQwenModelReader` (maps GGUF qwen2/llama tensor names to HF-style names, builds a Llama-compatible config). NivaraInference already uses the GGUF path for Qwen.
- `GgufTensorDecoder` currently supports tensor types: `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_0`, `Q4_K`, `Q6_K`.
- Current runtime is `LlamaForCausalLM` (Llama-family baseline: token embedding, RMSNorm, RoPE, GQA attention, SwiGLU MLP, LM head). Current chat tokenizers are BPE-based (`Gpt2BpeTokenizer`).

## External negative witness (capability gate)

A random small GGUF was inspected as a witness: `Superintelligence-1-Q4_K_M.gguf` (`general.architecture=superintelligence`, 73M, GGUF v3, mixed Q4_K/Q6_K/Q8_0/Q5_0/F32 tensors, embedded llama/SentencePiece-style tokenizer metadata).

Nivara cannot run it today. The useful result is *why*:

- Tensor data decoding: all quant types in that file are already supported by `GgufTensorDecoder`.
- Model/runtime features: unsupported (q/k norm, attention gate, extra post norms, alternating sliding-window/global pattern, logit softcapping, architecture-specific tensor names/semantics not mapped to `LlamaForCausalLM`).
- Tokenizer: embedded llama/SentencePiece-style metadata is readable, but Nivara has no GGUF-metadata tokenizer builder for that path (current chat path expects HF BPE vocab/merges files).

This confirms the design: the blocker is missing capabilities, not "GGUF" as a container. The gate must report the exact unsupported capability.

## Design direction

### User-facing shape (Phase 1 target)

```text
nivarachat --chat --model <path> --silk [options]

--model <path>            .gguf file OR HF model directory (auto-detected)
--tokenizer <dir>         HF tokenizer/config dir (required for GGUF in Phase 1)
--template auto|qwen|llama  chat template family (default: auto)
--text "..."              single-shot; omit for interactive REPL
--max-new-tokens N
--temperature F
--top-p F
--seed N
--kv-cache / --no-kv-cache
--silk                    required in Phase 1 (Silk/OpenCL execution)
```

Notes:
- `--chat` is the generic local-chat showcase mode. It does not overload `--interactive` (agents pipeline mode).
- Existing `--smollm` / `--qwen` specialized modes remain; they can later become aliases/wrappers over the same pipeline.
- `--chat` is Silk-only; without `--silk` or when Silk cannot run the model, fail loudly. No CPU chat path.

### Compiler-like capability gate

Build one generic load pipeline:

1. **Detect source**: `.gguf` file or HF model directory; otherwise fail loudly.
2. **Probe model**: read GGUF metadata/tensors (or HF config/safetensors metadata) and normalize into an internal model spec (arch, dims, heads, RoPE/norm/config, tensor names/types/shapes, tokenizer hints, feature flags).
3. **Check capabilities**: compare required features against Nivara's supported feature set. If fully supported, continue. If any required feature is unsupported, fail loudly with a specific diagnostic (unsupported arch feature, tensor type, tensor name/semantic, config field, tokenizer kind, missing tokenizer dir, etc.).
4. **Resolve tokenizer**: HF BPE files from HF dir; for GGUF Phase 1 require `--tokenizer <hf-dir>`.
5. **Resolve template/runtime**: map to existing `LlamaForCausalLM` + qwen/llama chat template.
6. **Run**: single-shot or streaming REPL.

The design center is the capability check, not a hardcoded arch-name allowlist. Phase 1 may start with a narrow supported feature set, but new capabilities are added by expanding the feature set.

## Phase 1 supported envelope (initial)

- Source: local GGUF file or local HF safetensors model directory.
- Architecture family/features: models that map to the current Llama-family runtime baseline (`LlamaForCausalLM`) with RMSNorm, RoPE, GQA, SwiGLU MLP, and no q/k norm, no attention gate, no logit softcapping, no alternating sliding-window pattern, no MoE/vision/unsupported block semantics.
- GGUF tensor types: decoder-supported types (`F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_0`, `Q4_K`, `Q6_K`); unsupported types fail loudly.
- Tokenizer: HF tokenizer/config directory. GGUF requires `--tokenizer <dir>` in Phase 1 (no GGUF tokenizer extraction).
- Chat template: `auto`/`qwen`/`llama` resolved to existing qwen or llama/smollm template.
- Execution: Silk/OpenCL only; interactive REPL and `--text` single-shot. Missing `--silk` or no usable Silk path for the model fails loudly. No CPU chat path.
- Failure mode: loud, actionable errors; no silent fallback.

## Phase 2 (Silk-only)

- GGUF-embedded tokenizer extraction/builders (SentencePiece/llama vocab+scores, BPE-from-GGUF metadata) for single-file Silk UX where possible.
- Broader tensor-name aliasing and config mapping for models whose semantics map to the existing Silk Llama-family runtime baseline.
- Add Silk runtime capabilities behind explicit feature gates (witness-driven): q/k norm, logit softcapping, sliding-window/alternating attention patterns, attention-gate variants, additional norms/block semantics as needed.
- Expand supported GGUF quant/tensor types as decoder/runtime support lands, only where the Silk runtime path is correct.
- No CPU chat path. Phase 2 stays Silk-first/Silk-only.

Status note (#2133, 2026-12-30): initial embedded tokenizer support landed for GGUF gpt2 BPE metadata with a proven pretokenizer mapping (`pre=qwen2`), using GGUF `tokens`/`merges`/`token_type`/special ids and GGUF `tokenizer.chat_template` when no `--tokenizer` dir is supplied. `--tokenizer <hf-dir>` remains an explicit override. Missing/unsupported embedded tokenizer metadata fails loudly (including SentencePiece/llama-style vocab+scores-only models). Remaining Phase 2 work continues under #2134/#2132.

## Phase 3

- Broader architecture families beyond the current Llama-family runtime where feasible.
- Alias `--smollm`/`--qwen` chat flows through the same generic loader where it reduces duplication.
- Better llama.cpp-like ergonomics (model metadata display, context size/rope overrides, more sampling controls) only when backed by real support.

## Decisions

- Command: `--chat` is the generic local-chat mode.
- `--interactive` remains the existing agents pipeline mode.
- Phase 1 tokenizer rule: GGUF requires `--tokenizer <hf-dir>`; missing tokenizer data fails loudly.
- Execution: Silk-only. `--chat` requires `--silk` / Silk OpenCL support; missing `--silk` or no usable Silk path for the model fails loudly. No CPU chat path (not in Phase 2; not planned for now).
- Capability gate is feature-based; "supported qwen2/llama-family baseline" is the initial feature set, not the permanent product boundary.
- No silent fallback.

## Tracker

Phase 2 issues (Silk-only, witness-driven; pickup order):

| Order | Issue | Status | Notes |
|---:|---:|---|---|
| 1 | [#2133](https://github.com/khurram-uworx/Nivara/issues/2133) GGUF chat Phase 2: embedded tokenizer extraction for single-file Silk chat | in progress (PR pending) | Implemented initial embedded tokenizer capability reporting + gpt2 BPE builder (tokens/merges/token_type + known `pre=qwen2`) with loud failures for missing/unsupported metadata; GGUF no-`--tokenizer` path loads when supported, `--tokenizer <hf-dir>` remains explicit override. |
| 2 | [#2134](https://github.com/khurram-uworx/Nivara/issues/2134) GGUF chat Phase 2: broader GGUF mapping and tensor/type coverage for Silk chat | in progress (PR pending) | Generalized Silk GGUF raw load path/API naming to accept decoder-supported tensor types end-to-end (probe+reader+Silk raw loader, not Q4K-name-only); added non-Q4K (F16) witness tests; unsupported types/names/metadata still fail loudly. |
| 3 | [#2132](https://github.com/khurram-uworx/Nivara/issues/2132) GGUF chat Phase 2: witness-driven Silk runtime feature gates | open | Witness-driven runtime capabilities (q/k norm, softcapping, sliding-window/alternating attention, attention gate, extra norms/block semantics as needed); feature-gated, loud failures for unsupported features. |

Phase 1 (complete): #2123 probe/gate, #2124 loader/Silk bundle, #2125 `--chat` mode/tests/docs. Pause note resolved: Phase 2 issues opened; real GGUF witnesses drive scope/order.

## Suggested Phase 1 task breakdown

### Task 1: Capability-gated model source probe

**Goal:** detect and normalize a local model source, then accept/reject by supported feature set.

**Acceptance criteria:**
- GGUF and HF dir sources are detected.
- GGUF metadata/tensor infos are normalized into a model spec.
- Supported Llama-family baseline passes.
- Unsupported features fail loudly with exact diagnostics.

### Task 2: Tokenizer, loader, and runnable Silk chat bundle

**Goal:** turn an approved spec into a runnable Silk chat bundle.

**Acceptance criteria:**
- Supported GGUF + HF tokenizer dir loads into the Silk Llama-family runtime (existing Silk session path; GGUF path follows the NivaraInference `SilkQwenSession` pattern).
- Supported HF dir loads into the Silk runtime as before.
- Template resolves to qwen or llama chat template.
- Missing tokenizer/unsupported template/missing Silk support fails loudly.

### Task 3: `--chat` CLI mode, tests, and docs

**Goal:** expose the feature as a llama.cpp-like sample mode.

**Acceptance criteria:**
- `--chat` supports interactive REPL and `--text` single-shot on Silk only.
- Without `--silk` or without usable Silk support for the selected model, the command fails loudly.
- CLI validation covers required/missing/invalid/unsupported options.
- README/support matrix document the supported subset and Silk-only Phase 1 limit.
- Targeted tests pass.

## Manual witness commands (local)

Positive/smoke candidates (local, not committed):
- Existing HF dirs used by `--smollm` / `--qwen`.
- A plain qwen2 or llama GGUF that matches the Phase 1 feature set, with a matching HF tokenizer dir.

Negative witness:
- `Superintelligence-1-Q4_K_M.gguf` (external local file) should fail loudly with unsupported-feature diagnostics (not a generic load crash).

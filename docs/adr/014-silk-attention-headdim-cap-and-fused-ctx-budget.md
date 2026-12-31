# ADR-014: Silk attention headDim cap and fused O-proj ctx budget

**Status:** Accepted
**Date:** 2026-12-31
**Issue:** #2143

## Context

Silk/OpenCL attention kernels (`src/Nivara.Extensions/Silk/SilkKernels.cs`) used a compile-time `MAXHEADDIM = 64` (C# `SilkKernels.MaxHeadDim`) for per-lane local/private accumulator tiles (`acc/laccv/accv`) indexed as `lane * MAXHEADDIM + d`. `SilkRuntime.EnsureAttentionLocalMemory` rejected larger head dimensions. Mistral 7B Instruct (GGUF, llama-family, 32 heads, 8 KV heads, headDim 128, SWA) required headDim 128 and failed at session initialization.

Raising MAXHEADDIM increases local-memory use: attention acc / decode laccv becomes `MAXHEADDIM * ATTNGROUP * 4` bytes (32 KB at 128, was 16 KB at 64). The fused decode O-proj kernel (`decode_gqa_attention_oproj_fused`) also carries a per-group context buffer `ctx` that stores one context vector per head.

## Decision

- Raise `MAXHEADDIM` / `SilkKernels.MaxHeadDim` to 128 to support headDim 128 attention (prefill, sliding, bf16-act, decode, flash-decode splitkv partial/reduce, fused decode O-proj, backward kernels) and keep the host flash-decode partial buffer stride (`partialCount * SilkKernels.MaxHeadDim`) coupled to the same constant.
- Keep fused O-proj `ctx` sized by a fixed element budget `FUSED_MAX_CTX = 4096` (`SilkKernels.MaxFusedCtxElements`), **not** `FUSED_MAX_HEADS * MAXHEADDIM`. Rationale: `ctx` is indexed by actual `curHead * headDim + d` (total elements = `numHeads * headDim`), so it needs total capacity, not MAXHEADDIM stride. Keeping it at 4096 preserves the 16 KB ctx and keeps fused O-proj local memory within 64 KB at MAXHEADDIM=128: `(FUSED_MAX_CTX + ATTNGROUP + ATTNGROUP + ATTNGROUP*MAXHEADDIM) * 4 = 49,664 B`.
- Make `SilkRuntime.EnsureFusedDecodeOprojLocalMemory` honest: require `headDim <= MaxHeadDim`, `numHeads <= 64`, `numHeads * headDim <= MaxFusedCtxElements`, and compute needed bytes from the actual compile-time allocation (fixed ctx budget + lmx + lsum + MAXHEADDIM-strided laccv). `CanFuseDecodeOproj` remains the capability gate; the non-fused decode attention + GEMV path remains the fallback.

## Consequences

- Supports Mistral 7B (32*128 = 4096 ctx elements) on devices with sufficient local memory.
- No perf regression for existing 64-dim models on 64 KB local-memory devices (fused O-proj still fits). A naive `FUSED_MAX_HEADS * MAXHEADDIM` ctx would have grown fused O-proj to 66,048 B and disabled it on common 64 KB devices.
- Models where `numHeads * headDim > 4096` (e.g. 64 heads * 128 dim) cannot use fused decode O-proj and fall back to the non-fused path; extending that requires raising `FUSED_MAX_CTX` and re-evaluating local-memory budget.
- Future headDim increases (>128) require raising MAXHEADDIM and re-evaluating laccv/acc tile local memory, device limits, and the fused ctx budget.

# Plan: #1825 — Silk GGUF fused QKV+RoPE GEMV kernels (Q4_K/Q5_0/Q6_K/Q8_0)

## Problem

Issue #1825 (follow-up to #1816): GGUF cached decode for Qwen uses native per-type GGUF GEMV kernels (`RmsNormGemvQ4K/Q5_0/Q6K/Q8_0`) but has no fused QKV+RoPE variants. In `SilkQwenGpuRunner.ForwardCached` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:1093-1125`) the GGUF (`q4kWeights`) path skips `TryRmsNormGemvQkvRope` and falls back to separate `RmsNormGemvQuant(...)` + `SilkLauncher.RotaryQk(...)`. This is functionally correct but misses the fused rope launch on the hot path.

`ForwardCachedArgmax` (`:751-759`) delegates to `ForwardCached` when `q4kWeights` is true, so `ForwardCached` is the GGUF decode hot path.

## Acceptance criteria (from issue)

- Fused rope GEMV kernels exist for Q4_K/Q5_0/Q6_K/Q8_0.
- GGUF cached decode uses fused rope path when eligible.
- GPU-gated parity test covers at least one quant type.

## Grounding / evidence (G1)

- Code-memory (`sql_query`/`get_edit_context`) located symbols:
  - `TryRmsNormGemvQkvRope` (Qwen) `SilkQwenGpuRunner.cs:1559-1633` — handles no-LoRA F32/BF16/INT8/INT4 + LoRA fallback; no GGUF type-aware branch.
  - `RmsNormGemvQuant` `:1437-1467` — fused fast path only when `slots.Length == 3 && types all equal` for {Q8_0,Q5_0,Q4_K,Q6_K,F32}; mixed types fall back per-slot. This defines "eligible".
  - `RmsNormGemv` `:1513-1534` throws when `q4kWeights` is true ("Mixed GGUF quantized runner requires typed dispatch (RmsNormGemvQuant)").
  - GGUF non-rope launchers: `SilkLauncher.RmsNormGemvQ4K/Q5_0/Q6K/Q8_0` (`SilkLauncher.cs:3357/3284/3430/3211`) — args `(runtime,x,gamma,slots,hasBias,aRows,aCols,eps)`, no `numBlocks` (block layout intrinsic).
  - Rope launcher reference: `SilkLauncher.RmsNormGemvInt8Rope` (`:2786`) / `RmsNormGemvInt4Rope` (`:3557`) / F32/BF16 rope variants — append rope args `(posIds,cosTab,sinTab,numHeadsQ,numHeadsK,headDim)`.
  - Kernel constants exist for non-rope GGUF (`SilkKernels.cs:202/209/216/223`) and rope F32/BF16/INT8/INT4 (`:152-189,360-368`); no GGUF rope constants.
  - OpenCL bodies: `rms_norm_gemv_q4_k/q5_0/q6_k/q8_0` at `SilkKernels.cs:9761/9597/9925/9433` (dequant via `read_q4_k/q5_0/q6_k/q8_0`, staged/unstaged normed paths). Rope reference `rms_norm_gemv_int8_rope` at `:11194` (pair-cols for Q/K slot 0/1, normal for V slot 2, applies cos/sin using posIds/cosTab/sinTab, halfDim=headDim/2).
- No new .NET Tensor/Vector API surface; this is OpenCL kernel + existing Silk launcher/runner plumbing. Microsoft-learn grounding not applicable beyond established .NET usage; pattern grounded in existing in-repo rope kernels.
- SmolLM (`SilkSmolLMGpuRunner.cs`) has identical `TryRmsNormGemvQkvRope` shape but no GGUF/q4kWeights mode — out of scope.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — add 4 kernel string constants + 4 OpenCL kernel bodies; add to `All` list. Risk: kernel compile/registration failure (caught by runtime HasKernel/compile); no effect on existing kernels.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — add 4 launcher methods. Risk: low, additive.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — `TryRmsNormGemvQkvRope` signature/dispatch and `ForwardCached` QKV block. Risk: decode-path behavior for GGUF mode; mitigated by preserving fallback and "no LoRA / same type / supported type" eligibility. Non-GGUF paths untouched. `ForwardCachedArgmax` already delegates for q4kWeights.
- Tests: new GPU-gated parity test under `tests/Nivara.Tests/Gpu/` (skips when no OpenCL device). No existing tests modified.
- No public API/package surface change; no `PublicAPI.*` / baseline suppressions expected.

## Proposed changes

1. **`SilkKernels.cs`**
   - Add constants: `RmsNormGemvQ4KRope = "rms_norm_gemv_q4_k_rope"`, `RmsNormGemvQ5_0Rope`, `RmsNormGemvQ6KRope`, `RmsNormGemvQ8_0Rope`.
   - Add to `All` list.
   - Add 4 OpenCL kernels. Each mirrors the corresponding non-rope GGUF kernel (same buffer layout/order for x/gamma/w0/bias0/out0/w1/bias1/out1/w2/bias2/out2, aCols, cols0/1/2, hasBias, eps) PLUS rope args at the end: `posIds, cosTab, sinTab, numHeadsQ, numHeadsK, headDim` (same tail as existing rope kernels). Fuse logic: for slot 0/1 (Q/K) compute pair-cols (`nHeads * halfDim`) and apply RoPE on write using `read_q*_k` dequant; slot 2 (V) uses normal col writes. Keep staged-norm (`STAGED_NORM_MAX`) and unstaged fallback paths, matching existing GGUF kernel structure.

2. **`SilkLauncher.cs`**
   - Add `RmsNormGemvQ4KRope/Q5_0Rope/Q6KRope/Q8_0Rope` methods. Signature mirrors non-rope GGUF launcher plus rope args: `(SilkRuntime runtime, nint x, nint gamma, ReadOnlySpan<GemvSlot> slots, bool hasBias, int aRows, int aCols, float eps, nint posIds, nint cosTab, nint sinTab, int numHeadsQ, int numHeadsK, int headDim)`. Set args in same slot order as non-rope kernel, then rope args. Compute global threads using pair-cols/groups for Q/K + normal groups for V (same math as existing rope launchers) so dispatch covers the pair-indexed Q/K work.

3. **`SilkQwenGpuRunner.cs`**
   - Extend `TryRmsNormGemvQkvRope` to accept GGUF type info needed for dispatch (minimal signature addition: pass `ReadOnlySpan<Nivara.AI.GgmlType> types` or equivalent). For `q4kWeights && !anyLora`: require `slots.Length == 3 && types.Length == 3 && types[0]==types[1]==types[2]` and type in {Q4_K,Q5_0,Q6_K,Q8_0}; dispatch to matching `SilkLauncher.RmsNormGemv{Type}Rope`; return false for mixed/unsupported/F32-in-GGUF (preserve existing fallback). Keep existing int8/int4/bf16/f32 branches unchanged.
   - In `ForwardCached`, attempt fused rope for q4kWeights too (remove the `if (!q4kWeights)` guard around the Try call; pass types). On `!fusedRope` keep existing fallback (GGUF -> `RmsNormGemvQuant` + `RotaryQk`; non-GGUF -> `RmsNormGemv` + `RotaryQk`).
   - Non-GGUF behavior unchanged; LoRA path unchanged.

4. **Tests**
   - Add GPU-gated parity test (one quant type, Q4_K preferred as representative) under `tests/Nivara.Tests/Gpu/` comparing fused `RmsNormGemvQ4KRope` output vs separate `RmsNormGemvQ4K` + `RotaryQk` on same inputs (small deterministic dims, seeded random, bias enabled). Skip when no OpenCL device. Assert within explicit tolerance appropriate for accumulation-order parity (follow existing Silk parity conventions).

## Eligibility / invariants

- Fused GGUF rope only when: no LoRA, 3 slots, 3 matching types, type is Q4_K/Q5_0/Q6_K/Q8_0. Otherwise return false -> existing native non-rope GGUF path + `RotaryQk` (correctness fallback).
- No dequant-to-F32/BF16 perf fallback introduced.
- No change to SmolLM, non-GGUF Qwen paths, or LoRA semantics.

## Verification

- Ask before running tests (AGENTS.md).
- Targeted: `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` and targeted test filter for new test (GPU-gated; may skip on machines without OpenCL).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- Review DocsCoveragePins (no docs/ fenced snippets or citation-count changes expected; confirm).
- G2 branch review before deleting this plan.

## Planned commits

1. `docs: plan #1825 GGUF fused QKV+RoPE GEMV kernels`
2. `feat(silk): add GGUF Q4_K/Q5_0/Q6_K/Q8_0 fused QKV+RoPE GEMV kernels` (kernels + launchers + runner dispatch + test)
3. (if needed) fix/test follow-up from review
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- (none yet) — create immediately if any deferred work/concern is discovered during execution.

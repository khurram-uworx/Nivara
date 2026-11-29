# TODO: Fuse RoPE into SmolLM/Qwen prefill Q/K GEMM epilogue (#1542)

## Problem

Issue [#1542](https://github.com/khurram-uworx/Nivara/issues/1542) (follow-up from #1461, milestone 1.5.5): prefill/full-forward SmolLM/Qwen QKV path fuses Q/K bias+RoPE into `rotary_qk_bias`, but Q/K GEMM outputs are still materialized before RoPE. The proposal is to evaluate fusing half-split RoPE (and optional bias) into Q/K GEMM epilogues for prefill/full-forward paths, avoiding the post-GEMM Q/K read-write pass.

## Current state

- **Decode (cached, seqLen=1)**: fused RMSNorm+Q/K/V GEMV+RoPE on Q/K in one dispatch when no LoRA fallback is active (`TryRmsNormGemvQkvRope`, `SilkSmolLMGpuRunner.cs:924`, `SilkQwenGpuRunner.cs` equivalent). Falls back to separate `RotaryQk` when LoRA/fallback applies.
- **Prefill/full-forward** (`Forward`, `ForwardArgmax`, `ForwardPrefillArgmax`, `ForwardPrefill` in both runners): 3 GEMMs via `GemmWithLora` produce Q/K/V; V gets `AddBias`; `RotaryQkBias` applies Q/K bias+RoPE in one dispatch. Q/K are materialized to global buffers between GEMM and RoPE.
- **GemmWithLora** (`SilkSmolLMGpuRunner.cs:868-879`): base GEMM writes output, optional LoRA does `Gemm(A)+Gemm(B)+Scale+Add` delta into output. LoRA delta is applied *after* base GEMM write.
- **Row4 GEMM epilogues**: `GemmEpilogue` (`SilkLauncher.cs:155`) dispatches `gemm_row4_*` kernels; family includes Bias/BiasBf16/BiasF16, GeLU/ReLU/SiLU, Qkv, Act variants (`SilkKernels.cs`). Each work-item computes 4 contiguous output cols (`BLOCK=4`), group tile `16x64` (`TILE=16, TILECOLS=64, ROWSTRIDE=80`). Accumulation is identical across variants via `GEMM_ROW4_ACCUMULATE*` + `GEMM_ACCUMULATE_CORE`.
- **RoPE**: half-split, `out[i]=x0*c-x1*s, out[i+half]=x0*s+x1*c`, pairwise across `headDim/2`. `rotary_qk_bias` kernel (`SilkKernels.cs:634`) handles Q and K in one dispatch, one work-item per (row, head, pair).

## Design evaluation / decisions (G1)

### D1: Row4 pairwise epilogue feasibility

RoPE is pairwise (`i`, `i+half`); Row4 produces 4 contiguous cols/thread. For SmolLM/Qwen `headDim==64 == TILECOLS`, each 16x64 group maps exactly to one head's 64 cols: y 0-7 own low half, y 8-15 own high half, same `x`/row. A low-half thread's pair partner is `y+8` in the same work-group.

**Proposed kernel shape:** after GEMM accumulation, each thread computes biased values `v0..v3 = a0+b0..a3+b3` and stores into a shared output staging tile (`sout`, 16x64 floats = 4KB). `barrier(CLK_LOCAL_MEM_FENCE)`. Low-half threads (`y < 8`) read their 4 values and partner 4 values from `sout`, apply RoPE using `posIds[row]*half + colInHead`, write 8 global outputs (4 low + 4 high). High-half threads skip global write. This preserves GEMM accumulation exactly and keeps coalesced B-tile loads.

**Red flag / constraint:** this assumes `headDim == TILECOLS == 64` and group column alignment to head boundaries (`colBase % headDim == 0`, guaranteed when `bCols` is a multiple of headDim and TILECOLS==headDim). SmolLM/Qwen satisfy this. If a future model breaks it, kernel must fall back. **Decision needed:** accept this constraint and guard with runtime assert/fallback to current `Gemm+RotaryQkBias` path when not aligned?

### D2: LoRA composition

`GemmWithLora` applies LoRA delta *after* base GEMM output. Fusing RoPE into base GEMM epilogue would rotate before LoRA delta - incorrect. Same class of constraint as decode fused path (`TryRmsNormGemvQkvRope` returns false when any LoRA active).

**Proposed:** do not fuse RoPE into GEMM when Q or K LoRA is active for that projection; fall back to existing `GemmWithLora + AddBias(V) + RotaryQkBias` path. Bias-only fusion is not enough benefit by itself. **Decision needed:** confirm LoRA-active fallback is acceptable (matches #1461 behavior).

### D3: Kernel surface

Issue notes "Larger kernel surface (GemmBias/GemmBf16/F16/act variants, LoRA composition)". 

**Proposed minimum scope:** add RoPE+bias epilogue for the variants actually used by SmolLM/Qwen prefill Q/K GEMM paths: `gemm_row4_bias_rope` (f32 weights) and `gemm_row4_bias_rope_bf16` (bf16 weights). F16 and act variants are not used by SmolLM/Qwen Q/K projections; add only if needed or defer with tracked issue. **Decision needed:** is f32+bf16 sufficient for #1542, with F16/act RoPE epilogues deferred?

### D4: Q/K separate GEMMs vs fused QK GEMM

Current: two GEMMs (Q, K) + one RotaryQkBias dispatch. Fused: two GEMMs with RoPE epilogue, no RotaryQkBias dispatch. Net saves 1 dispatch + Q/K post-GEMM read-write. K and Q have different `bCols` (kvDim vs qDim) and different bias/head counts, so a single fused QK GEMM kernel would be complex. Keeping separate GEMMs with RoPE epilogue is the pragmatic path.

## Proposed changes

1. **SilkKernels.cs** — add `GemmBiasRope` / `GemmBiasRopeBf16` kernel constants and OpenCL kernels. Kernel args: `a, b, c, bias, posIds, cosTab, sinTab, aRows, aCols, bCols, numHeads, headDim, hasBias`. Epilogue: bias -> shared staging -> barrier -> low-half RoPE -> global write low+high. Guard assumes headDim==TILECOLS==64; runtime caller guards alignment.
2. **SilkLauncher.cs** — add `GemmBiasRope` / `GemmBiasRopeBf16` launcher methods; arg validation (headDim==64, bCols%headDim==0, etc.).
3. **SilkSmolLMGpuRunner.cs** — in prefill/full-forward paths, when no Q/K LoRA active and alignment holds, replace `GemmWithLora(Q)+GemmWithLora(K)+AddBias(V)+RotaryQkBias` with `GemmBiasRope(Q)+GemmBiasRope(K)+AddBias(V)` (or V bias folded if convenient; keep V separate for clarity). Keep fallback path for LoRA/unaligned.
4. **SilkQwenGpuRunner.cs** — same pattern (Qwen always has QKV bias=true).
5. **Tests** — add Silk kernel parity tests comparing fused GemmBiasRope output against reference `GemmBias + RotaryQkBias` (or CPU reference) for f32 and bf16, including GQA head layout, multiple positions, hasBias true/false. Add/extend SmolLM/Qwen runner prefill parity test if existing harness covers it.
6. **Docs** — update `docs/SILK.md` #1461/#1542 note; update `CHANGELOG.md` unreleased. Revise `DocsCoveragePins` if citation/doc counts change.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: Silk kernel parity tests for new kernels; existing SmolLM/Qwen Silk tests (ask before running).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if docs/citations change (ask before running).
- Ask before any long-running/full suite run.

## Blast radius

- **New kernel/launcher API surface**: `SilkKernels.GemmBiasRope*` constants, `SilkLauncher.GemmBiasRope*` methods - additive.
- **Runners**: `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs` prefill/full-forward paths. Decode path untouched. LoRA-active path keeps old behavior.
- **Risk**: correctness parity for RoPE layout, GQA, headDim/alignment guard, bf16 weight path, LoRA fallback. Prefill is less dispatch-bound so perf gain may be modest; correctness is the main bar.
- **No public API changes** expected outside Nivara.Extensions Silk internals.

## Planned commits

1. `docs: plan Silk RoPE fusion into prefill Q/K GEMM epilogue (#1542)`
2. `feat(silk): add GemmBiasRope Row4 epilogue kernels`
3. `perf(silk): fuse SmolLM/Qwen prefill Q/K GEMM bias+RoPE (#1542)`
4. `test(silk): add GemmBiasRope parity coverage (#1542)` (may be combined with 2/3 depending on TDD flow)
5. `docs: record #1542 RoPE GEMM epilogue fusion`

## GitHub issues log

- [x] #1542 — Silk: fuse RoPE into SmolLM/Qwen prefill Q/K GEMM epilogue (this plan)
- [ ] #1548 — Silk: GemmBiasRope F16/act variants and LoRA-composed follow-up (deferred scope from D3)

# TODO: Fuse RoPE into QKV path for SmolLM/Qwen (issue #1461)

## Problem

Issue [#1461](https://github.com/khurram-uworx/Nivara/issues/1461) (OPEN, milestone 1.5.5), deferred from #1453: apply RoPE inside the QKV path on Silk for SmolLM/Qwen, reducing separate kernel dispatches / intermediate writes. RoPE is a small but frequent per-layer/per-token op; fusing into QKV path reduces dispatch overhead.

Current state (after `a7947491` fused Q+K into `RotaryQk`):
- **Decode** (`ForwardCached`/`ForwardCachedArgmax` in `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs`): `RmsNormGemv` produces Q,K,V in one dispatch, then `SilkLauncher.RotaryQk` applies half-split RoPE to Q/K in a second dispatch and writes Q/K in place. Per layer per token: 1 extra dispatch + read/write of Q and K.
- **Prefill/full forward** (`Forward`, `ForwardArgmax`, `ForwardPrefillArgmax`, `ForwardPrefill`): 3 GEMMs (Q,K,V) + up to 3 AddBias + `RotaryQk`. RoPE is a separate dispatch after Q/K are materialized.

Parity requirement: validate parity with existing RoPE behavior, including GQA/head layout (`numHeads` vs `numKvHeads`).

## Grounding (G1) — do before implementation

- [x] Confirmed RoPE/GQA semantics from existing implementation: `SilkKernels.cs:525-621` half-split RoPE, pair `(i, i+halfDim)`, `posIds[row]*halfDim + i`, GQA via `numHeadsQ` vs `numHeadsK`; `RotaryQk` already fuses Q+K dispatch (`a7947491`).
- [x] Code-memory/code scan confirmed RmsNormGemv variants in `SilkLauncher.cs`: f32, subgroup f32, bf16, subgroup bf16, int8, subgroup int8 (6 variants). SmolLM/Qwen decode wrappers dispatch to subgroup bf16/f32/int8 paths; LoRA-present fallback splits into norm+gemm+bias+separate RoPE.
- [x] Human scope decision: **Decode + prefill** (user selected). Decode is primary dispatch-bound win; prefill GEMM-epilogue fusion is larger surface - implement pragmatically, keep parity.

## Decisions / red flags (G1)

- Decode fusion: add RoPE-aware RmsNormGemv kernels/launchers for all 6 variants; pair-based Q/K output (4 lower + 4 upper dot products per lane, shared normed[k]) to avoid separate RotaryQk dispatch and Q/K read-write pass.
- LoRA fallback: when decode RmsNormGemv wrapper falls back to separate norm+gemm+lora+bias, keep RotaryQk (or apply RoPE explicitly) - no behavior change.
- Prefill: user requested prefill too. Q/K GEMM epilogue RoPE fusion is complex due to tiled GEMM pair layout; evaluate during implementation. If full GEMM epilogue fusion is too invasive, add a fused bias+RoPE QK dispatch as minimal prefill fusion and record follow-up issue for GEMM-epilogue fusion. **Flag:** I will confirm prefill approach after decode lands.
- BLOCK=4, GEMVCOLS=128, GEMVLANES=32, STAGED_NORM_MAX=4096; headDim 64/128 => halfDim divisible by BLOCK. Guard/assume even headDim.

## Proposed changes

### A. Decode: fuse RoPE into `RmsNormGemv` QKV path

Add RoPE-aware RmsNormGemv variants for the decode QKV case (3 slots: Q, K, V; `aRows==1`). For Q and K slots, compute lower+upper half-pair dot products in the same k-loop and write rotated outputs directly; V remains contiguous.

Why pair-based works: `BLOCK=4`, `GEMVCOLS=128`, `GEMVLANES=32`, `STAGED_NORM_MAX=4096` in `SilkKernels.cs`. headDim is even (halfDim=headDim/2). BLOCK divides halfDim for supported models (SmolLM headDim 64, Qwen headDim 64/128 etc. — verify). Each lane currently computes 4 contiguous columns. For Q/K, a lane in lower half computes 4 lower dots and 4 upper dots (`col+halfDim`), sharing `normed[k]`, then applies `x0*c-x1*s, x0*s+x1*c` and writes 8 values. Lanes in upper half are not dispatched for Q/K RoPE slots; instead dispatch covers `rows*numHeads*halfDim`-equivalent column coverage. Alternatively, dispatch same groups as today but interpret Q/K slot groups as pair-groups: group computes pair columns `i` and `i+halfDim`.

Design sketch (kernel signature extension):

```c
__kernel void rms_norm_gemv_rope(
    ... existing rms_norm_gemv args ...,
    __global const int* posIds,
    __global const float* cosTab,
    __global const float* sinTab,
    const uint numHeadsQ,
    const uint numHeadsK,
    const uint headDim) // halfDim = headDim/2
```

The kernel recognizes slot 0 as Q (uses numHeadsQ) and slot 1 as K (uses numHeadsK), slot 2 as V (no RoPE). It applies RoPE only when the slot is Q/K and RoPE params are active (headDim > 0). For pair-based Q/K, each lane computes 4 pairs: for each pair index `i`, compute `dotLower = dot(normed, w[col+i])`, `dotUpper = dot(normed, w[col+i+halfDim])`, rotate with cos/sin at `posIds[row]*halfDim + (i%halfDim)`, write both.

Implementation detail to settle during G1/implementation: the existing dispatch is per `GEMVCOLS` contiguous columns per group. For Q/K with RoPE, easiest is to keep group count by slot cols but make each lane in Q/K slot compute pair `(col, col+halfDim)` within the same head, and only process lanes whose `col%headDim < halfDim`. That means half the lanes in Q/K groups are idle - acceptable? Or remap dispatch to halfDim groups. Need to pick the simplest correct option.

Files/variants to cover (SmolLM/Qwen actual decode paths):
- `SilkKernels.cs`: add `RmsNormGemvRope`, `RmsNormGemvSubgroupRope`, `RmsNormGemvBf16Rope`? / `RmsNormGemvSubgroupBf16Rope`, `RmsNormGemvInt8Rope`, `RmsNormGemvSubgroupInt8Rope` as needed. Register in `KernelNames`.
- `SilkLauncher.cs`: add `RmsNormGemvRope`/subgroup/int8/bf16 launchers.
- `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs`: in decode QKV call, pass RoPE params and skip separate `RotaryQk` when fused path is used. Keep fallback for LoRA-present path (currently falls back to separate norm+gemm+lora+bias; RoPE still needs applying - can keep RotaryQk there or apply after).

### B. Prefill: fuse RoPE into Q/K projection epilogue (optional / follow-up if large)

Prefill uses 3 GEMMs + AddBias + RotaryQk. Fusing RoPE into Q/K GEMM epilogues saves 1 dispatch/layer and Q/K read-write. Larger kernel surface (GemmBias/Gemm* variants, BF16/F16/act). Defer unless trivial after A; create issue if not in scope.

### C. Tests / validation

- Existing RoPE behavior parity: add/extend tests that compare fused QKV+RoPE output against separate RmsNormGemv + RotaryQk for SmolLM/Qwen shapes (including GQA where numKvHeads < numHeads).
- Verify head layout, half-split pairing, position indexing.
- Run targeted Silk/SmolLM/Qwen tests; ask before full suite / long-running tests.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` - kernel source + KernelNames registry.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` - launcher methods.
- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` - decode QKV path, RmsNormGemv wrapper, ForwardCached/ForwardCachedArgmax.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` - same.
- Possibly `SilkSmolLMGpuRunner.Bf16.cs`, `SilkQwenGpuRunner.Bf16.cs` if they have separate decode paths.
- Tests: Silk/SmolLM/Qwen parity tests under `tests/Nivara.Tests/`.
- Docs: `docs/SILK.md`, `CHANGELOG.md` if behavior/perf claim documented; `DocsCoveragePins` if doc citations/counts change.

## Planned commits

1. [x] `docs: plan #1461 RoPE fusion in TODO.md`
2. [x] `perf(silk): fuse RoPE into decode QKV GEMV path (#1461)` (kernels + launchers + registry + SmolLM/Qwen decode wiring)
3. [x] `perf(silk): fuse bias+RoPE in SmolLM/Qwen prefill QKV path (#1461)` (rotary_qk_bias kernel/launcher, prefill/full-forward wiring)
4. [x] `test: add fused RmsNormGemv+RoPE parity coverage (#1461)`
5. [x] `docs: record #1461 RoPE QKV fusion in SILK and changelog`
6. [ ] `docs: remove TODO.md — plan executed`

## GitHub issues log

- [x] #1461 — Silk: fuse RoPE into QKV path for SmolLM/Qwen (this plan)
- [ ] #1542 — Silk: fuse RoPE into SmolLM/Qwen prefill Q/K GEMM epilogue (follow-up; prefill currently uses bias+RoPE fusion, not GEMM epilogue)

## Verification

- [x] `dotnet build Nivara.slnx -c Release` - passed
- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` - passed
- [x] Docs gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - 66/66 passed
- [ ] Targeted Silk/SmolLM/Qwen GPU parity tests - added `SilkRmsNormGemvRopeTests` ([Category("Gpu")]); requires GPU/OpenCL runtime to execute
- [x] Review branch as a whole and against TODO.md before deleting TODO.md (G2)

## Notes / decisions

- RotaryQk already fuses Q+K RoPE (dispatch reduction from 2->1, commit `a7947491`). #1461 asks to fuse into QKV path itself.
- LoRA-present decode QKV currently falls back to separate norm+gemm+lora+bias; must preserve correctness (keep RotaryQk or apply RoPE after fallback).
- Prefill fusion (GEMM epilogue) is higher surface area; treat as stretch/follow-up unless small.

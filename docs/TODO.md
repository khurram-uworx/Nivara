# TODO — #1501 INT4 decode perf opportunities (Silk/OpenCL)

## Problem

Issue #1501 (open, perf): INT4 block-32 decode weights landed on PR #1793 (`SilkWeightQuantization.Int4Block32`, `Int4Block32Quantizer`, INT4 GEMV/RMSNorm+GEMV+RoPE/LM-head kernels, SmolLM+Qwen float no-LoRA wiring). Corrected end-to-end probe (Intel iGPU, synthetic weights, 1 round smoke) shows INT4 is correct but slower than F32 and much slower than INT8:

- SmolLM (30L/576H/9H-3KV/1536I/49152V, 32 tok): F32 19.72 tok/s, INT8 38.41, INT4 14.05.
- Qwen 0.5B-shape (24L/896H/14H-2KV/4864I/151936V, 16 tok): F32 7.77, INT8 11.01, INT4 6.34.

Issue comment suspects scalar nibble unpack/sign-extend/per-element scale math in the inner GEMV loop dominates the 2x byte-bandwidth saving. Code review confirms a larger structural gap: INT4 decode MLP is unfused (6 kernel launches + extra global-memory round trips) while INT8 uses fused kernels (2 launches).

## Grounding (G1)

- Code-memory navigation (`sql_query` on `SymbolRecord`) mapped INT4 vs INT8 surface.
- INT4 kernels/helpers (`src/Nivara.Extensions/Silk/SilkKernels.cs`): `read_int4_scaled`/`read_int4x4_scaled` (~9095-9144), `rms_norm_gemv_int4` (9145), `rms_norm_gemv_int4_rope` (9294), `gemm_gemv_int4` (9559), `gemm_int4`, `rms_norm_lm_head_int4` (9613). No SwiGLU, no GemvAdd, no real subgroup kernels.
- INT4 launchers (`src/Nivara.Extensions/Silk/SilkLauncher.cs`): `RmsNormGemvSubgroupInt4/Rope` (3213-3223) are explicit stubs falling back to non-subgroup; no GemvAdd/SwiGlu INT4 launchers.
- INT4 runner wiring (`SilkQwenGpuRunner.cs`/`SilkSmolLMGpuRunner.cs`): MLP decode is a manual unfused path (RMSNorm -> Gemv gate -> Gemv up -> SwiGlu -> Gemv down -> Add; LoRA throws `NotSupportedException`). Oproj is unfused (DecodeGqaAttention + Gemv + Add). `SilkLoraDecodeOps.MlpBlock` has no INT4 branch (f32/bf16/int8 only) and selects fused `RmsNormGemvSwiGluSubgroupInt8` + `GemmGemvAddSubgroupInt8` for INT8 no-LoRA.
- INT8 reference tricks to mirror: fused `rms_norm_gemv_swiglu_int8` (+subgroup) (`SilkKernels.cs` ~10229+), fused `gemm_gemv_add_int8` (+subgroup) (~9892+), real subgroup `rms_norm_gemv_subgroup_int8/rope` (`sub_group_reduce_add` RMS, lane-strided k, staged normed buffer), `RmsNormGemvSubgroupInt8/Rope` launchers, `SilkLoraDecodeOps` fused dispatch.
- Format: symmetric INT4 block-32, one F32 scale per 32 rows per output column, scales `[outDim,numBlocks]` (stride `numBlocks` across adjacent cols), weights transposed `[inDim,outDim]` nibble-packed (low nibble = even linear index). Same block/scale shape as INT8. (Microsoft-learn confirms INT4 weight-only RTN is a standard mode; DirectML exposes INT4 tensor type — context only, not our stack.)
- microsoft-learn MCP consulted (`microsoft_docs_search`): no actionable OpenCL/Intel-iGPU INT4 GEMV kernel trick; confirms weight-only INT4 RTN is standard. Perf direction comes from code comparison + #1501 probe.

## Decisions / assumptions (escalate if wrong)

- **Scope (this branch):** close the structural fusion/subgroup gaps that INT8 already has and that are mechanically mirrored for INT4; do NOT change the INT4 format/layout, do NOT add INT4 LoRA fusion (keep explicit `NotSupportedException`), do NOT add CPU `Int4Block32Kernels/Weight` (AutoDiff CPU side, out of #1501 Silk decode scope).
- **Micro-opt in-scope:** hoist per-block scale loads inside INT4 kernels (loop blocks, load 4 scales once per 32-row block) because it falls out naturally when writing/mirroring kernels and reduces redundant scattered scale loads. No format change.
- **Benchmarks:** tok/s benchmarks are human-run per AGENTS; this branch will be verified by build + targeted tests + code review. Perf numbers to be re-measured by human with the smollm-quant / qwen-quant probe commands from `docs/QWEN.md` / issue comment.

## Proposed changes

1. **`SilkKernels.cs`** — add INT4 kernels mirroring INT8 structure:
   - `gemm_gemv_add_int4` (non-subgroup) + `gemm_gemv_add_subgroup_int4` (`#ifdef SILK_SUBGROUPS`): gemv + residual add, 4-col output per lane/group, nibble unpack via `read_int4x4_scaled`/scalar tail.
   - `rms_norm_gemv_swiglu_int4` (non-subgroup) + `rms_norm_gemv_swiglu_subgroup_int4`: fused RMSNorm + gate GEMV + up GEMV + SiLU(gate)*up, staged-norm path (`STAGED_NORM_MAX`), 4-col accumulators for gate and up.
   - Real `rms_norm_gemv_subgroup_int4` + `rms_norm_gemv_subgroup_int4_rope`: port INT8 subgroup structure (`sub_group_reduce_add` RMS, lane-strided k, staged normed buffer) using INT4 nibble reads.
   - Register new names in kernel string table / name constants (`GemmGemvAddInt4`, `RmsNormGemvSwiGluInt4`, subgroup names) so `SilkRuntime.HasKernel` works.
   - Hoist block scales in new kernels (load `s0..s3` once per 32-row block). Keep semantics identical to existing INT4 kernels.

2. **`SilkLauncher.cs`** — add launchers for new INT4 kernels (`GemmGemvAddInt4`, `GemmGemvAddSubgroupInt4` with fallback, `RmsNormGemvSwiGluInt4`, `RmsNormGemvSwiGluSubgroupInt4` with fallback). Replace subgroup stubs with real dispatch (check `SupportsSubgroups && HasKernel(...)` then fall back).

3. **`SilkLoraDecodeOps.cs`** — make MLP/Oproj decode ops INT4-aware:
   - `MlpBlock`: when `int4Weights` (new arg, default false) and no-LoRA, use fused INT4 SwiGLU+Add (subgroup when available) mirroring INT8 branch; keep LoRA paths unsupported for INT4 (explicit throw or fall through to existing unsupported behavior).
   - `DecodeOproj` / `GemmWithLora`: accept/plumb `int4Weights` as needed so INT4 no-LoRA uses `GemmGemvAddInt4`/subgroup path.

4. **`SilkQwenGpuRunner.cs` / `SilkSmolLMGpuRunner.cs`** — replace unfused INT4 MLP/Oproj special-cases with fused calls (pass `int4Weights` through `SilkLoraDecodeOps`), keeping explicit `NotSupportedException` for INT4+LoRA. Make subgroup selection consistent (Qwen currently skips subgroup attempt for norm+gemv INT4; SmolLM attempts but launcher stubbed).

5. **Tests** — extend/add targeted tests:
   - CPU: existing `Int4Block32QuantizerTests` must remain green.
   - GPU (category Gpu, only if runnable/compilable): add INT4 decode parity coverage mirroring existing INT8/quantized parity tests where practical (SmolLM/Qwen synthetic prefill parity already has INT8 env-opt-in style tests; add INT4 opt-in analog if pattern exists). Do not add timing assertions.

6. **Docs / pins** — no public doc contract change expected; recheck `DocsCoveragePins` only if any `docs/*.md` / citation changed (plan is to avoid doc changes except maybe none). Remove `docs/TODO.md` only after G2.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (OpenCL kernel strings + name constants/registry) — additive kernel defs; existing INT4/INT8 kernels unchanged except no edits planned.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — additive launchers; existing subgroup INT4 stubs replaced with real dispatch (behavior change: will use subgroup kernel when available instead of always falling back; fallback preserved).
- `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` — signature/branching change (new defaulted arg) affecting decode MLP/Oproj selection; INT8/f32/bf16 paths must remain behavior-identical.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs` — INT4 decode path selection only.
- Tests: `tests/Nivara.Tests/AutoDiff/Int4Block32QuantizerTests.cs` (must stay green), possibly GPU parity tests under `tests/Nivara.Tests/Gpu/` or `tests/Nivara.Tests/SmolLM/`/`Qwen/`.

Risk: OpenCL kernel correctness (nibble unpack, scale indexing, subgroup reduction) — mitigated by mirroring INT8 structure and running existing+new parity tests; perf claim requires human-run benchmark.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): `Int4Block32QuantizerTests`; any INT4-related Silk/GPU parity tests touched; then broader Silk/SmolLM/Qwen non-GPU filtered tests as appropriate.
- Build: `dotnet build Nivara.slnx -c Release`.
- Human-run benchmark (not run by agent unless explicitly approved): smollm-quant / qwen-quant INT4 vs INT8 vs F32 A/B (>=3 rounds) per #1501 comment.

## Planned commits

1. `docs: plan INT4 decode perf opportunities (#1501)`
2. `perf(silk): add fused/subgroup INT4 decode kernels` (kernels + launcher + registry)
3. `perf(silk): wire INT4 fused decode path in runners` (SilkLoraDecodeOps + runner dispatch)
4. `test(silk): cover INT4 fused decode parity` (if tests added/adjusted)
5. `docs: remove TODO.md — plan executed` (only after G2 clear)

## GitHub issues log

- [ ] #1501 — Silk: INT4 block-quantized decode weights (feasibility + implementation) (driving issue; this branch addresses perf opportunities listed in issue comment)

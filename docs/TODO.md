# Issue #2045 — Silk INT4 subgroup fused-kernel parity with INT8

Silk INT4 is missing real subgroup fused-kernel parity with INT8 for RMSNorm+GEMV, RMSNorm+GEMV+RoPE, and RMSNorm+GEMV+SwiGLU. The launcher entry points exist and unconditionally fall back to the non-subgroup kernels. INT8 has real kernel constants, OpenCL kernels, and launchers. `GemmGemvAddSubgroupInt4` is already real and is out of scope.

Branch: `khurram/2045`. Scope confirmed: kernels, launchers, capability-gated tests, and Qwen/SmolLM QKV/RoPE dispatch. SmolLM `useSubgroupSwiGlu: false` stays as documented in `docs/SILK.md`.

## GitHub issues log

- [x] #2045 — Silk INT4 subgroup fused kernel parity with INT8 (this plan).
- Deferred follow-ups are recorded here at discovery time. The human asked that new follow-up issues be opened only after they OK the suggestion, so a candidate is listed here first and filed only with that OK.

## Problem

Three INT4 subgroup launchers are stubs:

- `SilkLauncher.RmsNormGemvSubgroupInt4` (`src/Nivara.Extensions/Silk/SilkLauncher.cs`) always calls `RmsNormGemvInt4`.
- `SilkLauncher.RmsNormGemvSubgroupInt4Rope` always calls `RmsNormGemvInt4Rope`.
- `SilkLauncher.RmsNormGemvSwiGluSubgroupInt4` always calls `RmsNormGemvSwiGluInt4`.

Comments say "No subgroup INT4 kernel yet". The matching INT8 kernels exist under `#ifdef SILK_SUBGROUPS`:

- `rms_norm_gemv_subgroup_int8`
- `rms_norm_gemv_subgroup_int8_rope`
- `rms_norm_gemv_swiglu_subgroup_int8`

Decode does not call the QKV stubs. `SilkQwenGpuRunner` and `SilkSmolLMGpuRunner` call `RmsNormGemvInt4` / `RmsNormGemvInt4Rope` directly. Qwen MLP already calls `RmsNormGemvSwiGluSubgroupInt4` (`useSubgroupSwiGlu: true`), so that path picks up a real kernel once the launcher is wired. SmolLM passes `useSubgroupSwiGlu: false` on purpose; do not flip it.

Acceptance criteria from #2045:

- No INT4 subgroup launcher falls back to non-subgroup because the INT4 subgroup kernel is missing. Capability fallback (`!SupportsSubgroups || !HasKernel`) stays, matching INT8.
- INT4 subgroup kernels and constants exist with parity to the INT8 subgroup surface.
- Capability-gated parity tests cover the INT4 subgroup paths.

## Proposed changes

### 1. Kernel constants

In `src/Nivara.Extensions/Silk/SilkKernels.cs`, next to the INT8 subgroup constants, add:

- `RmsNormGemvSubgroupInt4 = "rms_norm_gemv_subgroup_int4"`
- `RmsNormGemvSubgroupInt4Rope = "rms_norm_gemv_subgroup_int4_rope"`
- `RmsNormGemvSwiGluSubgroupInt4 = "rms_norm_gemv_swiglu_subgroup_int4"`

Append the three names to `SubgroupKernelNames`. `SilkKernelsCatalogTests.SubgroupKernelNames_EachName_IsDefinedInSource` then requires `__kernel void {name}(` in `SilkKernels.Source`. Do not add them to `KernelNames`; subgroup kernels are compiled only under `SILK_SUBGROUPS`.

### 2. OpenCL kernels

Clone the three INT8 subgroup kernels inside the existing `#ifdef SILK_SUBGROUPS` block, after the INT8 copies. Same control flow:

- Subgroup sum-of-squares, then K-split dots (`k = sgLocal; k += sgSize`) reduced with `sub_group_reduce_add`.
- Staged norm when `aCols <= STAGED_NORM_MAX` (4096). The barrier happens before any early return, matching the comment on `rms_norm_gemv`.
- One subgroup per 4 output columns. Launch geometry is `GemvKSplitGlobalCols`, local size `GemvGroupSize` (32).
- Same argument layout as the INT8 kernels so the launchers are a straight copy.

Dequant is the only real difference. Weights are `__global const uchar*`, not `char*`. Use the existing helpers:

- `read_int4x4_scaled` on the aligned 4-wide path
- `read_int4_scaled` on the tail

Do not `vload4` packed nibbles. RoPE Q/K pair columns are not a contiguous nibble quad, so that path stays on scalar `read_int4_scaled`, matching `rms_norm_gemv_int4_rope`. The V slot and the non-RoPE tail may use the x4 helper, matching `gemm_gemv_add_subgroup_int4`.

Subgroup reduction is strided, so results differ from the base kernel by a few ULP. Parity is tolerance-based, same as the existing subgroup kernels.

### 3. Launchers

Replace the three stubs with INT8-shaped launchers:

- Validate the same ranges the INT8 methods validate (`aRows == 1`, positive cols, 1–3 slots, even `headDim` on the RoPE path).
- If `!runtime.SupportsSubgroups || !runtime.HasKernel(...)`, call the non-subgroup INT4 kernel and return.
- Otherwise set the same buffers/scalars as the INT8 launcher and `Run` with `GemvKSplitGlobalCols`.

### 4. Decode dispatch

- `SilkQwenGpuRunner.RmsNormGemv` and `SilkSmolLMGpuRunner.RmsNormGemv`: the `int4Weights` branch calls `RmsNormGemvSubgroupInt4` instead of `RmsNormGemvInt4`. The launcher owns the capability fallback.
- `TryRmsNormGemvQkvRope` in both runners: prefer `RmsNormGemvSubgroupInt4Rope` when `SupportsSubgroups && HasKernel`, else the existing `RmsNormGemvInt4Rope`.

Do not change `useSubgroupSwiGlu`. Do not touch `GemmGemvAddSubgroupInt4`.

### 5. Tests

All new GPU tests stay `[Category("Gpu")]`.

- Catalog coverage is automatic once the names are in `SubgroupKernelNames`.
- Extend `tests/Nivara.Tests/Gpu/SilkInt4KernelParityTests.cs` with three capability-gated tests that call the subgroup launchers and match `Int4Block32Kernels` within the existing `ScaledResidual` (1e-3). Do not assert bit-identical against the non-subgroup kernel on a real subgroup device.
  - GEMV: a staged shape (`aCols` 64 and 576) and one unaligned column tail (not a multiple of 4), with and without bias.
  - RoPE: reuse the SmolLM head shape (hidden 576, 9/3 heads, headDim 64) through the subgroup launcher.
  - SwiGLU: one aligned width and one tail width, compared to host RMSNorm plus INT4 matmul plus SiLU.
- One force-disabled case (`new SilkRuntime(enableSubgroups: false)`): `HasKernel` is false for the three new names, and each subgroup launcher matches the non-subgroup launcher bit-for-bit. That path is the same kernel.

### Out of scope

- `GemmGemvAddSubgroupInt4` (already real; runners already call it).
- SmolLM `useSubgroupSwiGlu: false`.
- The LoRA-active RoPE path in both runners still computes `numBlocks` from `SilkInt8Quantizer.BlockSize` even when `int4Weights` is set (`SilkQwenGpuRunner` around the LoRA-active block, same pattern in SmolLM). This change does not enter that path. Candidate follow-up; do not file until the human OKs it.
- No new `docs/*.md` and no new `File.cs` citation, so doc pins do not move. `docs/TODO.md` is scan-excluded. Correct `docs/SILK.md` only if a sentence claims these three kernels do not exist. The §13i sentence that INT4 surface parity with INT8 is complete becomes true again once this lands; do not edit it unless the review finds it still wrong.

## Blast radius

- `SilkKernels` constants and `Source`: new names are subgroup-only. `SilkRuntime` creates `SubgroupKernelNames` only when subgroups are enabled. A missing `__kernel void` fails `SilkKernelsCatalogTests` on every machine; a bad OpenCL body fails program build only on a subgroup device.
- Launchers: callers of the three stubs today are the stubs themselves, `SilkLoraDecodeOps.MlpBlock` (Qwen passes `useSubgroupSwiGlu: true`), and `SilkLoraDecodeFusionParityTests`. After wiring, those calls execute the real kernel when the device supports subgroups, and the old kernel otherwise.
- Runners: `RmsNormGemv` / `TryRmsNormGemvQkvRope` INT4 branches in `SilkQwenGpuRunner` and `SilkSmolLMGpuRunner`. No public API change. No `PublicAPI.*.txt` or package-validation update.
- Tests: `SilkKernelsCatalogTests` (device-free), `SilkInt4KernelParityTests` and a force-fallback assertion (Gpu category, not in the default CI filter).

Downstream of the launchers: Qwen/SmolLM cached decode (after the dispatch edit) and Qwen MLP via `SilkLoraDecodeOps`. F32/BF16/INT8/GGUF paths are untouched.

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` before the kernel/launcher commits.
- Device-free: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkKernelsCatalogTests"`.
- With a GPU, after the human's already-granted test authorization on this task: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkInt4KernelParityTests|FullyQualifiedName~SilkSubgroupForceFallbackTests"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR.

No new probe. The question is OpenCL subgroup parity against the existing INT4 CPU kernel, which `SilkInt4KernelParityTests` already hosts. `tests/Nivara.SimdProbe` answers host-kernel-vs-BCL questions, not OpenCL program build.

## Planned commits

1. `docs: plan #2045 INT4 subgroup fused kernels in TODO.md` (this file).
2. `Add INT4 subgroup RMSNorm GEMV kernels` — constants, `SubgroupKernelNames`, OpenCL bodies.
3. `Wire INT4 subgroup launchers to the real kernels` — remove unconditional stubs; keep capability fallback.
4. `Dispatch INT4 decode QKV through the subgroup launchers` — Qwen and SmolLM `RmsNormGemv` and `TryRmsNormGemvQkvRope` only.
5. `Cover INT4 subgroup fused kernels with capability-gated parity tests`.
6. Fix commits only if review or tests find a gap.
7. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Reminder

As each task executes, if deferred work or a concern appears outside this plan, record it in the GitHub issues log immediately. File a GitHub issue only after the human OKs that follow-up (explicit instruction on this task). Do not hold candidates only in memory.

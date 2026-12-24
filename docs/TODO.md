# TODO: Close remaining PR #2040 gaps

## GitHub issues log

- (none)

## Problem

Two gaps remain after GPU validation:
1. Silk GPU tests swallow all `SilkRuntime` init exceptions as "No OpenCL GPU available" skip, hiding real build/kernel-registration failures.
2. Dead INT4 subgroup constants exist (`RmsNormGemvSubgroupInt4`, `RmsNormGemvSubgroupInt4Rope`, `RmsNormGemvSwiGluSubgroupInt4`) but no corresponding OpenCL kernels; INT8 has these subgroup kernels.

## Plan

1. Fix GPU tests to skip only on true no-device cases (SilkRuntime "none was found" / non-GPU device type / DllNotFoundException for OpenCL), not on build/kernel/init failures. Apply to all tests using the swallow-all pattern.
2. Implement missing INT4 subgroup GEMV kernels (`rms_norm_gemv_subgroup_int4`, `rms_norm_gemv_subgroup_int4_rope`, `rms_norm_gemv_swiglu_subgroup_int4`) mirroring INT8, and register them in `SubgroupKernelNames`.
3. Build, format, run targeted GPU tests on real OpenCL.
4. G2 review, remove TODO, push, update PR.

## Blast radius

- `tests/Nivara.Tests/Gpu/*.cs` (skip condition only)
- `src/Nivara.Extensions/Silk/SilkKernels.cs` (add 3 subgroup kernels + register names)
- No public API removals.

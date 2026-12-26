# sgSize-generic K index for the other block-32 subgroup kernels

Stay on `khurram/1892` and update PR #2090. Do not open a new issue. The human asked to fix the gap on this branch instead.

## GitHub issues log

- [x] #2088 — other block-32 subgroup kernels still index K with `sgLocal`. Fixed here, not left as a follow-up. Q4_K and Q6_K have the same lane index and are included. No new issue.

As each task executes, if deferred work appears, do not open an issue unless the human asks. Record it here and either fix it on this branch or stop and ask.

## Problem

#1892 made `rms_norm_gemv_swiglu_q5_0_subgroup` stride K by `get_sub_group_size()`. The other GGUF block-32 subgroup kernels still do `k = (blk << 5) + sgLocal` and pass `sgLocal` as the 0..31 block lane. On a 16-lane compile that drops elements 16..31. They pass today, so they are compiling at 32 on this driver. A later edit that drops the SIMD width would silently lose half the dot product. That is the #1886 failure mode.

Q4_K and Q6_K use the same `lane` as a 0..31 index inside each 32-element sub-block (`qoff + lane`, `lane >> 4`). Same gap. Include them. Do not file a separate issue.

## Decision (human)

Branch stays `khurram/1892`. Update PR #2090. Do not open new issues.

Do not copy the gate/up header broadcast. That is an unmeasured optimization. This change is the stride only.

Do not change rope column mapping. Those kernels own columns by `get_group_id(0) * BLOCK`, and the launch is one 32-thread workgroup per BLOCK. A 16-lane compile duplicates the write; it does not skip columns. Changing the column formula without a launch change would skip or double-cover columns. K stride only.

Do not run the locked-artifact A/B. That stays human-run. Do not claim a selective win.

## Proposed changes

In `src/Nivara.Extensions/Silk/SilkKernels.cs` only, wrap each block-32 accumulation so the lane is the element index:

```
for (uint blk = 0; blk < nblk; ++blk)
{
    for (uint elem = sgLocal; elem < 32u; elem += sgSize)
    {
        uint k = (blk << 5) + elem;
        // existing per-column reads, with elem passed as the block lane
    }
}
```

Kernels:

- `rms_norm_lm_head_q8_0_subgroup`
- `rms_norm_gemv_q8_0_subgroup`
- `rms_norm_gemv_q5_0_subgroup`
- `rms_norm_gemv_q8_0_subgroup_rope` (rope loop and fallback loop)
- `rms_norm_gemv_q5_0_subgroup_rope` (rope loop and fallback loop)
- `gemm_gemv_add_q4_k_subgroup`
- `gemm_gemv_add_q6_k_subgroup`
- `gemm_gemv_add_q8_0_subgroup`
- `gemm_gemv_add_q5_0_subgroup`

Leave `read_q5_0_block`, `read_q8_0_block`, `read_q4_k_block`, and `read_q6_k_block` math unchanged. Q4_K/Q6_K super-block index (`sb`, `sb8`) stays outside the element loop. At `sgSize == 32` the inner loop runs once with `elem == sgLocal`, so the accumulation order matches today. No launcher change, no new kernel name, no public API change.

Correct the shared comment that says a subgroup is assumed to be `GEMVLANES` lanes. Block-32 K coverage strides by `sgSize`. Header sharing stays on the swiglu kernel only.

Update the #1892 handoff in `docs/plan/QWEN-Q4KM.md`. No `File.cs::Member` citation.

## Blast radius

Callers are the existing subgroup launchers, already gated on `aCols` alignment and `SupportsSubgroups`. Tests: `SilkGgufSubgroupGemvTests`, `SilkRmsNormGemvGgufRopeTests`, `SilkQwenGguf`, decode-attention, oproj-fused, lora-fusion, catalog, `SilkMlpBlock`. Non-GGUF MLP does not call these kernels.

## Grounding (G1)

Same OpenCL contract as the #1892 grounding. Khronos `sub_group_reduce_add` is per subgroup. Passing `elem` instead of `sgLocal` does not add a new builtin. Microsoft Learn still has no OpenCL subgroup K-index rule. No plan amendment.

Code-memory already showed the swiglu launcher's only production caller is `RmsNormGemvSwiGluQuant`. These siblings are the other GGUF subgroup GEMV launchers. No new caller.

## Verification

The human already authorized the PR test plan. After the edit, re-run that filter plus the rope fixture, Release. A skip is not a pass. Do not widen 5e-3 / 1e-4. If subgroup-vs-base exceeds 1e-4, stop and diagnose.

`dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkRmsNormGemvGgufRopeTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock"`

Docs filter if the handoff changes. Pins should not move.

## Planned commits

1. `docs: plan the block-32 subgroup K stride in TODO.md` (this file).
2. `fix: stride block-32 subgroup K by sgSize` (kernel loops and the shared comment).
3. `docs: record the sibling K-stride in the Q5_0 handoff`.
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

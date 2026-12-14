# Plan: #1886 stronger Q5_0 GGUF gate/up subgroup decode

## Problem

Issue: #1886 (follow-up to #1884 / PR #1885), target base `khurram/1875`.
The conservative #1884 hoist (lane constants pulled out of the block loop in
`rms_norm_gemv_swiglu_q5_0_subgroup`) did not show a selective gate/up win on the
locked Qwen2.5-0.5B-Instruct Q4_K_M artifact (median Gate+up/Down stayed ~1.921 vs
1.923 baseline; all phases moved proportionally => iGPU clock/thermal variance).
Gate+up remains the dominant MLP sub-phase (Q5_0, 2 GEMVs + RMSNorm + SwiGLU, 24
dispatches/token) and MLP is already dispatch-minimal (48 dispatches/token total).

Goal: evaluate a stronger memory-traffic/dequant strategy for Q5_0 gate/up behind
measured A/B + parity gates, with selective gate/up improvement normalized by an
unchanged phase and dispatch counts unchanged.

## Grounding / constraints (G1)

- Ground with microsoft-learn MCP (OpenCL subgroup functions / `sub_group_broadcast`
  uniform-source requirement) and code-memory MCP before implementation.
- OpenCL spec (cl_intel_subgroups / khr_subgroups): `sub_group_broadcast(value, id)`
  requires `id` to be the same for all work-items in the subgroup. Per-lane source id
  is undefined => cannot broadcast nibble bytes by per-lane index. Intel-only
  `intel_sub_group_shuffle` allows per-lane index but is not portable to the existing
  `SILK_SUBGROUP_KHR` build path; do not introduce it.
- Preserve raw GGUF layout, dispatch shape, kernel names/launcher signatures, and
  non-GGUF/BF16 paths. No public API change.
- `As each task executes, if you find deferred work or a concern, create a GitHub issue immediately (gh issue create --repo khurram-uworx/Nivara) and record its number in the log — don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.`

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (Q5_0 subgroup decode helper + gate/up
  subgroup kernel body only; `read_q5_0_block`/`read_q5_0_block_precomp` kept for
  QKV/rope/add/lmhead callers). No other kernels changed.
- `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs` (add locked-shape parity case).
- `docs/plan/QWEN-Q4KM.md` (evidence handoff / follow-up row / stale #1884 note).
- No `PublicAPI.Unshipped.txt` change expected. No DocsCoveragePins change expected
  (no new top-level docs/citations/snippet blocks; plan doc update is under
  `docs/plan/`). Confirm during G2.

Downstream/covered by: `SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup` dispatch
(`SilkQwenGpuRunner.RmsNormGemvSwiGluQuant` -> decode GGUF Q5_0 gate/up). Existing
tests: `SilkGgufSubgroupGemvTests`, `SilkQwenGgufQ4KPlumbingTests`,
`SilkDecodeAttentionParityTests`, `SilkDecodeOprojFusedTests`,
`SilkLoraDecodeFusionParityTests`, `SilkKernelsCatalogTests`, `SilkMlpBlock*`,
`SilkRuntimeLifecycleTests`.

## Proposed change (Phase 1 - in-kernel broadcast, no layout change)

Add a subgroup-cooperative Q5_0 block decode used only by
`rms_norm_gemv_swiglu_q5_0_subgroup`.

Current per-lane decode (`read_q5_0_block_precomp`) per `(row, block, buffer)`:
  - 2 byte loads `d` + 4 byte loads `qh` + 1 byte load packed nibble = 7 loads/lane
  - 32 lanes * 7 = 224 byte loads, repeated for up to 8 calls/block iteration
    (gate/up x 4 output columns) = 1792 byte loads / block iteration.

Planned cooperative decode:
  - lane 0 reads `d` (2 bytes) and `qh` (4 bytes) once; `sub_group_broadcast` both.
  - lanes 0-3 each load 4 packed nibble bytes from `boff+6 + lane*4` and pack into
    a `uint` (`b0 | b1<<8 | b2<<16 | b3<<24`); broadcast those 4 words with uniform
    source ids 0..3.
  - each lane selects word `j>>2` (`j = sgLocal & 15`) and extracts byte
    `(word >> ((j & 3u) * 8u)) & 0xFFu`; computes nibble/high-bit exactly as before.
  - returns `d * (float)((int)qv - 16)`; accumulation order unchanged.

Expected: 22 byte loads + 6 uniform broadcasts per `(row, block, buffer)` (vs 224
loads). Global memory transactions may reduce less than raw load count due to
coalescing; treat as a measured hypothesis.

Sketch (inside `#ifdef SILK_SUBGROUPS`):

```c
inline float read_q5_0_block_broadcast(__global const uchar* w, uint nblk, uint row, uint blk,
    uint sgLocal, uint j, uint bit, uint isHiLane)
{
    uint boff = (row * nblk + blk) * 22u;
    float d = 0.0f;
    uint qh = 0u;
    if (sgLocal == 0u) {
        d = half_from_uchar(w + boff);
        qh = (uint)w[boff+2] | ((uint)w[boff+3] << 8) | ((uint)w[boff+4] << 16) | ((uint)w[boff+5] << 24);
    }
    d = sub_group_broadcast(d, 0);
    qh = sub_group_broadcast(qh, 0);

    uint packedWord = 0u;
    if (sgLocal < 4u) {
        uint p = boff + 6u + sgLocal * 4u;
        packedWord = (uint)w[p] | ((uint)w[p + 1u] << 8) | ((uint)w[p + 2u] << 16) | ((uint)w[p + 3u] << 24);
    }
    uint w0 = sub_group_broadcast(packedWord, 0);
    uint w1 = sub_group_broadcast(packedWord, 1);
    uint w2 = sub_group_broadcast(packedWord, 2);
    uint w3 = sub_group_broadcast(packedWord, 3);
    uint nibWord = (j < 8u) ? ((j < 4u) ? w0 : w1) : ((j < 12u) ? w2 : w3);
    uint packed = (nibWord >> ((j & 3u) * 8u)) & 0xFFu;
    uint nib = isHiLane != 0u ? (packed >> 4) : (packed & 0x0Fu);
    uint qv = nib | (((qh >> bit) & 1u) << 4);
    return d * (float)((int)qv - 16);
}
```

`rms_norm_gemv_swiglu_q5_0_subgroup` body keeps its lane-constant hoist (`j/isHiLane/bit`)
and replaces `read_q5_0_block_precomp(..., j, bit, isHiLane)` with
`read_q5_0_block_broadcast(..., sgLocal, j, bit, isHiLane)`.

Risk/decision: if cooperative decode is not measurably selective (or regresses), keep
the evidence, revert the kernel change, and record as not demonstrated. Phase 2
(predecode/repack Q5_0 gate/up layout with explicit device-memory accounting) only
with explicit human approval.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (run targeted; do not run full suite unprompted):
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock|FullyQualifiedName~SilkRuntimeLifecycleTests"`
- If docs/plan touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Locked-artifact perf A/B is human-run only (AGENTS.md). Do not run/poll benchmarks.
  Human commands (sequential, AC power, after rebuild):
  `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
  then 3x `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk profile > release\vCurrent\issue1886_profile_after_<n>.txt`
  Compare against #1884 median (Gate+up 15.219, Down 7.926, ratio 1.921, MLP 23.134,
  dispatches 24/24). Selective win: Gate+up/Down ratio drops >=10% vs 1.921, Gate+up
  median >=5% lower, Down within +/-5%, dispatches unchanged.

## Planned commits

1. `docs: plan #1886 Q5_0 gate/up broadcast decode in TODO.md`
2. `perf(silk): broadcast Q5_0 gate/up subgroup block decode` (kernel + parity test)
3. `docs: record #1886 Q5_0 gate/up evaluation handoff` (QWEN-Q4KM + stale #1884 note)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1886 — this issue (tracked; no duplicate created)
- [ ] (add any deferred/follow-up issues discovered during execution here immediately)

## Review / completion notes

- G1 grounding must happen before commit 2.
- G2 requires whole-branch review + TODO-vs-branch review before commit 4.
- If selective perf win is not demonstrated, do not claim it; keep evidence and either
  revert or leave as neutral follow-up per human decision.

# Plan: #1889 Q5_0 subgroup broadcast/shuffle probe (post-#1886)

## Branch

- `khurram/1889` (confirmed by user request).

## Problem

Issue #1889 (follow-up to #1886/#1888): the cooperative Q5_0 gate/up decode attempt
(`rms_norm_gemv_swiglu_q5_0_subgroup`) tried to have lane 0 read per-block `d`/`qh` and share via
subgroup broadcast/shuffle (`sub_group_broadcast` / `intel_sub_group_shuffle`) with unchanged
decode math/dispatch shape/raw GGUF layout. On the locked OpenCL runtime it compiled but produced
incorrect gate/up outputs (subgroup vs base/reference diverged by ~0.36, outside 5e-3 reference /
1e-4 subgroup-vs-base tolerances) while other Q5_0 subgroup kernels remained green. Candidate was
reverted; locked-shape parity case exists.

Next step from issue: validate subgroup broadcast/shuffle semantics on the locked benchmark driver
with a minimal probe (same 32-lane, local size 32 shape) for float/uint. If valid, retry cooperative
header decode behind parity gate; otherwise evaluate Q5_0 gate/up predecode/repack layout (separate,
measured, memory-accounted) — only after a selective gate/up win consider down-proj.

## Grounding / evidence (G1)

- Code-memory navigation: `RmsNormGemvSwiGluQ5_0Subgroup` kernel (`SilkKernels.cs:10830`), launcher
  gate/fallback (`SilkLauncher.cs:3492-3512`, falls back when `aCols % 32 != 0` or no subgroups/no
  kernel), runner dispatch (`SilkQwenGpuRunner.RmsNormGemvSwiGluQuant` -> Q5_0 subgroup path,
  mixed gate/up types unsupported), parity tests
  `SilkGgufSubgroupGemvTests.RmsNormGemvSwiGluQ5_0Subgroup_MatchesBaseAndReference` (96x40) and
  `_LockedShape_MatchesBaseAndReference` (896x256, locked shape).
- Current subgroup build contract (`SilkKernels.cs` top): `#ifdef SILK_SUBGROUPS` enables
  `cl_intel_subgroups` / `cl_khr_subgroups` extensions based on runtime-detected support; kernels use
  `get_sub_group_size/get_sub_group_local_id/sub_group_reduce_add`. No broadcast/shuffle use today.
- Q5_0 block layout (source of truth): `GgufTensorDecoder.DequantizeQ5_0` (22 bytes / 32 weights:
  fp16 `d` + uint32 `qh` + 16 packed nibbles). The cooperative attempt's target values (`d` as
  float, `qh` as uint) match this header.
- Runtime capability: `SilkRuntime.SupportsSubgroups/SubgroupIntel/SubgroupKhr`, subgroup kernels
  compiled only when supported.
- Existing probe/harness check (iterative-work step 0): no existing subgroup broadcast/shuffle
  semantics probe in `tests/Nivara.SimdProbe` or `tests/Nivara.PerformanceTests`; closest is
  GGUF subgroup GEMV parity tests (GPU) but they do not isolate broadcast/shuffle primitives.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (internal): add one subgroup probe kernel name +
  source under `SILK_SUBGROUPS`; add to `SubgroupKernelNames`. No existing kernel math changed.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` (internal): add minimal probe launcher.
- `tests/Nivara.Tests/Silk/SilkKernelsCatalogTests.cs` (existing): no edit needed; catalog tests
  already assert every subgroup name is defined in source.
- `tests/Nivara.Tests/Gpu/` (new GPU test file): add a semantics/parity test for the probe (skips
  when no OpenCL/subgroups). No existing test changed.
- `docs/plan/QWEN-Q4KM.md`: record handoff/evidence note for #1889 probe.
- No public API changes. No non-GGUF path changes. No GGUF decode math changes (probe only).

## Proposed changes (step 1 - minimal probe)

1. Add `SubgroupBroadcastShuffleProbe` kernel (name `subgroup_broadcast_shuffle_probe`) compiled
   under `SILK_SUBGROUPS`. It runs with local size 32 / global 32 (one subgroup) and writes per-lane
   outputs for:
   - `sgLocal`, `sgSize`
   - `sub_group_broadcast` of a lane-0 float (`d`-like) and uint (`qh`-like)
   - `intel_sub_group_shuffle` of lane-0 float/uint when `SILK_SUBGROUP_INTEL` is defined (else a
     sentinel indicating not compiled); this isolates the exact primitive pair named in #1886/#1889.
   The kernel simulates the #1886 pattern: only lane 0 holds the header values; other lanes hold a
   poison value; broadcast/shuffle result is written per lane.
2. Add `SilkLauncher` method to run probe and return/download buffers.
3. Add GPU test that asserts every lane observed lane-0 float/uint via broadcast (and via shuffle
   when intel subgroup path is active / kernel reports it). This validates semantics on the actual
   driver. Test is `[Category("Gpu")]` and skips when no OpenCL/subgroups.
4. Document how to run the probe on the locked benchmark machine (targeted test filter) in plan
   handoff / issue evidence.

## Not in this commit (gated by probe result / human-run)

- Retrying cooperative header decode in `rms_norm_gemv_swiglu_q5_0_subgroup` (only if probe proves
  semantics valid on locked driver; then must pass locked-shape parity + GGUF/subgroup suite +
  human-run locked 3x profile showing selective gate/up+MLP win, dispatches unchanged).
- Q5_0 gate/up predecode/repack layout (option 2, only if probe invalid; needs measured A/B +
  parity + explicit device-memory accounting, avoid dual raw+repacked unless justified).
- Down-proj optimization (only after selective gate/up win).
- Benchmarks are human-run only / sequential (AGENTS.md). Agent will not run benchmarks.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push).
- Targeted tests (run targeted, no full suite): `SilkKernelsCatalogTests`,
  `SilkGgufSubgroupGemvTests` (and new probe test) as feasible on this machine.
- GPU probe test: runnable on locked machine with
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSubgroupBroadcastShuffleProbe"`.
- Existing acceptance constraint: no non-GGUF/BF16 safeTensors Silk decode path regression (no decode
  math changed; covered by not touching runner/kernel math).

## Planned commits

1. `docs: plan #1889 Q5_0 subgroup broadcast/shuffle probe in TODO.md`
2. `test(silk): add subgroup broadcast/shuffle semantics probe` (kernel + launcher + GPU test)
3. `docs: record #1889 probe handoff` (QWEN-Q4KM handoff/update) / remove TODO when done

## GitHub issues log

- [ ] #1889 — this issue (probe + follow-up decision).

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a
GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.

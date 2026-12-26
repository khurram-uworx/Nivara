# sgSize-generic Q5_0 gate/up header decode

Retry the cooperative Q5_0 gate/up header decode from issue 1892. The 1889 probe already showed `intel_sub_group_shuffle` of a lane-0 `float`/`uint` header works on the locked Intel iGPU (`sgSize=16`, intel-only). The 1886 miss (~0.36) was a shape bug: the attempt assumed one 32-lane subgroup per workgroup.

## GitHub issues log

- [ ] #2088 — other block-32 subgroup kernels still index K with `sgLocal` (created while editing the gate/up kernel).

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

`rms_norm_gemv_swiglu_q5_0_subgroup` maps output columns by `get_sub_group_size()`, but the K loop indexes a 32-element Q5_0 block with `sgLocal` (`k = (blk << 5) + sgLocal`, `isHiLane = sgLocal >= 16`). On the locked driver a local size of 32 is two 16-lane subgroups, and shuffle does not cross that boundary. Intel also picks the SIMD width per kernel, so a heavier body can compile at 16 even if today's body compiles at 32. A retry that still assumes `sgSize == 32` reproduces the 1886 divergence.

Gate+up is the dominant MLP sub-phase. Every lane currently reloads the 6-byte block header (`d` + `qh`) for every column. Lane 0 of each subgroup can load it once and share it. Dispatch shape stays one fused gate/up kernel per layer.

## Decision (human)

Branch `khurram/1892` was requested. The human asked to implement this plan, then push and open a PR, then run the PR test plan.

Locked-artifact profile/benchmark stays human-run. This session does not launch it. Before captures, if taken, go in `release/vCurrent/qwen-bench/baseline/` so they do not clobber the issue's stable names (`gguf_silk_profile.txt`, `gguf_silk_bench_1.txt`, `gguf_silk_bench_2.txt`, `gguf_silk_bench_3.txt`).

The selective-win keep/revert cannot be decided here. The PR lands a parity-proven candidate and says the perf acceptance is not met until the human runs the sequential A/B. Do not claim a win, and do not claim better than Ollama.

## Proposed changes

Edit only `rms_norm_gemv_swiglu_q5_0_subgroup` in `src/Nivara.Extensions/Silk/SilkKernels.cs`. Same kernel name, same arguments, same launch (`GemvKSplitGlobalCols`, local size 32). No launcher change, no new buffer, no predecode, no public API change.

1. Add two broadcast helpers used only by this kernel, matching the 1889 probe order: `sub_group_broadcast(v, 0u)` under `SILK_SUBGROUP_KHR`, otherwise `intel_sub_group_shuffle(v, 0u)` under `SILK_SUBGROUP_INTEL`. One for `float`, one for `uint`. Do not call `sub_group_broadcast` on the intel-only path.
2. Subgroup lane 0 (`sgLocal == 0`, not workgroup lane 0) loads `d` and `qh` for the columns that subgroup owns (up to 4 gate and 4 up). Other lanes do not load those headers. Every lane executes the shuffle. `avail` is uniform inside a subgroup, so the extra-column loads and shuffles stay inside uniform `if (avail > n)` branches.
3. Each lane walks `for (elem = sgLocal; elem < 32; elem += sgSize)`. At 32 that is one element, the same assignment as today. At 16 each lane takes the low and high nibble of one packed byte. Decode from `elem`, not from `sgLocal`. Nibble bytes stay per-lane. Activation loads stay per-element.
4. `sub_group_reduce_add` and the `sgLocal == 0` SwiGLU store stay as they are. Do not add `intel_reqd_sub_group_size(32)`.
5. Leave `read_q5_0_block` and `read_q5_0_block_precomp` unchanged so the other Q5_0 subgroup kernels stay bit-stable. Header loads stay scalar `uchar` plus the existing `half_from_uchar` (`as_half`). No `vload` of half.
6. A short comment on this kernel only: why the read is per subgroup and why K strides by `sgSize`. Do not rewrite the shared GGUF comment, which is still true of the other k-quant kernels.
7. After parity, record the handoff in `docs/plan/QWEN-Q4KM.md` (task row plus latest handoff). No `File.cs:NN` citations, so the citation pins do not move. No fenced csharp block.

Out of scope: QKV, rope, down-proj, LM head, BF16/safeTensors kernels, predecode/repack, a second kernel name, tolerance changes.

## Grounding (G1)

Cleared. No plan amendment. The human already asked to implement this plan.

Microsoft Learn has no OpenCL subgroup builtins. The [OpenCL](https://learn.microsoft.com/windows/win32/devnotes/opencl) page points at the Khronos registry. BCL `Avx2.Shuffle` / `Sse2.Shuffle` are unrelated CPU intrinsics; do not use them. `BitConverter.HalfToInt16Bits` exists, but the kernel must keep the existing scalar `half_from_uchar` (`as_half`) path. No `vload` of half.

Khronos `sub_group_broadcast(gentype x, uint sub_group_local_id)` (`float` and `uint` are `gentype`) must be encountered by every work-item in the subgroup, with the same index, and the index must be `< get_sub_group_size()`. It does not cross subgroups. That is why lane 0 is `sgLocal == 0`, the shuffle/broadcast sits outside that `if`, and `avail` guards stay uniform. The locked driver does not advertise `cl_khr_subgroups`. The 1889 probe is the authority for `intel_sub_group_shuffle(float/uint, 0u)` on that driver. Prefer KHR only when `SILK_SUBGROUP_KHR` is defined, matching the probe.

Code-memory impact of `SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup`: callers are the two parity tests and `SilkQwenGpuRunner.RmsNormGemvSwiGluQuant` (from `DecodeCachedCore`). No other production caller.

## Blast radius

- Symbol: `Nivara.Silk.SilkKernels.RmsNormGemvSwiGluQ5_0Subgroup` (the OpenCL body behind that name).
- Production caller: `SilkQwenGpuRunner.RmsNormGemvSwiGluQuant` for `GgmlType.Q5_0`, from `DecodeCachedCore`. Launcher `SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup` is unchanged and still falls back to the base kernel when subgroups are missing or `aCols` is not a multiple of 32.
- Tests that call the launcher: `RmsNormGemvSwiGluQ5_0Subgroup_MatchesBaseAndReference`, `RmsNormGemvSwiGluQ5_0Subgroup_LockedShape_MatchesBaseAndReference` in `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs`.
- Non-GGUF MLP (`SilkMlpBlock`, BF16 subgroup kernels) does not call this kernel. Catalog names do not change.
- Docs: `docs/plan/QWEN-Q4KM.md` only, after the kernel is in.

## Verification

1. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before each code commit.
2. Targeted Release filter, which the human authorized as the PR test plan. A skip is not a pass. Do not widen `5e-3` / `1e-4`. If subgroup-vs-base exceeds `1e-4`, stop and diagnose; do not edit the test to pass.

   `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock"`

3. If `docs/plan/QWEN-Q4KM.md` changes, also `FullyQualifiedName~Nivara.Tests.Docs`. Re-measure the pin arithmetic only if a citation or document count actually moves.
4. If parity fails, revert the kernel body. Do not benchmark a wrong decode.
5. Locked A/B is not run here. Commands, for the human, sequential, Release, locked blob `sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`:

   `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf <blob> --silk profile`

   `dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --gguf <blob> --silk benchmark`

   Signal is Gate+up/Down inside the new runs, not absolute tok/s against an older session. Dispatches must stay 945 (135.00/token) and MLP 48.00/token (24 + 24). Historical context only: 1886 median ratio 1.926, 1889 single sanity ratio 1.891.

## Planned commits

1. `docs: plan the Q5_0 cooperative header decode in TODO.md` (this file).
2. `docs: record G1 grounding for the Q5_0 header decode` (this file, grounding section).
3. `fix: share Q5_0 gate/up headers inside the subgroup` (kernel body only).
4. `docs: record the Q5_0 header-decode handoff` (`docs/plan/QWEN-Q4KM.md`), after parity.
5. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

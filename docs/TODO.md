# Plan: #1879 — optimize GGUF decode QKV norm+proj phase

## Problem

Follow-up to #1877/#1878. On the locked Qwen2.5-0.5B-Instruct Q4_K_M GGUF artifact
(`%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`,
same as `docs/plan/QWEN-Q4KM.md`), profiled decode was dominated by QKV norm+proj:
QKV 38.29 ms/token (44.9%), MLP 28.37 (33.3%), Final norm+LM head 8.57 (10.1%),
Attention 4.20 + O proj 3.26 (8.8%) = 85.23 ms/token (7 tokens, 1113 dispatches,
159/token, median-of-3 plain 113 ms/token / 8.84 tok/s). No controlled before/after
A/B was captured for #1877; treat as directional.

The QKV decode path (`SilkQwenGpuRunner.DecodeCachedCore` -> `TryRmsNormGemvQkvRope` /
`RmsNormGemvQuant`) fuses RMSNorm+GEMV+RoPE only when all 3 slots share one GGUF type.
The locked artifact is mixed (`Q5_0` Q/K/V on 12 layers; `Q5_0` Q/K + `Q8_0` V on 12
layers). Uniform Q5_0 layers currently use the base (non-subgroup) `rms_norm_gemv_q5_0_rope`
kernel; mixed layers fall back to 3 separate subgroup GEMVs (Q,K,V) plus a separate
`RotaryQk` dispatch. Q8_0/Q5_0 subgroup GEMVs exist for the non-rope path, but there is no
subgroup K-split GGUF rope kernel.

## Goal / acceptance (from #1879)

- Break out Q/K/V projection cost inside the QKV bucket (or confirm per-projection
  dispatch/cost) so the next change targets the right work.
- Optimize the QKV path without regressing Q5_0/Q8_0/Q4_K/Q6_K subgroup GEMV paths and
  keep GGUF flash-decode routing / fused decode paths coherent.
- On locked Q4_K_M artifact, optimized path dispatches (kernel/profile evidence, not
  wall-clock only).
- Parity: optimized decode matches existing base path on a synthetic GGUF-shaped case
  (exact where base is bit-identical; otherwise within established subgroup tolerance).
  Existing `SilkQwenGguf*` / subgroup / decode-attention / oproj-fused / lora-fusion parity
  tests stay green.
- Measured on locked artifact with median-of-3 or interleaved A/B normalized by an unchanged
  phase; record in `docs/plan/QWEN-Q4KM.md`. No "better than Ollama" claim without the
  `docs/QWEN.md` human-run gate.
- No regression to non-GGUF (BF16 safeTensors) Silk decode path.

## Proposed changes

### 1. QKV dispatch/cost instrumentation (profile evidence)

- `SilkRuntime` (`src/Nivara.Extensions/Silk/SilkRuntime.cs`): add internal opt-in
  per-kernel dispatch counting (dictionary keyed by kernel name) enabled only when a
  profiling capture is requested; reset alongside existing counters. No public API change.
- `SilkDecodeProfile` (`src/Nivara.Extensions/Silk/SilkDecodeProfile.cs`): keep existing
  fields additive-only. Prefer carrying QKV dispatch evidence via runtime/profile printout
  (internal counters) rather than expanding public record shape unless needed.
- `SilkQwenGpuRunner` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`): around the QKV
  block in `DecodeCachedCore`, capture dispatch-count delta for the QKV phase (and rotary
  when unfused) so profile reports per-phase dispatch evidence. Non-profiling path unchanged.
- `samples/NivaraInference/Qwen.cs` and `samples/NivaraInference/Program.cs`: print QKV
  dispatch breakdown in `PrintSilkDecodeProfile`.

### 2. Low-risk QKV dispatch reduction (no new kernel)

- `SilkQwenGpuRunner.RmsNormGemvQuant`: when slots have mixed types but Q and K share a type
  and V differs (the locked-artifact case: Q5_0/Q5_0/Q8_0), dispatch Q+K as one 2-slot
  subgroup GEMV call and V as one 1-slot subgroup GEMV call (2 dispatches instead of 3),
  preserving per-type subgroup selection/fallback.
- `TryRmsNormGemvQkvRope`: for mixed GGUF types where Q==K type is supported by a fused
  rope kernel but V differs, run fused RMSNorm+GEMV+RoPE for Q+K (2 slots) plus one
  subgroup GEMV for V (1 slot) instead of falling back to 3 GEMVs + separate rotary.
  This removes the separate `RotaryQk` dispatch for the mixed case and keeps Q/K fused.
- Keep existing same-type fast path and non-GGUF paths unchanged.

### 3. Subgroup K-split GGUF rope kernels (main perf win)

- `SilkKernels.cs`: add `RmsNormGemvQ8_0SubgroupRope` and `RmsNormGemvQ5_0SubgroupRope`
  (start with Q5_0/Q8_0 present in artifact). Implement under `SILK_SUBGROUPS` using
  `gguf_rms_scale` + `read_q*_0_block` with the same rope-pair math as base
  `rms_norm_gemv_q*_0_rope` (Q/K slots apply RoPE, V slot plain). Register in
  `SubgroupKernelNames`.
- `SilkLauncher.cs`: add capability/alignment-gated launchers that fall back to existing
  base `RmsNormGemvQ*_0Rope` when subgroups unavailable or `aCols` not 32-element aligned.
  Support 2 or 3 slots (QK+V or QK only) mirroring base signature/validation.
- `SilkQwenGpuRunner.TryRmsNormGemvQkvRope`: prefer subgroup rope launchers for Q5_0/Q8_0
  (same selection shape as other subgroup launchers: launcher owns fallback).

This targets the dominant case: uniform Q5_0 layers move from base rope to subgroup rope;
mixed Q5_0/Q5_0/Q8_0 layers move from 3 GEMVs + rotary to fused QK subgroup rope + V
subgroup GEMV.

### 4. Tests / parity

- `tests/Nivara.Tests/Silk/SilkKernelsCatalogTests.cs`: covered by existing
  `SubgroupKernelNames_EachName_IsDefinedInSource` (new names auto-checked once registered).
- `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs`: add Q5_0/Q8_0 subgroup-rope parity
  vs base rope and vs separate (RmsNormGemv* + RotaryQk) reference; add unaligned fallback.
- `tests/Nivara.Tests/Gpu/SilkRmsNormGemvGgufRopeTests.cs`: extend for subgroup path.
- `tests/Nivara.Tests/AutoDiff/SilkQwenGgufSyntheticDiagTests.cs`: add/adjust synthetic
  mixed-type QKV decode case (Q5_0/Q5_0/Q8_0) asserting output parity vs baseline path;
  profiling test remains green.
- Confirm existing `SilkQwenGguf*`, subgroup, decode-attention, oproj-fused, lora-fusion
  parity tests stay green (targeted filter).

### 5. Evidence / docs

- Run targeted Release tests. Run locked-artifact profile + 3 benchmark runs sequentially
  (user-approved) and capture under `release/vCurrent/issue1879_*`.
- Update `docs/plan/QWEN-Q4KM.md` Handoff with measured numbers (median-of-3 / A/B,
  dispatch evidence, residual bottleneck). No "better than Ollama" claim.

## Blast radius

- Code (hot): `src/Nivara.Extensions/Silk/SilkKernels.cs` (new subgroup rope kernels +
  registration), `SilkLauncher.cs` (new launchers), `SilkQwenGpuRunner.cs` (QKV dispatch
  routing/profiling), `SilkRuntime.cs` (internal profiling counter support).
- Code (reporting): `src/Nivara.Extensions/Silk/SilkDecodeProfile.cs` (only if additive
  field needed; prefer none), `samples/NivaraInference/Qwen.cs`, `samples/NivaraInference/Program.cs`.
- Tests: `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs`,
  `tests/Nivara.Tests/Gpu/SilkRmsNormGemvGgufRopeTests.cs`,
  `tests/Nivara.Tests/AutoDiff/SilkQwenGgufSyntheticDiagTests.cs`.
- Docs: `docs/plan/QWEN-Q4KM.md` handoff update; no public API surface change expected
  (`SilkKernels`/`SilkLauncher` internal). Non-GGUF BF16/INT8/INT4 paths, flash-decode
  routing, and GGUF LoRA behavior remain unchanged.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted Release tests (user-approved): SilkQwenGguf*, SilkGgufSubgroupGemvTests,
  SilkRmsNormGemv*RopeTests, SilkKernelsCatalogTests, SilkDecodeAttentionParityTests,
  SilkDecodeOprojFusedTests, SilkLoraDecodeFusionParityTests.
- Locked-artifact human-equivalent benchmark commands (user-approved, sequential), captured
  under `release/vCurrent/issue1879_*`.

## Planned commits

1. `docs: plan #1879 QKV decode optimization`
2. `feat(silk): add QKV decode dispatch profiling evidence`
3. `feat(silk): optimize GGUF QKV decode with subgroup rope path`
4. `test(silk): cover GGUF subgroup QKV rope parity`
5. `docs: record #1879 QKV profile/benchmark evidence` (after measurements)
6. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern found during execution)

## Execution note

As each task executes, if deferred work or a concern is found outside this plan, create a
GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its
number in the log above. Do not rely on memory or wait until the end of the plan.

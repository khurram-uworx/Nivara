# TODO: #1884 Silk GGUF MLP gate/up memory-traffic evaluation (Q5_0)

## Problem

Issue #1884 (follow-up to #1881/#1883): on the locked Qwen2.5-0.5B-Instruct Q4_K_M GGUF decode profile, MLP is 26.401 ms/token (56.3% of 46.91 ms/token). Split:
- Gate+up (fused RMSNorm+GEMV+SwiGLU, Q5_0): 17.368 ms/token (65.8% of MLP) — dominant.
- Down proj (GEMV+residual, Q4_K/Q6_K): 9.033 ms/token (34.2% of MLP).
- Dispatches: 48.00/token (24 gate+up + 24 down) = 1+1 per layer, 24 layers. Already dispatch-minimal.

Whole-MLP single-dispatch fusion is not safe/attractive (sync/atomics/utilization/parity risk). The issue asks to evaluate a memory-traffic-oriented optimization behind measured A/B + parity gates.

## Grounding / evidence

- Code-memory symbols:
  - `Nivara.Silk.SilkQwenGpuRunner.DecodeCachedCore` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:820`) — profiles MLP gate/up and down separately.
  - `Nivara.Silk.SilkQwenGpuRunner.RmsNormGemvSwiGluQuant` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:1534`) — Q5_0 selects `SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup`.
  - `Nivara.Silk.SilkQwenGpuRunner.GemmGemvAddQuant` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:1521`) — Q4_K/Q6_K down use subgroup GEMV-add.
  - `Nivara.Silk.SilkLauncher.RmsNormGemvSwiGluQ5_0Subgroup` (`src/Nivara.Extensions/Silk/SilkLauncher.cs:3492`) — capability/alignment gated, falls back to base.
  - `Nivara.Silk.SilkKernels` Q5_0 block decode + subgroup gate/up kernel (`src/Nivara.Extensions/Silk/SilkKernels.cs:10733`, `:10824`); base gate/up (`:9731`).
  - Down subgroup kernels: Q4_K `:11174`, Q6_K `:11215`.
- Existing parity tests: `SilkGgufSubgroupGemvTests.RmsNormGemvSwiGluQ5_0Subgroup_MatchesBaseAndReference` (`tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs:108`), Qwen GGUF plumbing/dispatch tests.
- Handoff/evidence source of truth: `docs/plan/QWEN-Q4KM.md` (issue #1881 handoff records locked artifact + baseline).

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — Q5_0 gate/up subgroup kernel / block-read helper (OpenCL source string). Affects Q5_0 GGUF MLP gate/up decode only.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — only if a new launcher variant is added (internal static class; no public API change).
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — only if dispatch selection changes (must keep dispatch count/profile semantics unchanged).
- Tests: `tests/Nivara.Tests/Gpu/SilkGgufSubgroupGemvTests.cs` (add/strengthen Q5_0 gate/up parity case).
- Docs: `docs/plan/QWEN-Q4KM.md` handoff update with evaluation evidence/decision.

No public API changes. No non-GGUF (BF16 safeTensors) path changes. No GGUF LoRA path changes (GGUF LoRA decode is rejected/unsupported by existing guards).

## Proposed changes

1. **Q5_0 gate/up subgroup kernel memory/dequant micro-optimization (conservative).**
   - Refactor `read_q5_0_block` usage in `rms_norm_gemv_swiglu_q5_0_subgroup` to hoist uniform per-block header loads (`d`, `qh`) once per (column, block) per subgroup iteration instead of re-reading through 8 calls in a way that obscures uniformity. Keep the decode math identical.
   - Keep block layout/format unchanged (no weight-layout/predecode, no file format change) to avoid memory/correctness risk.
   - Preserve fallback: launcher already falls back to base `rms_norm_gemv_swiglu_q5_0` when subgroup/capability/alignment conditions fail.

2. **Evaluate, don't claim perf without evidence.**
   - Do NOT run benchmarks (AGENTS.md: human-run only unless explicit approval). Prepare the locked-artifact A/B command and record that human-run measurement is required for the acceptance perf gate.
   - Record code-level evaluation in TODO/PR: dispatch count unchanged (still 1 gate/up + 1 down per layer); optimization is memory-access/dequant-oriented, no whole-MLP fusion.

3. **Parity tests.**
   - Add/confirm synthetic Q5_0 gate/up subgroup parity test covers base-vs-subgroup and CPU reference (existing `RmsNormGemvSwiGluQ5_0Subgroup_MatchesBaseAndReference` already does this; extend only if needed for the refactor shape).

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (Release): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGgufSubgroupGemvTests|FullyQualifiedName~SilkQwenGguf|FullyQualifiedName~SilkDecodeAttentionParityTests|FullyQualifiedName~SilkDecodeOprojFusedTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkKernelsCatalogTests|FullyQualifiedName~SilkMlpBlock"` (targeted; allowed by AGENTS).
- Build: `dotnet build Nivara.slnx -c Release` (or affected projects).
- Human-run perf gate (NOT run by agent): locked artifact profile before/after, normalized by unchanged phase.

## Planned commits

1. `docs: plan #1884 GGUF MLP gate/up evaluation in TODO.md`
2. `perf(silk): reduce Q5_0 gate/up subgroup dequant overhead` (kernel refactor + any tests)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1884 — evaluate GGUF MLP gate/up memory-traffic optimization (this work)

## Deferred/follow-up policy

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory.

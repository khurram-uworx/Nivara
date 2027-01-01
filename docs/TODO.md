# Plan: #2147 fused Silk decode kernels for native F16 and Q4_0 GGUF weights

## GitHub issues log

- [ ] #2147 — Fused Silk decode kernels for native F16 and Q4_0 GGUF weights (this plan)

## Problem

PR #2145/#2140 made F16, BF16, and Q4_0 execute natively on the Silk GGUF raw path. Decode for these types is intentionally unfused on the Qwen raw path (`SilkQwenGpuRunner`, `ggufRawWeights == true`): RMSNorm → per-slot `GemmF16`/`GemmBf16`/`GemmQ4_0` (row-1) → optional bias / Add / Rotary / SwiGLU. This is correct (CPU-reference GEMM tests exist) but more dispatches per token than the fused quant decode family (Q4_K/Q5_0/Q6_K/Q8_0).

Issue #2147 asks for fused decode only if a measurement shows the unfused path is the limiter. Acceptance: measured reason exists or issue closed as not-worth-it; any fused path that lands matches current unfused decode on a fixed prompt; unsupported types still throw.

## Grounding / evidence (code-memory + source)

- `src/Nivara.Extensions/Silk/GgufRawWeightPolicy.cs` (`GgufRawWeightPolicy`): F16/BF16 = native narrow buffers; Q4_0 = native raw bytes.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`:
  - `RmsNormGemvQuant` (line ~1709): fused fast path for Q8_0/Q5_0/Q4_K/Q6_K/F32; F16/BF16/Q4_0 fall to `ProjectNativeGemmSlots` (unfused). Mixed-type groups same.
  - `ProjectNativeGemm` (~1688): `GemmF16` / `GemmBf16` / `GemmQ4_0` only.
  - `GemmGemvAddQuant` (~1754): F16/BF16/Q4_0 = `ProjectNativeGemm` + `SilkLauncher.Add` (unfused).
  - `RmsNormGemvSwiGluQuant` (~1773): F16/BF16/Q4_0 = RMSNorm + gate GEMM + up GEMM + SwiGLU (unfused).
  - `RmsNormLmHeadQuant` (~1799): F16 -> `RmsNormLmHeadF16` (fused), BF16 -> `RmsNormLmHeadBf16` (fused), Q4_0 -> RMSNorm + `GemmQ4_0` (unfused).
  - `TryRmsNormGemvQkvRope` (~1864): ggufRaw RoPE fusion only for Q8_0/Q5_0/Q4_K/Q6_K (uniform or mixed QK-same-type). F16/BF16/Q4_0 return false => separate projection + rotary.
  - `DecodeOproj` (~2031): ggufRaw path uses `GemmGemvAddQuant` (rejects LoRA on GGUF quantized decode path).
  - Non-gguf-raw BF16 path already uses fused subgroup kernels (`RmsNormGemv`, BF16 rope branch in `TryRmsNormGemvQkvRope`).
- Existing fused BF16 kernels/launchers: `RmsNormGemvBf16`/Subgroup, `RmsNormGemvBf16Rope`, `GemmGemvAddBf16`/Subgroup, `RmsNormGemvSwiGluBf16`/Subgroup, `RmsNormLmHeadBf16` (`SilkLauncher.cs`, `SilkKernels.cs`).
- Existing F16: `GemmF16` + `RmsNormLmHeadF16` only. No F16 fused gemv/add/swiglu/rope.
- Existing Q4_0: `GemmQ4_0` only. No Q4_0 fused family.
- Tests: `tests/Nivara.Tests/AutoDiff/GgufRawNativeExecutionTests.cs` has CPU-reference GEMM parity (Q4_0/F16/BF16) and tiny-model prefill+decode in-range smoke; no fused-vs-unfused decode parity.

## Decision / red flag (G1 - must resolve before implementation)

Issue #2147 gates work on a measurement: "Only if a measurement says the unfused path is the limiter" / "A measured reason exists, or the issue is closed as not worth it". AGENTS.md forbids the agent from running benchmarks (human-run only). No measurement witness is present in the issue or repo artifacts.

**Human decision needed (choose one):**
- A) Provide/authorize a measurement witness (human runs benchmark) and confirm which scope to implement (BF16 dispatch-only / F16 kernels / Q4_0 kernels / all).
- B) Treat BF16 dispatch wiring as low-risk correctness-equivalent cleanup (uses existing tested fused kernels, no new kernels) and implement it now with parity tests; defer F16/Q4_0 new kernels until measurement exists.
- C) Close/defer #2147 as not-worth-it until a witness exists.

Do not implement fused kernel paths without this decision.

## Proposed changes (pending decision)

### Option B (minimal, if approved): BF16 GGUF raw dispatch wiring
- `SilkQwenGpuRunner.RmsNormGemvQuant`: route BF16 (uniform/mixed groups) to `SilkLauncher.RmsNormGemvSubgroupBf16` (capability-gated) instead of `ProjectNativeGemmSlots`.
- `SilkQwenGpuRunner.GemmGemvAddQuant`: route BF16 to `SilkLauncher.GemmGemvAddSubgroupBf16` / existing BF16 add.
- `SilkQwenGpuRunner.RmsNormGemvSwiGluQuant`: route BF16 to `SilkLauncher.RmsNormGemvSwiGluSubgroupBf16` (or BF16 fused) instead of unfused composition.
- `SilkQwenGpuRunner.TryRmsNormGemvQkvRope`: add BF16 uniform (and mixed QK==BF16) fused rope path using existing `RmsNormGemvBf16Rope` / subgroup variant as appropriate, guarded by `HasKernel`.
- Keep Q4_0/F16 behavior unchanged unless separately approved.
- Tests: add fixed-prompt parity test proving BF16 fused-dispatch path matches current unfused decode result for a tiny BF16 GGUF raw model (bit-exact or explicitly stated tolerance; assert unsupported types still throw). Reuse/extend `GgufRawNativeExecutionTests` style (GPU-gated).

### Option F16/Q4_0 (only after measurement witness)
- Add F16 fused kernels (`rms_norm_gemv_f16`, rope, swiglu, gemv_add) matching Q8_0 family; scalar half loads only (driver-sensitive; no vload4 over ushort* in F16 macro path). Wire `SilkKernels`/`SilkLauncher`/runtime/dispatch.
- Add Q4_0 fused GEMV family on top of `read_q4_0`; scalar byte load; no new quant format. Consider `RmsNormLmHeadQ4_0` explicitly.
- Parity tests vs current unfused path on fixed prompt.

## Blast radius

- Code: `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (GGUF raw decode dispatch) primary; optionally `SilkKernels.cs` + `SilkLauncher.cs` + `SilkRuntime.cs` only if new kernels added.
- No public API changes expected; no new runtime semantics; Silk-only.
- Risk: driver-sensitive F16 kernels (Intel NEO); BF16 wiring risk low because kernels already exist and are used on non-raw path.
- Tests: `tests/Nivara.Tests/AutoDiff/GgufRawNativeExecutionTests.cs` (existing) + new GPU-gated parity test.

## Verification steps (pending decision/approval)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted GPU-gated tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufRawNativeExecutionTests|FullyQualifiedName~SilkRmsNormGemvBf16Tests"`
- If new F16/Q4_0 kernels added: add/extend kernel parity tests (GPU-gated) and run them.
- Do not run full suite without asking.

## Planned commits (pending decision)

1. `docs: plan #2147 GGUF raw fused decode in TODO.md` (this)
2. (after human decision) implementation commit(s) per logical unit + tests
3. (if issues found) follow-up issue(s) recorded in log
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

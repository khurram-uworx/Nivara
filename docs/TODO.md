# TODO: #1548 — Silk GemmBiasRope F16/act variants and LoRA-composed follow-up

## Problem

Issue [#1548](https://github.com/khurram-uworx/Nivara/issues/1548) (follow-up from #1542, closed) tracks deferred scope after prefill Q/K GEMM RoPE epilogue fusion landed for `gemm_row4_bias_rope` (f32) and `gemm_row4_bias_rope_bf16` (bf16) only.

Deferred items from the issue:

1. **F16 weight variant** (`gemm_row4_bias_rope_f16`) if/when SmolLM/Qwen or other consumers need it.
2. **Act-epilogue RoPE variants** — evaluate only if a real Q/K projection path needs activation+RoPE fusion; current Q/K projections do not use act epilogues.
3. **LoRA-composed RoPE epilogue** — consider if profiling shows LoRA-active prefill is a hotspot (current path falls back to `GemmWithLora + RotaryQkBias`).

Acceptance criteria (issue): "Missing variant added only with parity tests and runner wiring. No behavior change for existing f32/bf16 no-LoRA aligned path."

## Grounding / facts (pre-G1 draft)

- Current fused path: `SilkKernels.GemmBiasRope`/`GemmBiasRopeBf16` (`src/Nivara.Extensions/Silk/SilkKernels.cs:112-113`, kernels `:1206-1304`), `SilkLauncher.GemmBiasRope`/`GemmBiasRopeBf16`/`GemmBiasRopeImpl` (`src/Nivara.Extensions/Silk/SilkLauncher.cs:172-209`).
- Runners fuse only when `QLora/KLora == null && headDim == GemmTileCols && qDim % headDim == 0 && kvDim % headDim == 0`: `SilkQwenGpuRunner.ProjectQkvPrefill` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:922-963`), `SilkSmolLMGpuRunner.ProjectQkvPrefill` (`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs:890-933`). Fallback: `GemmWithLora` Q/K (+V as needed) then `RotaryQkBias`.
- F16 GEMM kernel patterns exist (`GemmF16`, `GemmBiasF16` uses `GEMM_ROW4_ACCUMULATE_F16`, `ushort* b`; `src/Nivara.Extensions/Silk/SilkKernels.cs:111,1152-1174`). Launcher has `GemmF16` and `RmsNormLmHeadF16` but no `GemmBiasF16` dedicated method and no `GemmBiasRopeF16`.
- Runners currently model weight format as `bf16Weights` bool / int8 paths; no F16 prefill weight path in SmolLM/Qwen runners (`bf16Weights` set in `*.Bf16.cs`, dispatched in runners). Adding runner wiring for F16 implies format-dispatch changes beyond the RoPE epilogue.
- Act-epilogue GEMM variants exist (`GemmBiasBf16Act`, `GemmGelu*`, `GemmRelu*`, etc.), but Q/K prefill projections use bias+RoPE only; no activation+RoPE Q/K consumer found.
- LoRA-composed: fusion is explicitly disabled when LoRA is active; fallback is materialize + `RotaryQkBias`. No prefill profiling evidence attached to #1548.

## Proposed changes

### A. F16 GemmBiasRope variant (kernel + launcher + parity tests)

1. **`SilkKernels.cs`**: add `GemmBiasRopeF16` const (`"gemm_row4_bias_rope_f16"`); add to `AllKernelNames` in the same family position as existing GemmBiasRope entries; add `__kernel void gemm_row4_bias_rope_f16(...)` mirroring bf16 variant but using `GEMM_ROW4_ACCUMULATE_F16`.
2. **`SilkLauncher.cs`**: add `GemmBiasRopeF16(...)` wrapper calling `GemmBiasRopeImpl` with `SilkKernels.GemmBiasRopeF16`. Reuse existing guards.
3. **`tests/Nivara.Tests/Gpu/SilkElementaryTorchParityTests.cs`**: extend `AssertGemmBiasRopeMatchesCpu` to cover F16 weights (or add F16-specific helper) with CPU reference using widened F16 values, same RoPE/bias/GQA cases as bf16/f32 where appropriate. Add `[Test]` cases for F16 parity (bias/no-bias/GQA as needed).

### B. Runner wiring (DECISION REQUIRED)

Issue AC states "parity tests and runner wiring". Current SmolLM/Qwen runners have no F16 weight format path; `bf16Weights` is a bool. Wiring F16 through runners would require format-dispatch plumbing (bool -> enum/3-way) across runner init, Bf16 partials, Gemm dispatch, and QKV prefill selection.

**Options:**
- **B1 (minimal, AC-literal risk):** Add kernel+launcher+tests only; record runner wiring as blocked on an actual F16 consumer. Risk: may not satisfy AC "runner wiring" literally.
- **B2 (full AC):** Add F16 weight-format dispatch in SmolLM/Qwen runners (and any affected shared ops), touching Bf16 partials/init/dispatch. Risk: larger blast radius with no current F16 consumer to validate end-to-end; may introduce dead/unexercised paths.
- **B3 (defer whole F16 item):** Keep issue open / implement only evaluation notes; add nothing. Risk: doesn't move issue forward.

**Recommended:** B1 unless maintainer confirms a real F16 consumer exists now; escalate at G1.

### C. Act-epilogue RoPE variants (evaluation)

- Verify no Q/K projection path uses activation+RoPE fusion. Record finding in plan/issue comment; no code change unless a real consumer is identified.

### D. LoRA-composed RoPE epilogue (evaluation)

- Confirm current fallback (`GemmWithLora + RotaryQkBias`) and that fusion is gated by `QLora/KLora == null`. No profiling evidence in #1548. Record as deferred pending profiling; no code change.

## Blast radius

| Area | Files | Risk |
|---|---|---|
| Kernel source | `src/Nivara.Extensions/Silk/SilkKernels.cs` | Low - additive const + kernel; no existing kernel behavior change |
| Launcher | `src/Nivara.Extensions/Silk/SilkLauncher.cs` | Low - additive public static method + existing impl reuse |
| GPU parity tests | `tests/Nivara.Tests/Gpu/SilkElementaryTorchParityTests.cs` | Low - additive tests |
| Runners (if B2) | `SilkSmolLMGpuRunner*.cs`, `SilkQwenGpuRunner*.cs`, possibly `SilkLoraDecodeOps.cs` | Medium/High - format dispatch plumbing, no F16 consumer to validate |
| Docs/pins | `docs/` only if doc citations/counts change | Low - check DocsCoveragePins if docs touched |

No public API outside `Nivara.Extensions` Silk surface; no core Nivara changes. Existing f32/bf16 fused path must remain unchanged.

## Verification

- [ ] `dotnet build Nivara.slnx -c Release` (before commit)
- [ ] Targeted GPU parity tests for GemmBiasRope (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GemmBiasRope"`
- [ ] If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] Confirm no behavior change for existing f32/bf16 no-LoRA aligned path (existing tests cover).

## Planned commits

1. `docs: plan #1548 GemmBiasRope deferred variants` — this file.
2. `feat(silk): add GemmBiasRope F16 kernel and launcher` — kernel const + OpenCL kernel + launcher wrapper (if B1/B2 chosen).
3. `test(gpu): add GemmBiasRope F16 parity coverage` — parity tests.
4. Optional runner wiring commit if B2 chosen.
5. `docs: remove TODO.md — plan executed` — after G2 clears.

## GitHub issues log

- [ ] #1548 — Silk: GemmBiasRope F16/act variants and LoRA-composed follow-up (this plan)

## G1 decisions / red flags (must clear before implementation)

1. **Runner wiring scope (B1/B2/B3):** Issue AC requires "parity tests and runner wiring" for any missing variant added. There is no current F16 weight consumer in SmolLM/Qwen runners; runner wiring means format-dispatch plumbing with medium blast radius. Which option do you want?
2. **Act-epilogue RoPE:** confirm evaluation-only is sufficient (no code) given no Q/K activation+RoPE consumer exists.
3. **LoRA-composed RoPE:** confirm evaluation-only/deferred-pending-profiling is sufficient (no code) given no profiling evidence.

*Do not implement until human clears G1.*

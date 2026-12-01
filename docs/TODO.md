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

## Proposed changes (G1 cleared by human)

**Decisions:** B2 (F16 full AC + runner wiring), LoRA-composed RoPE implemented, Bf16Act RoPE implemented (act-epilogue interpreted as activation-level BF16 storage, `*Bf16Act` pattern). Deviations from issue gates are explicit: LoRA-composed has no profiling evidence; Bf16Act added without a demonstrated activation-level BF16 Q/K consumer. Behavior for existing f32/bf16 no-LoRA aligned path must not change.

### A. F16 GemmBiasRope variant (kernel + launcher + tests + runner wiring)

1. **`SilkKernels.cs`**: add `GemmBiasRopeF16 = "gemm_row4_bias_rope_f16"`; add to `AllKernelNames`; add `__kernel void gemm_row4_bias_rope_f16(...)` mirroring bf16 variant but using `GEMM_ROW4_ACCUMULATE_F16` and `ushort* b`.
2. **`SilkLauncher.cs`**: add `GemmBiasRopeF16(...)` wrapper calling `GemmBiasRopeImpl` with `SilkKernels.GemmBiasRopeF16`.
3. **Tests**: extend `AssertGemmBiasRopeMatchesCpu` / add F16 parity cases in `tests/Nivara.Tests/Gpu/SilkElementaryTorchParityTests.cs` (bias/no-bias/GQA). Add F16 conversion helpers as needed.
4. **Runner wiring (B2)**: add F16 weight-format dispatch through SmolLM/Qwen runners and shared ops where bf16/f32 is selected. Minimal shape: `bool f16Weights` (or equivalent) alongside `bf16Weights`, F16 weight loading path, Gemm/GemmBias/GemmSwiGlu/Gather/RmsNormLmHead dispatch, and ProjectQkvPrefill GemmBiasRopeF16 selection. Touch `SilkLoraDecodeOps` if it takes bf16Weights.

### B. Bf16Act GemmBiasRope variant

1. **`SilkKernels.cs`**: add `GemmBiasRopeBf16Act` const and kernel (A/C BF16 storage, B BF16 weights, bias+RoPE epilogue) following existing Bf16Act patterns.
2. **`SilkLauncher.cs`**: add launcher wrapper.
3. **Tests**: parity coverage for Bf16Act RoPE path.
4. **Runner wiring**: only where activation-level BF16 Q/K prefill path exists; otherwise kernel+launcher+tests with documented no-consumer status.

### C. LoRA-composed RoPE epilogue

1. Add fused kernel/launcher path that composes base Q/K GEMM + LoRA delta + bias + RoPE when Q/K LoRA is active and shape is aligned. Fallback remains `GemmWithLora + RotaryQkBias`.
2. Wire SmolLM/Qwen `ProjectQkvPrefill` to use fused path when eligible.
3. Add parity tests covering LoRA-active fused path vs fallback/reference.

## Blast radius

| Area | Files | Risk |
|---|---|---|
| Kernel source | `src/Nivara.Extensions/Silk/SilkKernels.cs` | Medium - additive kernels; must not change existing f32/bf16/bf16act kernels |
| Launcher | `src/Nivara.Extensions/Silk/SilkLauncher.cs` | Low/Medium - additive wrappers |
| Runners | `SilkSmolLMGpuRunner*.cs`, `SilkQwenGpuRunner*.cs`, `SilkLoraDecodeOps.cs` | High - format dispatch + LoRA-composed QKV prefill path; no F16 consumer to validate end-to-end |
| GPU tests | `tests/Nivara.Tests/Gpu/SilkElementaryTorchParityTests.cs` (+ possibly others) | Low - additive tests |
| Docs/pins | `docs/` if touched | Low - check DocsCoveragePins |

Existing f32/bf16 no-LoRA aligned path must remain unchanged (AC).

## Verification

- [ ] `dotnet build Nivara.slnx -c Release`
- [ ] Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GemmBiasRope|FullyQualifiedName~ProjectQkvPrefill|FullyQualifiedName~LoRA"`
- [ ] If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] Confirm no behavior change for existing f32/bf16 no-LoRA aligned path.

## Planned commits

1. `docs: plan #1548 GemmBiasRope deferred variants` — done.
2. `docs: record #1548 G1 scope decisions` — this update.
3. `feat(silk): add GemmBiasRope F16/Bf16Act kernels and launchers`
4. `feat(silk): wire F16 weight dispatch in SmolLM/Qwen runners`
5. `feat(silk): add LoRA-composed Q/K GemmBiasRope path`
6. `test(gpu): add GemmBiasRope F16/Bf16Act/LoRA parity coverage`
7. Fixups as needed.
8. `docs: remove TODO.md — plan executed` — after G2 clears.

## GitHub issues log

- [ ] #1548 — Silk: GemmBiasRope F16/act variants and LoRA-composed follow-up (this plan)

## G1 decisions / red flags (CLEARED)

1. **F16 scope (B2, cleared):** full AC including runner wiring. Human confirmed.
2. **Act-epilogue RoPE (cleared):** implement Bf16Act GemmBiasRope variant (activation-level BF16 storage). Human confirmed; deviation from issue's "evaluate only if consumer exists" gate noted.
3. **LoRA-composed RoPE (cleared):** implement now despite missing profiling evidence. Human confirmed; deviation noted.

*G1 cleared - implementation may proceed.*

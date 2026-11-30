# TODO: #1553 Silk bf16/int8 LoRA-aware decode composition before INT4

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1553 (OPEN, follow-up from #1545/#1544).

LoRA-aware decode currently assumes fp32/BF16-compatible composition and throws `NotSupportedException` for INT8 base-weight LoRA-active decode paths in shared fused composition helpers (`SilkLoraDecodeOps.DecodeOproj`, `MlpBlock`). BF16+LoRA composition exists in code paths but lacks parity coverage through the production `SilkLoraDecodeOps` API. QKV+RoPE fusion is disabled when any LoRA is present. There is no capability matrix documenting supported/fallback/unsupported combinations.

Before INT4 quantization, LoRA+quantized decode semantics must be settled: no silent wrong math.

## Decisions (user-confirmed)

1. **Gemm delegate should be int8-aware.** Base-matmul abstraction must handle int8 block-quantized weights (weight + scale + numBlocks) as well as f32/bf16.
2. **QKV+RoPE fusion should work for LoRA as well.** Preserve RoPE correctness: Q/K LoRA deltas must be rotated like base Q/K; V delta is not rotated.
3. **BF16 gaps should be fixed.** BF16+LoRA decode paths covered by parity tests for touched fusions.
4. **Capability matrix should capture LoRA-active DecodeOproj 2-step attention when flash-decode is On.** Matrix documents supported/composed/fallback/unsupported behavior.
5. **Matrix/tests should test both SmolLM and Qwen.**

User note: "int8 Gemm/kernel addition would be highly rewarding if its not there."

## Grounding (G1)

- Code-memory/code inspection:
  - `SilkLoraDecodeOps` (`src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs:9-283`): `GemmWithLora`, `AddLoraDelta`, `RmsNormGemvWithLora`, `DecodeOproj`, `MlpBlock`. INT8+LoRA throws at `DecodeOproj:132`, `MlpBlock:217`.
  - Runners: `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs` delegate DecodeOproj/MlpBlock to `SilkLoraDecodeOps`; `TryRmsNormGemvQkvRope` returns false if any LoRA active (SmolLM:1053, Qwen:1086). SmolLM `useSubgroupSwiGlu:false`, Qwen `true`.
  - Gemm delegate today: `Action<nint,nint,nint,int,int,int>`; runner `Gemm` dispatches only bf16/f32 (SmolLM:914-918). INT8 weights are block-quantized (`SilkInt8Quantizer.BlockSize`, weight+scale+numBlocks). No-LoRA int8 uses specialized kernels (`GemmGemvAddSubgroupInt8`, `RmsNormGemvSwiGluSubgroupInt8`, `RmsNormGemv*Int8*Rope`, `RmsNormLmHeadInt8`).
  - Existing parity tests: `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` - f32 only, manually composes kernels, does not exercise `SilkLoraDecodeOps` API; no bf16/int8.
- Silent-wrong-math audit finding: int8Weights + LoRA-active QKV reaches `RmsNormGemv` LoRA overload -> `SilkLoraDecodeOps.RmsNormGemvWithLora` -> runner f32/bf16 `Gemm` delegate. For int8 base weights this is wrong. Same shape risk in any GemmWithLora call through f32/bf16-only delegate. Must be guarded/fixed before enabling int8+LoRA composition.
- Microsoft Learn grounding: not required for OpenCL kernel composition semantics; relevant .NET/BCL behavior is stable. No new .NET tensor API assumptions.

## Blast radius

- **Core composition**: `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` (API shape change for format-aware base gemm; DecodeOproj/MlpBlock/QKV composition behavior).
- **Runners**: `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs` (Gemm delegate/dispatch, TryRmsNormGemvQkvRope LoRA path, DecodeOproj/MlpBlock call sites, int8+LoRA guards).
- **Kernels/Launcher**: `src/Nivara.Extensions/Silk/SilkKernels.cs`, `SilkLauncher.cs`, and OpenCL kernel sources under Silk if int8 Gemm/GemvScaledAdd kernels are missing (expected rewarding per user). Need to confirm existing int8 primitives before adding.
- **Tests**: `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` extended; possibly new test files for bf16/int8/QKV+RoPE capability coverage.
- **Docs**: `docs/SILK.md` capability matrix section; `docs/TODO.md` lifecycle. DocsCoveragePins revision only if gated doc/citation counts change (check before PR).
- **Not in scope**: INT4 quantization, trainer backward-path int8, unrelated model runners.

## Proposed changes

### A. Format-aware base matmul abstraction (Decision 1)

- Replace `Action<nint,nint,nint,int,int,int> gemm` in `SilkLoraDecodeOps` with a format-aware abstraction that can execute base projection for f32, bf16, and int8 block-quantized weights. Shape to evaluate:
  - A delegate/object carrying `Gemm(...)` plus int8 metadata/alternate path, or
  - `Gemm` that accepts weight-format descriptor (weight, scale, numBlocks, format).
- Keep LoRA A/B in fp32. LoRA delta uses existing `Gemm`/`GemmGemvScaledAdd`/`GemmScaledAdd` fp32 path.
- Update SmolLM/Qwen Gemm dispatch and all SilkLoraDecodeOps call sites.
- Audit all int8+LoRA call paths for silent wrong math: RmsNormGemvWithLora, GemmWithLora, prefill QKV projection, DecodeOproj, MlpBlock. Add explicit guard or correct composition.

### B. INT8+LoRA decode composition (Decision 1, issue AC)

- DecodeOproj: base int8 fused/decomposed path + fp32 LoRA delta into fp32 output. Reuse existing `DecodeGqaAttention` + `GemmGemvAddSubgroupInt8` base+residual where possible, then `AddLoraDelta` (fp32) on context output. Need int8 base projection that writes fp32 output compatible with residual add; confirm kernel signatures.
- MLP: gate/up pre-SwiGLU deltas require normed/pre-swiglu buffers (already present in LoRA-active MLP path). Down delta linear after MLP. For int8 base weights, use int8 RmsNormGemvSwiGlu*/int8 down GemvAddSubgroup equivalents for the no-gate/up-LoRA case; for gate/up LoRA, normed + int8 base gemm + fp32 delta before SwiGLU.
- Add missing int8 Gemm/GemvScaledAdd kernels if needed for composition; keep specialized and justified by profiling/need. User indicated this is highly rewarding if missing.

### C. QKV+RoPE LoRA-aware fusion (Decision 2)

- Extend `TryRmsNormGemvQkvRope` / add LoRA-aware composition path. For any LoRA active:
  - RmsNorm once to normed buffer (reuse existing `normed` workspace).
  - Compute base Q,K,V projections in weight format (f32/bf16/int8). For Q/K, apply RoPE as today.
  - Apply LoRA deltas: Q/K deltas computed on normed, then RoPE applied to delta output before adding to Q/K; V delta added directly. Alternatively compose in a way mathematically equivalent to RoPE(base+delta)=RoPE(base)+RoPE(delta).
  - Ensure no-LoRA fast path unchanged.
- Cover LoRA-active Q/K/V combinations; at minimum all-QKV-LoRA and partial cases touched by tests.

### D. BF16 parity coverage (Decision 3)

- Add bf16+LoRA parity tests exercising `SilkLoraDecodeOps` API (or runner-equivalent composition) for DecodeOproj LoRA-active, MLP down-only LoRA, MLP gate+up+down LoRA, QKV+RoPE LoRA-active.
- Fix any bf16 selection/dispatch gaps found.

### E. Capability matrix (Decision 4, 5)

- Document in `docs/SILK.md` (new section near existing LoRA decode fusion notes). Matrix covers SmolLM and Qwen: f32/bf16/int8 x DecodeOproj/MLP/QKV+RoPE x no-LoRA/LoRA-active x subgroup/flash-decode interactions. 
- Explicit note: LoRA-active DecodeOproj with `flashDecodeMode == On` uses 2-step flash-decode attention to preserve `contextScratch`, then base oproj+residual + fp32 LoRA delta (composed, not single-pass fused).
- Document unsupported/fallback cells explicitly with "no silent wrong math" rule.

## Verification steps

- Targeted GPU parity tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkGemmScaledAddTests"`.
- Add/extend tests for bf16+LoRA, int8+LoRA supported/fallback behavior, QKV+RoPE LoRA parity, both SmolLM and Qwen.
- Unsupported cells: assert explicit `NotSupportedException` with clear message, not wrong math.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- If docs changed: check DocsCoveragePins / snippet gate as needed (`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` may be long - ask before running).
- Profiling before adding specialized kernels: capture dispatch/profile data for LoRA-enabled SmolLM/Qwen decode before/after; do not add kernel explosion without profiling signal. (Human-run if long; record artefacts.)

## Planned commits

1. `docs: plan #1553 bf16/int8 LoRA-aware decode composition`
2. `fix(silk): make LoRA base GEMM dispatch format-aware and guard int8+LoRA paths`
3. `feat(silk): add int8 LoRA-aware decode composition for SmolLM/Qwen` (or split by DecodeOproj/MLP/QKV if large)
4. `feat(silk): enable LoRA-aware QKV+RoPE decode fusion`
5. `test(silk): cover bf16/int8 LoRA decode parity for SmolLM and Qwen`
6. `docs(silk): add LoRA decode capability matrix and flash-decode note`
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1553 — Silk: bf16/int8 LoRA-aware decode composition before INT4 quantization (this plan)

## Execution notes

- As each task executes, if deferred work/concerns are found outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory.
- Ask before running `dotnet test` or any long-running verification command.
- Before deleting TODO.md, run G2: review branch as a whole + against this plan. Revise DocsCoveragePins if required by doc/citation changes.
- After G2 clears and TODO removed, offer push + PR; user explicitly requested push/PR/test/fix/update flow for this task. Still report clearly before each irreversible remote action.

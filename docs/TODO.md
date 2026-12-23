# Plan: Silk INT8 block-32 prefill uses F32 buffer with INT8 kernel (issue #1975)

## GitHub issues log

- [ ] #1975 — Silk INT8 block-32 SmolLM/Qwen produces garbage on Intel Ultra 2 OpenCL (prefill buffer/dispatch mismatch)

## Problem

Real-checkpoint CPU<->Silk INT8 greedy-decode parity fails on Intel Ultra 2 / OpenCL 3.0 NEO (32.0.101.8991) for both SmolLM and Qwen, while CPU INT8 and Silk F32/BF16/flash-decode paths pass.

- SmolLM: expected first token `7042` (CPU INT8), actual `26363` (Silk INT8).
- Qwen: expected first token `576` (CPU INT8), actual `94680`.
- First generated token comes from `ForwardPrefill(prompt)` logits (`SilkSmolLMRealCheckpointParityTests.cs` / `SilkQwenRealCheckpointParityTests.cs`), so prefill output is corrupted.

Root cause (code evidence): for INT8 mode both runners store an INT8 weight (`Wq`) + F32 dequantized copy (`WqF32`) and expose `WqPrefill` as the F32 copy:
- `SilkSmolLMGpuRunner.cs:1495` `WqPrefill => (Int8 || F16) ? WqF32 : Wq` (F16-only needs F32; INT8 incorrectly also returns F32)
- `SilkQwenGpuRunner.cs:2058` `WqPrefill => WqF32 != 0 ? WqF32 : Wq` (returns F32 whenever a dequant copy exists, so INT8 and INT4)

Prefill matmul sites pass `w.*Prefill` into `GemmWithLora`/`GemmBase` (`SilkSmolLMGpuRunner.cs:296,307,308,319,404,414,415,425,478,488,489,499,807,817,818,828,1007,1025,1032,1033,...`; `SilkQwenGpuRunner.cs:550,561,562,573,649,659,660,670,749,759,760,770,1212,1222,1233,1233,1416,1432,1438,1439,...`). `GemmBase` dispatches by mode flag (`int8Weights==true` => `GemmInt8/GemmGemvInt8`; `int4Weights==true` => INT4). The F32 buffer is therefore interpreted as INT8/INT4 weight bytes. Garbage.

Not the cause: quantization/layout. `SilkInt8Quantizer` delegates to `Int8Block32Quantizer` (same `SilkInt8Block32 v1` format as CPU `LlamaForCausalLM.QuantizeWeightsToInt8()` / `Int8Block32Weight`). Kernel layout matches (`gemm_gemv_int8` / `gemm_int8` read `[inDim,outDim]` weights and `[outDim,numBlocks]` scales). Decode fused GEMV already uses the correct INT8 buffer (`w.Wq`, `w.WqScale`).

## Grounding (G1)

- Codebase-grounded (code-memory MCP symbol/relationship navigation + source read). No new .NET Tensor/BFloat16 API usage; fix is internal Silk buffer-selection/dispatch.
- Microsoft-learn grounding: not applicable to this OpenCL-kernel/buffer-selection bug (no new BCL tensor API). Confirmed behavior by source evidence instead.
- Blast radius is limited to Silk prefill weight selection in the two runners (see below). No public API shape change.

## Proposed changes

1. **Separate "matmul prefill weight" from "fused-rope/bias prefill weight".**
   - GemmWithLora/GemmBase supports INT8/INT4/BF16/F32 kernels (selects by mode flag) => must receive the mode-native matmul weight: `Wq` for INT8/INT4/BF16/F32; `WqF32` only for the F16-only fallback (GemmBase has no F16 matmul branch and F16-only prefill is intentionally dequantized to F32).
   - GemmBias/GemmBiasRope/GemmBiasRopeBf16/GemmBiasRopeF16 have NO INT8/INT4 variant => must continue receiving the F32/BF16/F16 buffer matching the selected fused kernel. This is the existing working behavior for INT8+F32 fused rope.
2. **SmolLM (`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`)**
   - Add explicit matmul-prefill accessors (or equivalent) per projection: use `Wq` when `Int8` or when not F16-only; use `WqF32` only when `F16 && !Int8` (F16-only F32 fallback). Keep `WqPrefill` semantics correct for GemmBias/GemmBiasRope F32 fallback.
   - Update GemmWithLora prefill call sites to pass the matmul-prefill weight (not the F32 dequant copy) for INT8/INT4. Keep fused GemmBias/GemmBiasRope calls using the F32/BF16/F16-compatible weight.
3. **Qwen (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`)**
   - Same fix. Qwen `WqPrefill` currently returns F32 whenever `WqF32 != 0`, which also makes INT4 prefill take the broken path (GemmBase dispatches INT4 kernel) — fix the same way (matmul uses native INT4/INT8 buffer; fused rope/bias keeps F32/BF16/F16-compatible buffer).
4. **Tests**
   - Existing failing real-checkpoint gates are the acceptance tests (`RealCheckpoint_Int8_GreedyDecode_CpuMatchesSilk` for SmolLM/Qwen). They are GPU+checkpoint gated (already skip cleanly where unavailable).
   - Add a small CPU-side/unit-level regression test only if a deterministic non-GPU seam exists; otherwise rely on the real-checkpoint gates + existing passing F32/BF16/flash-decode gates (do not add fake coverage).
   - Review `DocsCoveragePins` only if docs/citations change (expected: no doc/citation change).

## Blast radius

- **Code:** `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`, `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (LayerWeights prefill-weight properties + prefill GemmWithLora call sites). No kernel changes. No quantizer changes. No public API changes.
- **Callers/symbols:** Silk prefill paths in both runners (`GemmWithLora`/`GemmBase`/`ProjectQkvPrefill`/`ProjectQkLoRABiasRope`/MLP prefill). Decode fused GEMV path unchanged (already uses `Wq`/`WqScale`).
- **Risk:** F16-only prefill must keep using F32 dequant weight (GemmBase has no F16 matmul); fused GemmBiasRope must keep using F32/BF16/F16 weight matching its kernel (no INT8 rope kernel). BF16+INT8 prefill currently also suspect for GemmBias/GemmBiasRope buffer selection; fix must not worsen it.
- **Tests covering area:** `SilkSmolLMRealCheckpointParityTests`, `SilkQwenRealCheckpointParityTests` (GPU/ckpt gated; INT8 greedy fails before fix, others pass), existing Silk/SmolLM/Qwen tests.

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after code changes).
- Targeted build: `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` (and tests project build as needed).
- Targeted tests (GPU/ckpt gated, will skip if unavailable here): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMRealCheckpointParityTests|FullyQualifiedName~SilkQwenRealCheckpointParityTests"`
- Existing non-GPU Silk/SmolLM/Qwen tests as feasible (targeted) to confirm no compile/regression in non-device paths.
- If no OpenCL device/checkpoint available, report that device-gated acceptance tests were not runnable here and rely on CI/device evidence; do not claim pass.

## Planned commits

1. `docs: plan #1975 Silk INT8 prefill buffer mismatch in TODO.md`
2. `fix(silk): use native INT8/INT4 weights for SmolLM/Qwen prefill matmul`
3. (only if needed) follow-up test/docs adjustment commit(s)
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes

- One logical change per commit; no push.
- As execution proceeds, create GitHub issues immediately for any deferred concern and record in the log above.
- Human decision needed before resolving any ambiguity with non-trivial blast radius.

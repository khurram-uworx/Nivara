# Issue #2030 — Silk BF16+INT8 real-checkpoint parity gate for SmolLM/Qwen

## GitHub issues log

- [ ] #2030 — Add Silk BF16+INT8 real-checkpoint parity gate for SmolLM/Qwen (this plan)

> Reminder (iterative-work): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

PR #2031 (merged) fixed the code-side BF16+INT8/INT4 fused-prefill dispatch/buffer mismatch in `SilkSmolLMGpuRunner` / `SilkQwenGpuRunner` (fused ops use F32 kernel path when a quantized mode is active). Issue #2030 remains open for the missing acceptance criterion: no real-checkpoint BF16+INT8 greedy/prefill parity gate exists for SmolLM or Qwen Silk.

## Grounding (G1)

- Code fix is already in place (verified): fused prefill guards `bf16Weights && !int8Weights && !int4Weights` in both runners (`SilkSmolLMGpuRunner.cs:963/969/975/986/1054`, `SilkQwenGpuRunner.cs:1378/1384/1390/1403/...`); matmul uses native quantized buffer via `*MatmulPrefill` / `PrefillGemm`. No runner/session code change expected.
- Existing real-checkpoint gate pattern (`[Category("Gpu")]`, OpenCL+checkpoint gated, `Assert.Ignore` when unavailable):
  - `tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs` — has F32 greedy/prefill, BF16-native greedy, INT8 greedy, INT4 greedy/prefill, flash-decode; missing BF16+INT8.
  - `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs` — same shape; missing BF16+INT8.
- CPU reference/contract (AC 1, decided/confirmed): BF16+INT8 means "BF16-source checkpoint quantized to INT8 block-32". This is the BF16-source analogue of the existing F32+INT8 gate and is supported by existing APIs:
  - CPU: `LlamaLoader.Load<float, BFloat16>(config, bf16Tensors)` + `model.QuantizeWeightsToInt8()` (BF16-weight INT8 quantization is supported; unit proof: `tests/Nivara.Tests/AutoDiff/LlamaInt8QuantizationTests.cs::QuantizeWeightsToInt8_Bf16Weights_PrefillAndDecodeStayClose`).
  - Silk: `new SilkSmolLMSession/SilkQwenSession(ToSilkConfig(config), bf16Tensors, enableQueueProfiling: false, SilkWeightQuantization.Int8Block32, SilkFlashDecodeMode.Off, 256)` (BF16 tensor ctor converts BF16->F32 then runner quantizes; same conversion shape as existing BF16-native Open path). `Open(BF16...)` convenience overloads hardcode `None`, so ctor is required (same as existing INT8 tests).
- INT4 precedent: #2032 (closed) added INT4 greedy + prefill logits gates using CPU `QuantizeWeightsToInt4()` reference; BF16+INT8 follows the same shape.
- Contract/matrix surfaces checked (no false claim found): `samples/NivaraInference/SmolLmQwenParityMatrix.cs` parity-scope strings mention "INT8" generically (not false for BF16+INT8) but do not explicitly name BF16+INT8. `docs/SILK-PARITY.md` / `SupportMatrix.cs` treat quantization as a knob (not a precision axis). No contract-text change required to satisfy #2030; I will not widen claims without device evidence.

## Proposed changes

1. **`tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs`** — add 2 tests:
   - `RealCheckpoint_Bf16_Int8_GreedyDecode_CpuMatchesSilk()` (mirrors `RealCheckpoint_Int8_GreedyDecode_CpuMatchesSilk` but uses `LoadBf16()` + `Load<float,BFloat16>` and BF16 Silk ctor with `Int8Block32`).
   - `RealCheckpoint_Bf16_Int8_PrefillLogits_CpuMatchesSilk()` (mirrors INT4 prefill logits shape, BF16+INT8 source/ref; asserts argmax + logits close with `LogitToleranceScale`).
2. **`tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs`** — add same 2 tests (Qwen shape: `QwenTestWeights.ToSilkConfig`, `QwenHelpers` greedy, `ForwardPrefill` last-logits slice by `(promptIds.Length - 1) * vocabSize` for full-forward path as existing Qwen prefill tests do).
3. **No production code changes.** No docs/matrix/pin change expected (no new `docs/*.md`, no public API, no citation change).

## Blast radius

- New test methods only in two existing `[Category("Gpu")]` real-checkpoint parity fixtures. No production code, no public API, no package surface, no docs.
- Risk: low. Tests are checkpoint+OpenCL gated (`Assert.Ignore` when unavailable) and follow established patterns. The only real risk is a genuine BF16+INT8 parity mismatch on device (which would be signal, not a regression introduced by this change).
- Downstream/CI impact: tests are in `Category("Gpu")` so excluded from normal CI filtered runs (`Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu`).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted (user gave explicit confirmation to test): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMRealCheckpointParityTests|FullyQualifiedName~SilkQwenRealCheckpointParityTests"` (expect pass or clean ignore depending on OpenCL/checkpoint availability; record outcome honestly).
- Targeted contract gate sanity (no matrix/doc change intended): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"`.
- Device evidence (AC 3): record what this machine provides (OpenCL availability / checkpoint presence / test outcome). If not available, report clearly in PR/issue comment.

## Planned commits

1. `docs: plan #2030 BF16+INT8 real-checkpoint parity gate in TODO.md`
2. `test: add Silk BF16+INT8 real-checkpoint parity gates for SmolLM and Qwen`
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## Review notes (G2 prep)

- Confirm tests pin the BF16+INT8 case (BF16 source + Int8Block32), not F32+INT8.
- Confirm both greedy and prefill logits covered for both models (4 tests total).
- Confirm no unrelated changes; no DocsCoveragePins update needed.
- Confirm issue/PR evidence comment states device/checkpoint outcome honestly.

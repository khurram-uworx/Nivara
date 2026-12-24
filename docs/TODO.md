# Follow-ups on #2034 / PR #2036

Branch `khurram/2034`. The INT4 greedy gates already pass. These three holes were left out of that fix on purpose. The human asked to fold them into the same PR.

## GitHub issues log

- #2034 — parent bug. Not re-filed. These items are implemented here, not tracked as new issues.

## Problem

1. BF16/F16 construction does not take the INT4 path the F32 constructor now takes. SmolLM BF16/F16 constructors never assign `int4Weights` (it stays false), so `Int4Block32` is silently ignored. Qwen sets the flag, and the BF16 constructor also sets `bf16Weights = !int8Weights`, so INT4 is both "bf16 kernels" and "int4 kernels" while the layer upload only special-cases INT8. A BF16 checkpoint opened as INT4 does not quantize.
2. `UploadTInt4` is copied in `SilkSmolLMGpuRunner` and `SilkQwenGpuRunner`. The BF16/F16 path would copy it again.
3. Prefill O (and no-bias V) still go through packed `gemm_int4` via `GemmWithLora` → `GemmBase`, while Q/K/MLP and the LM head use an F32 kernel on the dequantized copy. Two numeric paths for one forward.

## Proposed changes

### Shared upload

Add `SilkInt4Quantizer.Upload(SilkRuntime, ReadOnlySpan<float> transposed, int inDim)` returning `(Packed, Scale, Dequantized)`. Both F32 `UploadTInt4` methods become a call to it. BF16/F16 widen the transposed checkpoint to float, then call the same method. One quantize/dequant/upload implementation.

### BF16/F16 INT4 construction

- Assign `int4Weights` in every constructor that accepts `SilkWeightQuantization`.
- When INT4 is selected, `bf16Weights` and `f16Weights` are false. Decode and gather must not treat the widened float tables as BF16/F16. Norm weights stay widened floats, as they already do for INT8.
- Layer constructors set `Int4 = owner.int4Weights`. Without that, `W*Prefill` does not select the dequant buffer on SmolLM.
- Projection upload uses the shared helper. `W*F32` is the dequantized payload, same as the F32 constructor.
- Embedding gather stays the widened original row (CPU `CopyEmbeddingRow` does not use `EmbedInt4`). The LM-head transpose is the dequantized INT4 payload. Packed buffers feed decode.

### One prefill numeric path

`*MatmulPrefill` returns the dequantized F32 buffer when `Int4` is set. `GemmWithLora`, on the no-LoRA INT4 path, runs `SilkLauncher.Gemm` on that buffer instead of `GemmBase` / `gemm_int4`. Decode launchers are unchanged. LoRA + INT4 stays unsupported.

### Test

GPU test, tiny SmolLM and Qwen configs (1 layer, small even dims, short max position). Same widened values as float tensors and as BF16 tensors. `Int4Block32` prefill logits must match across the two constructors (scaled residual `1e-3`). That fails today because the BF16 constructor never quantizes. Re-run the existing F32 real-checkpoint INT4 gates after the prefill path change, because O moves off `gemm_int4`.

## Verification

Targeted GPU tests only. No full suite.

1. Build the test project, Release.
2. `SilkInt4KernelParityTests` still passes (kernels unchanged).
3. New BF16-constructor parity test passes.
4. `RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk` still passes for SmolLM and Qwen.
5. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

## Planned commits

1. `docs: plan #2034 INT4 upload follow-ups in TODO.md`
2. `refactor(silk): share INT4 pack and dequant upload`
3. `fix(silk): quantize BF16/F16 checkpoints when INT4 is requested`
4. `fix(silk): run INT4 prefill matmuls on the dequantized copy`
5. `test: pin BF16 INT4 construction against the F32 INT4 session`
6. `docs: remove TODO.md — plan executed`

## Blast radius

- `SilkInt4Quantizer` — new upload helper. Callers are the two runners.
- Runner constructors and `LayerWeights` for float, BF16, and Half. INT8 and unquantized branches stay as they are.
- `*MatmulPrefill` and `GemmWithLora` in both runners. Decode GEMV / LM-head launchers are not edited.
- Tests: new GPU fixture plus the existing INT4 checkpoint gates as the regression check.
- Public API: none. No `DocsCoveragePins` move.

## Grounding notes

Filled in after the plan commit, before implementation.

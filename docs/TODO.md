# TODO: Issue #1684 — Wire INT8 quantization into SilkLlamaLoRATrainer / NivaraFineTuning ft-lora

## Problem

`SilkWeightQuantization.Int8Block32` is wired for Qwen/SmolLM Silk inference sessions (`SilkQwenSession` / `SilkSmolLMSession`, and their runners) but not for the Silk LoRA fine-tuning path (`SilkLlamaLoRATrainer` / NivaraFineTuning `ft-lora`). This prevents measuring/using INT8-quantized frozen base weights during Silk training.

Evidence (issue #1684): inference reads `NIVARA_QUANT_INT8` and selects `Int8Block32`; training has no quant option. Smoke: Qwen 0.5B Silk native ~2.65s/step; INT8 eval was slower on that iGPU (95.4s vs 24.0s) — training impact unknown.

Constraint (user/issue): expose all knobs, good or bad; implementation may not be very performant. Behavior must be explicit (no silent fallback). Record quantization mode in run reports/provenance.

## Grounding (G1) / facts

- Inference reference pattern:
  - `src/Nivara.Extensions/Silk/SilkWeightQuantization.cs` — `None | Int8Block32`.
  - `src/Nivara.Extensions/Silk/SilkQwenSession.cs` / `SilkSmolLMSession.cs` — ctor takes `SilkWeightQuantization` (default None) and honors `NIVARA_QUANT_INT8` env hook when `None`; passes to runner.
  - `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` / `SilkSmolLMGpuRunner*.cs` — `int8Weights = quantization == Int8Block32`; quantizes weights via `SilkInt8Quantizer` (`Int8Block32Quantizer`), stores int8+scale+numBlocks; dispatches `GemmInt8` / `SilkLoraDecodeOps.GemmWithLora(..., int8Weights)`.
  - `src/Nivara.Extensions/Silk/SilkLauncher.cs` exposes `GemmInt8(...)` and `RmsNormGemvSwiGluInt8(...)` (GEMV) but **no** `GemmNtInt8`/residual INT8 variant and no batched INT8 SwiGLU.
  - `src/Nivara/AutoDiff/Nn/Int8Block32Quantizer.cs` — block-32, transposed `[in,out]` layout, `Quantize`/`QuantizeFromCheckpoint`.
- Trainer today (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs`):
  - `Options` record (positional) — no quantization. Ctor allocates float-only buffers.
  - `UploadBaseWeights(Dictionary<string,(float[] Data,int[] Shape)>)` uploads float `nint` buffers (raw + transposed) for tokEmb/finalNorm/Q/K/V/O/Gate/Up/Down (+ optional QKV bias); attaches LoRA.
  - Forward: `GemmWithLora` -> `SilkLauncher.Gemm`/fused GEMV-LoRA/`GemmScaledAdd`; no-LoRA gate/up uses `GemmSwiGlu` (float, fused).
  - Backward: `BackwardLinearWithLora` computes base dx via `GemmNt`/`GemmNtResidual` with base weight (frozen; grads flow through to LoRA inputs) and uses `GemmSwiGluBackward` with base gate/up weights. LoRA grads/Adam are F32.
- NivaraFineTuning (`samples/NivaraFineTuning/Program.cs`): `RunFtLoraSilk` builds `Options` (no quant), constructs trainer, `UploadBaseWeights(tensors)`, trains/evals, writes `LoraSftRunReport`. CLI (`CliArgs`/ParseArgs) has no quant knob. `LoraSftRunReport.cs` has no quant field. `SupportMatrix.cs` documents precision but not quantization.
- Tests touching trainer: `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (synthetic + real-checkpoint smokes, GPU-gated).

## Proposed changes

### A. `SilkLlamaLoRATrainer` (src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs)
1. Add `SilkWeightQuantization Quantization = SilkWeightQuantization.None` as final defaulted parameter of `Options` record (explicit knob). Store resolved quantization on trainer (property) after applying env hook.
2. Env hook: when resolved quantization is `None`, honor `NIVARA_QUANT_INT8` (`"1"` or `"true"`, case-insensitive) -> `Int8Block32` (mirrors session pattern). Resolve once in ctor; no silent fallback for unknown values.
3. Validate quantization value explicitly (`ArgumentOutOfRangeException` on unsupported).
4. Add INT8 storage for base projection weights (Q/K/V/O/Gate/Up/Down): per-weight `nint` int8 buffer + scale buffer + numBlocks (and keep float handle unused/null/zero as appropriate). Norms/biases stay float. tokEmb: keep float for gather/norm paths as today (trainer uses `Gather`/`RmsNorm`/`Gemm` for lm head); quantize projection matmul weights only (the ones going through Gemm/GemmNt/GemmSwiGlu) — explicit, minimal.
5. `UploadBaseWeights` / upload helpers: when INT8, quantize transposed weight matrix with `SilkInt8Quantizer.Quantize` (layout matches existing transposed upload) and upload int8+scales; record numBlocks. When None, current float path unchanged.
6. Forward `GemmWithLora`: when INT8 active, dispatch base matmul via `GemmInt8` (rows x in x out, numBlocks); LoRA delta stays F32. No-LoRA GEMV fast path currently uses `GemmGemvLora` only when lora != null; for INT8 no-lora case use `GemmInt8` (or GEMV int8 equivalent if appropriate) — explicit.
7. Fused gate/up no-LoRA forward (`GemmSwiGlu` float kernel, batched): no batched INT8 SwiGLU kernel. Explicit dequantize-to-scratch-float then call existing float `GemmSwiGlu` (or decompose into two INT8 GEMMs + SwiGlu) — marked/documented as non-performant explicit path (NOT a silent fallback to "float mode"; only the matmul inputs are materialized). 
8. Backward `BackwardLinearWithLora` / `GemmSwiGluBackward`: no `GemmNtInt8`. Explicitly dequantize quantized base weight into scratch float buffer, then use existing float `GemmNt`/`GemmNtResidual`/`GemmSwiGluBackward`. This keeps LoRA gradient correctness; perf caveat documented. No silent fallback.
9. Add scratch buffer(s) for dequantization sized to max weight; free on Dispose. Keep LoRA/optimizer buffers F32.
10. Expose resolved quantization for reporting (`public SilkWeightQuantization Quantization { get; }` or similar).

### B. NivaraFineTuning (samples/NivaraFineTuning)
1. `Program.cs` `CliArgs`: add quantization knob (e.g. `QuantInt8` bool or `Quantization` string; prefer explicit `--quant-int8` flag plus env hook parity) — explicit, default off.
2. Parse args: `--quant-int8` (and optionally `--quantization none|int8-block32`); validate; no silent fallback. Print resolved quantization.
3. `RunFtLoraSilk`: pass quantization to `SilkLlamaLoRATrainer.Options` and print it. If `NIVARA_QUANT_INT8` env set, honor as hook (trainer also honors; but surface resolved value in report). For non-Silk/CPU ft-lora: if quant requested, fail loudly (unsupported) rather than silently ignoring.
4. `LoraSftRunReport.cs`: add `Quantization`/`WeightQuantization` field serialized to JSON+md; set in Silk run report (and CPU report as `none`/explicit).
5. `SupportMatrix.cs` / help text: mention `--quant-int8` / `NIVARA_QUANT_INT8` for Silk ft-lora (explicit opt-in, device-dependent, may be slower on some iGPUs; no silent fallback).

### C. Docs/tests
1. Update/extend GPU-gated trainer parity test to cover INT8 quantized path (small synthetic smoke: forward/loss/grad sanity vs float or loss finite + step runs) — GPU-gated/Explicit consistent with existing tests.
2. Record perf caveat in docs/report text (device-specific; INT8 may be slower on some iGPUs).

## Blast radius

- `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` — public `Options` record signature (defaulted param appended; source-compatible for named args, but public API surface changes) and new public property; internal weight storage/dispatch. Affects Silk LoRA training only.
- `samples/NivaraFineTuning/Program.cs`, `LoraSftRunReport.cs`, `SupportMatrix.cs` — CLI/report surface.
- `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs` (GPU-gated) — add/adjust smoke.
- Public API: `Nivara.Extensions` public API surface changes for `SilkLlamaLoRATrainer.Options` ctor/property; will require PublicAPI update / pack validation check and possibly ApiCompat suppression only if needed (prefer updating tracked API). Core unchanged.
- No change to inference sessions/runners, no change to CPU training path behavior (except explicit rejection if quant requested where unsupported).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkLlamaLoRATrainerParityTests"` (GPU-gated; may skip on machines without OpenCL — record outcome).
- Build: `dotnet build Nivara.slnx -c Release`.
- Pack validation (both): `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` if public API changed.
- Manual smoke (human/agent when confirmed): small Silk Qwen ft-lora run with `--silk --quant-int8` (or env) confirming seconds/step + loss sanity and report records quantization; note device/perf caveat.

## Planned commits

1. `docs: plan #1684 Silk trainer INT8 quantization knob`
2. `feat: add INT8 quantization option to SilkLlamaLoRATrainer`
3. `feat: surface INT8 quant knob in ft-lora CLI and report`
4. `test: cover Silk trainer INT8 quantization smoke path` (and any doc/support-matrix touch)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1684 — wire INT8 quantization into SilkLlamaLoRATrainer / NivaraFineTuning ft-lora (this task)

## Risks / decisions / red flags

- No `GemmNtInt8` / batched INT8 SwiGLU kernel exists. Plan uses explicit dequantize-to-scratch-float for backward base-weight matmuls and fused gate/up forward when quantized (correctness-preserving, not performant). This is deliberate given "knobs good or bad / may not be very performant" and avoids silent fallback; perf caveat documented. (If you prefer adding kernels instead, say so before implementation.)
- Public API change to `SilkLlamaLoRATrainer.Options` (defaulted record param) — needs PublicAPI/pack validation handling.
- CPU ft-lora quant request: plan is to fail loudly (unsupported) to honor "no silent fallback".
- INT8 may be slower on some iGPUs (known from issue) — documented, not blocked.

## G1 decision (human confirmed)
- User chose: "add that" (add missing INT8 kernels) rather than dequant-scratch-only.
- Concrete: add GemmNtInt8 / GemmNtResidualInt8 kernels + launcher methods for backward base-weight dx path; keep explicit dequant-scratch for batched fused GemmSwiGlu/GemmSwiGluBackward (no batched INT8 SwiGLU kernel exists) — documented, no silent fallback.

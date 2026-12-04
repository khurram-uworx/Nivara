# NivaraInference: philosophy contract, precision/Silk semantics cleanup

## Problem

NivaraInference is an inference showcase, but its training-adjacent demo modes (`modernbert train-head`, `laya train`, `qwen distill`) have inconsistent precision/Silk semantics:

- `modernbert train-head` and `laya train` hardcode F32 dispatch but `ConsumesNarrow` allows narrow precisions, so narrow flags can be silently ignored (`samples/NivaraInference/Program.cs`).
- `qwen distill` currently rejects `native` and Silk+`bf16` with an overly conservative guard claiming gradients require widened F32 (`Program.cs` guard around distill). In reality, Qwen is teacher inference-only; only the tiny student/baseline train in F32 inside `GradientUtils.Grad()` (`samples/NivaraInference/Qwen.cs`). The CPU distill path also hardcodes `LlamaLoader.LoadModel<float,float>` and F32 dispatch.
- README lacks an upfront Philosophy/Overview section documenting the sample's boundaries and knob semantics, making future drift likely.

## Decisions (confirmed by human)

- NivaraInference is inference-first. Precision and `--silk` are inference knobs.
- Training demos are close showcases only; do not pollute NivaraInference with more training workflows. NivaraFineTuning owns training recipes/policy (separate scope).
- Precision flag applies to inference only. Heads/distilled training artifacts always remain F32 regardless of precision flag passed/used.
- If `--silk` is specified, inference/forward passes in the selected mode use Silk. Training may remain CPU where no Silk training path exists, but inference must not silently fall back to CPU.
- Qwen does not support f16. For Qwen distillation, `f32`, `bf16`, and `native` should work for teacher inference on both CPU and Silk; `fp16` remains rejected. Student/baseline remain F32.

## Proposed changes

### 1. README Philosophy/Overview

Add `## Philosophy / Overview` near top of `samples/NivaraInference/README.md` (before `## Quick start`) documenting:
- Inference-first showcase; knobs apply to inference paths.
- Training demos (`modernbert train-head`, `laya train`, `qwen distill`) are narrow showcases; new training workflows go to `samples/NivaraFineTuning/`.
- Precision controls inference, not training artifacts. Heads/student always F32. Qwen distill teacher supports `f32|bf16|native` (CPU/Silk), `fp16` rejected.
- `--silk` means inference uses Silk; training may stay CPU but inference must not silently fall back.
- No kitchen-sink growth.

Update stale README text:
- Quick start: remove "F32-only; gradients" for qwen distill; show bf16/native as valid teacher-inference options.
- Argument validation: replace "qwen distill rejects it (gradients need widened F32...)" with new contract; clarify train-head/train precision flag is inference-only / F32 training artifact.

### 2. Program.cs validation/dispatch

- **Qwen distill guard**: remove overly conservative block that rejects `native || (useSilk && bf16)`. Keep `fp16` rejection for Qwen. Allow `f32|bf16|native` for distill.
- **ConsumesNarrow / silkNarrowModel**: allow Qwen distill to consume narrow precision for teacher inference (bf16/native). Ensure `silkNarrowModel` includes qwen distill for bf16/native where Silk path exists.
- **Narrow-precision rejection message**: update "bf16 supports only the 'benchmark' mode; tools/distill run F32 or native" to reflect distill support.
- **Dispatch**: 
  - CPU distill: `native -> Qwen.RunDistill<float,BFloat16>(tensorsBf16,...)`, `bf16 -> Qwen.RunDistill<BFloat16,BFloat16>(tensorsBf16,...)`, `f32 -> Qwen.RunDistill<float,float>(F32(),...)`.
  - Silk distill: `native || bf16 -> Qwen.RunDistillSilk<BFloat16>(tensorsBf16,...)`, `f32 -> Qwen.RunDistillSilk<float>(F32(),...)`.
- **modernbert train-head / laya train**: keep training artifacts F32 regardless of precision flag. Make behavior deterministic (no silent semantic mismatch). Preferred implementation: accept precision flag but always run F32 training showcase; print a clear info line when an explicitly-set non-f32 precision is ignored for training mode? Or reject? Human said "whatever flag is passed/used; thats perfect" - implement as always-F32, no rejection; add explicit info note when precision was explicitly set and differs from f32 to avoid silent surprise. Keep validation simple and do not silently route narrow tensors into F32-only training code paths unexpectedly.

### 3. Qwen.cs distill implementation

- Make `RunDistill` generic: `RunDistill<TModel,TWeight>(Dictionary<string, (TWeight[] Data, int[] Shape)> tensors, ...)` or matching existing pattern. Load teacher via `LlamaLoader.LoadModel<TModel,TWeight>`.
- Teacher remains inference-only; no `GradientUtils.Grad()` around teacher. Student/baseline remain `float` MLPs with `Adam<float>`.
- Update header/precision reporting to show actual teacher precision.
- `RunDistillSilk<T>` is already generic; confirm it accepts BF16/native tensor path as dispatched and reports precision clearly.

### 4. Tests

Update `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`:
- `QwenPrecision_Rejected`: bf16 no longer benchmark-only; native distill allowed (reaches model load / not rejected for gradient reason); fp16 still rejected for qwen distill.
- `QwenSilk_Bf16Distill_Rejected` -> becomes accepted/reaches weight load.
- Add `qwen distill --precision native` (CPU) accepted.
- Add `qwen distill --precision bf16` (CPU) accepted.
- Add `qwen distill --precision fp16` rejected.
- Add train-head/train precision cases as needed per chosen deterministic behavior.
- Keep distill flag-scope tests unchanged.

Consider small runtime/unit test only if cheap and existing pattern fits; no model-download tests.

## Blast radius

- `samples/NivaraInference/README.md` - docs only.
- `samples/NivaraInference/Program.cs` - CLI validation, precision/dispatch for qwen distill, modernbert train-head, laya train. Risk: regress existing inference mode routing. Mitigated by existing `InferenceCliArgumentTests`.
- `samples/NivaraInference/Qwen.cs` - distill CPU path becomes generic; Silk distill dispatch may change. Risk: distill behavior regression. Mitigated by targeted tests and careful review; student training remains F32.
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` - expected messages/acceptance change per new contract.

No changes to `src/Nivara` or `src/Nivara.Extensions` expected. No public API changes.

## Verification

- Ask before running tests.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- Docs changed -> `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Review DocsCoveragePins if required by branch/doc changes.
- Do not run full suite unprompted.

## Planned commits

1. `docs: plan NivaraInference inference-contract cleanup in TODO.md`
2. `docs: add NivaraInference philosophy/overview contract`
3. `fix: align NivaraInference training-demo precision and Silk semantics`
4. `test: update InferenceCliArgumentTests for training-demo precision contract`
5. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- (none yet)

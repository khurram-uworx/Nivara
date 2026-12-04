# NivaraInference: philosophy contract, precision/Silk semantics cleanup

## Problem

NivaraInference is an inference showcase, but its training-adjacent demo modes (`modernbert train-head`, `laya train`, `qwen distill`) have inconsistent precision/Silk semantics:

- `modernbert train-head` and `laya train` hardcode F32 dispatch but `ConsumesNarrow` allows narrow precisions, so narrow flags can be silently ignored (`samples/NivaraInference/Program.cs`).
- `qwen distill` currently rejects `native` and Silk+`bf16` with an overly conservative guard claiming gradients require widened F32 (`Program.cs`). In reality, Qwen is teacher inference-only; only the tiny student/baseline train in F32 inside `GradientUtils.Grad()` (`samples/NivaraInference/Qwen.cs`). The CPU distill path also hardcodes `LlamaLoader.LoadModel<float,float>` and F32 dispatch.
- README lacks an upfront Philosophy/Overview section documenting the sample's boundaries and knob semantics, making future drift likely.

## Decisions (confirmed by human)

- NivaraInference is inference-first. Precision and `--silk` are inference knobs.
- Training demos are close showcases only; do not pollute NivaraInference with more training workflows. NivaraFineTuning owns training recipes/policy (separate scope).
- **Trained artifacts always F32** (heads, distilled student/baseline). **Inference honors the switch** so users can experiment with different inference precisions/devices while training F32 artifacts.
- `modernbert train-head`: frozen encoder inference honors `--precision`/`--silk`; classification head stays F32.
- `laya train`: head stays F32; no model encoder inference in this smoke demo (synthetic hidden states), so precision has no model-inference path to switch.
- `qwen distill`: teacher inference honors `f32|bf16|native` on CPU and Silk; `fp16` rejected for Qwen. Student/baseline remain F32.
- `--silk` means inference/forward passes in the selected mode use Silk. Training may remain CPU where no Silk training path exists, but inference must not silently fall back to CPU.
- `ModernBertHeadTraining.Train` may be evolved creatively (generic/overload) to mature Nivara.Samples; keep it clean and backward-compatible in practice where cheap.

## Proposed changes

### 1. README Philosophy/Overview

Add `## Philosophy / Overview` near top of `samples/NivaraInference/README.md` (before `## Quick start`) documenting the decisions above. Update stale distill/precision/argument-validation text.

### 2. Program.cs validation/dispatch

- Qwen distill: allow `f32|bf16|native` for teacher inference on CPU/Silk; reject only `fp16`. Remove overly conservative gradient guard. Update `ConsumesNarrow`/`silkNarrowModel`/error messages. Dispatch to generic distill methods with correct tensor dtypes.
- ModernBERT train-head: honor precision/`--silk` for encoder inference; keep head F32. Plumb selected precision tensors into train-head path.
- Laya train: head always F32; no encoder inference to switch. Keep deterministic F32 behavior.
- Ensure `--silk` uses Silk for inference paths in training demos.

### 3. Qwen.cs distill implementation

- Make `RunDistill` generic over teacher `TModel,TWeight` (matching existing Qwen patterns). Load teacher via `LlamaLoader.LoadModel<TModel,TWeight>`. Teacher inference-only; student/baseline remain F32.
- `RunDistillSilk<T>` already generic; confirm BF16/native dispatch and precision reporting.

### 4. ModernBertHeadTraining / train-head wiring

- Evolve `samples/Nivara.Samples/ModernBertHeadTraining.cs` so encoder inference can run in selected precision while training F32 head. Preferred: generic `Train<TModel,TWeight>(ModernBertEncoder<TModel,TWeight> encoder, ModernBertClassificationHead<float,float> head, ...)` extracting float CLS features via `float.CreateChecked`. Add feature-based overload if useful.
- Update `samples/NivaraInference/ModernBert.TrainHead.cs` (and possibly `ModernBert.TrainHeadGpu.cs`) to load encoder in selected precision and train F32 head.
- Update docs mention in `docs/MODERNBERT.md` if needed.

### 5. Tests

Update `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` for new distill/train-head/train precision contract. Keep flag-scope tests. Add/adjust cases for Qwen distill f32/bf16/native accepted, fp16 rejected.

## Blast radius

- `samples/NivaraInference/README.md`
- `samples/NivaraInference/Program.cs`
- `samples/NivaraInference/Qwen.cs`
- `samples/NivaraInference/ModernBert.TrainHead.cs` (and possibly `ModernBert.TrainHeadGpu.cs`)
- `samples/Nivara.Samples/ModernBertHeadTraining.cs`
- `docs/MODERNBERT.md` (if signature/behavior mention changes)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`
- `docs/TODO.md`

No `src/Nivara`/`src/Nivara.Extensions` public API changes expected. Nivara.Samples is sample code being matured.

## Verification

- Ask before running tests.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests"`
- Docs changed -> `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Review DocsCoveragePins if required by branch/doc changes.
- Do not run full suite unprompted.

## Planned commits

1. `docs: plan NivaraInference inference-contract cleanup in TODO.md` (done)
2. `docs: refine TODO with confirmed inference-honors-switch contract`
3. `docs: add NivaraInference philosophy/overview contract`
4. `feat: honor inference precision in NivaraInference training showcases`
5. `test: update InferenceCliArgumentTests for training-demo precision contract`
6. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- (none yet)

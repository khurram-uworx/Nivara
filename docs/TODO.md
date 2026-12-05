# TODO: #1682 NivaraFineTuning precision knobs + support matrix/CLI guard tests

## Problem

NivaraFineTuning LoRA/ft-* precision handling is inconsistent and under-specified vs NivaraInference, and lacks the same guardrail surface.

Evidence (grounded via code-memory symbols + source read):
- `samples/NivaraFineTuning/Program.cs` accepts `--precision` only `f32|bf16` (default `f32`, help "f32 (default) or bf16"). Wired to DistilBERT train path only (`cli.Precision == "bf16"`).
- CPU LoRA training hardcodes F32 compute + BF16 base weights regardless of `--precision`: `WorklogLoraSftTrainer.TrainQwenFloatBf16/TrainSmolLMFloatBf16()` -> `Train<float, BFloat16>(...)` (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs:62-66`), called by `RunFtLora` (`Program.cs:1001-1005`).
- CPU ft-eval loads `<float,float>` (`LlamaLoader.LoadModel<float, float>(...)` at `Program.cs:1037,1520`) while ft-lora trains `<float,BFloat16>` — eval/train precision/storage mismatch.
- Silk ft-lora/ft-eval (`RunFtLoraSilk`/`RunFtEvalSilk`) have no precision knob; precision is implicit in device path.
- No NivaraInference-style support matrix, no CLI-arg guard tests, no README matrix block.

## Grounding (G1)

- Code-memory navigation: confirmed `CliArgs.Precision` (default f32), parse/validation, `TrainQwenFloatBf16/TrainSmolLMFloatBf16`, `LlamaLoader.LoadModel<TModel,TWeight>` overloads, `RunFtEval/RunFtLora/RunFtGenerate` paths, Silk trainer/session types.
- NivaraInference reference pattern read: `samples/NivaraInference/Program.cs` precision parsing/validation (`f32|bf16|fp16|native`, model-aware defaults/rejects), `samples/NivaraInference/SupportMatrix.cs` (single source of truth + RenderMarkdown), `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (DLL spawn, empty temp cwd, exit code + stderr message assertions, "reaches model load" accepted-path checks), README matrix block.
- .NET in-flux types note (skill): BFloat16/Half are in-flux; we are NOT adding new BFloat16/Half member calls, only selecting existing generic `<TModel,TWeight>` combos already supported by `LlamaLoader.LoadModel`/trainer. No new BFloat16 API surface used beyond existing generic instantiation. No microsoft-learn doc fetch needed for this specific change; existing code already compiles/uses these combos.
- Decision/risk surfaced: default/alias semantics. Chosen (consistent with user direction + inference): expose `native|f32|bf16|fp16`; for qwen/smollm ft-* `native` = BF16 storage + F32 compute (`<float,BFloat16>`, native-weights path), `f32` = full float (`<float,float>`), `bf16` = alias of native for qwen/smollm (same storage/compute shape) for CLI parity, `fp16` = parsed but rejected for SmolLM/Qwen (dropped, like inference). Global default remains `f32` (no silent behavior change); help states native recommended for qwen/smollm. DistilBERT keeps existing f32/bf16 meaning; native/fp16 on distilbert rejected with clear message unless explicitly supported (not supported now). Silk+precision: accept `native`/`bf16` alias for qwen/smollm Silk (matches native BF16-weight/F32-compute device path); reject `f32`/`fp16` on Silk ft-* with clear message unless supported (no silent widen/fallback). This is explicit, not a silent fallback.

## Blast radius

- `samples/NivaraFineTuning/Program.cs` (CliArgs, Parse, PrintHelp, RunFtLora, RunFtEval/RunFtEvalSilk, RunFtGenerate unaffected) — CLI parse/validation/dispatch/report fields.
- `samples/NivaraFineTuning/LoraSftRunReport.cs` — add resolved precision field (backward-compat JSON).
- `samples/NivaraFineTuning/SupportMatrix.cs` (new) — single source of truth + markdown.
- `samples/NivaraFineTuning/README.md` and/or `LORA-TUNING.md` — help/matrix/precision docs.
- `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs` (new) — DLL-spawn CLI guard tests.
- `tests/Nivara.Tests/FineTuning/LoraSftRunReportTests.cs` (maybe small precision-field assertion) — only if needed.
- No `src/` library changes. No public API changes.

## Planned changes

1. **CLI + validation (`Program.cs`)**
   - Parse `--precision native|f32|bf16|fp16` (accept aliases `bfloat16`, `f16/half` like inference; bare tokens not required but harmless if added).
   - Model/mode/device-aware validation + clear stderr errors (exit 1). Reject fp16 for smollm/qwen (CPU+Silk). Reject unsupported distilbert native/fp16 combos explicitly.
   - Default stays `f32` globally; banner prints resolved precision. For ft-* qwen/smollm, help recommends `--precision native`.
2. **Dispatch consistency (`Program.cs`)**
   - Add helper to resolve ft-* qwen/smollm CPU generic types from precision: native/bf16 -> `Train/Eval< float,BFloat16 >`; f32 -> `<float,float>`; fp16 rejected.
   - RunFtLora CPU: use resolved precision (replaces hardcoded TrainQwenFloatBf16/TrainSmolLMFloatBf16 call sites) and pass precision to report.
   - RunFtEval CPU: use resolved precision instead of hardcoded `<float,float>`.
   - RunFtLoraSilk/RunFtEvalSilk: validate precision (allow native/bf16 alias; reject f32/fp16 with clear "no silent fallback" message) and pass precision to report/banner.
3. **Report/provenance (`LoraSftRunReport.cs`)**
   - Add `Precision` (string?) field; include in JSON/markdown/console-facing report.
4. **Support matrix + docs**
   - New `samples/NivaraFineTuning/SupportMatrix.cs` (model family x mode x device x precision => ok/reject reason) + `RenderMarkdown()`.
   - Update `samples/NivaraFineTuning/README.md` (and LORA-TUNING.md as needed) with precision knob + matrix block / note kept in sync with guards+tests.
5. **Tests**
   - New `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs` mirroring InferenceCliArgumentTests (spawn built DLL, empty temp cwd, assert exit+stderr). Cover: bad value; qwen/smollm fp16 reject CPU+Silk for ft-lora/ft-eval; native/f32 accepted reaches model-load/checkpoint-missing point; bf16 alias accepted for qwen/smollm ft-*; distilbert existing f32/bf16; distilbert native/fp16 reject.
   - Small report test for Precision field if needed.
6. **G2 / DocsCoveragePins review** when plan completed: check whether any docs/gated-block/citation counts changed; revise pins only if actually required.

## Verification (targeted; ask-before-full-suite)

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~FineTuningCliArgumentTests|FullyQualifiedName~WorklogSftEvaluatorTests|FullyQualifiedName~LoraSftRunReportTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- If docs/gated blocks changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan #1682 NivaraFineTuning precision knobs in TODO.md`
2. `feat: add precision knob + validation/dispatch for NivaraFineTuning ft modes`
3. `feat: record precision in LoRA SFT reports and update fine-tuning docs`
4. `test: add NivaraFineTuning support matrix and CLI guard tests`
5. (`docs: remove TODO.md — plan executed` after G2 clears) + any fixup commits discovered by review

## GitHub issues log

- [ ] #1682 — NivaraFineTuning: expose precision knobs + support matrix/CLI guard tests (native/f32, drop fp16 for SmolLM/Qwen) (created for this plan)
- [ ] #1675 — existing run-of-record issue; this work unblocks clean precision-recorded Silk runs (not fixed here)

Reminder: as each task executes, if deferred work/concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here.

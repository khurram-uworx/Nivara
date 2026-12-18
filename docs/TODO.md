# Issue 1856: Normalize quantization knob naming/semantics across Inference/FineTuning/Chat

## GitHub issues log

- [ ] #1856 — Silk parity: normalize quantization knob naming/semantics across Inference/FineTuning/Chat (this plan)

## Problem

Quantization knob naming/shape/semantics drift across the three samples (source-verified):

- **NivaraChat (SmolLM/Qwen)**: `--quantization none|int8|int4` (Silk-only; non-none requires `--silk`); duplicated `ResolveQuantization` in `samples/NivaraChat/SmolLM/SmollmMode.cs:148-172` and `samples/NivaraChat/Qwen/QwenMode.cs:939-963`; options default `none` (`SmollmMode.cs:494`, `QwenMode.cs:1086`). Session-level env fallback (`NIVARA_QUANT_INT8=1|true`) promotes `None -> Int8Block32` inside `SilkSmolLMSession`/`SilkQwenSession` constructors (`src/Nivara.Extensions/Silk/SilkSmolLMSession.cs:38-44,72-78`, `SilkQwenSession.cs:53-59,88-94`). Chat README documents the env fallback (`samples/NivaraChat/README.md:636`).
- **NivaraInference**: no `--quantization` CLI knob, no `--quant-int8`. INT8 opt-in only via env `NIVARA_QUANT_INT8` (`samples/NivaraInference/Qwen.cs:48-61` `IsInt8Env/MaybeQuantizeToInt8`); CPU paths call `MaybeQuantizeToInt8` (Program.cs:4159,4736,4802,4942; Qwen.cs many sites). Silk paths construct sessions via `Silk*Session.Open(..., SilkWeightQuantization.None, ...)` (Program.cs:4278/4283/..., Qwen.cs:369/416/...) relying on session env fallback. README documents env only (`samples/NivaraInference/README.md:139`).
- **NivaraFineTuning**: `--quant-int8` boolean (+ `--no-quant-int8`) and env `NIVARA_QUANT_INT8` ORed (`samples/NivaraFineTuning/Program.cs:58,1035-1045,1280-1296`); only for `--silk ft-lora` (rejected otherwise, no silent fallback). Trainer also env-fallbacks (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:303-311`). Support matrix prose mentions quant-int8 but matrix has no quantization dimension (`samples/NivaraFineTuning/SupportMatrix.cs`).
- **Canonical domain type** already exists: `Nivara.Silk.SilkWeightQuantization` (`None|Int8Block32|Int4Block32|Q4K`) (`src/Nivara.Extensions/Silk/SilkWeightQuantization.cs`).

Drift: name/shape (`--quantization` vs `--quant-int8` vs none), value surface (int4 only in Chat), env precedence/where applied (session vs sample vs both), validation scope, duplicated resolvers, doc/matrix/test gaps.

## Decision (canonical contract)

- **Canonical CLI knob**: `--quantization <none|int8|int4>` across Chat, Inference, FineTuning.
- **Compat alias (FineTuning)**: accept `--quant-int8` as alias for `--quantization int8` and `--no-quant-int8` as alias for `--quantization none` (identical semantics). If both `--quantization` and `--quant-int8/--no-quant-int8` are explicitly provided with conflicting values, reject loudly. (FineTuning only had the bool; alias preserves compat with no drift.)
- **Env var**: `NIVARA_QUANT_INT8=1|true` is a compat fallback that promotes **unspecified** quantization to `int8`. **Explicit CLI wins** over env (including explicit `--quantization none` / `--no-quant-int8`, which defeats env). One resolver applies this once; no double-apply.
- **Validation (uniform, no silent fallback)**: invalid value -> reject listing allowed values. Non-`none` quantization requires `--silk` (and, for FineTuning, the existing `--silk ft-lora`-only restriction remains). Unsupported/contradictory combo -> reject with clear message. No silent ignore/fallback.
- **Q4K**: remains enum-only/GGUF-specific path; NOT exposed as a generic `--quantization q4k` CLI value (no runtime path exists in these samples). Documented.
- **Session/trainer env fallback**: keep library env-fallback behavior for backward compat BUT add an opt-out (`honorEnvQuantizationFallback` bool, default true) so samples that have already resolved can prevent double-promotion and make explicit-none win. Samples pass resolved value with fallback disabled.

## Proposed changes

1. **Shared resolver (single source of truth)**: add `samples/Nivara.Samples/QuantizationKnob.cs` (shared by all samples) with:
   - parse `none|int8|int4` (reject others incl q4k) with clear message
   - resolve precedence: explicit `--quantization` > `--quant-int8/--no-quant-int8` alias > `NIVARA_QUANT_INT8` env fallback > default none
   - detect conflicting explicit alias+knob
   - validate "non-none requires --silk" (and FineTuning-specific `silk ft-lora` constraint)
   - expose `ApplyInt8ToCpuModel`/helper for Inference CPU path (int8 only; int4 on CPU rejected loudly)
   Rationale: removes duplicated Chat resolvers, gives Inference/FineTuning the same shape.

2. **NivaraChat (SmolLM/Qwen)**: replace duplicated `ResolveQuantization` with shared resolver; keep behavior identical except explicit-CLI-wins-over-env is now honored (resolver handles env; pass resolved value and disable session env fallback when constructing session). Update help text to state env is fallback when unspecified and explicit CLI wins.

3. **NivaraInference**: add `--quantization <none|int8|int4>` parsing/help; resolve via shared resolver. For CPU smollm/qwen paths, generalize `Qwen.MaybeQuantizeToInt8` to apply resolved quantization (int8 only supported on CPU path today - keep that constraint explicit: int4 on CPU rejected loudly, no silent fallback). For Silk paths, pass resolved quantization into `Silk*Session.Open` (add overloads or use ctors) instead of hardcoded None; disable env fallback since resolved. Keep `NIVARA_QUANT_INT8` env as fallback when knob unspecified.

4. **NivaraFineTuning**: add `--quantization <none|int8|int4>`; keep `--quant-int8`/`--no-quant-int8` as aliases with conflict detection. Resolve via shared resolver (env fallback preserved). Enforce existing restriction: quantization (non-none) only supported for `--silk ft-lora` in this path; reject otherwise (no silent fallback). Reject int4 on ft-lora if trainer path does not support it (trainer currently accepts only None|Int8Block32) - reject loudly. Pass resolved quantization to trainer; record in report.

5. **Silk session/trainer (library, minimal additive)**: add `honorEnvQuantizationFallback` (default true) to public ctors/options so samples can disable double-promotion when they already resolved. Default preserves existing behavior.

6. **Support matrices / contract tests / docs**:
   - `samples/NivaraFineTuning/SupportMatrix.cs`: update prose to canonical knob + alias + env precedence + explicit-wins rule; keep matrix accurate.
   - `samples/NivaraInference/SupportMatrix.cs`: add a note in rendered markdown about canonical quantization knob / env precedence (precision matrix remains precision-only).
   - Tests: extend `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs` and add FineTuning + Inference CLI argument tests for quantization parsing/validation/alias/env precedence (follow existing style; pin rejection messages). Update `InferenceCliArgumentTests` coverage comment if CLI surface changes.
   - READMEs/docs: `samples/NivaraChat/README.md`, `samples/NivaraFineTuning/README.md`, `samples/NivaraInference/README.md`, `docs/QWEN.md`, `docs/SMOLLM.md`, `docs/SILK.md`.

7. **DocsCoveragePins**: adjust only if citation/document counts change (plan doc `docs/TODO.md` is excluded from scan; will be deleted before end). Review at end.

## Blast radius

- Samples: `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraInference/Program.cs`, `samples/NivaraInference/Qwen.cs`, `samples/NivaraFineTuning/Program.cs`.
- Shared sample helper: new `samples/Nivara.Samples/QuantizationKnob.cs` (referenced by all three samples; verify project refs).
- Support matrices: `samples/NivaraFineTuning/SupportMatrix.cs`, `samples/NivaraInference/SupportMatrix.cs`.
- Library (additive): `src/Nivara.Extensions/Silk/SilkSmolLMSession.cs`, `SilkQwenSession.cs`, `SilkLlamaLoRATrainer.cs` (optional env-fallback opt-out; default-preserving).
- Tests: `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs`, `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (surface comment/update), FineTuning CLI arg tests, possibly shared resolver unit tests.
- Docs: Chat/FineTuning/Inference READMEs, `docs/QWEN.md`, `docs/SMOLLM.md`, `docs/SILK.md`.

Risk: CLI behavior change for explicit `--quantization none` when env var is set (currently env promotes inside session; after fix explicit CLI wins). Intended normalization; must be documented/tested. FineTuning gains `--quantization` and keeps alias.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraChatCliArgumentTests|FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~FineTuningCliArgumentTests|FullyQualifiedName~QuantizationKnob"` (adjust to actual names).
- Doc snippet gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Build affected projects: `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`, `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`, `dotnet build samples/NivaraFineTuning/NivaraFineTuning.csproj -c Release`.
- Confirm no conflicting/ambiguous semantics by reading the shared resolver + call sites.

## Planned commits

1. `docs: plan quantization knob normalization in TODO.md` (this file)
2. `feat: add shared quantization knob resolver for samples` (+ tests)
3. `feat: normalize NivaraChat quantization to shared resolver`
4. `feat: add canonical quantization knob to NivaraInference`
5. `feat: normalize NivaraFineTuning quantization knob and alias`
6. `docs: update READMEs/docs/support matrices for quantization knob`
7. `test: cover quantization knob contract across samples` (may be folded into above per logical unit)
8. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commits may be merged/split to keep one logical change per commit; tests will accompany the code they validate.)

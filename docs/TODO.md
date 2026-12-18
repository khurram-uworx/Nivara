# Plan: Quantization follow-ups (#1856 PR hardening)

## GitHub issues log

- [ ] (none created yet; create immediately if deferred work/concern appears outside this plan)

## Problem

PR #1970 fixed #1856 (canonical `--quantization` knob across Chat/Inference/FineTuning) but CI exposed two contract-gate misses (fixed in `cae4a2ad`). Three follow-up improvements were identified during conclusion:

1. No pure unit test for `QuantizationKnob` (precedence/alias-conflict/env/invalid-value) — semantics are only pinned indirectly by sample CLI process tests.
2. Library sessions/trainer still contain ambient `NIVARA_QUANT_INT8` env fallback behind `honorEnvQuantizationFallback` (default `true`) — a second quantization-resolution path in the library. Samples now resolve and pass `honorEnvQuantizationFallback:false`, leaving dead/ambient behavior in the public API.
3. Inference GGUF path (`--gguf`, including Silk `OpenGgufQ4K`) resolves the global quantization knob but never applies/rejects it; explicit/env-promoted non-none quantization is silently ignored/misleading for GGUF.

## Proposed changes

### 1) Pure QuantizationKnob unit tests
- Add `tests/Nivara.Tests/Samples/QuantizationKnobTests.cs` covering: Parse valid/invalid/missing, Resolve precedence (explicit wins over alias wins over env wins over default), explicit `none` beats env, alias conflict rejected, env `1/true/TRUE`/unset/other, ToCliValue, ValidateRequiresSilk/ValidateFineTuningScope/ValidateInferenceCpuQuantization fail-loud messages.
- No process spawning; direct calls.

### 2) Remove ambient env fallback from library (breaking, greater good)
- Remove `honorEnvQuantizationFallback`/env-reading from `SilkSmolLMSession`, `SilkQwenSession` (both float/BF16 overloads) and `SilkLlamaLoRATrainer.Options`/constructor path.
- Library takes explicit `SilkWeightQuantization` only; env resolution stays in `QuantizationKnob` (sample layer).
- Update `src/Nivara.Extensions/PublicAPI.Shipped.txt` to remove the overload/option member added earlier in this PR (same PR, not shipped).
- Update samples call sites (remove `honorEnvQuantizationFallback:false` / `HonorEnvQuantizationFallback = false`).
- Update docs that mention session-level env fallback as library behavior.

### 3) Reject ambiguous quantization on GGUF path
- In `samples/NivaraInference/Program.cs`, when `ggufSet && _quantization != SilkWeightQuantization.None`, reject loudly with a message explaining GGUF quantization is determined by the GGUF file/Q4K path and `--quantization`/`NIVARA_QUANT_INT8` do not apply (no silent ignore). Covers explicit and env-promoted non-none (fail-loud).
- Add CLI contract test in `InferenceCliArgumentTests`.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests: `QuantizationKnobTests`, `InferenceCliArgumentTests` (quantization cases), `FineTuningCliArgumentTests` (quantization cases), `NivaraChatCliArgumentTests`, `SilkParityContractGateTests`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs gate if docs changed: `FullyQualifiedName~Nivara.Tests.Docs` (and confirm DocsCoveragePins unaffected).

## Planned commits

1. `docs: plan quantization follow-up hardening in TODO.md`
2. `test: add pure QuantizationKnob unit tests`
3. `fix: remove ambient quantization env fallback from library API`
4. `fix: reject ambiguous quantization knob on GGUF inference path`
5. `docs: remove TODO.md — plan executed` (after G2)

## Blast radius

- `Nivara.Samples.QuantizationKnob` (sample helper, not shipped package) — tests only.
- `SilkSmolLMSession`/`SilkQwenSession`/`SilkLlamaLoRATrainer` public constructors/options (Nivara.Extensions public API) — breaking but same-PR/unreleased; PublicAPI.Shipped.txt touched.
- Inference CLI validation only; no model/runtime behavior.
- GGUF rejection is a behavior change for previously-silent env+gguf combo (now fail-loud) — intentional.

## Decision / red flag (G1)

- Suggestion 2 is a public API break (removes `honorEnvQuantizationFallback` / `HonorEnvQuantizationFallback` added earlier in this PR). User explicitly approved breaking changes for greater good. I will remove the ambient env fallback from library API entirely (one resolution path in QuantizationKnob/sample layer) unless you prefer keeping the param but defaulting false.
- Suggestion 3 rejects non-none quantization when `--gguf` is selected (including env-promoted). This is stricter but eliminates silent ignore. Alternative would reject only explicit `--quantization`; I prefer rejecting any non-none resolved value so env doesn't silently mislead.
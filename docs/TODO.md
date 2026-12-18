# Plan: #1854 follow-up — unify quant knob naming + runtime contract tests

## GitHub issues log

- [ ] #1854 — follow-up on same PR: unify quant naming across samples, fix stale env name in contract, add runtime Chat parse-contract tests.

## Problem

Follow-up requested by human (continue on same branch/PR, no backward-compat concern):
1. Quant knob naming/semantics diverged across samples (FineTuning `--quant-int8/--no-quant-int8`; Chat `--quantization none|int8|int4`; Inference env-only). Contract documented divergence but the better fix is to unify.
2. Contract had stale env name `NIVARA_SILK_INT8_DECODE` (actual code uses `NIVARA_QUANT_INT8`) — fix.
3. Add runtime/behavior contract tests for Chat sub-CLI parsing where possible (not only source-token assertions).

## Grounding / evidence (G1)

- Code-memory MCP used to locate `QwenMode.ResolveQuantization/ParseArgs`, `SmollmMode.ResolveQuantization/ParseArgs`, FineTuning quant parsing.
- Source confirmed: `SilkSmolLMSession`/`SilkQwenSession` consume env `NIVARA_QUANT_INT8` (not `NIVARA_SILK_INT8_DECODE`). FineTuning uses `--quant-int8/--no-quant-int8` + `NIVARA_QUANT_INT8`. Chat uses `--quantization none|int8|int4`.
- No new .NET/BCL API; no microsoft-learn API grounding required.

## Blast radius

- `samples/NivaraFineTuning/Program.cs` (CLI parse/help/validation) — breaking CLI rename (`--quant-int8` -> `--quantization <none|int8>`).
- `samples/NivaraFineTuning/README.md`, `LORA-TUNING.md` if referenced.
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (contract tokens + runtime assertions).
- `docs/SILK-PARITY.md` (contract correction + unification).
- `samples/NivaraChat/*` (make parse methods internal + InternalsVisibleTo for tests) — no behavior change.
- `tests/Nivara.Tests/Nivara.Tests.csproj` may need reference to NivaraChat, or use InternalsVisibleTo.

## Proposed changes

1. Fix stale env name in SILK-PARITY contract/gate (`NIVARA_SILK_INT8_DECODE` -> `NIVARA_QUANT_INT8`).
2. Unify FineTuning quant CLI to `--quantization <none|int8>` (reject int4/other; keep `NIVARA_QUANT_INT8` env as fallback; keep `--silk ft-lora` restriction). Update help/readme/support-matrix messages/tests.
3. Expose Chat Qwen/SmolLM parse/quantization validation for runtime tests (`internal` + `InternalsVisibleTo` to Nivara.Tests) and add runtime contract tests (invalid value, non-none without --silk, valid cases).
4. Update SILK-PARITY contract to reflect unified names.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build samples/NivaraFineTuning/NivaraFineTuning.csproj -c Release -v minimal`
- `dotnet test ... --filter "FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~FineTuningCliArgumentTests"` 
- `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan #1854 quant knob unification follow-up in TODO.md`
2. `fix(docs): correct Silk quant env name in knob contract`
3. `feat(samples)!: unify FineTuning quant CLI with --quantization`
4. `test: add runtime Chat quantization contract tests`
5. `docs: remove TODO.md — plan executed`

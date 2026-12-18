# Plan: fix LORA.md PEFT lora_dropout doc drift (#1950)

## GitHub issues log

- (none discovered so far; #1950 is the issue being addressed)

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1950 (open)

`docs/LORA.md` "Supported subset (fail-fast)" states non-zero `lora_dropout` is rejected for PEFT import, but the implementation and tests accept and ignore non-zero `lora_dropout` for inference.

Evidence (grounded via code-memory symbols/relationships + source):

- `Nivara.AI.PeftLoraAdapterIO.ValidateConfig(PeftLoraAdapterConfig config, string source, bool requireBaseModelNameOrPath)` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs:238-275`) rejects only `fan_in_fan_out==true` and `use_rslora==true`. It does **not** reject `lora_dropout`; it explicitly comments that `lora_dropout` is a training-time regularization parameter with no inference effect and that real PEFT adapters may carry non-zero dropout, so it is accepted and ignored.
- Caller relationship (code-memory): `PeftLoraAdapterIO.Load(string configPath, string weightsPath, bool requireBaseModelNameOrPath)` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs:71-124`) calls `ValidateConfig`.
- Test pin: `PeftLoraAdapterIOTests.Load_IgnoresNonZeroLoraDropout_ForInference` (`tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs:463`) loads a config with `lora_dropout = 0.1` and asserts successful load.
- Doc contradiction: `docs/LORA.md:211` currently lists "and non-zero `lora_dropout` (train-time only)" among rejected values. `docs/LORA.md:311` already documents export writes `lora_dropout=0.0` (consistent).

## Proposed change

Edit `docs/LORA.md` line 211 (Supported subset bullet) so it matches code/test:

- Remove non-zero `lora_dropout` from the rejected list.
- State that non-zero `lora_dropout` is accepted and ignored for inference (training-time only; no inference effect); `lora_dropout=0`/omitted also accepted.
- Keep rejection for `fan_in_fan_out=true` and `use_rslora=true` unchanged.

Planned wording (minimal):

> - Unsafe/unsupported config values are rejected (no silent misapply): `fan_in_fan_out=true` and `use_rslora=true`. `fan_in_fan_out=false`/omitted and `use_rslora=false`/omitted are accepted. Non-zero `lora_dropout` is accepted and ignored for inference (training-time only; no effect at inference); `lora_dropout=0`/omitted are also accepted.

No code/API/test change. No `DocsCoveragePins` change expected (no file added/removed, no citation count change, no new fenced csharp block).

## Blast radius

- Files: `docs/LORA.md` (one bullet). No source, no tests, no public API.
- Downstream impact: documentation-only; aligns doc with existing behavior pinned by `PeftLoraAdapterIOTests.Load_IgnoresNonZeroLoraDropout_ForInference`.
- Risk: very low (wording fix).

## Verification

- `git diff -- docs/LORA.md` confirms only the intended bullet changes.
- Ask before running tests. Then run Docs namespace tests (required when docs change):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Run formatting gate before PR: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

## Planned commits

1. `docs: plan #1950 lora_dropout doc fix in TODO.md`
2. `docs: align PEFT lora_dropout support note with loader behavior` (fixes #1950)
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## Grounding / G1

- Grounded against source (`PeftLoraAdapterIO.ValidateConfig`) and existing test (`Load_IgnoresNonZeroLoraDropout_ForInference`) via code-memory + direct read. No .NET/tensor API assumptions involved; this is a doc wording correction. No red flags/decisions requiring human input identified.

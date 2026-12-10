# Plan: PEFT LoRA export/import fidelity and safety validation (#1779)

## Problem

Follow-up to the shipped PEFT LoRA slice (`docs/plan/IO-LORA-LENS.md`). The current PEFT path (`PeftLoraAdapterIO` / `PeftLoraAdapterConfig`) has fidelity/safety gaps:

- `PeftLoraAdapterConfig` is missing fields needed for honest round-trip/validation: `lora_dropout`, `fan_in_fan_out`, `use_rslora`, `inference_mode`, `revision`.
- Import validation does not reject unsafe/unsupported config values that can silently misapply: `fan_in_fan_out==true`, `use_rslora==true`, non-zero `lora_dropout`.
- Export config is incomplete (omits `inference_mode`, `use_rslora`, `revision`) and always writes F32 weights; no explicit weight-dtype option (F16/BF16) even though `SafeTensorsWriter` supports Half/BF16.
- No explicit PEFT F16/BF16 import + round-trip coverage (reader supports it, PEFT path lacks evidence).
- Docs/Public API do not reflect the tightened contract.

## Grounding (G1)

- Code-memory (symbols/relationships): `PeftLoraAdapterConfig` (`src/Nivara.Extensions/AI/PeftLoraAdapterConfig.cs:8-45`) referenced by `PeftLoraAdapterIO.ReadConfig/ValidateConfig` (`src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs:152,177`). `PeftLoraAdapterIO.Load` reads weights via `SafeTensorsReader.Read<float>` (`:70`); `Save` writes config+weights (`:112-150`) via `SafeTensorsWriter.Write` float overload (`:149`). `LoraAdapterIO.LoadAuto` dispatches to PEFT loader (`src/Nivara.Extensions/AI/LoraAdapterIO.cs:122-146`).
- .NET type check (BFloat16/Half): `SafeTensorsWriter` already exposes `Write(string, IDictionary<string,(Half[] Data,int[] Shape)>)` and `Write(string, IDictionary<string,(BFloat16[] Data,int[] Shape)>)` (`src/Nivara/IO/SafeTensorsWriter.cs:43-51`); `SafeTensorsReader.Read<float>` converts F16/BF16 (`src/Nivara/IO/SafeTensorsReader.cs:270-304`). No new BCL API assumptions required; export will convert float[] -> Half[]/BFloat16[] explicitly.
- microsoft-learn: not directly applicable (PEFT is HF format); .NET Half/BFloat16/JSON serialization behavior confirmed by existing in-repo writer/reader usage and compile surface.
- Blast radius stated below. No unresolved decision/red flag identified; issue specifies contract. If implementation reveals ambiguity (e.g. dropout NaN semantics), escalate before assuming.

## Blast radius

- **Code (public, Nivara.Extensions):** `src/Nivara.Extensions/AI/PeftLoraAdapterConfig.cs` (add 5 properties), `src/Nivara.Extensions/AI/PeftLoraAdapterIO.cs` (validation + export config + dtype overload/enum + export conversion).
- **Public API surface:** `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (new config properties, new enum, new Save overload).
- **Docs:** `docs/LORA.md` (PEFT subset/notes, export example). No new doc file; no citation changes expected.
- **Tests:** `tests/Nivara.Tests/AutoDiff/PeftLoraAdapterIOTests.cs` (new cases). Existing `LoraAdapterIO*`/`LoraCpuApplier*`/Silk adapter tests unaffected but must remain green.
- **No mapping refactor / no Batch 2 / no Silk/CPU loader behavior change.** `LoraAdapterIO.LoadAuto` unchanged.

## Proposed changes

1. **Config** (`PeftLoraAdapterConfig.cs`): add nullable properties `LoraDropout` (`float?`, `lora_dropout`), `FanInFanOut` (`bool?`, `fan_in_fan_out`), `UseRsLora` (`bool?`, `use_rslora`), `InferenceMode` (`bool?`, `inference_mode`), `Revision` (`string?`, `revision`) with JSON names.
2. **Import validation** (`PeftLoraAdapterIO.ValidateConfig`): reject `fan_in_fan_out == true`; reject `use_rslora == true`; reject `lora_dropout` when present and non-zero (including NaN/Infinity/non-finite? => reject as invalid; only 0.0 accepted when specified). Keep existing rejections unchanged.
3. **Export** (`PeftLoraAdapterIO.Save`): keep existing `Save(artifact, dir)` => Float32 default. Add `PeftLoraWeightDType { Float32, Float16, BFloat16 }` and overload `Save(artifact, dir, weightDType)`. Emit config fields `inference_mode=true`, `use_rslora=false`, `revision=null`, `lora_dropout=0.0`, `fan_in_fan_out=false` (plus existing). Write tensors in selected dtype (convert float[] values to Half/BFloat16 arrays when requested).
4. **Public API**: update `PublicAPI.Unshipped.txt` for new config props, enum, and Save overload.
5. **Tests**: F16/BF16 PEFT import + round-trip coverage; reject `fan_in_fan_out=true`, `use_rslora=true`, non-zero `lora_dropout`; export config contains new fields; dtype option writes expected dtype and round-trips (within selected dtype representation).
6. **Docs**: update `docs/LORA.md` PEFT subset/notes (dtype option, stricter validation, emitted fields).

## Verification

- `dotnet build Nivara.slnx -c Release` (or targeted projects) — compile.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterIOTests|FullyQualifiedName~LoraAdapterIOTests|FullyQualifiedName~LoraCpuApplierTests"`
- Docs changed => Docs namespace (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan PEFT LoRA fidelity/validation in TODO.md` (this file)
2. `Tighten PEFT LoRA config validation and export fidelity` (code + PublicAPI + tests)
3. `docs: update LORA PEFT subset notes` (docs; include DocsCoveragePins revision only if required by review)
4. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1779 — PEFT LoRA: tighten export/import fidelity and safety validation (this plan)

## Notes / deferred-work rule

As each task executes, if I find deferred work or a concern outside this plan, I will create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record it here (do not defer to memory).

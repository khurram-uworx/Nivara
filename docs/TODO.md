# TODO: Clean up stale LoRA adapter format references (IO plan follow-up)

## Problem

After P3 (canonical `lora_adapter` v1 binary artifact, `Nivara.AI.LoraAdapterIO`), stale legacy format references remain:

- `samples/NivaraFineTuning/Program.cs` reports adapter format as `"nivara-lora-sft-adapters-v1"` in 4 places (ft-lora report / eval paths).
- `samples/NivaraFineTuning/README.md` documents `LoraAdapterSerializer` (`nivara-lora-adapter-v1`) and multi-adapter SFT bundle (`nivara-lora-sft-adapters-v1`).
- `samples/NivaraChat/README.md` documents adapter bundle format as `nivara-lora-sft-adapters-v1` with "base64 A/B matrices" (wrong for canonical binary envelope).
- `src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs` is a dead internal legacy JSON+base64 serializer (`nivara-lora-adapter-v1`), unused by code.

Separately, human decisions on the IO plan review need to be recorded in the plan doc to avoid spec/code drift:
- NVZ magic `"NIVARA"` is kept (human decision).
- SafeTensors reader/writer/loader placement in core (`Nivara.IO`/`Nivara.AI`, BCL-only) is kept (human decision, strengthens core I/O).

## Proposed changes

1. **FineTuning sample report format label** (`samples/NivaraFineTuning/Program.cs`)
   - Replace 4 hardcoded `"nivara-lora-sft-adapters-v1"` values with canonical artifact identity derived from constants:
     - `$"{Nivara.AI.LoraAdapterIO.FormatName}/{Nivara.AI.LoraAdapterIO.Kind}-v{Nivara.AI.LoraAdapterIO.Version}"` (or equivalent constant-based string). No new type/field.

2. **FineTuning README** (`samples/NivaraFineTuning/README.md`)
   - Replace stale "Persistence formats" LoRA section:
     - remove `LoraAdapterSerializer` (`nivara-lora-adapter-v1`) and `nivara-lora-sft-adapters-v1` claims.
     - document canonical `Nivara.AI.LoraAdapterIO.Save/Load/Validate` + `LoraAdapterBundle` (`kind=lora_adapter`, version 1, Nivara binary envelope, raw tensor blocks; no base64/JSON; shared by CPU + Silk).
     - keep sample ownership note accurate (trainer emits canonical artifact; CPU apply/merge via `Nivara.AI.LoraCpuApplier`; Silk load via session `LoadAdapterBundle`).

3. **NivaraChat README** (`samples/NivaraChat/README.md`)
   - Replace adapter bundle format bullet:
     - canonical binary `lora_adapter` v1 artifact (manifest + raw tensor blocks, CRC32C-checked blocks, Nivara envelope), not JSON/base64.
     - rank/alpha/targets/template/baseModelId metadata preserved; validated by `Nivara.AI.LoraAdapterIO` on load.

4. **Remove dead legacy serializer** (`src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs`)
   - Delete file (internal, no code references; superseded by canonical `LoraAdapterIO` per IO plan P3).
   - Confirm `rg "LoraAdapterSerializer"` has no source references before/after (docs/historical mentions in IO plan are historical record; README will be updated).

5. **IO plan spec amendment** (`docs/plan/IO.md`)
   - Add an amendment note (do not rewrite locked P0 text) recording human decisions:
     - NVZ keeps `"NIVARA"` magic prefix; record actual envelope (`"NIVARA"` magic + u64 LE header length + UTF-8 JSON manifest + payload) and payload-offset base.
     - SafeTensors reader/writer/loader are in core (`Nivara.IO.SafeTensorsReader/Writer`, `Nivara.AI.SafeTensorsLoader`) as BCL-only core I/O direction; §4.5 placement text superseded for SafeTensors by this decision.
   - Keep history explicit.

6. **DocsCoveragePins / docs gates**
   - No `docs/*.md` file added/removed (only edited) => ExpectedDocumentCount unchanged.
   - No new `File.cs:NN` citations added => citation pins unchanged.
   - If any citation/reference changes, update pins per AGENTS arithmetic. Verify DocsCoverage/DocRef/DocCitation tests.

## Blast radius

- `samples/NivaraFineTuning/Program.cs` — string label only in report objects; no runtime behavior / serialization / model loading.
- `samples/NivaraFineTuning/README.md`, `samples/NivaraChat/README.md` — docs only.
- `src/Nivara/AutoDiff/Serialization/LoraAdapterSerializer.cs` — internal, no code references (verified by rg); deletion removes dead code only.
- `docs/plan/IO.md` — plan doc amendment; no runtime code.
- No public API changes, no package/compat suppression changes, no storage/kernel/query behavior changes.
- Downstream risk: none (samples/docs/dead code). Existing LoRA tests (`NivaraChat`/AutoDiff/IO) must remain green.

## Verification

- `rg "nivara-lora-sft-adapters-v1|nivara-lora-adapter-v1|LoraAdapterSerializer" src samples docs` — expect only historical `docs/plan/IO.md` mentions (intentional record) or none outside plan; no runtime/sample/README stale refs.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (pre-PR, CI gate).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LoraAdapter|FullyQualifiedName~SafeTensorsWriter|FullyQualifiedName~Nvz"` (covers touched LoRA/NVZ/SafeTensors areas).
- If docs citations/refs change materially: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Build samples touched: `dotnet build samples/NivaraFineTuning/NivaraFineTuning.csproj -c Release` and `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release` (or solution build as needed).

## Planned commits

1. `docs: plan stale LoRA format cleanup in TODO.md`
2. `docs: align IO plan with NVZ magic and core SafeTensors decisions`
3. `fix: remove stale legacy LoRA format references from samples`
4. `refactor: remove dead legacy LoraAdapterSerializer` (may be folded with 3 if small; keep single logical change)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet) — create issues immediately if deferred work/concerns are discovered during execution.

## Reminder

As each task executes, if deferred work or a concern is found (outside this plan), create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until plan end.

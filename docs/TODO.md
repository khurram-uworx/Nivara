# Issue 1949: Partial-FFN LoRA regression coverage (Silk loader + merged exporter)

## GitHub issues log

- [ ] #1949 — add partial-FFN coverage for Silk adapter loader and merged exporter rejection (this plan)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log. Do not rely on memory or wait until the end of the plan.

## Problem

Follow-up to #1873 (partial-FFN LoRA policy, Option B). Policy is implemented/documented:

- PEFT/canonical/GGUF interop preserves partial FFN (any combination of `gate`/`up`/`down`).
- Per-projection consumers (e.g. Silk adapter loader) accept partial FFN.
- `LlamaForCausalLM.AttachLora` / `LoraMergedModelExporter` (same attach path) reject partial FFN with a clear `ArgumentException`.

Two claims lack direct regression tests (issue #1949):

1. Silk per-projection loader accepts a partial-FFN PEFT adapter.
2. `LoraMergedModelExporter` rejects a partial-FFN artifact with a clear `ArgumentException` and no partial mutation/write.

## Grounding (G1)

- Code-memory navigation (symbols/relations):
  - `Nivara.Silk.SilkLoraAdapterLoader.BuildExpectedSlots/ParseTargets/ValidateAndParse` (`src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs:19-89`) — per-projection, flag-driven; no FFN-completeness requirement.
  - `Nivara.AI.LoraTargetMapping.ParseNormalizedSilkTargets` (`src/Nivara.Extensions/AI/LoraTargetMapping.cs:144-167`) maps `gate`/`up`/`down` individually (accepts partial).
  - `Nivara.AI.LlamaLoraExtensions.ParseLoraTargets` (`src/Nivara.Extensions/AI/LlamaLoraExtensions.cs:96-149`) rejects partial FFN (`ArgumentException`, "Partial FFN target selection..." / "gate,up,down"). Used by exporter.
  - `Nivara.AI.LoraMergedModelExporter.SaveMergedSafeTensorsCore` (`src/Nivara.Extensions/AI/LoraMergedModelExporter.cs:93-119`) calls `ParseLoraTargets` at `:109` before `AttachLora` (`:113`) and write (`:118`) => rejection happens before mutation/write.
  - Existing direct attach rejection coverage: `LlamaCausalLMTests.AttachLora_PartialFfnTarget_ThrowsArgumentException` / `AttachLora_PartialFfnArtifact_ThrowsArgumentException` (`tests/Nivara.Tests/AutoDiff/LlamaCausalLMTests.cs:183-213`).
  - Existing exporter "throws before mutation" pattern: e.g. `LoraMergedModelExporterTests.SaveMergedSafeTensors_AdapterModelMismatch_ThrowsBeforeMutation` (`tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs:356-381`).
- Microsoft-learn MCP: not required (no new/unstable .NET or Tensor API; change is test-only using existing NUnit/project patterns).
- No decisions/red flags. Policy/behavior is already implemented and documented (`docs/LORA.md:205`); this adds missing regression pins only.

## Blast radius

- **Files changed:** `tests/Nivara.Tests/Silk/PeftLoraAdapterInteropTests.cs`, `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs` (tests only). Optional `docs/TODO.md` lifecycle only.
- **Production code:** none.
- **Public API / docs / packages:** none.
- **Downstream impact:** none; tests only. Runs under normal CI filter (no GPU/Performance/ReleaseReadiness category).
- **Risk:** very low. New tests pin existing behavior.

## Proposed changes

1. **`PeftLoraAdapterInteropTests`** — add a test that imports a PEFT adapter with a partial FFN selection (e.g. `gate_proj` only, or `q_proj` + `down_proj`) and validates it through `SilkLoraAdapterLoader.ParseTargets` / `BuildExpectedSlots` / `ValidateAndParse`. Assert parsed targets/slots match the partial selection and validation returns the expected adapter count.
2. **`LoraMergedModelExporterTests`** — add a `*ThrowsBeforeMutation*`-style test: build a partial-FFN artifact (`targets: ["gate"]`, matching slot), call `LoraMergedModelExporter.SaveMergedSafeTensors(...)`, assert `ArgumentException` message contains partial-FFN / `gate,up,down`, assert output file not written, and assert model weights not mutated (and model remains attachable / no adapters attached) following existing pattern.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR).
- Ask before running tests. Targeted tests (Release):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterInteropTests|FullyQualifiedName~LoraMergedModelExporterTests"`
- Confirm no `DocsCoveragePins` change required (no docs/citation/ADR/count changes).

## Planned commits

1. `docs: plan #1949 partial-FFN regression coverage in TODO.md`
2. `test: cover partial-FFN Silk loader and merged-exporter rejection (#1949)`
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

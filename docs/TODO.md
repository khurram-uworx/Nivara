# Issue 1949 follow-up: strengthen partial-FFN regression coverage

## GitHub issues log

- [ ] #1949 — extend regression coverage (mixed cross-family partial FFN, exporter path overload, Silk loader unit case) on existing PR #1959

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log. Do not rely on memory or wait until the end of the plan.

## Problem

PR #1959 already satisfies #1949 acceptance criteria. Three small coverage gaps remain (low risk, but cheap to pin on the same branch):

1. PEFT interop test covers only single-target partial FFN (`gate_proj`); a mixed cross-family case (`q_proj + down_proj`) also pins per-projection acceptance across families and slot ordering.
2. Exporter rejection is pinned only via the artifact overload; the path overload (`SaveMergedSafeTensors(model, adapterPath, ...)`) routes through `LoadAuto` -> same core but is not explicitly pinned.
3. `SilkLoraAdapterLoaderTests` has no direct unit-level partial-FFN case (no PEFT IO), so loader acceptance is only pinned through PEFT interop.

## Grounding (G1)

- Code-memory navigation (confirmed earlier on this branch): `SilkLoraAdapterLoader.BuildExpectedSlots` is per-flag (`Q,K,V,O,Gate,Up,Down` order, `src/Nivara.Extensions/Silk/SilkLoraAdapterLoader.cs:19-34`); `ParseNormalizedSilkTargets` accepts individual `gate`/`up`/`down` (`LoraTargetMapping.cs:144-167`).
- PEFT loader builds slots in config target order (`PeftLoraAdapterIO.cs:320-345`, iterates `targets` list); canonical q-before-down matches BuildExpectedSlots flag order.
- `LoraMergedModelExporter.SaveMergedSafeTensors` path overload (`LoraMergedModelExporter.cs:41-60`) loads via `LoraAdapterIO.LoadAuto` then `SaveMergedSafeTensorsCore` (same rejection point at `ParseLoraTargets`).
- `SilkLoraAdapterLoaderTests.MakeArtifact` (`tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs:10-50`) builds a valid artifact from any target string via `ParseTargets/BuildExpectedSlots` - supports partial FFN.
- Microsoft-learn MCP: not required (test-only, no new/unstable .NET/Tensor API).
- No decisions/red flags. Behavior already implemented; tests only.

## Blast radius

- **Files changed:** `tests/Nivara.Tests/Silk/PeftLoraAdapterInteropTests.cs`, `tests/Nivara.Tests/AutoDiff/LoraMergedModelExporterTests.cs`, `tests/Nivara.Tests/Silk/SilkLoraAdapterLoaderTests.cs` (tests only). TODO lifecycle only.
- **Production code / public API / docs / DocsCoveragePins:** none.
- **Risk:** very low.

## Proposed changes

1. **`PeftLoraAdapterInteropTests`** — add mixed partial-FFN PEFT case (`q_proj,down_proj`) validating through `ParseTargets/BuildExpectedSlots/ValidateAndParse`; assert targets = `Q|Down` and slots ordered Q then Down with correct shapes.
2. **`LoraMergedModelExporterTests`** — add path-overload partial-FFN rejection test (`SaveMergedSafeTensors(model, adapterPath, template, outPath, ...)`) asserting `ArgumentException` ("gate,up,down"), no output file, no mutation, model still attachable.
3. **`SilkLoraAdapterLoaderTests`** — add unit test that builds/validates a partial-FFN artifact (`gate` only) via `MakeArtifact`/`BuildExpectedSlots`/`ValidateAndParse`; assert accepted and parsed slot shape/count correct.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Ask before running tests. Targeted (Release):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~PeftLoraAdapterInteropTests|FullyQualifiedName~LoraMergedModelExporterTests|FullyQualifiedName~SilkLoraAdapterLoaderTests"`
- Confirm DocsCoveragePins unchanged.

## Planned commits

1. `docs: plan #1949 follow-up coverage in TODO.md`
2. `test: extend partial-FFN LoRA regression coverage (#1949)`
3. `docs: remove TODO.md — plan executed` (after G2 clears)

# Plan: fix SILK-PARITY LoRA component name drift

## Problem

`docs/SILK-PARITY.md` (row "Causal LM LoRA (Llama-family workflows, e.g. Qwen/SmolLM)", line 57) lists `LoraSftAdapterBundle` as a Silk component. That type does not exist in source. The live types are `Nivara.AI.LoraAdapterBundle` (canonical manifest) and `Nivara.AI.LoraAdapterIO` (canonical save/load/validate flow), per `src/Nivara.Extensions/AI/LoraAdapterBundle.cs` and `src/Nivara.Extensions/AI/LoraAdapterIO.cs` and consistent with `docs/LORA.md`.

## Proposed changes

- `docs/SILK-PARITY.md`: replace `LoraSftAdapterBundle` with `LoraAdapterBundle / LoraAdapterIO (canonical adapter flow)` in the Causal LM LoRA row's component list.
  - No citation changes, no fenced code block changes, no doc-count/citation-count pin changes.

## Blast radius

- One table cell in one reader-facing doc (`docs/SILK-PARITY.md`).
- No code, no tests, no public API, no pins affected.
- `docs/plan/IO-LORA-LENS.md` contains the same stale name but is a plan artefact excluded from doc scan (`DocSnippetExtractor.ScanExcludedDocuments`); out of scope.
- `src/Nivara.Extensions/CompatibilitySuppressions.xml` contains historical suppression targets for the old name; not doc drift.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (sanity; no C# changed).
- Docs gate (changed area = whole Docs namespace): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Review branch diff against this plan before deleting `docs/TODO.md` (G2).

## Planned commits

1. `docs: plan SILK-PARITY LoRA component name fix in TODO.md`
2. `docs: fix stale LoraSftAdapterBundle name in SILK-PARITY`
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- (none)

## Execution notes

- Base branch: `khurram/load-auto` (PR target: `khurram/load-auto`).
- User explicitly confirmed: push, create PR, run tests. Still run tests only after confirming commands are the targeted/appropriate ones; capture output for long runs per AGENTS.

# Plan: stale LoRA public-API compat suppressions (review + release-note record)

## Reminder
As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log below. Do not rely on memory or wait until the end of the plan.

## Problem
`src/Nivara.Extensions/CompatibilitySuppressions.xml` contains 3 baseline suppressions for dead source types/members:
- `CP0001 T:Nivara.Silk.LoraSftAdapterBundle`
- `CP0001 T:Nivara.Silk.LoraSftAdapterEntry`
- `CP0002 M:Nivara.Silk.SilkLoraAdapterLoader.ValidateAndParse(Nivara.Silk.LoraSftAdapterBundle,System.Collections.Generic.IReadOnlyList{Nivara.Silk.SilkLoraAdapterLoader.ExpectedSlot})`

The source types/members are gone (confirmed: no `LoraSftAdapterBundle`/`LoraSftAdapterEntry` in `src/` or `tests/`; v1.5.5 baseline *did* contain them). The suppressions were added intentionally in `ca04fe44` ("chore: suppress intentional Extensions LoRA API removals", #1693 closed) when the LoRA SFT adapter surface was replaced by canonical `Nivara.AI.LoraAdapterBundle` / `LoraAdapterIO` / `LoraAdapterArtifact`.

The question is whether these are "stale" suppressions that can be removed now. They are **not** stale in the RELEASING.md Step 10b sense: `PackageValidationBaselineVersion` is still `1.5.5` (both `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj`), and v1.5.5 shipped these public APIs. Removing the suppressions now would fail package validation against the 1.5.5 baseline. Cleanup is only valid after the release containing this break is published and the baseline is bumped (Step 10b).

What *is* missing is the release-note/changelog record for the intentional break (AGENTS.md: "document the break/relocation in PR/release notes"). `CHANGELOG.md` `[Unreleased]` has no entry for this Extensions API removal.

Related residue already handled on base branch `khurram/doc-drift`: `docs/SILK-PARITY.md` stale name fixed in `5a1fd78f`; `docs/plan/IO-LORA-LENS.md` (which referenced the old type) is not present on this branch.

## Grounding (G1)
- Baseline/version: `PackageValidationBaselineVersion=1.5.5` in both package csproj files; latest tag `v1.5.6`; no baseline-bump commit after v1.5.6.
- Baseline contained the removed APIs: `git show v1.5.5:src/Nivara.Extensions/Silk/LoraSftAdapterBundle.cs` and `.../SilkLoraAdapterLoader.cs` confirm `LoraSftAdapterBundle`, `LoraSftAdapterEntry`, and `ValidateAndParse(LoraSftAdapterBundle, ...)` existed.
- Replacement exists: `src/Nivara.Extensions/AI/LoraAdapterBundle.cs` (`Nivara.AI.LoraAdapterBundle`), `src/Nivara.Extensions/AI/LoraAdapterIO.cs` (`Nivara.AI.LoraAdapterIO`); old names absent from `PublicAPI.*.txt`.
- Policy: AGENTS.md "Intentional public API breaks" requires confirm replacement/owner + PublicAPI update + suppressions tied to specific symbols when deliberate, and "do not silently remove suppressions later — document the break/relocation in PR/release notes". RELEASING.md Step 10b requires cleaning stale baseline suppressions only after the breaking release is published on NuGet and baseline is bumped.
- Doc scan: no remaining source/doc references to `LoraSftAdapterBundle`/`LoraSftAdapterEntry` outside `bin/obj` build artifacts.
- No microsoft-learn API behavior is involved (package-validation/release-process policy + repo-internal API removal). Grounding is repo policy + git/source evidence.

## Blast radius
- `CHANGELOG.md` `[Unreleased]` only (add a Breaking note). No code, no suppressions, no PublicAPI, no tests, no docs counts/citations affected.
- No runtime behavior change. No package validation behavior change.

## Proposed changes
1. Add a `### Breaking` entry under `## [Unreleased]` in `CHANGELOG.md` documenting the intentional Extensions LoRA API removal/replacement (#1693 / `ca04fe44`), naming the removed public surface and the replacement. This records the release-note story required by AGENTS.md.
2. Do **not** remove or edit `src/Nivara.Extensions/CompatibilitySuppressions.xml`. The 3 flagged suppressions (and the other 3 in the file) remain required against baseline 1.5.5 and must be cleaned only at RELEASING.md Step 10b after the release containing the break is published.

## Verification
- `git diff --check` / visual diff sanity.
- Confirm no doc citation/count changes: no `docs/` files changed (CHANGELOG is not under `docs/`), so DocsCoveragePins/docs tests not required by the coupling rules. Still review DocsCoveragePins as requested.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (confirm no formatting drift; CHANGELOG-only change should be unaffected).
- PR test plan: confirm suppressions remain present; confirm CHANGELOG entry accurately names removed/replacement APIs and #1693; confirm package validation would still be satisfied by suppressions (reasoned from baseline evidence; no baseline bump performed).

## Planned commits
1. `docs: plan LoRA compat suppression review in TODO.md`
2. `docs: record LoRA adapter API break in changelog` (CHANGELOG.md only)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log
- (none)

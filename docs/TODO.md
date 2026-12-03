# Plan: Refactor Waves 1-3 — move reusable helpers into Nivara.Samples (#1618, #1619, #1620)

## Problem

`tests/Nivara.Tests/Nivara.Tests.csproj` still references CLI sample projects (`NivaraChat`, `NivaraClassifier`, `NivaraInference`) because reusable logic is hosted there. The target shape is: tests reference only `Nivara.Samples`; CLI projects remain thin orchestration layers consuming sample-owned reusable code. This plan covers Waves 1-3 from `docs/plan/REFACTORING.md`.

- #1618 (Wave 1): transfer `NivaraChat.Helpers` compile ownership to `Nivara.Samples` (after Wave 0 prereqs).
- #1619 (Wave 2): transfer `BenchStats` from `NivaraClassifier` to `Nivara.Samples`.
- #1620 (Wave 3): promote minimal test-needed `NivaraInference` helpers to `Nivara.Samples`; do **not** promote whole 67K `Qwen.cs`.

Reminder (iterative-work rule 8): as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log below. Do not rely on memory or wait until plan end.

## Grounding / decisions / red flags (G1)

- [ ] Ground via microsoft-learn MCP and code-memory MCP before implementation.
- [ ] Confirm .NET/project-file behavior for `Compile Include/Remove` with SDK-style globs and cross-project source inclusion (msbuild semantics). Verify with a small compile probe if needed.
- [ ] **Red flag:** `samples/NivaraChat/Helpers/LayaRetrievalDecisionHead.cs` imports `NivaraChat.Modes` and calls `ModeHelpers.GetRepoRoot()` (lines ~95,239). Wave 0 as written in issue/plan covers ModeContext + FeedbackCollector unused using, but not ModeHelpers. Moving helpers into `Nivara.Samples` breaks this upward dependency. Decision needed: promote/extract a small repo-root helper to `Nivara.Samples` (or compatible location) without pulling workflow/agent `ModeHelpers` behavior; keep API compatible.
- [ ] **Red flag:** Transferred helper files are mostly `internal`. `Nivara.Samples` already grants `InternalsVisibleTo` to `Nivara.Tests` and `Nivara.PerformanceTests`. After transfer, `NivaraChat`/`NivaraClassifier`/`NivaraInference` may need access to transferred internal types they previously compiled in-source. Decide narrowest fix: add `InternalsVisibleTo` for consuming CLI projects as needed, or make specific types public only when justified. Avoid broad visibility widening.
- [ ] **Red flag:** #1620 type-safe client surface - `tests/Nivara.Tests/Inference/NivaraTypeSafeClientTests.cs` uses `NivaraTypeSafeLayaMapping.ContentToText` and `TypeSafeAI.TypeSafeContent`. Need to inventory where these live and promote only minimal reusable helpers; do not move CLI orchestration.
- [ ] Any other decision/red flag surfaced by grounding: stop and involve human.

## Blast radius

| Area | Files/symbols | Dependents / tests | Risk |
|---|---|---|---|
| Wave 0 ModeContext promotion | `samples/NivaraChat/Modes/ModeContext.cs`, `samples/Nivara.Samples/Nivara.Samples.csproj`, `samples/NivaraChat/NivaraChat.csproj` | All NivaraChat modes, 4 helper files taking `ModeContext`, tests under `Nivara.Tests/Samples/*` | Medium: wrong compile ownership causes duplicate type or missing type |
| Wave 0 ModeHelpers/GetRepoRoot | `samples/NivaraChat/Modes/ModeHelpers.cs` (or extracted helper), `LayaRetrievalDecisionHead.cs` | Laya decision engine tests, any mode using ModeHelpers | Medium: easy to over-move; keep narrow |
| Wave 1 helpers transfer | `samples/NivaraChat/Helpers/*.cs` except `WriterCriticLoop.cs`; both csproj files | Many `tests/Nivara.Tests/Samples/*`, `tests/Nivara.Tests/NivaraChat/LoraAdapterLoaderTests.cs`, `tests/Nivara.Tests/Gpu/LayaDecisionEngineSilkSmokeTests.cs`; `NivaraChat` runtime | High: 37 files, namespace/visibility/duplication risks |
| Wave 2 BenchStats | `samples/NivaraClassifier/BenchStats.cs`, classifier/samples csproj | `tests/Nivara.Tests/Samples/BenchStatsTests.cs`, NivaraClassifier bench mode, process-spawning classifier tests | Low: pure arithmetic, no CLI deps |
| Wave 3 Qwen helpers | `samples/NivaraInference/Qwen.cs`, new narrow sidecar in `Nivara.Samples`, tests | `SilkQwenKvCacheTests`, `SynthesizeTensorsBiasGatingTests`, `SilkQwenToolsWeatherLoopTests`, `LoRALinearTests`, `QwenNativeCheckpointTests`, `NivaraTypeSafeClientTests` | High: Qwen.cs is large/coupled; must not promote wholesale |
| Shared | `samples/Nivara.Samples/Nivara.Samples.csproj` | all waves | Merge/conflict hotspot; serialize edits |

## Proposed changes

### Wave 2 (#1619) first — establish pattern
1. Add `BenchStats.cs` compile ownership to `Nivara.Samples` via `<Compile Include="..\NivaraClassifier\BenchStats.cs" Link="NivaraClassifier\BenchStats.cs" />` (or equivalent stable pattern). Exclude from `NivaraClassifier` compilation.
2. Preserve namespace `NivaraClassifier`. Keep file path stable.
3. Add `InternalsVisibleTo` for `NivaraClassifier` in `Nivara.Samples` only if needed (BenchStats is internal).
4. Build and run targeted BenchStats/classifier tests.

### Wave 1 (#1618) — after Wave 0
1. **Wave 0**: resolve ModeContext promotion. Preferred: compile-include `ModeContext.cs` in `Nivara.Samples`, exclude from `NivaraChat`, keep namespace `NivaraChat.Modes`. If this creates visibility issues, add narrow IVT.
2. **Wave 0**: resolve ModeHelpers.GetRepoRoot dependency. Extract/promote a small `GetRepoRoot` helper usable by `Nivara.Samples` (do not move whole `ModeHelpers` with workflow deps). Update `LayaRetrievalDecisionHead.cs` to use the promoted helper. Keep behavior identical.
3. **Wave 0**: remove unused `using NivaraChat.Training;` from `FeedbackCollector.cs`.
4. **Wave 0**: confirm `WriterCriticLoop.cs` stays compiled only in NivaraChat.
5. **Transfer**: include `samples/NivaraChat/Helpers/*.cs` in `Nivara.Samples` except `WriterCriticLoop.cs`; exclude those from `NivaraChat` except `WriterCriticLoop.cs`.
6. **Visibility**: add `InternalsVisibleTo` for `NivaraChat` in `Nivara.Samples` if any NivaraChat code consumes transferred internal helpers; verify with build.
7. Build and run targeted helper/sample tests.

### Wave 3 (#1620) — narrow, inventory-first
1. Inventory exact test-needed API surface: `SynthesizeTensors` (generic/non-generic), `GenerateSilk`, `GenerateSilkTimed` if needed, `RunToolsSilk`; type-safe mapping helpers for `NivaraTypeSafeClientTests`.
2. Create narrow sidecar/helper in `Nivara.Samples` with promoted implementations. Keep namespaces/API compatible where practical.
3. Refactor `NivaraInference.Qwen` methods to delegate to promoted helpers; no duplicate logic.
4. Promote minimal type-safe helpers only; leave CLI orchestration in NivaraInference.
5. Add missing package refs to `Nivara.Samples` only if required.
6. Build and run targeted Qwen/type-safe tests.

## Verification steps

- `dotnet format Nivara.slnx whitespace` then `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits as needed.
- Ask before running `dotnet test` / long-running verification.
- Targeted tests (Release):
  - Wave 2: `--filter "FullyQualifiedName~BenchStats|FullyQualifiedName~ClassifierCliArgumentTests"`
  - Wave 1: `--filter "FullyQualifiedName~Samples|FullyQualifiedName~NivaraChat.Helpers|FullyQualifiedName~LoraAdapterLoaderTests|FullyQualifiedName~LayaDecisionEngineSilkSmokeTests"`
  - Wave 3: `--filter "FullyQualifiedName~Qwen|FullyQualifiedName~NivaraTypeSafeClientTests|FullyQualifiedName~LoRALinearTests"`
- `dotnet build Nivara.slnx -c Release` after each wave.
- Before PR: format gate, targeted tests, docs snippet gate if docs touched, review DocsCoveragePins if required by branch changes (user requested). `docs/` should not be touched by compile-ownership transfer; confirm.
- G2: branch review as a whole + against this TODO before deleting TODO.

## Planned commit list

1. `docs: plan refactoring waves 1-3 in TODO.md`
2. `refactor: transfer BenchStats compile ownership to Nivara.Samples` (#1619)
3. `refactor: resolve Wave 0 prerequisites for NivaraChat helper transfer` (#1618, if separated) — may be combined if small/clear
4. `refactor: transfer NivaraChat.Helpers compile ownership to Nivara.Samples` (#1618)
5. `refactor: promote minimal NivaraInference helpers to Nivara.Samples` (#1620)
6. `test/docs/chore: fixups found during validation` (only if needed)
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

Commits may be split further if a logical change is large; do not bundle unrelated waves.

## GitHub issues log

- [ ] #1618 — Refactor Wave 1: transfer NivaraChat.Helpers to Nivara.Samples (existing)
- [ ] #1619 — Refactor Wave 2: transfer BenchStats from NivaraClassifier to Nivara.Samples (existing)
- [ ] #1620 — Refactor Wave 3: promote test-needed NivaraInference helpers to Nivara.Samples (existing)
- [ ] #1625 — Refactor follow-up: promote Qwen.RunToolsSilk helper to unblock Wave 5 (created during execution)

## Execution notes

- #1618: `FeedbackCollector.cs` kept in NivaraChat (not test-referenced; depends on `NivaraChat.Training.IntentTrainer`). `ModeHelpers.GetRepoRoot()` dependency resolved via `SampleRepoPaths.GetRepoRoot()` in helpers.
- #1620: promoted `SynthesizeTensors`, `GenerateSilk`/`GenerateSilkTimed`, `Generate`/`GenerateCore`, and `NivaraTypeSafeLayaMapping` to `Nivara.Samples` via `NivaraInference.QwenHelpers` / extracted mapping file. `Qwen.RunToolsSilk` remains in `NivaraInference` (CLI-heavy; needs QwenChatTemplate/QwenToolParser/Weather tool deps) and tests still reference it through `NivaraInference.Qwen` — follow-up #1625.

<!-- Add newly discovered issues here during execution, with issue number and one-line description. -->

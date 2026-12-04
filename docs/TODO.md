# Plan: Wave 5 — remove CLI project references from Nivara.Tests (#1636)

## Problem

`tests/Nivara.Tests/Nivara.Tests.csproj` still has compile-time `ProjectReference`s to three CLI sample projects (`NivaraChat`, `NivaraClassifier`, `NivaraInference`). Waves 1-4 / #1625 promoted most test-needed helpers into `Nivara.Samples` (compile-inclusion, namespaces preserved). #1636 removes the remaining CLI project references so `Nivara.Tests` depends on `Nivara.Samples` (and other legitimate refs) without compile-time references to those CLI apps.

Source: `docs/plan/REFACTORING.md` (Wave 5). Issue: https://github.com/khurram-uworx/Nivara/issues/1636

## Blast radius

- `tests/Nivara.Tests/Nivara.Tests.csproj` — remove 3 `ProjectReference` lines (NivaraChat, NivaraClassifier, NivaraInference). Keep `Nivara.Samples`, `NivaraFineTuning`, src refs.
- `samples/Nivara.Samples/Nivara.Samples.csproj` — add compile-include for the minimal Transformer files needed by tests (`BatchedTransformer.cs`, `PositionEncoding.cs`, `TransformerKVCache.cs`) (blocker; see Decisions/Red flags).
- `samples/NivaraChat/NivaraChat.csproj` — add matching `Compile Remove` for those Transformer files (avoid duplicate definitions), while keeping them compiled in NivaraChat? (No — same pattern as others: include in Nivara.Samples, remove from NivaraChat; NivaraChat already references Nivara.Samples.)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` and `tests/Nivara.Tests/Samples/ClassifierCliArgumentTests.cs` — process-spawning tests. They locate `NivaraInference.dll` / `NivaraClassifier.dll` in `AppContext.BaseDirectory`. Removing the ProjectReference means the DLL is no longer copied into the test output dir (build-only via solution still builds the CLI projects, but not into test bin). **Decision needed** (see below).
- Test source files under `tests/Nivara.Tests` containing `NivaraChat.*`/`NivaraInference.*`/`NivaraClassifier.*` strings (64 matches / 39 files) — most are namespace/usings that resolve to types compiled into `Nivara.Samples` (no compile-time dep once ProjectReferences removed). **Decision needed** re the literal "no remaining source references" acceptance criterion.

Downstream/consumers: Nivara.Tests only. No src/Nivara or src/Nivara.Extensions changes. No CLI runtime behavior changes.

## Audit (code-memory + rg, 2026-12-04)

Blockers confirmed closed: #1618, #1619, #1620, #1625, #1635.

Compile-time refs in tests (rg `NivaraChat\.|NivaraClassifier\.|NivaraInference\.`):
- Category A (process-spawning path strings, OK to keep): `InferenceCliArgumentTests.cs` (dll name/comment), `ClassifierCliArgumentTests.cs` (dll name/comment).
- Category B (namespace/type refs; symbols already owned by Nivara.Samples, namespaces preserved): `NivaraChat.Helpers.*` (many), `NivaraChat.Modes.ModeContext`, `NivaraChat.Qwen.QwenToolCallParser`/`QwenChatTemplate` import site, `NivaraChat.Shared.TokenizePrefixCache`/`TokenSampling`, `NivaraInference.QwenHelpers.*`, `NivaraInference.QwenToolLoop.*`. Confirmed by code-memory `SymbolRecord` (e.g. QwenHelpers -> `samples/Nivara.Samples/Inference/QwenHelpers.cs` FullName `NivaraInference.QwenHelpers`; QwenToolCallParser -> `samples/NivaraChat/Qwen/QwenToolCallParser.cs` FullName `NivaraChat.Qwen.QwenToolCallParser` but compiled into Nivara.Samples).
- Category C (REAL blocker — not promoted): `using NivaraChat.Transformer;` in `tests/Nivara.Tests/Transformer/BatchedTransformerSilkWeightsTests.cs`, `tests/Nivara.Tests/Gpu/SilkTinyShakespeareTrainerTests.cs`, `tests/Nivara.Tests/Gpu/SilkTinyShakespeareParityTests.cs` (use `BatchedTransformer<T>`; trainer/parity also use `Nivara.Silk` types which are already in Extensions). `BatchedTransformer<T>`/`PositionEncoding`/`TransformerKVCache<T>` live only in `samples/NivaraChat/Transformer/` and are not compiled into `Nivara.Samples`.
- Category D (comments only): `SmolLMTestWeights.cs`, `QwenTestWeights.cs`, `SynthesizeTensorsBiasGatingTests.cs` mention `NivaraInference.Qwen*`.

Process-spawning tests (must keep passing): `InferenceCliArgumentTests` (spawns NivaraInference.dll), `ClassifierCliArgumentTests` (spawns NivaraClassifier.dll). No other sample DLL process-spawns found.

## Decisions / Red flags (G1 — need human confirmation before implementation)

1. **Transformer promotion (blocker).** Category C means removing the NivaraChat ProjectReference will break 3 tests. Proposed fix (consistent with Waves 1-4, namespace preserved): compile-include `samples/NivaraChat/Transformer/BatchedTransformer.cs`, `PositionEncoding.cs`, `TransformerKVCache.cs` in `Nivara.Samples`; `Compile Remove` them from `NivaraChat`. Leave app-only Transformer files (`TransformerMode.cs`, `TinyShakespeare.cs`, `BatchedChatClient.cs`, `SilkBatchedChatClient.cs`) in NivaraChat. Risk: must confirm no other NivaraChat-only deps inside those 3 files (rg shows deps are only within Transformer namespace types PositionEncoding/TransformerKVCache). Confirm this promotion is in-scope for #1636.

2. **"No remaining source references..." literal acceptance criterion vs namespace preservation.** #1636 Task 3 says "Confirm no remaining source references to `NivaraChat.`, `NivaraClassifier.`, or `NivaraInference.` in `Nivara.Tests` except intentional path strings/comments..." but Waves 1-4 deliberately preserved namespaces and the plan says "Namespace and physical-path cleanup... should be a separate follow-up." Removing ProjectReferences achieves "No unintended compile-time dependency on CLI projects remains" (also in acceptance). Proposed: satisfy compile-time dependency removal + ProjectReference removal; keep namespace usings (they resolve to Nivara.Samples) and treat string-level namespace cleanup as follow-up (or do it now only if you want the churn). **Need human call.**

3. **Process-spawning tests + DLL copy.** Removing the 3 ProjectReferences stops `NivaraInference.dll` / `NivaraClassifier.dll` from being copied into Nivara.Tests bin; the two process-spawning tests resolve DLLs from `AppContext.BaseDirectory` and will fail with "DLL not found". Options:
   - (a) Change DllPath resolution in the 2 tests to also probe the sample's build output (`samples/NivaraInference/bin/<cfg>/net11.0/NivaraInference.dll` relative to repo/test layout) — small test change, contradicts "keep them unchanged".
   - (b) Keep ProjectReferences but set `ReferenceOutputAssembly="false"` (build dependency only, no compile-time ref) — contradicts literal "Remove ... ProjectReferences" but satisfies "no compile-time references".
   - (c) Add a build-only mechanism (MSBuild target) to copy DLLs without ProjectReference — more moving parts.
   Proposed: (a) minimal, explicit, keeps no compile-time ref and no ProjectReference; adjust only DLL-locate logic, not test assertions/behavior. **Need human call.**

## Proposed changes (pending decision confirmation)

1. Promote `BatchedTransformer.cs`, `PositionEncoding.cs`, `TransformerKVCache.cs` compile-ownership to `Nivara.Samples`; exclude from `NivaraChat`. (only if decision 1 approved)
2. Update `tests/Nivara.Tests/Nivara.Tests.csproj`: remove 3 CLI ProjectReferences.
3. Make process-spawning tests locate CLI DLLs reliably after reference removal (per decision 3).
4. Address remaining `NivaraChat.*`/`NivaraInference.*` source refs per decision 2.
5. Build, format, targeted tests.

## Verification steps (ask before running tests)

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask first): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Samples|FullyQualifiedName~Qwen|FullyQualifiedName~Inference|FullyQualifiedName~ClassifierCliArgumentTests|FullyQualifiedName~BatchedTransformerSilkWeightsTests|FullyQualifiedName~SilkTinyShakespeare"`
- Confirm no unintended compile-time ProjectReference remains in Nivara.Tests.csproj.
- Confirm process-spawning tests still pass.

## Planned commit list

1. `docs: plan Wave 5 CLI reference removal in TODO.md` (this)
2. `refactor: promote transformer test deps to Nivara.Samples` (decision 1; if approved)
3. `refactor: remove CLI project references from Nivara.Tests` (csproj + DLL-locate fix per decision 3)
4. (optional) namespace/string cleanup if decision 2 requires it
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] (none yet) — record any deferred/follow-up issues created during execution here.

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log — don't rely on memory or wait until the end of the plan.

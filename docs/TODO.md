# TODO — Align decision model surface to MEAI (IDecisionClient) and remove TypeSafeAI

Branch: `khurram/meai-decision` (off `main`)

## Problem

Nivara's decision-model sample surface depends on the external `TypeSafeAI` (tryAGI SystemOne) NuGet package for wire/DTO/client types (`ITypeSafeClient`, `SystemOneRequest/Response`, `QuestionSet`, choice/score/noul question+answer types). Microsoft.Extensions.AI now ships a provider-neutral decision abstraction (merged dotnet/extensions #7795/#7796/#7999, OpenAI adapter #7957) in the already-pinned `Microsoft.Extensions.AI.Abstractions`/`Microsoft.Extensions.AI` 11.1.0 packages (`MEAI001`, experimental). Nivara should align to that ecosystem shape and drop `TypeSafeAI`.

## Grounding (G1)

- Confirmed by reading PRs via `gh` (#7795/#7796/#7999/#7957) and by inspecting local NuGet packages:
  - `Microsoft.Extensions.AI.Abstractions` 11.1.0 contains Layer 1 decision types (`IDecisionClient`, `DecisionRequest/Response/Options`, `DecisionQuestion/Answer` hierarchy, `DecisionClientMetadata`, `DecisionClientExtensions`).
  - `Microsoft.Extensions.AI` 11.1.0 contains Layer 2 + DI/middleware (`DecisionDefinition<TResult>`, typed `GetDecisionAsync`, `AsAIFunction`, `DecisionClientBuilder`, logging/configure-options, `AddDecisionClient`).
- MS Learn does not yet document these APIs; source of truth is the dotnet/extensions PRs + shipped package surface.
- MEAI contract rules (from 7795/7957): one answer per question in request order; unanswered is in-band (`UnansweredDecisionAnswer`/`DecisionUnansweredReason.Refusal`); do not threshold/calibrate/renormalize/retry; map supported content faithfully or throw `NotSupportedException` (never silently drop); unmappable provider output => `InvalidOperationException`; transport/provider exceptions propagate.
- Laya is Nivara's in-process decision engine (`src/Nivara.Extensions/AI/` + `src/Nivara.Extensions/Silk/`). TypeSafeAI was only the contract/client layer in samples.

## Mapping (TypeSafe/Laya -> MEAI)

- `ITypeSafeClient.SystemOneAsync` -> `IDecisionClient.GetDecisionAsync`
- noul (yes/no probability) -> `BinaryDecisionQuestion/Answer` (`TrueProbability`) <-> `LayaQuestionType.Noul` / `LayaDecision.NoulProbability`
- choice -> `ChoiceDecisionQuestion/Answer` <-> `LayaQuestionType.Choice`
- score (ordered levels) -> `ScoreDecisionQuestion/Answer` <-> `LayaQuestionType.Score`
- `TypeSafeContent` text/JSON flattening -> `DecisionRequest.State` JSON -> text (and supported `AIContent` only; otherwise `NotSupportedException`)

## Proposed changes

1. **Core adapter (Nivara.Extensions.AI, additive public API)**
   - Add `NivaraLayaDecisionClient : IDecisionClient` (or `LayaDecisionClient`) implementing MEAI Layer 1 over existing Laya runtime (`ILayaGpuSession`, `Gpt2BpeTokenizer`, `LayaPromptBuilder`, `LayaCalibration`).
   - Port load/precision/device/phase-timing behavior from `samples/NivaraInference/NivaraTypeSafeClient.cs`.
   - Add MEAI<->Laya mapping (state JSON/text flattening, question mapping, answer mapping, refusal/unsupported handling) following 7795/7957 contract rules.
   - Expose `DecisionClientMetadata` (`SupportedKinds` binary/choice/score).

2. **Samples: ditch TypeSafeAI**
   - `samples/Nivara.Samples/Inference/NivaraTypeSafeLayaMapping.cs` -> replace with MEAI<->Laya mapping (or move to shared location used by client/tests).
   - `samples/NivaraInference/NivaraTypeSafeClient.cs` -> remove/replace with core adapter usage.
   - `samples/NivaraInference/TypeSafe.cs` / `Program.cs` -> use `IDecisionClient` (+ Layer 2 `DecisionDefinition<T>` where ergonomic) instead of `TypeSafeAI.QuestionSet`/`ITypeSafeClient`; keep `typesafe` CLI entry working.
   - `samples/NivaraVdm/*` -> remove unused `TypeSafeAI` PackageReference and TypeSafe-only wording where no longer accurate (endpoint remains hand-rolled JSON; no TypeSafe types used).
   - Remove `TypeSafeAI` from `Directory.Packages.props` and all csproj refs.

3. **Tests**
   - Update `tests/Nivara.Tests/Inference/NivaraTypeSafeClientTests.cs` to MEAI decision mapping/client assertions (same coverage: content/state flattening, binary/choice/score mapping, confidence/probabilities, null/empty cases).
   - Run targeted inference/Laya tests.

4. **Docs**
   - Add `docs/research/MEAI-DECISION.md` (grounding notes, this PR context).
   - Update `docs/DECISION-MODELS.md`, `docs/LAYA.md`, `samples/NivaraInference/README.md`, `samples/NivaraVdm/README.md` to frame around MEAI `IDecisionClient` (MEAI001) + Laya in-process impl (+ Azure OpenAI Decisions as cloud service analogue), not TypeSafeAI SDK.
   - Update AGENTS.md / snippets only if affected.

## Blast radius

- New public type in `Nivara.Extensions` (additive): Laya MEAI decision client/adapter.
- Samples: `NivaraInference`, `Nivara.Samples`, `NivaraVdm` (remove TypeSafeAI dependency/usage).
- Tests: `tests/Nivara.Tests/Inference/NivaraTypeSafeClientTests.cs` (rename/adapt).
- Central package: remove `TypeSafeAI` from `Directory.Packages.props`.
- Docs: decision/Laya/sample READMEs + research note.
- No core `Nivara` package behavior change; no storage/execution/AutoDiff kernel changes.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Inference|FullyQualifiedName~Laya"`
- Docs gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR
- Grep confirms no remaining `TypeSafeAI`/`ITypeSafeClient`/`QuestionSet` usage (except historical commit messages none).

## Planned commits (logical units)

1. `docs: capture MEAI decision research notes`
2. `docs: plan MEAI decision alignment in TODO`
3. `feat: add Laya IDecisionClient adapter`
4. `refactor: move inference sample to MEAI decision API and drop TypeSafeAI`
5. `docs: update decision-model docs for MEAI alignment`
6. `docs: remove TODO plan after execution`

## GitHub issues log

- (none yet)

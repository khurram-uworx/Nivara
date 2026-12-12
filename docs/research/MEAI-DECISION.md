# MEAI Decision APIs (dotnet/extensions #7795/#7796/#7999/#7957)

Captured 2026-12-12 while evaluating how Nivara should align with the upcoming Microsoft.Extensions.AI (MEAI) decision ecosystem. Sources were the merged dotnet/extensions PRs (via `gh`); Microsoft Learn does not yet document these APIs and the carrying MEAI package version is not yet on nuget.org (latest `Microsoft.Extensions.AI.Abstractions` on nuget.org remains 11.1.0 as of this note).

## Status / provenance

| PR | Merged | Scope | What it adds |
|---|---|---|---|
| #7795 | 2026-12-05 | `Microsoft.Extensions.AI.Abstractions` (Layer 1) | Provider-neutral decision contract + exchange types (`MEAI001`, experimental) |
| #7796 | 2026-12-05 | `Microsoft.Extensions.AI` (Layer 2) | Typed definition/binding + `AsAIFunction` interop over Layer 1 |
| #7999 | 2026-12-07 | Abstractions + `Microsoft.Extensions.AI` | `DelegatingDecisionClient`, `DecisionClientBuilder`, logging/configure-options middleware, DI (`AddDecisionClient`) |
| #7957 | 2026-12-07 | `Microsoft.Extensions.AI.OpenAI` | `OpenAIDecisionClient : IDecisionClient` adapter over `OpenAI.Decisions.DecisionsClient` (reference implementation) |

All are marked `[Experimental(DiagnosticIds.Experiments.AIDecisions, UrlFormat = DiagnosticIds.UrlFormat)]` (`MEAI001`).

## Layer 1 — provider contract (Abstractions)

Core interface (same shape role as `IChatClient`):

```csharp
public interface IDecisionClient : IDisposable
{
    Task<DecisionResponse> GetDecisionAsync(
        DecisionRequest request,
        DecisionOptions? options = null,
        CancellationToken cancellationToken = default);

    object? GetService(Type serviceType, object? serviceKey = null);
}
```

Request/response:
- `DecisionRequest` = ordered `Questions` + optional JSON `State` (cloned) + optional ordered `Contents` (`IList<AIContent>`, read-only snapshot). A request must provide state or non-empty contents (validated by the implementation at execution). State and contents are shared by every question.
- `DecisionResponse` = `Answers` (one per question, request order), `ModelId`, `Usage`, `RawRepresentation`, `AdditionalProperties`; `GetAnswer(questionId)` for exact-id lookup.

Question/answer kinds (JSON polymorphic, discriminator `$type` = `binary|choice|score|unanswered`):
- `BinaryDecisionQuestion(id, instructions?, trueDescription?, falseDescription?)` -> `BinaryDecisionAnswer(questionId, trueProbability)`.
- `ChoiceDecisionQuestion(id, candidates, instructions?)` -> `ChoiceDecisionAnswer(questionId, selectedCandidateId, probabilities)`.
- `ScoreDecisionQuestion(id, orderedLevels, instructions?)` -> `ScoreDecisionAnswer(questionId, score?, probabilities)`; `GetExpectedScore(question)` computes normalized expected level position (ignores unknown IDs, order-independent).
- `UnansweredDecisionAnswer(questionId, kind)` with optional `Reason` (`DecisionUnansweredReason.Refusal` well-known). Per-question "could not answer" stays in-band so other answers are preserved.

Supporting types: `DecisionCandidate(id, description?)`, `DecisionScoreLevel(id, description?)`, `DecisionProbability(id, value)`, `DecisionKind`, `DecisionOptions` (`ModelId`, `RawRepresentationFactory`, `AdditionalProperties`), `DecisionClientMetadata` (`ProviderName`, `ProviderUri`, `DefaultModelId`, `SupportedKinds`).

Convenience: `DecisionClientExtensions.GetDecisionAsync<TState>(...)` serializes state with `AIJsonUtilities.DefaultOptions` or supplied `JsonSerializerOptions` (AOT: pass source-generated context options). `AIContent` is not valid as state (goes in `contents`).

## Layer 2 — typed interop (Microsoft.Extensions.AI)

- `DecisionDefinition<TResult>.Create(builder => ..., serializerOptions?)` binds one direct result property per question; question id = property's JSON name. Builder methods: `Choice<TEnum>(selector, instructions?)` (enum values become candidates by JSON string name; `[Description]` used), `BinaryProbability(selector, instructions?)`, `Score(selector, levels, instructions?)`, `ExpectedScore(selector, levels, instructions?)`.
- Typed `GetDecisionAsync<TState,TResult>` binds the response into `DecisionResponse<TResult> : DecisionResponse` (`Result`). Binding validates answer/question match (id/kind/candidate/level) and throws `DecisionUnansweredException` for unanswered *bound* questions; materializes via the definition's `JsonTypeInfo`.
- `definition.AsAIFunction<TState>(client, functionOptions?, decisionOptions?)` exposes a tool (default name `EvaluateDecision`, input = `TState`, output = `TResult`); definition serializer options must cover both state and result contracts.
- `GetChoiceDistribution<TEnum>(response, selector)` reads a choice distribution keyed by enum.

## Middleware / DI (#7999)

Mirrors chat: `DelegatingDecisionClient` (Abstractions); `DecisionClientBuilder` + `Use`/`Use(innerFactory)` pipeline; `ConfigureOptionsDecisionClient` / `ConfigureOptions`; `LoggingDecisionClient` / `UseLogging`; `AddDecisionClient(...)` service-collection registration.

## OpenAI adapter (#7957) — implementation reference

`OpenAIDecisionClient` maps MEAI decisions to `OpenAI.Decisions`:
- validates request has state or contents; builds `DecisionCreationOptions` (`Model` from options/default); state JSON object -> JSON input part, string -> text, other JSON -> raw JSON text; contents map `TextContent`/image `DataContent`/`UriContent` (image detail via `AdditionalProperties["detail"]`), else `NotSupportedException`.
- maps questions: binary -> predicate (true/false descriptions folded into instructions), choice -> choice (text descriptions only), score -> score. Required-instructions APIs get an empty text part when none supplied.
- maps answers back by question id; unknown/unreturned -> `UnansweredDecisionAnswer`; refusal -> unanswered with `Reason.Refusal`; type mismatch -> `InvalidOperationException`; confidence stored in `AdditionalProperties["confidence"]`; score clamped to level scale; probabilities deduped (last wins); float->double via round-trippable string to avoid binary widening artifacts.
- `GetService` exposes metadata / underlying client / self.

## Contract rules that matter for Nivara

- One answer per question, in request order; preserve per-question refusal in-band (`UnansweredDecisionAnswer`).
- Do not threshold, calibrate, renormalize, or retry inside the abstraction/client; report provider-observed probabilities.
- Map supported inputs faithfully; throw `NotSupportedException` for unsupported input/content; never silently drop input.
- Provider-output-that-cannot-be-mapped -> `InvalidOperationException`; transport/provider exceptions propagate unchanged.
- `AIContent.RawRepresentation` may carry provider-native parts; `RawRepresentationFactory` / `AdditionalProperties` carry provider options.

## Mapping to Nivara (implemented)

Nivara's decision *engine* is Laya (`src/Nivara.Extensions/AI/` — `LayaPromptBuilder`/`LayaQuestion`/`LayaDecision`/`LayaCalibration`/head, Silk runtime). TypeSafeAI was the former wire/client contract used by samples; it has been replaced by MEAI decision abstractions.

- `samples/Nivara.Samples/Inference/NivaraLayaDecisionMapping.cs` — MEAI decision (binary/choice/score, `AIContent` state) <-> Laya mapping.
- `samples/NivaraInference/NivaraLayaDecisionClient.cs` — in-process Laya exposed as `IDecisionClient` (MEAI001).
- `samples/NivaraInference/TypeSafe.cs` / `Program.cs` — CLI demo/benchmark/verify over `IDecisionClient`.
- `tests/Nivara.Tests/Inference/NivaraLayaDecisionMappingTests.cs` — mapping tests.
- `samples/NivaraVdm` — MEAI+MEVD+AutoDiff composition; hand-rolled SystemOne-shaped `/v1/systemone` JSON endpoint (no TypeSafeAI package).

Semantic mapping is direct:
- MEAI `BinaryDecisionQuestion/Answer` (true-probability) <-> `LayaQuestionType.Noul` / `LayaDecision.NoulProbability` (formerly TypeSafe "noul").
- MEAI `ChoiceDecisionQuestion/Answer` <-> `LayaQuestionType.Choice`.
- MEAI `ScoreDecisionQuestion/Answer` (ordered levels) <-> `LayaQuestionType.Score`.

## Decision (direction)

Align Nivara to the MEAI decision shape (7795/7796/7999; 7957 as implementation reference) and remove the `TypeSafeAI` dependency. Implement a Laya-backed `IDecisionClient` (in-process engine adapter) and move samples/tests/docs to the MEAI decision API (Layer 2 `DecisionDefinition<T>`/`AsAIFunction` for ergonomics, DI builder for ecosystem fit). Because the carrying MEAI package is not on nuget.org yet, the implementation must either consume a nightly/feed build carrying these APIs or stage behind a temporary MEAI001-compatible shim that is removed once the package lands.

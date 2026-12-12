# MEAI Decision APIs (dotnet/extensions #7795/#7796/#7999/#7957)

Captured 2026-12-12 while evaluating how Nivara should align with the Microsoft.Extensions.AI (MEAI) decision ecosystem. Sources were the merged dotnet/extensions PRs (via `gh`) and the shipped `Microsoft.Extensions.AI.Abstractions` 11.1.0 package XML (local NuGet cache). Microsoft Learn does not yet document the .NET `IDecisionClient` surface; the Azure OpenAI Decisions docs describe the same problem space from the service side.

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
- Each answer keeps the question's `Kind` (including `UnansweredDecisionAnswer`).
- Do not threshold, calibrate, renormalize, or retry inside the abstraction/client; report provider-observed probabilities.
- Probabilities may be partial, in any order, or not sum to one; `BinaryDecisionAnswer` carries only `trueProbability`; `ScoreDecisionAnswer.Score` is a provider-reported zero-based level position (or `null`) and `GetExpectedScore(question)` computes the expected position from probabilities (weights by level position, ignores unknown IDs, order-independent).
- Map supported inputs faithfully; throw `NotSupportedException` for unsupported input/content; never silently drop input.
- Provider-output-that-cannot-be-mapped -> `InvalidOperationException`; transport/provider exceptions propagate unchanged.
- `AIContent.RawRepresentation` may carry provider-native parts; `RawRepresentationFactory` / `AdditionalProperties` carry provider options.

## Learnings applied in Nivara (from #7795/#7796/#7999/#7957)

- **#7795 (contract):** Nivara clients return one answer per question in request order and keep abstention in-band as `UnansweredDecisionAnswer(questionId, question.Kind)` with `Reason=Refusal`; they do not renormalize provider/engine probabilities (VDM subset-restriction reports the selected candidate probabilities as observed). Binary maps to `trueProbability` only; score reports per-level probabilities and sets `Score` from expected-position semantics.
- **#7796 (typed interop):** `DecisionDefinition<TResult>` / `AsAIFunction<TState>` are the natural next ergonomics layer over Nivara decision clients (typed result binding, tool exposure) once a stable MEAI package is consumed; no Nivara-specific parallel type system is needed.
- **#7999 (middleware/DI):** `DecisionClientBuilder`/`DelegatingDecisionClient`/`AddDecisionClient` are the composition path for logging, options, telemetry, and registration; Nivara clients should remain plain `IDecisionClient` implementations so they compose.
- **#7957 (adapter reference):** confirms the mapping discipline used by Nivara adapters: validate request has state or contents; map supported inputs, throw for unsupported; map answers by question id; unknown/unreturned -> unanswered; refusal preserved; do not silently drop input.

## Mapping to Nivara (implemented)

Nivara's decision engines sit behind MEAI `IDecisionClient`:

- **Laya (trained typed head, samples):** `samples/Nivara.Samples/Inference/NivaraLayaDecisionMapping.cs` maps MEAI decision (binary/choice/score, `AIContent` state) <-> Laya; `samples/NivaraInference/NivaraLayaDecisionClient.cs` exposes in-process Laya as `IDecisionClient`; `samples/NivaraInference/SystemOneHttpDecisionClient.cs` is the SystemOne HTTP adapter; tests in `tests/Nivara.Tests/Inference/NivaraLayaDecisionMappingTests.cs`.
- **VDM (vector decision model, Extensions):** `src/Nivara.Extensions/AI/VdmDecisionClient.cs` exposes VDM as in-process `IDecisionClient` over `OutcomeStore` + optional `VdmLinearChoiceHead` (`Nivara.AI`). It uses MEAI abstraction types only (no new engine-side decision types), supports choice/binary/score, honors per-question option restriction, reports observed probabilities, and returns in-band refusal when evidence is insufficient. `samples/NivaraVdm` composes the same engine for the end-to-end MEAI+MEVD+AutoDiff demo/endpoint.

Semantic mapping:
- MEAI `BinaryDecisionQuestion/Answer` (true-probability) <-> Laya `LayaQuestionType.Noul` / `LayaDecision.NoulProbability`; VDM maps binary to fixed `true`/`false` option ids.
- MEAI `ChoiceDecisionQuestion/Answer` <-> Laya/VDM choice options/candidates.
- MEAI `ScoreDecisionQuestion/Answer` (ordered levels) <-> Laya score / VDM ordered level ids.

## What's next

- Exercise `DecisionDefinition<TResult>` / `AsAIFunction` over `VdmDecisionClient` and the Laya client (typed binding + tool exposure) on the pinned MEAI 11.1.0 package.
- Add DI/middleware composition examples (`DecisionClientBuilder`/`AddDecisionClient`) once a consumer needs logging/telemetry/options layering.
- Consider exposing knobs for VDM nearest-outcome (`k`/`minSupport`/`goal`) and routing `samples/NivaraVdm` endpoint through `VdmDecisionClient` (tracked as follow-ups).
- Revisit when newer MEAI decision packages land (AOT/source-gen shape, OpenAI adapter behavior) and keep Nivara adapters aligned with the contract rules above.

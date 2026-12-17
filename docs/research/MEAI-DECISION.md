# MEAI Decision APIs (dotnet/extensions #7795/#7796/#7999/#7957)

Captured 2026-12-12, expanded 2026-12-13 from the merged dotnet/extensions PRs. This is a learning hub for the new Microsoft.Extensions.AI (MEAI) **decision** surface: provider-neutral, closed-form decision making (not chat text generation). It is written for humans and agents working in this repo.

> Status: **experimental** (`MEAI001`). The .NET `IDecisionClient` API is not yet documented on Microsoft Learn; the Azure OpenAI "Decisions" service docs describe the same problem space from the service side. Treat this document as the local working reference until official docs land.

## Mental model

- A **decision** evaluates one shared input (state + optional `AIContent`) against a batch of **closed-form questions** and returns a **probability distribution per question** over the outcomes the question allows.
- The contract is deliberately narrow: it carries questions to a provider and returns the answers the provider observed. It does **not** threshold, calibrate, renormalize, retry, or turn probabilities into business decisions. The application owns policy.
- Shape parallels chat: `IDecisionClient` / `DecisionRequest` / `DecisionResponse` / `DecisionOptions` mirror `IChatClient` / `ChatMessage`+options / `ChatResponse` / `ChatOptions`. Middleware/DI mirror the chat pipeline.

## Packages / availability

| Package | Layer | What it owns |
|---|---|---|
| `Microsoft.Extensions.AI.Abstractions` | 1 (contract) | `IDecisionClient`, request/response/question/answer types, metadata, extensions (`MEAI001`) |
| `Microsoft.Extensions.AI` | 2 (interop + middleware) | `DecisionDefinition<TResult>` typed binding, `AsAIFunction`, `DecisionClientBuilder`, `DelegatingDecisionClient`, logging/options/DI |
| `Microsoft.Extensions.AI.OpenAI` | adapter | `AsIDecisionClient()` over `OpenAI.Decisions.DecisionsClient` (reference implementation) |

Nivara currently consumes MEAI abstraction types (see "Mapping to Nivara"). The OpenAI .NET SDK Decisions surface is itself experimental.

## The PRs (primary source)

| PR | Merged | Scope | What it adds | Why it matters |
|---|---|---|---|---|
| [#7795](https://github.com/dotnet/extensions/pull/7795) | 2026-12-05 | Abstractions (Layer 1) | Provider-neutral contract + exchange types (`MEAI001`) | Defines the semantics everyone must follow (ordering, refusal, probability honesty, content rules). |
| [#7796](https://github.com/dotnet/extensions/pull/7796) | 2026-12-05 | `Microsoft.Extensions.AI` (Layer 2) | Typed definition/binding + `AsAIFunction` over Layer 1 | Ergonomic, AOT-friendly typed results and tool exposure; keeps typing out of Abstractions (same split as `ChatResponse<T>`). |
| [#7999](https://github.com/dotnet/extensions/pull/7999) | 2026-12-07 | Abstractions + `Microsoft.Extensions.AI` | `DelegatingDecisionClient`, `DecisionClientBuilder`, logging/configure-options middleware, DI (`AddDecisionClient`) | Composition story (logging/options/telemetry/registration) mirrors chat. |
| [#7957](https://github.com/dotnet/extensions/pull/7957) | 2026-12-07 | `Microsoft.Extensions.AI.OpenAI` | `OpenAIDecisionClient : IDecisionClient` adapter over `OpenAI.Decisions.DecisionsClient` | Reference implementation: shows real request/answer mapping and contract enforcement. |

To re-fetch the source material (agents): `gh pr view <number> --repo dotnet/extensions --json number,title,body,mergedAt,url,files`.

### Design decisions worth knowing (from the PR discussions)

- **Name is `GetDecisionAsync`, not `GetResponseAsync`.** Matches the OpenAI `DecisionsClient.CreateDecisionAsync`/decision resource, follows MEAI's `GetTextAsync`/`GetAudioAsync` naming, and avoids ambiguity when one class implements both `IChatClient` and `IDecisionClient`.
- **Refusal is in-band.** A per-question refusal becomes `UnansweredDecisionAnswer` (with `DecisionUnansweredReason.Refusal`) so valid answers to other questions are preserved. Representing refusal as `false`/low score would be wrong. Whole-call failures remain exceptions.
- **No `Validate` / no `DecisionClientException` / no `DecisionProtocolException`.** Implementations are trusted to correlate (like `IChatClient`); mapping failures throw `InvalidOperationException`; provider/transport exceptions propagate unchanged so existing retry policies classify them.
- **Probabilities are reported as observed.** Constructors/adapter do not require a complete, request-ordered distribution or a selected choice present in the distribution; score is not range-checked against levels at construction. Consumers that hold the question (typed binding, app logic) do the question-aware checks.
- **`State` + `Contents` are both request-level inputs shared by every question.** State is a JSON `JsonElement?` (cloned on assignment). Contents are an `IList<AIContent>` read-only snapshot. A request needs state or non-empty contents (validated at execution). `AIContent` passed as state is an `ArgumentException` — it belongs in `contents`.
- **Content handling is stricter than chat.** Implementations must map each content item faithfully or throw `NotSupportedException`, and must never silently drop content (a dropped input changes the decision).
- **Reference guidance placement (no new API):** pass reference material/rubric as `TextContent` in `contents` or include it in `State`; per-question guidance goes in `Instructions`; provider-specific channels go through `RawRepresentationFactory` / `AdditionalProperties`.

## Layer 1 — provider contract (Abstractions, #7795)

Core interface (same role as `IChatClient`):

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

### Request / response

- `DecisionRequest` = `new DecisionRequest(questions) { State = ..., Contents = ... }`.
  - `State` (`JsonElement?`, cloned on set): JSON input shared by every question. A JSON string is a string state; explicit JSON `null` reads back as absent after round-trip.
  - `Contents` (`IList<AIContent>`, read-only snapshot): ordered multimodal inputs (text, images, ...) shared by every question.
  - `Questions` (`IReadOnlyList<DecisionQuestion>`): ordered.
- `DecisionResponse` = `Answers` (`IList<DecisionAnswer>`, settable, one per question in request order), `ModelId`, `Usage`, `RawRepresentation`, `AdditionalProperties`; `GetAnswer(questionId)` for exact-id lookup.

### Question / answer kinds

Polymorphic JSON (`$type` = `binary|choice|score|unanswered`). Constructors take the id, then required candidates/levels, then optional instructions.

| Question | Key fields | Answer | Key fields |
|---|---|---|---|
| `BinaryDecisionQuestion` | `Instructions?`, `TrueDescription?`, `FalseDescription?` | `BinaryDecisionAnswer` | `TrueProbability` (double) |
| `ChoiceDecisionQuestion` | `Candidates` (`DecisionCandidate(id, description?)`), `Instructions?` | `ChoiceDecisionAnswer` | `SelectedCandidateId`, `Probabilities` (`DecisionProbability(id, value)`) |
| `ScoreDecisionQuestion` | ordered `Levels` (`DecisionScoreLevel(id, description?)`), `Instructions?` | `ScoreDecisionAnswer` | `Score?` (provider-reported, zero-based level position), `Probabilities`, `GetExpectedScore(question)` |
| — | — | `UnansweredDecisionAnswer` | `Reason?` (`DecisionUnansweredReason.Refusal` well-known); keeps the question's `Kind` |

Supporting types: `DecisionKind` (`Binary|Choice|Score`), `DecisionProbability(id, value)`, `DecisionOptions` (`ModelId`, `RawRepresentationFactory`, `AdditionalProperties`, `Clone()`), `DecisionClientMetadata` (`ProviderName`, `ProviderUri`, `DefaultModelId`, `SupportedKinds`).

### Convenience extensions

`DecisionClientExtensions.GetDecisionAsync<TState>(...)` serializes state with `AIJsonUtilities.DefaultOptions` or a supplied `JsonSerializerOptions` (AOT: pass source-generated context options). There is also `GetService<TService>()`.

### Basic usage (Layer 1)

```csharp
using Microsoft.Extensions.AI;

DecisionResponse response = await client.GetDecisionAsync(
    new DecisionRequest(
    [
        new BinaryDecisionQuestion("refund", "Is the customer asking for a refund?"),
        new ChoiceDecisionQuestion("category",
            [new("billing", "Payment, invoice, or charge concerns."), new("technical", "Product defects, errors, or outages.")],
            "Classify the customer's main concern."),
    ])
    {
        State = JsonSerializer.SerializeToElement(new { ticketId = "T-1001", text = "I was charged twice this month." }),
        Contents = [new DataContent(screenshotBytes, "image/png")],
    });

foreach (DecisionAnswer answer in response.Answers)
{
    switch (answer)
    {
        case ChoiceDecisionAnswer choice:
            Console.WriteLine($"{choice.QuestionId} -> {choice.SelectedCandidateId}");
            break;
        case BinaryDecisionAnswer binary:
            Console.WriteLine($"{binary.QuestionId} -> p(true)={binary.TrueProbability:0.###}");
            break;
        case ScoreDecisionAnswer score:
            Console.WriteLine($"{score.QuestionId} -> score={score.Score}");
            break;
        case UnansweredDecisionAnswer unanswered:
            Console.WriteLine($"{unanswered.QuestionId} -> unanswered ({unanswered.Reason?.Value})");
            break;
    }
}

// Exact lookup by id:
DecisionAnswer category = response.GetAnswer("category");
```

Notes:
- A request with neither state nor contents throws `ArgumentException` at execution.
- Distributions may be partial, in any order, or not sum to 1. Do not assume completeness.
- `BinaryDecisionAnswer` carries only `trueProbability` (derive `false` as `1 - p` only if your app decides that is meaningful; the abstraction does not).
- For `ScoreDecisionAnswer`, `Score` is the provider-reported zero-based level position (or `null`). `GetExpectedScore(question)` computes the expected position from probabilities (weights by level position, ignores unknown IDs, order-independent).

## Layer 2 — typed interop (Microsoft.Extensions.AI, #7796)

Layer 2 binds decisions to a .NET result type (same split as `ChatResponse<T>`).

- `DecisionDefinition<TResult>.Create(builder => ..., serializerOptions?)` binds one direct result property per question; question id = the property's JSON name (from the supplied `JsonSerializerOptions`).
- Builder methods:
  - `Choice<TEnum>(selector, instructions?)` — enum members become candidates by JSON string name; `[Description]` becomes the candidate description.
  - `BinaryProbability(selector, instructions?)` — binds true probability to `double`.
  - `Score(selector, levels, instructions?)` — binds provider-reported score; throws `InvalidOperationException` if the provider did not report one.
  - `ExpectedScore(selector, levels, instructions?)` — binds `GetExpectedScore(question)`; throws if the distribution has no positive probability.
- Typed `GetDecisionAsync<TState,TResult>` (extensions) serializes state with the definition's `SerializerOptions` and returns `DecisionResponse<TResult> : DecisionResponse` with a bound `Result`.
- Binding validates answer/question match (id, kind, selected candidate declared, probability IDs declared, reported score within level scale). Distributions may be partial/out of order. Throws `DecisionUnansweredException` (carries `Response`, `QuestionIds`) when a question that `TResult` binds is unanswered; unanswered questions not bound by `TResult` are ignored.
- `GetChoiceDistribution<TEnum>(response, selector)` reads the reported distribution keyed by enum (can be partial).
- `definition.AsAIFunction<TState>(client, functionOptions?, decisionOptions?)` exposes an `AIFunction` (default name `EvaluateDecision`, input = `TState`, output = `TResult`). Give each registered decision tool a distinct `AIFunctionFactoryOptions.Name`. `DecisionOptions` is copied at creation and cloned per invocation. The definition's serializer options must cover both state and result (combine source-generated contexts if needed).

```csharp
using Microsoft.Extensions.AI;

public enum TicketCategory { Billing, Technical }
public sealed record TicketDecision(TicketCategory Category, double RefundProbability, double Urgency);
public sealed record SupportTicket(string Id, string Text);

DecisionDefinition<TicketDecision> definition = DecisionDefinition<TicketDecision>.Create(builder =>
{
    builder.Choice(r => r.Category, "Classify the customer's main concern.");
    builder.BinaryProbability(r => r.RefundProbability, "Is the customer asking for a refund?");
    builder.ExpectedScore(r => r.Urgency,
        [new("low", "Can wait."), new("medium", "Handle today."), new("high", "Needs immediate attention.")]);
});

DecisionResponse<TicketDecision> response = await client.GetDecisionAsync(
    new SupportTicket("T-1001", "I was charged twice this month."),
    definition);

TicketDecision decision = response.Result; // typed
IReadOnlyDictionary<TicketCategory, double> categories = response.GetChoiceDistribution(r => r.Category);

// Expose as a tool (default name "EvaluateDecision"):
AIFunction tool = definition.AsAIFunction<SupportTicket>(client,
    new AIFunctionFactoryOptions { Name = "EvaluateTicket" });
```

Notes:
- Contents-only (no state) typed evaluation is not a typed overload: build `new DecisionRequest(definition.Questions) { Contents = [...] }` and call the untyped `IDecisionClient.GetDecisionAsync`.
- `Score` vs `ExpectedScore`: use `Score` when you need the provider's reported level; use `ExpectedScore` when you want a probability-weighted position over the declared levels.
- For AOT, the state type must be covered by the same serializer options as the result type (one source-generated context, or `JsonTypeInfoResolver.Combine`).

## Middleware / DI (Microsoft.Extensions.AI, #7999)

The composition model mirrors chat:

- `DelegatingDecisionClient` (Abstractions): base class for middleware.
- `DecisionClientBuilder` + `AsBuilder()`: compose middleware around an inner client (`Use` / `Use(innerFactory)`).
- `ConfigureOptions(...)` / `ConfigureOptionsDecisionClient`: applies defaults to a **clone** of each call's `DecisionOptions`.
- `UseLogging(...)` / `LoggingDecisionClient`: logs invocation/completion/cancellation (Debug) and failure (Error); logs request/options/response JSON only at **Trace** because they contain state/contents.
- `AddDecisionClient(...)` / `AddKeyedDecisionClient(...)`: register a pipeline as `IDecisionClient` (singleton by default).
- OpenTelemetry and caching middleware are intentionally deferred.

```csharp
using Microsoft.Extensions.AI;
using Microsoft.Extensions.DependencyInjection;

var services = new ServiceCollection();

services.AddDecisionClient(sp =>
    new OpenAIDecisionClient(innerDecisionsClient, "gpt-6-luna")
        .AsBuilder()
        .ConfigureOptions(o => o.ModelId ??= "gpt-6-luna")
        .UseLogging()
        .Build());

ServiceProvider provider = services.BuildServiceProvider();
IDecisionClient client = provider.GetRequiredService<IDecisionClient>();
```

The typed Layer 2 APIs (`GetDecisionAsync<TState,TResult>`, `AsAIFunction`) work unchanged over a built pipeline.

## OpenAI adapter (Microsoft.Extensions.AI.OpenAI, #7957) — reference implementation

`OpenAIClientExtensions.AsIDecisionClient(this DecisionsClient, string? defaultModelId = null)` wraps `OpenAI.Decisions.DecisionsClient` as an `IDecisionClient`. It only translates and enforces the contract; it does not post-process probabilities.

### Mapping

| MEAI abstraction | OpenAI Decisions |
|---|---|
| `DecisionRequest.State` (JSON object) | `input_json` content part |
| `DecisionRequest.State` (JSON string) | `input_text` |
| `DecisionRequest.State` (other JSON, incl. explicit `null`) | `input_text` with raw JSON text |
| `TextContent` | `input_text` |
| Image `DataContent` / `UriContent` (+ optional `"detail"` additional property) | `input_image` |
| `AIContent.RawRepresentation` already a native part | passed through as-is |
| `BinaryDecisionQuestion` | `predicate` (true/false descriptions appended to instructions; predicates have no outcome descriptions) |
| `ChoiceDecisionQuestion` / `DecisionCandidate` | `choice` / `choices[].value` |
| `ScoreDecisionQuestion` / `DecisionScoreLevel` | `score` / `levels[].label` |
| `DecisionOptions.ModelId`, `RawRepresentationFactory` | `model`, pre-populated `DecisionCreationOptions` |
| refusal answer | `UnansweredDecisionAnswer` with `DecisionUnansweredReason.Refusal` |
| choice/score `confidence` | `AdditionalProperties["confidence"]` |
| usage (incl. cached/reasoning tokens) | `UsageDetails` |
| native answer / decision resource | `RawRepresentation` on each answer and on response |

### Contract enforcement in the adapter

- Correlates native answers to questions by name; returns one answer per question in request order. A question the service did not answer -> `UnansweredDecisionAnswer` (no reason). Answers to unasked questions are ignored; repeated name -> last wins.
- Wrong-kind answer -> `InvalidOperationException` (cannot be represented). Probabilities passed through as reported (order preserved, omissions kept; duplicate id -> last wins). Checking IDs against the question is left to the consumer (e.g. typed binding).
- Score probabilities keyed by level label; reported score clamped to the level scale to absorb rounding. Single-precision values converted without widening artifacts (e.g. `0.1f` -> `0.1`); non-finite or out-of-range values throw `InvalidOperationException`.
- Request with no state (`null`) and no contents throws `ArgumentException` before any service call. Explicit JSON-null state counts as state.
- Unsupported content -> `NotSupportedException` (never dropped). Candidate/level descriptions must be text (OpenAI supports only text there).
- SDK exceptions (e.g. `ClientResultException`) propagate unchanged; no wrapping/transient classification.
- Caller owns the `DecisionsClient`; disposing the adapter does nothing. `GetService` exposes `DecisionClientMetadata` (provider `openai`, endpoint, default model, all three kinds) and the underlying `DecisionsClient`.

## Contract rules (apply to every implementation)

- One answer per question, in request order; preserve per-question refusal in-band (`UnansweredDecisionAnswer`).
- Each answer keeps the question's `Kind` (including `UnansweredDecisionAnswer`).
- Do not threshold, calibrate, renormalize, or retry inside the abstraction/client; report provider-observed probabilities.
- Probabilities may be partial, in any order, or not sum to one. `BinaryDecisionAnswer` carries only `trueProbability`. `ScoreDecisionAnswer.Score` is a provider-reported zero-based level position (or `null`); `GetExpectedScore(question)` computes the expected position (weights by level position, ignores unknown IDs, order-independent).
- Map supported inputs faithfully; throw `NotSupportedException` for unsupported input/content; never silently drop input.
- Provider-output-that-cannot-be-mapped -> `InvalidOperationException`; transport/provider exceptions propagate unchanged.
- `AIContent.RawRepresentation` may carry provider-native parts; `RawRepresentationFactory` / `AdditionalProperties` carry provider options.

## How to use it well (practical guidance)

- **Pick the layer by need.** Use Layer 1 when you need dynamic questions, multimodal content, or per-question partial handling. Use Layer 2 (`DecisionDefinition<TResult>`) when the question set maps to a stable .NET result type (cleanest for tools/agents and AOT).
- **Handle `UnansweredDecisionAnswer` explicitly.** It is not an error and not a low score; it means the model refused/could not answer that question. Typed binding throws `DecisionUnansweredException` only for *bound* unanswered questions.
- **Treat probabilities as evidence, not decisions.** Apply thresholds, calibration, and business policy in your app (and make them observable). Never bake policy into a reusable client/adapter.
- **Be lenient on distributions.** Do not assume probabilities are complete, ordered, or sum to 1. Read by candidate/level id. For scores prefer `GetExpectedScore(question)` when you want an expected position.
- **Respect the content contract.** If your client cannot represent an input, throw `NotSupportedException` — never drop it silently.
- **Build on the pipeline.** Implement a plain `IDecisionClient`; add logging/options/telemetry via `DecisionClientBuilder`/`AddDecisionClient` rather than baking concerns into the client. Log bodies only at Trace (state/contents are sensitive).
- **AOT.** Pass source-generated `JsonSerializerOptions` to state-serializing overloads / `DecisionDefinition.Create`; ensure options cover both state and result for typed/`AsAIFunction` use.
- **Tooling.** When exposing multiple decision tools, give each a distinct function name (`AIFunctionFactoryOptions.Name`); the default is `EvaluateDecision`.

## Mapping to Nivara (implemented)

Nivara's decision engines sit behind MEAI `IDecisionClient` (the engines stay Nivara-native; the MEAI layer is the interop/agent boundary).

- **Laya (trained typed head, samples):** `samples/Nivara.Samples/Inference/NivaraLayaDecisionMapping.cs` maps MEAI decision (binary/choice/score, `AIContent` state) <-> Laya; `samples/NivaraInference/NivaraLayaDecisionClient.cs` exposes in-process Laya as `IDecisionClient`; the `ollama` engine uses the OllamaSharp NuGet `AsIDecisionClient()` MEAI adapter, while `samples/NivaraInference/SystemOneHttpDecisionClient.cs` remains the SystemOne HTTP adapter for non-Ollama endpoints (e.g. Ollaya); tests in `tests/Nivara.Tests/Inference/NivaraLayaDecisionMappingTests.cs`.
- **VDM (vector decision model, Extensions):** `src/Nivara.Extensions/AI/VdmDecisionClient.cs` exposes VDM as in-process `IDecisionClient` over `OutcomeStore` + optional `VdmLinearChoiceHead` (`Nivara.AI`). It uses MEAI abstraction types only (no new engine-side decision types), supports choice/binary/score, honors per-question option restriction, reports observed probabilities, and returns in-band refusal when evidence is insufficient. `samples/NivaraVdm` composes the same engine for the end-to-end MEAI+MEVD+AutoDiff demo/endpoint.

Semantic mapping:
- MEAI `BinaryDecisionQuestion/Answer` (true-probability) <-> Laya `LayaQuestionType.Noul` / `LayaDecision.NoulProbability`; VDM maps binary to fixed `true`/`false` option ids.
- MEAI `ChoiceDecisionQuestion/Answer` <-> Laya/VDM choice options/candidates.
- MEAI `ScoreDecisionQuestion/Answer` (ordered levels) <-> Laya score / VDM ordered level ids.

Nivara implementation notes (aligned with the PR contract):
- `VdmDecisionClient` validates state-or-contents, answers one-per-question in request order, returns `UnansweredDecisionAnswer(questionId, question.Kind)` with `Reason=Refusal` on abstain/insufficient evidence, and reports head/nearest-outcome probabilities as observed (head probs for requested ids not renormalized; nearest-outcome distribution derived from evidence scores). `GetService` exposes metadata/self; `Dispose` is a no-op (caller owns store/head).
- `NivaraLayaDecisionClient` maps request state to Laya prompt text, runs the typed head, and returns MEAI answers (with confidence/temperature/act-probability in `AdditionalProperties`); it also reports `Usage`.
- `samples/NivaraVdm/Program.cs` shows the composition: build a `VdmDecisionClient`, route the `/v1/systemone` endpoint through `GetDecisionAsync`, and map MEAI answers back to the sample's wire shape (unanswered -> refusal error).

## What's next

- Exercise `DecisionDefinition<TResult>` / `AsAIFunction` over `VdmDecisionClient` and the Laya client (typed binding + tool exposure) on the pinned MEAI 11.1.0 package.
- Add DI/middleware composition examples (`DecisionClientBuilder`/`AddDecisionClient`) once a consumer needs logging/telemetry/options layering.
- VDM nearest-outcome knobs (`k`/`minSupport`/`goal`) are exposed per client and per call via `VdmDecisionOptions` (#1831). Remaining: route `samples/NivaraVdm` endpoint through `VdmDecisionClient` where appropriate.
- Revisit when newer MEAI decision packages land (AOT/source-gen shape, OpenAI adapter behavior) and keep Nivara adapters aligned with the contract rules above.

## Sources

- dotnet/extensions PRs: [#7795](https://github.com/dotnet/extensions/pull/7795), [#7796](https://github.com/dotnet/extensions/pull/7796), [#7999](https://github.com/dotnet/extensions/pull/7999), [#7957](https://github.com/dotnet/extensions/pull/7957) (bodies fetched 2026-12-13 via `gh pr view --repo dotnet/extensions`).
- Local package: `Microsoft.Extensions.AI.Abstractions` 11.1.0 (NuGet cache XML) — confirms shipped surface.
- Nivara code: `src/Nivara.Extensions/AI/VdmDecisionClient.cs`, `samples/NivaraInference/NivaraLayaDecisionClient.cs`, `samples/Nivara.Samples/Inference/NivaraLayaDecisionMapping.cs`, `samples/NivaraVdm/Program.cs`.
- Related: Azure OpenAI "Decisions" service documentation (service-side problem space; .NET API differs in naming/shape).

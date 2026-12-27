# Issue #1928 — non-text AIContent for VDM choice context

`VdmDecisionClient` can only turn `TextContent` into a vector. Question instructions and option criteria that carry an image, a video, or any other `AIContent` either throw inside `ContentsToText` or, for instructions on a non-cosine path, are ignored. MEAI requires a client to throw for an input it cannot represent, and never to drop one. The agreed seam is one function, not a content-type registry and not a new head interface.

## GitHub issues log

- [ ] #1928 — define non-text `AIContent` handling for choice head context (this plan).

Create a follow-up issue at discovery time if deferred work appears, and record its number here. Do not hold it in memory.

## Problem

`VdmDecisionMapping.ContentsToText` accepts only `TextContent`. It is called while building `VdmChoiceOption` for binary true/false criteria, choice candidate descriptions, and score level descriptions, so non-text throws before any head runs. `VdmHeadApplicability.TryGetCosineQuestion` is the only reader of `DecisionQuestion.Instructions`. A linear head, a nearest head, or no head therefore ignores an image in the instructions. That is a dropped input.

The embedding seam is `IEmbeddingGenerator<string, Embedding<float>>`. `NivaraEmbeddingGenerator<TInput>` is already generic, so a caller can already build an image or video generator. Nothing on `VdmChoiceContext` can call it. `EmbedTextAsync` takes a string.

Text-only decisions must stay the same. `VdmChoiceOption(string Id, string? Description)` is shipped and must not change.

## Agreed policy

Text is already configured: the store generator is text to `float[]`. Everything else comes from MEAI. If DI can supply `IEmbeddingGenerator<TInput, Embedding<float>>` for the content type, that is the embedder. A Nivara registration exists only to override that for special behavior.

```csharp
public IServiceProvider? Services { get; init; }
public VdmEmbeddingOverrides? EmbeddingOverrides { get; init; }
```

Lookup order for one non-text item:

1. `EmbeddingOverrides.Use<T>(mediaType, generator)` for that media type or its top-level type (`image`, `video`).
2. `EmbeddingOverrides.Use<T>(generator)` for that type.
3. A keyed DI service `IEmbeddingGenerator<T, Embedding<float>>` with key equal to the media type, then the top-level type.
4. An unkeyed DI service `IEmbeddingGenerator<T, Embedding<float>>`.
5. The same walk on base types, up to `AIContent`.
6. Otherwise `NotSupportedException`. The message keeps `not supported by the Nivara VDM decision client`, and names the runtime type, the site, and the question id when the item belongs to a question.

An image embedder is `IEmbeddingGenerator<DataContent, Embedding<float>>`, unkeyed or keyed by `image`. A video embedder is the same closed type keyed by `video`, or an override. Nivara does not switch on image or video itself.

`VdmChoiceContext.EmbedContentAsync(AIContent, CancellationToken)` dispatches:

- `TextContent` uses the existing text function. `EmbedContent` is not called.
- Any other `AIContent` calls `EmbedContent` when it is set.
- No function throws `NotSupportedException`. The message keeps `not supported by the Nivara VDM decision client`, and names the runtime type, the site, and the question id when the item belongs to a question.

A returned vector must be finite and the same length as the text profile (`StateEmbedding` / `EmbeddingProfile.Dimensions`). A length mismatch is `InvalidOperationException`. Same length is not a joint-space proof. That stays the caller's responsibility.

One content item, one vector. No fusion.

| Slot | Result |
|---|---|
| Text only, including several `TextContent` items joined with newlines | Today's string path. `EmbedContent` is not called. |
| Exactly one non-text item, function set | That vector. |
| Non-text, function not set | Throw before embed, head, or nearest search. |
| Text mixed with non-text, or more than one non-text item in one slot | Throw. The caller combines before the request. |

Slots are `DecisionRequest.Contents` (shared state), `DecisionQuestion.Instructions`, `BinaryDecisionQuestion.TrueDescription` / `FalseDescription`, `DecisionCandidate.Description`, and `DecisionScoreLevel.Description`.

Request state stays one vector:

- Text state and text contents, as today.
- The only input is one non-text item and `EmbedContent` is set: that vector is the state embedding. Do not also call the string embedder.
- Text plus non-text in the request throws.
- Non-text in request contents with no function throws, as today.

Linear, nearest, and composite do not grow a capability interface. They already ignore criteria text. With no function they throw too, including on non-text instructions, which they currently ignore. With a function set, cosine uses it; linear still ignores criteria, same as it ignores text criteria today.

## Proposed changes

1. `VdmDecisionClient.EmbedContent` init property. Existing constructors stay.
2. Pass the function into the internal `VdmChoiceContext` constructor. Add `EmbedContentAsync`.
3. `VdmChoiceOption.Contents` as an init-only `IReadOnlyList<AIContent>`, default a shared empty list. Shipped constructor unchanged. Text options still set `Description`. A non-text option leaves `Description` null and keeps the item in `Contents`.
4. Stop calling `ContentsToText` on a slot that is not all text. Classify the slot first. Throw with a site label when the slot is unsupported.
5. One internal helper used by `VdmCosineAbstentionChoiceHead` and `SilkVdmCosineAbstentionChoiceHead`. All-text still uses one `EmbedTextsAsync` call. A non-text question or option uses `EmbedContentAsync`. The heads do not mention image or video.
6. `TryGetCosineQuestion` must not flatten a non-text instruction through `ContentsToText` before the function is consulted. A blank text question still reports `missing_question`. A non-text instruction with no function throws rather than reporting missing question.
7. XML docs on the client, the context, the option, and `EmbedContentAsync`. One prose bullet in `docs/DECISION-MODELS.md`. No new fenced csharp block. No new `File.cs` citation, so `DocsCoveragePins` does not move.
8. New public members in `PublicAPI.Unshipped.txt`. Additive. No compatibility suppression.

Sketch of the dispatch, not the final helper:

```csharp
internal readonly record struct VdmContentSlot(string? Text, AIContent? Other);

internal static VdmContentSlot Classify(IList<AIContent>? contents, string site, string? questionId)
{
    // empty / all TextContent -> Text (null when empty)
    // exactly one non-text and nothing else -> Other
    // mixed, or more than one non-text -> NotSupportedException naming site
}
```

`StateToText` keeps throwing for non-text request contents when `EmbedContent` is null, and must learn the single-item state rule when the function is set. Do not silently concatenate a non-text item away.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace` then `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests, after asking: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- Docs suite if `docs/DECISION-MODELS.md` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Do not start the full suite.

Tests, in `VdmDecisionClientTests` unless a cosine-only case fits the existing cosine fixture better:

- Text-only choice, binary, and score do not call `EmbedContent`.
- One image `DataContent` and one video `DataContent`, through the same function, on a candidate, a binary description, a score level, and instructions. The cosine path uses the function's vector.
- Those inputs with the function unset throw. The head is not called. The string embedder is not called.
- Mixed text and image in one description throws.
- A short vector throws `InvalidOperationException`.
- A request whose only input is one image uses the function's vector as the state embedding. Text plus image in the request throws.
- Existing `GetDecisionAsync_UnsupportedContent_ThrowsNotSupportedException` stays green. Assert the type name and the site phrase, not the whole message.

Use `NivaraEmbeddingGenerator<DataContent>` or a small test double. No vision model.

## Planned commits

1. `docs: plan #1928 content embed function in TODO.md` — this file.
2. `Add VdmDecisionClient.EmbedContent for non-text AIContent` — client property, context hook, option contents, slot classification, public API, XML docs.
3. `Route cosine choice heads through EmbedContentAsync` — shared helper, CPU and Silk heads, applicability change.
4. `Test non-text VDM content against the embed function` — the cases above.
5. `Document the VDM content embed function` — `docs/DECISION-MODELS.md` prose only.
6. Fix commits only if a review or a test finds a real gap.
7. `docs: remove TODO.md — plan executed` — only after both G2 reviews clear.

## Blast radius

- `VdmDecisionMapping.ContentsToText` / `ContentToText` / `StateToText` — callers are `AnswerBinaryAsync`, `AnswerChoiceAsync`, `AnswerScoreAsync`, `StateToText` from `GetDecisionAsync`, and `TryGetCosineQuestion`. `SpaceOpsDecisionClient.GetDecisionAsync` calls `StateToText`. A behavior change in `StateToText` for non-text request contents hits SpaceOps too. Keep the no-function throw identical for that shared path. The single-item state rule is VDM-only unless SpaceOps is given the same function, which it is not. Do not change SpaceOps to accept non-text state in this issue. If `StateToText` grows a function parameter, SpaceOps keeps passing null and still throws.
- `VdmChoiceContext` constructor is internal. Adding a function parameter does not change the public constructor surface. Test helpers that construct a context (`CosineAbstentionChoiceHeadTests`, `SilkVdmCosineAbstentionChoiceHeadTests`, `SilkVdmLinearChoiceHeadTests`, `VdmCompositeChoiceHeadTests`, `VdmDecisionClientTests`, `VdmLinearChoiceHeadTests`) must keep compiling. Give the new parameter a default of null.
- `VdmChoiceOption` equality will include `Contents` once the property exists. Existing `new VdmChoiceOption(id, description)` stays equal to itself because `Contents` defaults to empty. Do not change the positional constructor.
- Cosine `DecideAsync` on CPU and Silk. All-text must remain one `EmbedTextsAsync` batch. `GetDecisionAsync_CosineHead_EmbedsOptionAndQuestionTextInOneBatch` pins that.
- Downstream heads that only read `Description` and `Id` are unchanged for text. A non-text option has a null `Description`; cosine must not fall back to the option id in that case.
- Tests: `tests/Nivara.Tests/Vdm/`. Docs pin file is not expected to change.
- No Silk device work. The Silk head calls the same helper before `Score`. New tests do not need a GPU.

## Out of scope

- A dictionary of content types inside Nivara.
- Fetching `UriContent`.
- Changing `OutcomeStore` off `IEmbeddingGenerator<string, Embedding<float>>`.
- Teaching linear, nearest, composite, or SpaceOps to read criteria.
- A real image or video model.

## Grounding notes

MEAI `IEmbeddingGenerator<TInput, Embedding<float>>.GenerateAsync` returns `Embedding<float>`, and `GenerateVectorAsync` exposes `Vector` as `ReadOnlyMemory<float>`. DI registers that closed generic with `AddEmbeddingGenerator` / `AddKeyedEmbeddingGenerator` (`Microsoft.Extensions.DependencyInjection`). `IKeyedServiceProvider.GetKeyedService` is the keyed lookup. `IServiceProvider` is already available to `Nivara.Extensions` through the caching package; no new package reference.

`StateToText` is also called by `SpaceOpsDecisionClient`. That path still throws on non-text request contents. The single non-text state rule is VDM-only.

The human replaced the Func seam with this DI-plus-override lookup before implementation. No further decision is open.

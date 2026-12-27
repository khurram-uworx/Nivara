# Close the non-text gaps on PR #2117

No image-plus-text fusion. A slot that mixes text and non-text still throws. A request that has both text state and a non-text content item still throws.

## GitHub issues log

- [x] #1928 — non-text choice context (landed on this branch; this plan closes the follow-up gaps on the same PR).

## Problem

`SpaceOpsDecisionClient` still maps every request through `StateToText`, so a single image in request contents throws even when DI has a `DataContent` embedder. It also ignores non-text question instructions and option criteria and scores labels anyway.

`VdmLinearChoiceHead`, `VdmNearestOutcomeChoiceHead`, and a composite that answers from one of those heads do the same: if a generator is registered, the client lets them succeed from the state vector and the image is dropped. MEAI forbids that. Cosine already embeds the item. Nearest-outcome fallback after a skip would drop it too.

## Policy

No fusion. One slot is still text, or exactly one non-text item.

A head represents non-text only when it implements `IVdmContentAwareChoiceHead` and `CanRepresent` is true. Cosine and Silk cosine do. Composite does when any step does. Linear, nearest, and SpaceOps do not.

When a question has non-text instructions or criteria:

- A content-aware head is called. Composite skips steps that cannot represent the item, so linear-then-cosine reaches cosine.
- A head that cannot represent it throws `NotSupportedException` before it runs. The message keeps `not supported by the Nivara VDM decision client` and names the content type, the site, and the head type.
- A null head, or a content-aware head that returns null, does not fall back to nearest-outcome. That search cannot see the item. Throw instead.
- An abstention from a content-aware head stays final. It scored the item.

`SpaceOpsDecisionClient` gets the same `Services` and `EmbeddingOverrides` properties. A request whose only input is one non-text item uses that vector as the query and does not call the text embedder. The vector must be finite and the same length as the reference embeddings. Question or option non-text still throws: SpaceOps scores labels, it does not score criteria images.

## Proposed changes

1. `IVdmContentAwareChoiceHead` with `CanRepresent(AIContent)`.
2. Implement it on both cosine heads and on `VdmCompositeChoiceHead`. Composite `DecideAsync` skips a step that cannot represent a non-text item on the context.
3. `VdmDecisionClient` throws before a non-aware head and before nearest fallback when the question has non-text.
4. `SpaceOpsDecisionClient` uses `VdmContentEmbedder` for the query. Throws on question non-text. Mixed state still throws.
5. Tests and a prose update in `docs/DECISION-MODELS.md` and `docs/SPACEOPS.md`. No new fenced csharp block. No new citation, so pins do not move.
6. Public API entries in `PublicAPI.Unshipped.txt`.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm|FullyQualifiedName~Nivara.Tests.Docs"`
- Pack `Nivara.Extensions` if the public surface changed.

## Planned commits

1. `docs: plan non-text gap closure in TODO.md`
2. `Refuse VDM heads that cannot represent non-text content`
3. `Share the VDM content embedder with SpaceOps`
4. `Test non-text refusal and SpaceOps image queries`
5. `Document non-text refusal and SpaceOps image queries`
6. `docs: remove TODO.md — plan executed`

## Blast radius

- `VdmDecisionClient.DecideDistributionAsync` nearest fallback. Text-only null still falls back. Non-text null throws.
- Composite order changes only when a question has non-text. Text composite tests stay on the old path.
- `SpaceOpsDecisionClient.GetDecisionAsync`. Existing unsupported-content test has no `Services`, so it still throws. Image-only with a generator is new.
- Cosine all-text batch is unchanged.

## Grounding

MEAI `DecisionRequest` remarks require `NotSupportedException` and forbid dropping an input. A head that answers without reading the image has dropped it. No fusion is an explicit human constraint, not an open decision.

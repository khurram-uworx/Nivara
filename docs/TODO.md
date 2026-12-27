# Wire RequestEmbeddingCache into VdmDecisionClient (#1926)

`VdmDecisionClient.GetDecisionAsync` embeds the state text once, then builds a new `VdmChoiceContext` per question whose embed delegate calls `OutcomeStore.EmbedAsync` directly. Duplicate question and option text is embedded again. #2104 landed `RequestEmbeddingCache` for this. This session wires that helper. It does not add another cache primitive.

## GitHub issues log

- [x] #1926 — cache and reuse embeddings in `VdmChoiceContext` per request (this plan).
- [x] #2103 — request-scoped embedding cache helper (landed in PR #2104; do not redesign).

No new follow-up issue yet. If a concern appears during execution, create it with `gh issue create --repo khurram-uworx/Nivara` and record the number here. Concluding suggestions are shared with the human before any extra issue is opened.

## Problem

`DecideDistributionAsync` passes `(text, ct) => new ValueTask<ReadOnlyMemory<float>>(store.EmbedAsync(text, ct))`. The only production `EmbedTextAsync` callers are `VdmCosineAbstentionChoiceHead` and `SilkVdmCosineAbstentionChoiceHead`. Each embeds every option (description, or the id when the description is blank), then the question instructions. A request with several questions, or shared candidate text, re-embeds the same string. The cache must die with the request. A second `GetDecisionAsync` on the same client must miss. Cancellation must not leave a stored failure.

## Proposed changes

1. In `GetDecisionAsync`, after the state embed succeeds, create one cache and seed the state vector:

```csharp
using var cache = new RequestEmbeddingCache(store.Profile);
cache.Set(stateText, embedding);
```

Pass `cache` through `AnswerAsync`, `AnswerBinaryAsync`, `AnswerChoiceAsync`, `AnswerScoreAsync`, and `DecideDistributionAsync`. Those signatures are private. No public member is added.

2. Replace the direct embed delegate with the helper. `GetOrEmbedAsync` already does `TryGetValue`, then the caller token, then `Set` only on success. Do not call `CacheExtensions.GetOrCreateAsync`. Do not cache the `Task`.

```csharp
(text, ct) => cache.GetOrEmbedAsync(
    text,
    (t, token) => new ValueTask<ReadOnlyMemory<float>>(store.EmbedAsync(t, token)),
    ct)
```

Use the default constructor. That owns a `MemoryCache` with no expiration and no size limit. Do not use `UseDictionary` on this path, and do not allocate a private dictionary in the client. `using` disposes the cache when the call returns, including on an exception. A later call constructs a new cache.

3. Leave the heads, `VdmChoiceContext`, `OutcomeStore`, and the helper unchanged.

4. Update the two sentences that say the client does not use the cache yet:

- `docs/DECISION-MODELS.md` — `GetDecisionAsync` creates one cache per call, seeds the state vector, and disposes it when the call returns. Keep the existing illustrative `UseMemory` example. Do not add a fenced block, a `docs/` link, or a symbol citation.
- `RequestEmbeddingCache` XML remarks — the client now uses the cache. No signature change, so `PublicAPI.Unshipped.txt` does not move.

## Verification

- `dotnet build Nivara.slnx -c Release` after the wiring commit.
- Ask before `dotnet test`. Planned targeted run, not the full suite: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm|FullyQualifiedName~Nivara.Tests.Docs"`.
- `dotnet format Nivara.slnx whitespace` and `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the push.
- Docs pins: a prose-only edit of `docs/DECISION-MODELS.md` should not move `DocsCoveragePins`. Confirm at G2. Revise a pin only if the scan actually moved, and extend that pin's arithmetic comment.

## Tests

Add client tests in `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs`. Do not duplicate `RequestEmbeddingCacheTests`.

- Two questions in one request that share option text cause one embedder call for that text. The shared question's answer matches the same question asked alone.
- A second `GetDecisionAsync` on the same client embeds that text again.
- A cancelled embed propagates the caller's token and does not affect a later call with a fresh token. That later call embeds and returns the same answer.
- A head that embeds `context.StateText` does not call the embedder again for that text. The seed paid for it.

Use a counting `IEmbeddingGenerator<string, Embedding<float>>` over `HashEmbeddingGenerator`. The hash embedder is deterministic, so parity is exact, not a tolerance.

## Planned commits

1. `docs: plan request embedding cache wiring in TODO.md` (this file).
2. Wire `RequestEmbeddingCache` into `GetDecisionAsync` and update the two stale sentences.
3. Add the client tests.
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Blast radius

- `Nivara.AI.VdmDecisionClient.GetDecisionAsync` and the private answer methods. Callers are MEAI `IDecisionClient` consumers and the VDM tests. Public signatures do not change.
- `EmbedTextAsync` callers: `VdmCosineAbstentionChoiceHead.DecideAsync`, `SilkVdmCosineAbstentionChoiceHead.DecideAsync`. They are not edited. A custom head that calls `EmbedTextAsync` picks up the cache through the delegate.
- `RequestEmbeddingCache` remarks only. Behavior of the helper is unchanged.
- `docs/DECISION-MODELS.md` prose only. No new fence, so the snippet inventory does not move.
- No package, no `PublicAPI.Unshipped.txt` entry, no `OutcomeStore` memo, no process cache.

## Out of scope

- Do not redesign `RequestEmbeddingCache`, the builder, or `IEmbeddingCacheStore`.
- Do not put a cache in `OutcomeStore`.
- Do not register `IMemoryCache` or `HybridCache`.
- Do not add a batching hook.
- Do not add a probe mode.

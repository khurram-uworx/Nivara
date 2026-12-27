# Close the three request-cache gaps on khurram/1926

PR #2105 wires `RequestEmbeddingCache` into `GetDecisionAsync`. Three gaps remain. Fix them on this branch and update that PR. Do not open follow-up issues.

## GitHub issues log

- [x] #1926 — per-request embedding reuse (PR #2105).
- [x] #2103 — the helper (PR #2104). Do not replace it.

No new issue. These gaps are in scope for this branch.

## Problem

- A call with no head still constructs a `MemoryCache`, seeds it, and disposes it. Nothing reads it.
- Two concurrent misses for the same text both call the embedder. Learn's `HybridCache` rule is one factory per key on one instance, and the factory token is cancelled only when every waiter has cancelled. A cancelled or failed embed must still not be stored.
- Heads that need many vectors have only `EmbedTextAsync`. The cosine heads embed each option, then the question, as separate generator calls.

## Proposed changes

1. In `GetDecisionAsync`, construct and seed the cache only when `head is not null`. A null head passes a null cache into the private answer methods. `DecideDistributionAsync` uses the cache only inside the existing `head is not null` branch. Decision results do not change.

2. Coalesce in-flight misses inside `RequestEmbeddingCache`. One embed runs per profile-tag and text. Other callers on that cache wait. The embed token is cancelled when every waiter for that text has cancelled, which is the HybridCache rule from Learn, not a subclass of `HybridCache`. `Set` runs only after a successful return. A cancelled or failed embed is not stored. Do not store the `Task`. A hit still does not observe the token. A single waiter still cancels the embed; the token instance passed to the embedder may be the flight token rather than the caller's token.

3. Batch hook, public, no new `OutcomeStore` member on the shipped surface:

- `RequestEmbeddingCache.GetOrEmbedManyAsync(IReadOnlyList<string> texts, Func<IReadOnlyList<string>, CancellationToken, ValueTask<IReadOnlyList<ReadOnlyMemory<float>>>> embed, CancellationToken cancellationToken = default)`. Unique misses are one embed call. Hits and texts already in flight are not in that list. Results keep input order, including duplicates. A short or failed batch stores nothing.
- `VdmChoiceContext.EmbedTextsAsync(IReadOnlyList<string> texts, CancellationToken cancellationToken = default)`. The client passes a delegate that calls `GetOrEmbedManyAsync` and an internal `OutcomeStore.EmbedManyAsync` over `GenerateAsync`. A context built without that delegate embeds one text at a time, so existing test constructors keep compiling.
- Both cosine `DecideAsync` methods scan for a none label first, then embed the option texts and the question text in one `EmbedTextsAsync` call. A none label still returns null and does not embed.

Add both public methods to `PublicAPI.Unshipped.txt` and XML docs. Mention the batch method in the existing ungated `docs/DECISION-MODELS.md` example. Do not add a new fence, a `docs/` link, or a symbol citation.

## Tests

- No-head `GetDecisionAsync` embeds the state text once and does not embed option text.
- Two concurrent `GetOrEmbedAsync` calls for one text embed once. One cancelled waiter does not stop the other. Every waiter cancelling stores nothing, and a later call embeds.
- `GetOrEmbedManyAsync` sends unique misses once, preserves order, and does not store a failed batch.
- A cosine decision with several option texts uses one generator call for those texts plus the question, after the state embed. Shared text across questions is not in the second batch.

## Verification

Build Release after each code commit. Ask before `dotnet test` unless the human already authorized the PR filter. Planned filter: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm|FullyQualifiedName~Nivara.Tests.Docs"`. Format whitespace before the push. Update PR #2105 after the push. `DocsCoveragePins` moves only if the scan moves.

## Planned commits

1. `docs: plan the three request-cache gaps in TODO.md`
2. Skip the cache when no head is configured.
3. Coalesce in-flight embedding misses.
4. Add the batch hook and use it from the cosine heads.
5. `docs: remove TODO.md — plan executed` after both reviews clear.

## Blast radius

- `VdmDecisionClient.GetDecisionAsync` and the private answer methods. Public client signatures do not change.
- `RequestEmbeddingCache` gains coalescing and `GetOrEmbedManyAsync`. Existing single-caller success, failure, and dispose tests must stay green.
- `VdmChoiceContext` gains `EmbedTextsAsync`. Constructor stays internal. Test call sites keep the current arguments.
- `VdmCosineAbstentionChoiceHead` and `SilkVdmCosineAbstentionChoiceHead` `DecideAsync` only. Score methods stay put.
- `OutcomeStore.EmbedManyAsync` is internal.
- Unshipped public API file and the decision-models prose.

## Out of scope

- Do not register `IMemoryCache` or `HybridCache`.
- Do not put a cache in `OutcomeStore`.
- Do not add a probe.

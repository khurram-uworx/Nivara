# PR #2115 follow-up — batch gaps

Close the three gaps left on `khurram/1922` and update PR #2115. Do not open new issues.

## GitHub issues log

- No new issues. The human asked to fix these on this branch instead of filing them.

## Decisions already made

- Stay on `khurram/1922`. Update the existing PR. Do not open a new branch.
- Address all three gaps: vector client batch, one embed per identical state text, and `TerminalNearestSearchCount` on client batches.
- Cancellation stays per item. A cache hit must not skip the cancellation check or the decision.
- Do not use `RequestEmbeddingCache` inside `OutcomeStore`. Its hit path does not observe the caller token. A private ordinal dictionary in the text-batch loops is the call-scoped cache.

## Problem

1. `VdmDecisionClient.DecideNearestOutcomeBatchAsync` accepts state texts only. A caller with query vectors cannot get `VdmBatchedNearestOutcome` without embedding again.
2. Both store text-batch overloads call `EmbedAsync` for every item. The same ordinal state text is embedded twice. `GetDecisionAsync` embeds a repeated state once.
3. Client batch paths call the store directly, so `TerminalNearestSearchCount` stays 0. The single-question path increments it immediately before each terminal search. A reused refusal does not increment it. Batch items always search.

## Proposed changes

### 1. Call-scoped text embed cache

In both `OutcomeStore` text-batch overloads, after validation:

- Check cancellation, then look up the state text in a `Dictionary<string, ReadOnlyMemory<float>>` with `StringComparer.Ordinal`.
- A miss embeds with the caller token and stores the vector. A throw or cancellation is not stored.
- A hit reuses the vector. The cancellation check already ran.
- The decision still runs, so a shared `Random` still advances.
- Case-different texts are different keys. Whitespace was already rejected.

Update the XML and `docs/DECISION-MODELS.md` sentence that says the same text is embedded twice.

Tests: two identical texts embed once and still produce two decisions; a shared `Random` is consumed twice; `"Alpha"` and `"alpha"` embed twice; cancellation after the first draw still stops before the second decision.

### 2. Vector client batch

New `VdmNearestOutcomeVectorBatchItem(ReadOnlyMemory<float> QueryVector, DecisionQuestion Question, VdmDecisionOptions? Options = null)`.

New `VdmDecisionClient` overload calls the store vector batch. No embed. Same question mapping, policy resolution, order, and RNG rules as the text item overload. `QueryVector` equality remains region identity. `PublicAPI.Unshipped.txt` gets the full record surface and the method.

Tests: precomputed vectors do not embed, answers keep question ids, a configured head is not consulted, empty returns empty, and an invalid later item throws before a draw.

### 3. Terminal search count

After validation and before the store call, add the item count to `TerminalNearestSearchCount` on every client batch overload, including the existing shared-text overload. An empty list adds zero. A validation failure adds zero. This matches the single-question path, which increments before the await. A store failure after that add still counts the batch, because each item on this path searches and none reuse a refusal.

Update the named-question test that currently expects 0. Pin the shared-text overload and the new vector overload too. Update the property remarks.

## Blast radius

- `OutcomeStore` text batches: observable embed count for duplicate ordinal texts drops. Decision order, RNG, and per-item cancellation stay. Callers: `VdmDecisionClient` text batches and `samples/NivaraVdm` (`--decision-log` uses three distinct texts).
- `VdmDecisionClient` batch methods: new vector overload; existing overloads gain a counter update. `GetDecisionAsync` and refusal reuse are unchanged. `VdmDecisionClientTests.GetDecisionAsync_ReservedNoneAfterHeadSkip_RefusesWithoutSearching` still expects 0 and does not call a batch method.
- `TerminalNearestSearchCount` is internal. The only batch assertion is `VdmDecisionPolicyTests.DecideNearestOutcomeBatchAsync_NamedQuestions_DoNotConsultHead`.

## Verification

Targeted Release filter after the code lands:

`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~OutcomeStoreTests|FullyQualifiedName~VdmDecisionPolicyTests"`

Then whitespace format. Docs prose only, so pins should not move.

## Planned commits

1. `docs: plan PR #2115 batch-gap follow-up in TODO.md`
2. Cache identical state-text embeddings in the store text batches.
3. Add the vector client batch.
4. Count one terminal search per client batch item.

# Issue 2000: SpaceOps-backed MEAI IDecisionClient

## GitHub issues log

- [ ] #2000 — feat(ai): add SpaceOps-backed MEAI IDecisionClient (this plan)

## Problem

Nivara has `VdmDecisionClient : IDecisionClient` (MEAI decision contract) backed by `OutcomeStore` + optional `IVdmChoiceHead`, and it has geometric `SpaceOps` primitives (`NearestReference`, `MembershipByKnnDistance`) plus MEAI AIFunction wrappers. Missing: a lightweight in-process `IDecisionClient` for callers that already have labeled reference embeddings and want MEAI decision answers (selected option/probabilities/score/refusal) using SpaceOps geometry only, with no `OutcomeStore`/MEVD and no trained head.

## Grounding (G1 - before implementation)

- MEAI decision contract is experimental (`MEAI001`); local authority is `docs/research/MEAI-DECISION.md` + installed `Microsoft.Extensions.AI.Abstractions` + existing `VdmDecisionClient` pattern.
- Microsoft Learn MCP: used for .NET/MEAI grounding where available; MEAI `IDecisionClient` API is not documented on Microsoft Learn (research doc notes this). Grounding relies on local MEAI abstractions/package + repo patterns.
- Code anchors (code-memory MCP): `VdmDecisionClient` (`src/Nivara.Extensions/AI/VdmDecisionClient.cs`, GetDecisionAsync/Answer*/DecideDistribution*/VdmDecisionMapping), `IVdmChoiceHead`/`VdmChoiceContext`/`VdmChoiceOption` (`IVdmChoiceHead.cs`), `VdmDecisionMetadata`/`VdmDecisionOptions`, `SpaceOps.NearestReference`/`MembershipByKnnDistance`/`VectorDistance` (`SpaceOps*.cs`, `SpaceOpsResults.cs`), `SpaceOpsAIFunctions`, tests `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs`.
- Blast radius: additive only. New public type(s) in `Nivara.Extensions` (`Nivara.AI`), new tests, PublicAPI.Unshipped updates, docs updates. No changes to `VdmDecisionClient`, `OutcomeStore`, or SpaceOps primitives. Existing VDM tests remain the contract guardrail.

## Decisions (G1) - recommended defaults (need human confirmation)

1. **Reference input shape (MVP):** pre-labeled reference embeddings keyed by candidate label. Constructor takes `IEmbeddingGenerator<string, Embedding<float>> embedder` + `IReadOnlyList<SpaceOpsLabeledReference>` (record: `Label`, `Embedding` as `ReadOnlyMemory<float>`). Deterministic, no zero-shot candidate-description embedding. Frame overload deferred.
2. **Distribution rule:** for each requested candidate id, compute best geometric score among references whose label exactly matches that candidate id (Ordinal, case-sensitive, same as VDM option-id matching). Convert per-candidate best scores to probabilities via softmax over scores; for `SquaredEuclidean` scores are already negated (larger=closer) so softmax applies directly. If all scores are equal, result is uniform. Document as geometric normalization, not a posterior/calibrated probability.
3. **Refusal policy:** refuse (`UnansweredDecisionAnswer`, `Refusal`) when no references; when a requested candidate has no matching reference label; when fewer than 2 candidates can be scored for a choice/score decision; or when an optional min-margin gate is configured and margin is below threshold. No membership gate in MVP (cosine-only, adds complexity); can be follow-up. Missing candidate references => refusal (not zero mass) to avoid silent mis-routing.
4. **Options surface:** client properties for defaults (`Distance`, optional `MinMargin`) + `SpaceOpsDecisionOptions : DecisionOptions` for per-call overrides (`Distance`, `MinMargin`). Keep small.
5. **Score semantics:** expected score over levels from geometric distribution (same `GetExpectedScore` pattern as VdmDecisionClient). XML docs/metadata state geometric weighting, not calibrated score posterior.
6. **Metadata:** add `SpaceOpsDecisionMetadata` (separate type) with `Source = "spaceops"`, `Distance`, `BestScore`, `Margin`, `Confidence`, `Abstained`, `Calibrated = false`, `Semantics = "Geometric; not a posterior."` and `AdditionalPropertiesKey = "nivara.spaceops"`. Avoid overloading VDM metadata (`head`/`nearest_outcome`) semantics.

## Proposed changes

1. **`src/Nivara.Extensions/AI/SpaceOpsDecisionClient.cs`** (new)
   - `public sealed record SpaceOpsLabeledReference(string Label, ReadOnlyMemory<float> Embedding);`
   - `public sealed class SpaceOpsDecisionClient : IDecisionClient` with ctor `(IEmbeddingGenerator<string, Embedding<float>> embedder, IReadOnlyList<SpaceOpsLabeledReference> references, string? defaultModelId = null)`.
   - Properties: `VectorDistance Distance { get; init; } = VectorDistance.Cosine;` `double? MinMargin { get; init; }`
   - `GetDecisionAsync`: validate request (state or contents required), `VdmDecisionMapping`-equivalent state-to-text (reuse internal mapping if accessible; else internal helper in same file/namespace), embed state once via embedder, answer per question in request order.
   - Per question: resolve candidate ids/labels; for each candidate compute best score over matching references using same score formula as `SpaceOps` (cosine/dot/negated squared-euclidean; finite/empty validation). If any candidate uncovered or <2 scorable => refusal. Build softmax distribution (geometric normalization). Apply optional min-margin refusal. Map to Binary/Choice/Score answers like VdmDecisionClient. Attach `SpaceOpsDecisionMetadata`.
   - `GetService` returns metadata/self; `Dispose` no-op.
2. **`src/Nivara.Extensions/AI/SpaceOpsDecisionOptions.cs`** (new, small) - per-call `Distance`/`MinMargin` overrides.
3. **`src/Nivara.Extensions/AI/SpaceOpsDecisionMetadata.cs`** (new) - metadata record + `TryGet`/`AttachTo`.
4. **`src/Nivara.Extensions/PublicAPI.Unshipped.txt`** - add new public symbols.
5. **Tests** `tests/Nivara.Tests/Vdm/SpaceOpsDecisionClientTests.cs` (or `tests/Nivara.Tests/AI/`) covering: choice routing, binary mapping, score mapping, refusal (no refs, missing candidate refs, insufficient candidates, min-margin), request-order/multi-question, unsupported content, missing state+contents, determinism, metadata/semantics.
6. **Docs** - update `docs/SPACEOPS.md` (new "MEAI decision client" subsection) and/or `docs/DECISION-MODELS.md` (mention SpaceOpsDecisionClient alongside VdmDecisionClient); note geometric/not-posterior semantics.

## Verification

- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOpsDecisionClient|FullyQualifiedName~VdmDecisionClient"`
- Then broader VDM/SpaceOps targeted as needed: `--filter "FullyQualifiedName~Nivara.Tests.Vdm"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits

1. `docs: plan SpaceOps MEAI decision client in TODO.md` (this file)
2. `feat(ai): add SpaceOpsDecisionClient MEAI decision client` (implementation + PublicAPI)
3. `test(ai): cover SpaceOpsDecisionClient decision mapping` (tests) - may be combined with (2) if small/tightly coupled
4. `docs: document SpaceOps decision client` (docs)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes / risks

- `VdmDecisionMapping` is internal in `VdmDecisionClient.cs`; can reuse from same assembly/namespace (internal static class). Confirm visibility.
- SpaceOps scoring helpers (`Score`, `ToDouble`, norm) are private; reimplement small scoring helper in new file (explicit, avoids exposing internals). Must match SpaceOps semantics exactly.
- Squared-euclidean scores are negated distances (<=0). Softmax over these is valid but should be documented.
- Candidate label matching is Ordinal (case-sensitive) to avoid silent mis-routing; document.
- No MEVD/OutcomeStore dependency; no Microsoft.Extensions.AI.Abstractions change needed (already referenced).

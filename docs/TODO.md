# Plan: compose VDM choice heads and fall through on abstention (#1924)

Issue: https://github.com/khurram-uworx/Nivara/issues/1924
Branch: `khurram/1924` off `origin/main` (`e1195e70`).
Human confirmed the branch name and the scope: composite head plus a nearest-outcome head.
Human also authorized push, PR, and the planned targeted tests once the work is sorted. Follow-up issues are recorded here and filed only after the human confirms them (explicit instruction for this run).

## GitHub issues log

- None filed yet. Candidates, not filed, awaiting human confirmation at the end:
  - Repeated nearest-outcome search when `VdmNearestOutcomeChoiceHead` returns null and the client terminal path searches again.
  - A custom evidence head cannot set `Source` to `nearest_outcome`; only the shipped nearest head can, via an internal hint.

As each task executes, if deferred work appears, record it here immediately. Do not rely on memory.

## Problem

`VdmDecisionClient` accepts one `IVdmChoiceHead`. A non-null decision is final, including abstention. `null` falls back to nearest-outcome evidence. That blocks two compositions the issue names:

1. Several heads with explicit precedence, where an earlier abstention may fall through.
2. Prefer auditable outcome evidence, then a zero-shot semantic head when evidence is insufficient.

Single-head behavior must stay unchanged. Both existing constructors stay source- and binary-compatible.

## Proposed changes

Do not add a `VdmDecisionClient` constructor. Do not change the client's precedence. Composition is itself an `IVdmChoiceHead`.

### 1. Context knobs

`VdmChoiceContext` gains public getters `NearestK`, `MinSupport`, and `Goal`. The internal constructor is the only caller (`VdmDecisionClient`). It passes the values `ResolveNearestOutcomeOptions` already computed, so per-call `VdmDecisionOptions` and `AdditionalProperties` remain the source of truth. No second knob layer on the nearest head.

### 2. Internal source hint

`VdmChoiceDecision` gains an internal init-only `ReportedSource`. It is not a positional parameter. The shipped six-argument constructor and the unshipped seven-argument `AbstentionThreshold` constructor stay. Official record equality includes additional properties, so two decisions that differ only by this hint are not equal. Existing public constructions leave it null, so their equality is unchanged. The client copies it onto `VdmDecisionMetadata.Source` only when the value is exactly `nearest_outcome`. Any other value, including null, stays `head`.

### 3. Shared nearest-outcome distribution

Move the score-to-distribution math and nearest refusal classification out of `DecideDistributionAsync` into an internal helper on `VdmDecisionMapping` (same assembly, not public). Both the client terminal path and the new nearest head call it. Formula stays:

- supported score = `max(0, meanOutcome) * max(1, count)`
- `minimize` inverts with `1 / (1 + raw)`
- no supported option, or answer `none`, is a refusal
- total `<= 0` becomes a uniform distribution
- otherwise divide by the total
- confidence is the max probability over requested ids
- refusal reason stays `missing_evidence` (no hits) or `insufficient_evidence` (hits below support)

Do not change tie behavior, option order, or the terminal path's metadata.

### 4. `VdmCompositeChoiceHead`

Sealed public `IVdmChoiceHead`. Ordered `VdmChoiceHeadStep` list. Each step is a head plus `FallThroughOnAbstention`, default `false`.

| Step result | Composite |
|---|---|
| `null` | Not applicable. Continue. |
| Success (`!Abstained` and choice is not `none` / `no_match`) | Return that decision unchanged. Later steps are not called. |
| Abstention or none, fallthrough off | Return that decision. The client refuses. |
| Abstention or none, fallthrough on | Continue. |
| Chain exhausted | Return `null`. The client's terminal nearest-outcome path still runs. |

Use the same none predicate the client uses (`VdmDecisionMapping.IsNone`). A `params IVdmChoiceHead[]` constructor wraps each head with fallthrough off. Reject a null list, a null head, and an empty chain at construction. Pass the same context and cancellation token. Check cancellation before each step. No parallel calls.

The interface contract does not change: from the client's point of view, null means not applicable and a non-null abstention is final. Fallthrough is a composite policy.

### 5. `VdmNearestOutcomeChoiceHead`

Sealed public `IVdmChoiceHead`. Constructor takes the same `OutcomeStore` the client uses. `DecideAsync` calls `DecideNearestOutcomeAsync` with `context.StateEmbedding`, the option ids, and the context knobs. It does not re-embed and does not pass epsilon or action options.

- Enough evidence: non-abstaining decision from the shared helper. `Calibrated` false, `NoneProbability` 0, `AbstentionThreshold` null, `ReportedSource = nearest_outcome`. `Choice` is the first requested id with a strictly greater probability, matching `AnswerChoiceAsync`.
- Missing or insufficient evidence, or an empty option list: return `null`, not an abstention. A later head can run. If the chain still returns null, the client searches again and refuses with the existing nearest-outcome reason. Document the repeated search. Do not special-case a requested id of `none` beyond the existing formula.

### 6. Client wiring

`DecideDistributionAsync` builds the context with the resolved knobs and reads `ReportedSource` when mapping a head success or head refusal. Terminal nearest-outcome metadata is unchanged. Class and constructor XML docs mention composition and that a head may report `nearest_outcome` only through the shipped nearest head.

### 7. Docs, changelog, public API

- `docs/DECISION-MODELS.md` prose only, in "Head selection, fallback, and refusal". No new fenced block. No new symbol citation, so coverage pins should not move. State the chain rules, the evidence-then-semantic example, and the repeated-search note.
- `CHANGELOG.md` Unreleased Added entry for the two public types and the context knobs.
- `PublicAPI.Unshipped.txt` entries for the new public types, members, and the three context getters. No internal members. No internal type in a public signature.

## Blast radius

- `new VdmChoiceContext` is internal. Production caller is `VdmDecisionClient.DecideDistributionAsync`. Test helpers in `VdmLinearChoiceHeadTests` and `CosineAbstentionChoiceHeadTests` also call it and must pass the knobs. External callers cannot.
- Downstream of `IVdmChoiceHead`: `VdmLinearChoiceHead`, `VdmCosineAbstentionChoiceHead`, `SpaceOpsChoiceHead`, `SilkVdmLinearChoiceHead`, `SilkVdmCosineAbstentionChoiceHead`, and the test `DelegateChoiceHead`. They ignore new context properties. Their `DecideAsync` signatures do not change.
- `VdmChoiceDecision` public constructors do not change. Equality and the shipped deconstruct do not change.
- Existing `VdmDecisionClientTests` cover single-head success, null fallback, abstention-without-fallback, metadata, and nearest-outcome knobs. Those expectations must stay green without edits.
- Docs scan excludes `docs/TODO.md`. A prose-only `DECISION-MODELS.md` edit should not move `DocsCoveragePins`. Re-check at G2 and revise pins only if a citation or document reference actually landed.

## Verification

Ask is already granted for these targeted commands, not for the full suite:

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace` and `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` after the docs edit

## Tests to add

`tests/Nivara.Tests/Vdm/VdmCompositeChoiceHeadTests.cs`. Copy the small seeded-store setup locally. Do not refactor `VdmDecisionClientTests`.

- First success stops the walk.
- Null then success preserves `Calibrated` and `NoneProbability`; client `Source` is `head`.
- Abstention with fallthrough off does not call the next head; client refusal metadata matches the existing rules.
- Abstention with fallthrough on uses the later success.
- A later final abstention refuses even when the seeded store has evidence.
- An exhausted chain returns null and the client answers from nearest-outcome.
- Null list, null head, and empty chain throw at construction.
- Evidence with support does not call the following head. Probabilities and selected id match a no-head client on the same request. `Source` is `nearest_outcome`. Exact, not a tolerance.
- Evidence without support returns null, the next head answers, and `Source` is `head`.
- A nearest head used alone, with no evidence, still refuses as `nearest_outcome` with `missing_evidence` or `insufficient_evidence`.
- A per-call `MinSupport` override is visible to the nearest head through the context.

## Planned commits

1. `docs: plan VDM choice-head composition in TODO.md`
2. Context knobs and internal `ReportedSource`, no behavior change.
3. Extract the shared nearest-outcome distribution helper. Behavior-preserving.
4. Add `VdmCompositeChoiceHead` and its tests.
5. Add `VdmNearestOutcomeChoiceHead`, client wiring, docs, changelog, and public API.
6. Fix-up commits only if review or tests require them.

## Out of scope

- New `VdmDecisionClient` constructor or a change to single-head abstention-is-final.
- Sample or CLI changes.
- Eliminating the repeated nearest-outcome search.
- A public way for custom heads to set `Source`.

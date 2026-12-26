# Plan: close the two VDM composition gaps (#1924)

Branch: `khurram/1924`. Update PR #2099. Do not open follow-up issues. The human asked to fix these gaps here.

## GitHub issues log

- None. The human said not to open issues for these gaps; fix them on this branch.

## Problem

1. `VdmNearestOutcomeChoiceHead` returns `null` when evidence is insufficient so a later head can run. If no later head answers, `VdmDecisionClient` calls `DecideNearestOutcomeAsync` again. The refusal is the same, but the search is repeated.
2. `VdmChoiceDecision.ReportedSource` is internal. A custom evidence head cannot ask the client to report `Source = nearest_outcome`.

## Proposed changes

### Reuse a nearest refusal

`OutcomeStore` is sealed, so a test cannot subclass it. `VectorStoreCollection` is a large abstract type, so a counting wrapper is the wrong seam. Keep the fix inside the decision call.

- Add an internal settable `ReusableNearestRefusal` on `VdmChoiceContext`. The client creates a fresh context per question, so the slot cannot leak across questions.
- `VdmNearestOutcomeChoiceHead` stores the `NearestOutcomeDecision` only when the shared mapper refuses. A successful evidence decision does not occupy the slot.
- Before the client's terminal search, reuse that decision when `K`, `MinSupport`, normalized goal, and the requested option ids match. Otherwise search as today.
- Add an internal `TerminalNearestSearchCount` on `VdmDecisionClient` so the test can pin that the terminal path did not search. It is not public API.
- Refusal metadata stays `nearest_outcome` with `missing_evidence` or `insufficient_evidence`. A later head that answers still wins, and that path does not read the slot.

### Public source hint

- Change `ReportedSource` from internal to public init-only. No new positional constructor. Callers set it with an object initializer, which is the documented record pattern.
- The client still reports `nearest_outcome` only when the value is exactly that string. Any other value, including null, stays `head`. Do not open a new source vocabulary.
- Record equality includes the property. Existing constructions leave it null, so their equality is unchanged.
- Add `PublicAPI.Unshipped.txt` entries for the getter and init setter.

## Blast radius

- Context constructor signature does not change. Existing heads ignore the new internal slot.
- Single-head abstention and the no-head nearest path do not set the slot, so they still search once.
- `VdmDecisionClientTests` must stay green without behavior edits.
- Docs prose in `docs/DECISION-MODELS.md` must drop the repeated-search note and say a custom head may set `ReportedSource` to `nearest_outcome`.

## Verification

Targeted only, already authorized for this PR:

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.VdmCompositeChoiceHeadTests|FullyQualifiedName~Nivara.Tests.Vdm.VdmDecisionClientTests"`
- Docs filter if `docs/` changes: `FullyQualifiedName~Nivara.Tests.Docs`

## Tests

- Empty store, nearest head alone: refusal reason stays `missing_evidence`, and `TerminalNearestSearchCount` is 0.
- Seeded store with `MinSupport` 2, nearest head alone: `insufficient_evidence`, terminal search count 0.
- Nearest head then a later success: later head answers, terminal search count 0.
- No nearest head, null head: terminal search count is 1. Existing fallback behavior stays.
- Custom head sets `ReportedSource` to `nearest_outcome` on a success: client source is `nearest_outcome`.
- Custom head sets any other source string: client source stays `head`.

## Planned commits

1. `docs: plan the two VDM composition gaps in TODO.md`
2. Reuse a nearest-outcome refusal inside one decision.
3. Make `ReportedSource` public and document the closed gaps.

# Issue 2000 follow-up: SpaceOpsDecisionClient gaps

## GitHub issues log

- [ ] (none - user requested no new follow-up issues; addressing gaps on this branch)

## Problem

PR #2005 delivered the MVP `SpaceOpsDecisionClient`. Remaining gaps identified during review:
- Per-call knobs only via typed `SpaceOpsDecisionOptions` (no AdditionalProperties keys like VDM).
- No frame/row-major helper for building labeled references from NivaraFrame embedding+label columns.
- No optional membership gate / richer refusal diagnostics (membership is cosine-only).
- No `SpaceOpsChoiceHead : IVdmChoiceHead` adapter for composing with `VdmDecisionClient`.
- Metadata lacks per-candidate score breakdown for debugging/audits.

## Grounding (G1)

- Reuse existing patterns: `VdmDecisionOptions` AdditionalProperties keys; `SpaceOps.MembershipByKnnDistance` (cosine-only); `IVdmChoiceHead`/`VdmChoiceContext`/`VdmChoiceDecision`; frame embedding column convention (`SpaceOps.Frame` / `NivaraEmbeddingExtensions`).
- Blast radius: additive changes in `Nivara.Extensions` AI surface (unshipped public API may change before release) + tests + docs. No core changes. No changes to VDM/OutcomeStore behavior.
- Decision/red flags to confirm with human before implementation:
  1. **Membership gate**: apply only when `Distance==Cosine`? (MembershipByKnnDistance is cosine-only). For non-cosine, ignore/throw? Recommend: support gate only for Cosine; throw ArgumentException if gate requested with non-cosine.
  2. **Metadata shape**: `SpaceOpsDecisionMetadata` is unshipped; adding a per-candidate score field changes public record ctor/deconstruct. Recommend adding `IReadOnlyDictionary<string, double>? CandidateScores` (best score per candidate) as a new field (unshipped API change) and update PublicAPI.
  3. **Frame references helper**: add `static IReadOnlyList<SpaceOpsLabeledReference> CreateReferences(NivaraFrame frame, string labelColumnName, string embeddingColumnName, NullEmbeddingReplacement? nullReplacement = null)` on `SpaceOpsDecisionClient` (or a static helper class). Null embeddings follow SpaceOps frame policy (throw unless replacement provided).
  4. **Choice head adapter**: `SpaceOpsChoiceHead : IVdmChoiceHead` takes references (+ distance/margin options). It scores requested options by label match like the client; returns `VdmChoiceDecision` with probabilities and abstain/refusal semantics; returns null when option labels are not covered (so VdmDecisionClient can fall back).
  5. **AdditionalProperties keys**: add `nivara.spaceops.distance`, `nivara.spaceops.minMargin` (and membership keys if gate added) mirroring typed options.

## Proposed changes

- `SpaceOpsDecisionClient`: read AdditionalProperties keys; optional membership gate; richer refusal metadata reason? (keep metadata simple, add CandidateScores).
- `SpaceOpsDecisionOptions`: add membership gate options (`MembershipGateK?`, `MembershipQuantile?`) and AdditionalProperties keys.
- `SpaceOpsDecisionMetadata`: add `CandidateScores` (best per-candidate geometric score map) + keep semantics.
- `SpaceOpsChoiceHead.cs`: new `IVdmChoiceHead` adapter.
- `SpaceOpsDecisionClient` frame helper (`CreateReferences`).
- Tests: cover new knobs, frame helper, choice head adapter, membership gate.
- Docs: update SPACEOPS.md/DECISION-MODELS.md.

## Verification

- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOpsDecisionClient|FullyQualifiedName~VdmDecisionClient|FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. docs: plan SpaceOpsDecisionClient follow-up gaps
2. feat(ai): extend SpaceOps decision client knobs and metadata
3. feat(ai): add SpaceOpsChoiceHead and frame reference helper
4. test(ai): cover SpaceOps decision follow-up gaps
5. docs: update SpaceOps decision docs
6. docs: remove TODO.md — plan executed

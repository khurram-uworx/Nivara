# Plan: expose VDM head identity and fallback reason (#1925)

Branch: `khurram/1925`, synced to `main` at `64a35aa9`. Do not redo abstention metadata. Do not change `Source` or `IVdmChoiceHead.DecideAsync`.

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold it in memory.

## GitHub issues log

- [ ] #2100 — cosine `none` id throws in nearest fallback before metadata is attached (found while testing the none-label path)

## Problem

`#1925` wants callers to see which head produced a decision or refusal, and why a configured head was skipped when nearest-outcome is used.

Already on `main` (do not redo):

- `VdmDecisionMetadata.AbstentionReason` and `AbstentionThreshold`, with the shipped 5-argument constructor and `Deconstruct`.
- Head refusals classify as `natural_none` or `threshold`. Nearest-outcome refusals classify as `missing_evidence` or `insufficient_evidence`.
- `VdmChoiceDecision.ReportedSource` is honored only when it is exactly `nearest_outcome`. Any other value stays `Source = "head"`.
- `VdmCompositeChoiceHead` and `VdmNearestOutcomeChoiceHead` exist. A composite `null` still falls through to the client's nearest-outcome path. A nearest head that refuses stores `ReusableNearestRefusal` so the client does not search again.

Still missing:

- `Source` is only `"head"` or `"nearest_outcome"`. It does not name the head.
- A head that returns `null` leaves no reason. The client cannot infer options mismatch, a missing question, a `none` label, or a missing SpaceOps reference from `null` alone.

## Proposed changes

### Metadata

Add two trailing nullable fields on `VdmDecisionMetadata`:

- `string? HeadId`
- `string? FallbackReason`

Keep the existing 5-argument and 7-argument constructors and `Deconstruct` overloads. If the primary constructor grows, add explicit 7-argument constructor and `Deconstruct` so current positional callers keep compiling. New symbols go in `PublicAPI.Unshipped.txt` only. This is additive against the shipped baseline, so no `CompatibilitySuppressions.xml` change.

`Source` stays `"head"` or `"nearest_outcome"`. `HeadSource` is unchanged.

`FallbackReason` is set only when a configured head returned `null` and the nearest-outcome path ran (success or later refusal). It is `null` on head success, head refusal, and when no head was configured. A later nearest refusal keeps both fields: `FallbackReason` says why the head was skipped, `AbstentionReason` says why the evidence path refused.

### Head identity

New interface. Do not add a member to the shipped `IVdmChoiceHead`.

```csharp
public interface IVdmIdentifiedChoiceHead : IVdmChoiceHead
{
    string HeadId { get; }
}
```

Built-in ids:

- `VdmLinearChoiceHead` — `linear`
- `VdmCosineAbstentionChoiceHead` — `cosine`
- `SilkVdmLinearChoiceHead` — `silk-linear`
- `SilkVdmCosineAbstentionChoiceHead` — `silk-cosine`
- `SpaceOpsChoiceHead` — `spaceops`
- `VdmNearestOutcomeChoiceHead` — `nearest`

`samples/NivaraVdm`'s `DemoLinearHead` is the object the client sees. It implements the interface and forwards `linear` or `silk-linear`.

Optional `VdmDecisionClient.HeadId` init property. Resolution, caller override wins:

1. Client `HeadId` when non-null and not whitespace.
2. Otherwise the producing head's id, when known.
3. Otherwise `null`. Do not use `GetType().Name`.

`HeadId` is set on head success, head refusal, and nearest-outcome fallback whenever a producing or configured identified head is known. It stays `null` when no head was configured.

### Composite and nearest heads

`#1924` landed after the design was chosen. A property on `VdmCompositeChoiceHead` cannot name the winner, because the winner changes per call. The client sees the composite, not the inner head.

Use an internal per-question slot on `VdmChoiceContext`, same assembly, same lifetime as `ReusableNearestRefusal`:

- `ProducingHeadId` — the composite sets this from the winning step when that step implements `IVdmIdentifiedChoiceHead`, before returning the decision. A direct identified head does not need to set it; the client reads the configured head.
- The client uses the slot only when the configured head itself is not identified (the composite case). Caller `HeadId` still wins.
- `VdmNearestOutcomeChoiceHead` implements the interface with `nearest`. A successful evidence decision inside a composite therefore reports `HeadId = nearest` and `Source = nearest_outcome`. A direct nearest head does the same.

When a composite returns `null`, every step returned `null`. `FallbackReason` is the last `ReportNotApplicable` call. Earlier skips are not a list. That limit is documented, not a second metadata field. If that list is worth tracking later, file an issue at discovery time.

`VdmNearestOutcomeChoiceHead` returns `null` on insufficient evidence without calling `ReportNotApplicable`. That `null` means "try the next head", not "the client's terminal fallback skipped a head for a reason". The client's own terminal refusal still uses `AbstentionReason`. Do not stamp `not_applicable` onto a nearest-head `null` that only exists so a later head can run. When the composite itself returns `null` and the only reports are absent, the client uses `not_applicable`.

### Fallback reason channel

Add public `VdmChoiceContext.ReportNotApplicable(string reason)`. Reject null or whitespace. First report wins inside one head call. The client reads the slot only when the outer `DecideAsync` returns `null`, so a skipped earlier step does not leak onto a later success.

Constants on `VdmDecisionMetadata`:

- `FallbackReasonOptionsMismatch` = `options_mismatch` — linear and silk-linear, requested ids are not a subset of fixed options
- `FallbackReasonMissingQuestion` = `missing_question` — cosine and silk-cosine, blank question instructions
- `FallbackReasonNoneLabel` = `none_label` — cosine and silk-cosine, a requested id is `none` / `no_match`
- `FallbackReasonMissingReference` = `missing_reference` — SpaceOps, no references or an option has no reference
- `FallbackReasonInsufficientOptions` = `insufficient_options` — SpaceOps, fewer than two options
- `FallbackReasonNotApplicable` = `not_applicable` — client default when a head returns `null` and reported nothing

Cosine's empty-options `null` is not a public client path. Leave that branch as an unreported `null` (client default `not_applicable` if it is the outer result). Do not add a sixth constant.

Custom heads may pass any non-empty string. The client stores it. Built-ins use the constants.

### Wire sample

`VdmSystemOneWire` adds `headId` and `fallbackReason` on the refusal map and on `Answered`. Existing keys stay. Wire tests assert the new keys, including null when unset.

### Docs

Update the head-selection bullet in `docs/DECISION-MODELS.md`, and mention composite winner identity and the single fallback reason. Prose only. No new file and no new `File.cs::` citation, so `DocsCoveragePins` does not move. Re-check the pins at G2 anyway.

## Blast radius

- `VdmDecisionMetadata` consumers: in-repo constructions use the 5-argument or 7-argument constructor. New fields default null through those overloads, so equality of existing constructions is unchanged. `with` copies the new fields.
- `VdmDecisionClient.DecideDistributionAsync`, `DistributionResult.Refused`, and `HeadSource`. `HeadSource` stays a source-vocabulary helper. Identity is a separate field.
- Built-in heads and Silk twins: each `return null` that is a real not-applicable reports a reason. Silk linear also has `ThrowIfDisposed` before that check; do not report a reason for disposal.
- `VdmCompositeChoiceHead.DecideAsync` stamps the winner. It does not implement `IVdmIdentifiedChoiceHead`.
- `VdmNearestOutcomeChoiceHead` gains an id. Its `null` refusal path does not report a fallback reason.
- `VdmChoiceContext` gains a public report method and one internal slot. Constructor signature does not change.
- `DemoLinearHead` in `samples/NivaraVdm/Program.cs` forwards the kind. The sample is not a public package surface.
- Tests: `VdmDecisionClientTests`, `VdmSystemOneWireTests`, `SpaceOpsDecisionClientTests`, `VdmCompositeChoiceHeadTests`. Existing `Source` and `AbstentionReason` assertions stay valid.
- Docs prose only. Pins should not move.

Downstream of metadata: `VdmSystemOneWire.Map`, `VdmDecisionMetadata.TryGet`, and the decision-client tests. No other production caller constructs the 7-argument record.

## Verification

Targeted only. The human authorized the PR test plan. Do not start the full suite.

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Tests

Extend existing metadata tests. Add only the cases they do not already pin.

- Linear and cosine success: `HeadId` is the kind, `FallbackReason` is null, `Source` is still `"head"`.
- Caller `HeadId` overrides the built-in kind.
- Unidentified custom head: `HeadId` is null unless the client property is set.
- Linear options mismatch, cosine missing question, cosine `no_match` label, SpaceOps missing reference: `Source` is `"nearest_outcome"`, `HeadId` is set, `FallbackReason` matches. Exact `none` throws in nearest-outcome before metadata is attached; that gap is #2100, not this branch.
- Head abstention: `HeadId` set, `FallbackReason` null, existing `AbstentionReason` unchanged.
- No head: both new fields null.
- Custom `null` with no report: `FallbackReason` is `not_applicable`.
- Head skipped and then evidence missing: both `FallbackReason` and `AbstentionReason` are set.
- Composite of linear then cosine: the winner's kind is `HeadId`. A skipped linear `ReportNotApplicable` does not appear on the cosine success.
- Composite that returns `null`: `FallbackReason` is the last reported reason, or `not_applicable` when none was reported.
- Nearest head success inside the client: `HeadId` is `nearest`, `Source` is `nearest_outcome`, `FallbackReason` is null.
- 5-argument and 7-argument construction still compile. Wire tests cover the new keys.

## Planned commits

1. `docs: plan VDM head identity and fallback reason in TODO.md`
2. Add metadata fields, the identity interface, and the context report slot.
3. Report reasons from the built-in heads and stamp the composite winner.
4. Attach identity and fallback reason in the client, and cover them with tests.
5. Document the metadata shape and emit the wire fields.

## Grounding note

G1 runs after this commit and before implementation. Record-constructor compatibility and interface addition must be checked against current C# / APICompat guidance. The composite slot above is the resolution of the post-#1924 gap; it does not add a member to `IVdmChoiceHead` and does not change `DecideAsync`.

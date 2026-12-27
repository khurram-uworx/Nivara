# Close the VDM options clone and ExactMatch gaps (#1917)

Two gaps left on `khurram/1917` after the MEAI policy surface landed. Do not open follow-up issues. Land both on this branch and update PR #2106.

## GitHub issues log

- [x] #1917 — parent issue. These gaps stay on that PR; no new issue.

## Problem

- `DecisionOptions.Clone()` is virtual and returns `new DecisionOptions(this)`. The protected copy constructor copies only `ModelId`, `AdditionalProperties`, and `RawRepresentationFactory`. A middleware that clones `VdmDecisionOptions` through a `DecisionOptions` reference drops `Epsilon`, `Random`, `RandomSeed`, `UnsupportedValue`, `Filters`, `ExactMatch`, `IncludeDecisionTrace`, and the older `NearestK` / `MinSupport` / `Goal` fields. A lost `Random` cannot be recovered from additional properties, so the next call throws instead of sampling.
- `ExactMatch` is forwarded to the store, and the store tests cover it, but no client test proves the flag changes which evidence the MEAI answer used.

## Proposed changes

### Clone

Override `VdmDecisionOptions.Clone()`. A private copy constructor calls `base(other)` so the base fields stay on the MEAI path, then copies every VDM field.

- `Random` is the same instance. It cannot be copied, and the base method is a shallow clone.
- `Filters` is a new dictionary with the same entries, matching `AdditionalProperties.Clone()`. Values inside the dictionary stay shared.
- `null` filters stay null.
- No public copy constructor. The only new public symbol is the override.

```csharp
public override DecisionOptions Clone() => new VdmDecisionOptions(this);

private VdmDecisionOptions(VdmDecisionOptions other) : base(other)
{
    NearestK = other.NearestK;
    MinSupport = other.MinSupport;
    Goal = other.Goal;
    Epsilon = other.Epsilon;
    RandomSeed = other.RandomSeed;
    Random = other.Random;
    UnsupportedValue = other.UnsupportedValue;
    Filters = other.Filters is null ? null : new Dictionary<string, object?>(other.Filters);
    ExactMatch = other.ExactMatch;
    IncludeDecisionTrace = other.IncludeDecisionTrace;
}
```

Call the override through a `DecisionOptions` variable in the test, not only through `VdmDecisionOptions`. Assert the typed fields, that `Random` is the same instance, that `Filters` is a different dictionary with the same entry, and that `AdditionalProperties` was cloned by the base.

### ExactMatch client test

In `VdmDecisionPolicyTests`, seed one option with the embedded state vector and a second nearby vector. `k` is large enough to see both without the flag. With `ExactMatch = true` and `IncludeDecisionTrace = true`, the action metadata evidence ids for that option are only the exact record. Without the flag, both ids are present. That pins the flag reaching the store, not just the selected candidate.

### Docs

One sentence on the existing MEAI policy section: `Clone` copies the VDM fields, shares `Random`, and copies the filter dictionary. Extend the unreleased changelog bullet. No new fenced block, no new citation, so the pins should not move.

## Blast radius

- `VdmDecisionOptions.Clone` is a new override. Callers of `DecisionOptions.Clone()` on a VDM instance start receiving a `VdmDecisionOptions` instead of a base instance. That is the fix. `SpaceOpsDecisionOptions` is the same shape and is out of scope for this pass.
- ExactMatch behavior is unchanged. The new test only observes it.
- Public API: one unshipped override. No shipped signature change.

## Grounding

MEAI 11.1.0 source (`DecisionOptions.cs` on dotnet/extensions): `public virtual DecisionOptions Clone() => new(this);` and the protected copy constructor copies only the three base fields. `AdditionalProperties.Clone()` is what the base uses for the dictionary. No tensor or new BCL type is involved. No new decision.

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.VdmDecisionPolicyTests"`
- Docs filter only if the doc sentence lands. Pins should not move.

## Planned commits

1. `docs: plan VDM options clone and ExactMatch coverage in TODO.md`
2. `Preserve VDM fields when DecisionOptions.Clone runs`
3. `Test ExactMatch through the MEAI decision client`
4. `Document VdmDecisionOptions.Clone`

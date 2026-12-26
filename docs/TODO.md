# Close VDM refusal observability gaps (#1910, PR #2091)

## GitHub issues log

- [x] #1910 — already open; these gaps stay on that issue and PR #2091. Do not file follow-up issues.

## Problem

Two gaps left on PR #2091:

1. A cosine or custom head cannot report the threshold that fired. `VdmDecisionClient` only copies `VdmLinearChoiceHead.AbstentionThreshold`. `VdmChoiceDecision` has no threshold field, and that record shipped in 1.5.9.
2. `MapWireAnswer` in `samples/NivaraVdm/Program.cs` is untested. The host is an ASP.NET project, so the test project must not reference it. The sample library `Nivara.Samples` is already referenced by tests (`NivaraLayaDecisionMapping`).

## Grounding (G1)

- microsoft-learn and code-memory are not available. No Tensor or other in-flux BCL member is involved.
- `VdmChoiceDecision(string, double, IReadOnlyDictionary<string, double>, double, bool, bool)` is in NuGet `Nivara.Extensions` 1.5.9. Keep that constructor and the six-argument `Deconstruct`. Add `AbstentionThreshold` on a longer primary constructor, same pattern as `VdmDecisionMetadata` and `OutcomeOptionSummary`.
- `SpaceOpsChoiceHead.MinMargin` is a geometric margin, not a confidence threshold. Leave it null. Do not pretend it is `AbstentionThreshold`.
- Cosine `DecideAsync` still calls `Score` with no threshold, so the client path stays null unless a caller passed one into `Score` or a custom head set the field. That is correct, not a new abstention rule.
- Do not change who is refused.

## Blast radius

- `VdmChoiceDecision` — new optional field. Call sites that use the six-argument constructor keep compiling: linear `Predict`, cosine `Score`, `SpaceOpsChoiceHead`, and the decision-client tests.
- `VdmDecisionClient` refusal path — read `headDecision.AbstentionThreshold` instead of casting to `VdmLinearChoiceHead`.
- `PublicAPI.Unshipped.txt` — new members. Shipped six-argument lines stay.
- `samples/Nivara.Samples/Vdm/` — new public mapper, called by `samples/NivaraVdm/Program.cs`. Tests already reference `Nivara.Samples`. No new docs file, citation, or docs reference. `DocsCoveragePins` should not move.

## Proposed changes

1. Add `double? AbstentionThreshold` to `VdmChoiceDecision`. Linear `Predict` copies the head threshold. Cosine `Score` copies the call's threshold argument. The client copies the decision field on refusal.
2. Extract `MapWireAnswer` / `WireType` to `VdmSystemOneWire.Map` in `Nivara.Samples.Vdm`. Return a dictionary the host can pass to `Results.Json`. Test refusal and answered choice, noul, and score through JSON so the wire names are pinned. Keep `type` and `error`.
3. Update the metadata doc, changelog, decision-models prose, and the sample README. The HTTP host remains untested; the mapping does not.

## Verification

- Build Extensions, Nivara.Samples, and NivaraVdm.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Targeted Release tests: `FullyQualifiedName~Nivara.Tests.Vdm` and `FullyQualifiedName~Nivara.Tests.Docs`. Prior authorization on this PR covers these targeted runs.
- Pack Extensions and confirm no new suppression.

## Planned commits

1. `docs: plan head-seam threshold and wire mapper tests in TODO.md`
2. `feat: carry abstention threshold on the VDM choice decision`
3. `test: pin head-seam threshold on linear, cosine, and custom refusals`
4. `test: extract and pin the SystemOne wire mapping`

## Out of scope

- New GitHub issues.
- Changing refusal semantics, cosine `DecideAsync` (it still passes no threshold), or `SpaceOpsChoiceHead.MinMargin`.
- Referencing the ASP.NET sample from `Nivara.Tests`.
- An HTTP endpoint test.

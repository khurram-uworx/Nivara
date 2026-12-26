# VDM refusal metadata and wire calibration (#1910)

## GitHub issues log

- [x] #1910 — enrich refusal metadata and surface calibration metadata on the wire (this plan)

## Problem

`VdmDecisionClient` returns every abstention as `UnansweredDecisionAnswer` with `Reason=Refusal`, and `DistributionResult.Refused` stamps `VdmDecisionMetadata` with `Confidence: 0`. Consumers cannot tell natural none, threshold abstention, missing evidence, and insufficient evidence apart. The sample SystemOne mapper drops calibration fields.

## Grounding (G1)

- microsoft-learn MCP is not available in this session. The change does not depend on Tensor or other in-flux BCL members. C# record compatibility constructors are already the house pattern (`OutcomeOptionSummary`).
- NuGet `Nivara.Extensions` 1.5.8 and 1.5.9 already ship `VdmDecisionMetadata(bool, double, bool, double, string)`. Replacing that constructor with optional trailing parameters would be a binary break (CP0002) against `PackageValidationBaselineVersion` 1.5.9.
- Amendment to the discussed plan, using the existing house pattern rather than a suppression: keep the five-argument constructor and five-argument `Deconstruct` as compatibility overloads. Add `AbstentionReason` and `AbstentionThreshold` on a longer primary constructor so equality includes them. Five-argument positional and named construction stays source- and binary-compatible. No baseline bump. No suppression unless pack validation still fails.
- Head seam does not carry a threshold. `VdmLinearChoiceHead.AbstentionThreshold` is readable. Cosine `DecideAsync` calls `Score` with no threshold. Threshold stays null unless the client holds a linear head. Deliberate omission; `VdmChoiceDecision` is not widened.
- Classification uses fields the seam already returns. `Confidence` is winner mass and is not rewritten on abstention:
  - `natural_none` when the choice is `none`/`no_match` and `Confidence <= NoneProbability` (none was the winning mass).
  - `threshold` otherwise.
- Nearest `Answer == "none"`: every option `Count == 0` is `missing_evidence`; any hit but none supported is `insufficient_evidence`. Empty option list is also `missing_evidence`. MEAI rejects empty choice candidates and score questions with fewer than two levels, so that guard is not a public path and does not get its own reason.
- Refusal semantics do not change. No fallback from a head abstention.

## Blast radius

- `VdmDecisionMetadata` — new properties, constants, compatibility constructor and 5-arg `Deconstruct`. Downstream: `VdmDecisionClient.DistributionResult`, tests that `TryGet` metadata, sample `MapWireAnswer`. No other production callers construct the record (code search: three sites, all in the client).
- `VdmDecisionClient.DecideDistributionAsync` / `DistributionResult.Refused` — metadata only. Answer type and `DecisionUnansweredReason.Refusal` unchanged.
- `PublicAPI.Unshipped.txt` — new members. `PublicAPI.Shipped.txt` five-argument lines stay.
- `samples/NivaraVdm/Program.cs` `MapWireAnswer` — additive JSON fields. Not referenced by `Nivara.Tests`. No new public mapper.
- `docs/DECISION-MODELS.md` prose and `samples/NivaraVdm/README.md`. No new `docs/*.md` file, no new citation, no new docs reference. `DocsCoveragePins` should not move.
- Tests: `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs`. Existing `Confidence == 0` assertion on threshold abstention must change; that assertion is the bug.

## Proposed changes

1. Extend `VdmDecisionMetadata` with `AbstentionReason` and `AbstentionThreshold`, plus constants `natural_none`, `threshold`, `missing_evidence`, `insufficient_evidence`. Update the `Confidence` doc: head refusals keep observed top probability; nearest refusals stay 0.
2. Populate reason, preserved head confidence, and linear-head threshold on refusal paths. Success metadata leaves the new fields null.
3. Sample wire: keep `type` and `error`. Add `source`, `abstentionReason`, `confidence`, `calibrated`, `noneProbability`, `abstained`, `threshold` (null when unknown) on refusals. Add `source`, `calibrated`, `abstained`, `noneProbability` on answered choice/noul/score.
4. Document the wire and the reason rules. Changelog under Unreleased Added (not Breaking, because the shipped constructor remains).

## Verification

- `dotnet build` the Extensions project and the sample.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` after edits.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"` (human already authorized testing this branch).
- Docs prose change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and confirm no new suppression is required.

## Planned commits

1. `docs: plan VDM refusal metadata in TODO.md`
2. `feat: report VDM abstention reason and preserved confidence`
3. `test: pin VDM refusal metadata on each abstention path`
4. `docs: surface VDM calibration fields on the sample wire`

## Out of scope

- Changing who is refused, or falling back from head abstention to nearest-outcome.
- Adding a threshold field to `VdmChoiceDecision` or `IVdmChoiceHead`.
- Extracting `MapWireAnswer` into a tested library type. Sample HTTP surface remains untested; README already says so.

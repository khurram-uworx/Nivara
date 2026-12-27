# Plan: close the three VDM metadata gaps on khurram/1925

Branch: `khurram/1925`. Update PR #2101. Do not open follow-up issues. The human asked to fix these gaps here.

## GitHub issues log

- [ ] #2100 — cosine `none` id throws in nearest fallback before metadata is attached. Fix on this branch. The PR should say `Fixes #2100`.

## Problem

1. A requested id of exactly `none` makes a cosine head return `null` and report `none_label`. The client then calls `OutcomeStore.DecideNearestOutcomeAsync`, which rejects that name and throws. The reported reason never reaches the answer. `no_match` is not reserved, so that path already works.
2. A composite that falls through keeps only the last `ReportNotApplicable` call. Earlier skips are discarded.
3. Silk linear and silk cosine copy the same early `null` reports as the CPU heads, but no test calls those Silk `DecideAsync` branches.

## Proposed changes

### Reserved `none` does not throw away a head report

`OutcomeStore.ValidateOptionName` rejects only the ordinal value `none`. Do not change that rule, and do not change the no-head path: a client with no head and a `none` candidate still throws.

When a configured head has already returned `null` and any requested id is exactly `none`, do not call the store and do not increment `TerminalNearestSearchCount`. Return an in-band refusal:

- `Source` = `nearest_outcome`
- `Abstained` = true, `Confidence` = 0
- `HeadId` from the usual resolution
- `FallbackReason` and the new reason list from the context
- `AbstentionReason` = null. The search did not run, so `missing_evidence` would be a lie.

A reusable nearest refusal cannot exist for this input, because that head would have thrown on the same ids. No special reuse case.

### Keep the last reason, and keep the list

`FallbackReason` stays the last reported reason, or `not_applicable` when nobody reported. Add a trailing `IReadOnlyList<string>? FallbackReasons`.

- Null when this answer is not a head-skip fallback.
- A copied list when it is. Empty when the head returned `null` and reported nothing. The summary field is still `not_applicable`.
- One entry per observation. The first report in an observation still wins. A later step's first report is appended, not a replacement of the list.
- `FallbackReason` remains the last list entry, or `not_applicable` when the list is empty.

Record equality for the list is reference equality, same as `VdmChoiceDecision.Probabilities`. Tests compare contents. Copy the list when attaching metadata so a later report cannot mutate a published answer.

Keep the 5-argument, 7-argument, and current 9-argument constructors and `Deconstruct` overloads. The new field is a tenth positional parameter. New symbols go in `PublicAPI.Unshipped.txt` only.

Wire maps add `fallbackReasons`. Null stays null. A list becomes a JSON array. `fallbackReason` stays.

### Silk reports use the same helper, and a device test calls them

Move the pre-device `null` reports into one internal helper in `Nivara.AI`:

- linear / silk-linear options mismatch
- cosine / silk-cosine blank question
- cosine / silk-cosine none label
- cosine / silk-cosine empty options stays an unreported `null`

CPU and Silk `DecideAsync` call that helper and return `null` when it reports. SpaceOps stays local. It has no Silk twin.

Add `[Category("Gpu")]` tests on the existing Silk fixtures. They construct a runtime or ignore, then call `DecideAsync` for options mismatch, blank question, and a `none` label. They assert the context reason. They do not need a store. CI's non-Gpu filter will skip them. The helper is what the PR filter pins, through the existing CPU client tests.

## Blast radius

- `VdmDecisionMetadata` gains one trailing field. Existing constructions keep null for it through the shorter constructors.
- `VdmChoiceContext.ReportNotApplicable` appends as well as remembering the last reason. A success path still does not read the list.
- `VdmDecisionClient` short-circuits only after a head `null` and only for exact `none`. Other fallbacks still search.
- `VdmSystemOneWire` and its tests gain one key.
- Docs prose in `docs/DECISION-MODELS.md` and the NivaraVdm README. No new `File.cs::` citation, so pins should not move.

## Verification

Targeted only. The human asked to update the PR, which includes the existing PR test plan.

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm|FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Tests

- Cosine plus a candidate id of `none` returns a refusal, not an exception. `HeadId` is `cosine`, `FallbackReason` is `none_label`, `AbstentionReason` is null, and the terminal search count is 0.
- No head plus a candidate id of `none` still throws `ArgumentException`.
- Composite fall-through records both reports, in order. `FallbackReason` is still the last one.
- A skipped reason does not appear on a later success.
- Silk `DecideAsync` reports the same three reasons when a runtime is available.

## Planned commits

1. `docs: plan the three VDM metadata gaps in TODO.md`
2. Accumulate fallback reasons and refuse in-band when `none` is reserved.
3. Share the Silk applicability reports and cover them.
4. Document the list and the reserved-name refusal.

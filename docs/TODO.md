# 1935 — SpaceOpsAIFunctions: centralize validation and remove per-call split allocation

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issue created during execution here)

## Problem

Issue #1935 (follow-up to PR #1929 / #1902) notes two cleanup opportunities in
`samples/Nivara.Samples/SpaceOpsAIFunctions.cs`:

1. **Duplicated validation / scattered shape checks.** Wrappers pre-validate some arguments
   (nulls, empty query/candidate, dimensions, flat-length multiple, reference-count match) while
   `SpaceOps` core validates others. `SplitVectors` also owns the row-splitting + shape validation.
2. **Per-call allocation.** `SplitVectors` allocates a new `ReadOnlyMemory<float>[]` row-view array
   on every invocation, even though each `SpaceOps` list overload copies immediately into `double[]`
   and does not retain the list.

Constraints (must hold): same tool names/param names/defaults/descriptions; same camelCase result
records; same caveat text ("not a posterior"; "p-value is not P(shifted)"); clear validation errors
and existing key message phrases preserved; no `Nivara.Extensions` public API / `PublicAPI.*.txt`
changes; formatting gate passes.

## Grounding / evidence (G1 input)

- Wrapper: `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` (private static, sample-only). Tools:
  `CreateNearestReferenceTool` (`:63-90`), `CreateMembershipTool` (`:92-113`),
  `CreatePopulationShiftTool` (`:115-149`), `CreateCompareChoiceLogitsTool` (`:151-178`),
  `CreateKnnOutlierScoresTool` (`:180-196`), `CreateLeaveOneOutCentroidDistancesTool` (`:198-212`).
  Helpers: `ParseDistance` (`:288-302`), `SplitVectors` (`:304-320`).
- Core flat row-major overloads already exist for all 5 vector-taking ops (no new core API needed):
  `SpaceOps.NearestReference(...rowMajorReferences,referenceCount,dimension...)` (`SpaceOps.cs:62`),
  `SpaceOps.LeaveOneOutCentroidDistances(rowMajorVectors,rowCount,dimension)` (`SpaceOps.cs:110`),
  `SpaceOps.KnnOutlierScores(rowMajorVectors,rowCount,dimension,...)` (`SpaceOps.Knn.cs:56`),
  `SpaceOps.MembershipByKnnDistance(candidate,rowMajorMembers,memberCount,dimension,...)` (`SpaceOps.Knn.cs:130`),
  `SpaceOps.PopulationShiftRbfMmd(rowMajorA,rowCountA,rowMajorB,rowCountB,dimension,...)` (`SpaceOps.PopulationShift.cs:74`).
- Retention check (safe): list overloads copy via `CopyRowMajor` into `double[]` during the call and
  return results; no list/row view is stored (confirmed by reading core). Flat overloads also copy.
- Tests pinning messages/param names: `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs`
  (invalid-input assertions for "Unknown distance", "not a multiple of vector dimension 2",
  "must match referenceLabelIndices", "non-empty", "at least two members"/"at least two rows",
  "dimension must be positive" + `ParamName == "dimensions"`, "At least 19 permutations",
  "Base logits must have 1 rows of 3 values", "none", "At least one state row", k ParamName) and
  `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs`.
- Style reference: `samples/Nivara.Samples/NivaraAIFunctions.cs`.

## Proposed changes

1. **Centralize flat-shape validation (no allocation, preserve throws).**
   - Replace `SplitVectors` with a helper that validates the flat array and returns row count only,
     e.g. `static int GetFlatRowCount(float[] flat, int dimensions, string paramName)`.
   - Preserve exact behavior: `ArgumentNullException.ThrowIfNull(flat, paramName)`;
     `dimensions < 1` -> `ArgumentOutOfRangeException(nameof(dimensions), dimensions, "Vector dimension must be positive.")`;
     `flat.Length % dimensions != 0` -> `ArgumentException($"{paramName} length {flat.Length} is not a multiple of vector dimension {dimensions}.", paramName)`;
     return `flat.Length / dimensions`.
   - This keeps the pinned messages/types/param names intact (note: tests assert ParamName
     `dimensions` for the dimension<1 case; core flat overloads would throw `dimension` singular /
     different messages, so we must NOT delegate this check to core).

2. **Use existing core flat overloads (removes `ReadOnlyMemory<float>[]` allocation).**
   - NearestReference: compute `referenceCount = GetFlatRowCount(referencesFlat, query.Length, nameof(referencesFlat))`;
     keep the explicit `referenceCount != referenceLabelIndices.Length` check/message; call flat
     `SpaceOps.NearestReference(query, referenceLabelIndices, referencesFlat, referenceCount, query.Length, labels, ParseDistance(distance))`.
   - Membership: `memberCount = GetFlatRowCount(membersFlat, candidate.Length, nameof(membersFlat))`; keep
     candidate non-empty check; call flat overload.
   - PopulationShift: `rowCountA/rowCountB = GetFlatRowCount(...)`; call flat overload (keeps
     dimensions validated by helper, preserving the pinned exception).
   - KnnOutlierScores / LeaveOneOutCentroidDistances: validate + rowCount via helper; call flat overloads.
   - No ArrayPool needed; no view array allocated; no retention risk.

3. **Leave behavior/translation intact.**
   - `ParseDistance` unchanged (wrapper-only translation; not duplicate core validation).
   - `CompareChoiceLogits` unchanged (already flat; only null checks).
   - No schema/description/name/default/record changes. No PublicAPI.*.txt changes.

4. **Docs/plan hygiene.** Do not touch docs unless required; revise DocsCoveragePins only if this
   work changes any counted doc/citation surface (expected: none). Record lifecycle in this plan.

## Blast radius

- **Code:** `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` only (private helper + 5 tool bodies).
- **No production/package API changes:** `src/Nivara.Extensions/AI/SpaceOps*.cs` untouched;
  `PublicAPI.Unshipped.txt` unchanged.
- **Tests affected/covering:** `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs`,
  `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs` (and nearby VDM/SpaceOps tests as
  confidence; no behavior change expected).
- **Risk:** low-medium (behavior-preserving refactor). Main risk is accidental message/param-name
  drift breaking pinned tests or agent-facing clarity; mitigated by keeping the validation helper's
  throws identical and running targeted tests.

## Verification steps (ask before running tests)

- Build: `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore`
- Targeted tests (confirm before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- Sample smoke (if feasible): `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash`
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Review branch vs plan + revise DocsCoveragePins if required (expected: not required).

## Planned commits

1. `docs: plan SpaceOps MEAI tool validation/allocation cleanup in TODO.md` (this file)
2. `refactor: centralize SpaceOps tool flat-shape validation and use flat core overloads` (code change + any test adjustment only if message intentionally improved — not expected)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a
GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the
GitHub issues log above — do not rely on memory or wait until the end of the plan.

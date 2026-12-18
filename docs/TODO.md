# Plan: #1945 — population-shift frame null policy cannot distinguish population A from B

## GitHub issues log

- [ ] #1945 — population-shift frame null policy cannot distinguish population A from B (this plan)

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1945 (follow-up to #1905 / PR #1944).

`SpaceOps.PopulationShiftRbfMmd` / `PopulationShiftFrame` (frame overloads) take one `NullEmbeddingReplacement? nullReplacement` that is passed to both populations (`src/Nivara.Extensions/AI/SpaceOps.Frame.cs:287-288`). `ReadRowMajor` (`SpaceOps.Frame.cs:354-406`) receives only `(rowIndex, dimension)` and throws messages that name row/column but not which population (A/B).

Consequences:
1. A stateless policy cannot select different replacements for population A vs B when both have a null at the same local row (existing test uses stateful call order as a workaround: `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs:755-803`).
2. Missing-policy / bad-replacement / dimension-mismatch exceptions from `ReadRowMajor` do not identify population A vs B.

Acceptance criteria (from issue):
- [ ] Callers can supply different replacements for null rows in A and B without relying on callback call order.
- [ ] Exception messages identify the population, row, column, and policy/dimension issue.
- [ ] Existing single-policy behavior remains documented and tested; nulls are never silently zero-filled.
- [ ] Public API baseline and tests updated.

## Grounding (G1)

- Code-memory: `SpaceOps.PopulationShiftRbfMmd` (frame) calls `ReadRowMajor` twice with same `nullReplacement` (Frame.cs:287-288). `ReadRowMajor` is the single choke point used by all 5 single-frame SpaceOps methods plus the two population-shift reads (Frame.cs:24,83,148,214,287,288). `NullEmbeddingReplacement` is a shipped public delegate (`src/Nivara.Extensions/AI/NivaraEmbeddingExtensions.cs:12`, `PublicAPI.Shipped.txt:996,2542`) also used by `NivaraEmbeddingExtensions.ToGeneratedEmbeddings` and all single-frame SpaceOps overloads.
- Microsoft Learn (framework design guidelines): for two inputs of the same kind the BCL uses separate role-named parameters (`Enumerable.Join` `outer`/`inner` + `outerKeySelector`/`innerKeySelector`), not one callback with a side flag. Member-overload/descriptive-name guidance favors role-named params; `SpanAction<T,TArg>` shows context-carrying callbacks but that pattern fits generic state, not two named inputs. Exception messages should be meaningful and identify the failing argument/data.
- Repo convention: population params already named `populationA`/`populationB`; frame SpaceOps use optional-arg signatures; public API tracked in `PublicAPI.Unshipped.txt`.

Decision (no unresolved ambiguity): use Option A (per-population policies) + population label in diagnostics. Do NOT change the shipped `NullEmbeddingReplacement` delegate signature (would be a breaking public API change with wide blast radius) and do NOT add a context-delegate type (more surface than needed; two fixed inputs already have stable names).

## Proposed changes

### 1. `ReadRowMajor` gains a population label (diagnostics)

`src/Nivara.Extensions/AI/SpaceOps.Frame.cs`:

- Change `ReadRowMajor` signature to include `string populationLabel` (required parameter).
- Include the label in exception messages for: null-without-policy, bad replacement (null/wrong length), dimension mismatch. Keep existing row/column/length facts.
- Message shape (example): `"Row {row} of column '{embeddingColumnName}' in population A holds a null embedding..."` / `"The '{nameof(nullReplacement)}' supplied for row {row} of column '{embeddingColumnName}' in population A returned ..."`.
- Update all call sites:
  - `KnnOutlierScores` -> `"frame"`
  - `LeaveOneOutCentroidDistances` -> `"frame"`
  - `MembershipByKnnDistance` -> `"members"`
  - `NearestReference` -> `"references"`
  - `PopulationShiftRbfMmd` (frame) -> `"population A"` / `"population B"`

Note: `ResolveEmbeddingDimension` errors are not population-specific (report column/all-null) — leave scoped to issue.

### 2. Add per-population overloads (additive public API)

Add new overloads (keep existing single-`nullReplacement` overloads unchanged):

```csharp
public static PopulationShiftResult PopulationShiftRbfMmd(
    this NivaraFrame populationA,
    NivaraFrame populationB,
    string embeddingColumnName,
    NullEmbeddingReplacement? nullReplacementA,
    NullEmbeddingReplacement? nullReplacementB,
    double bandwidth = 1.0,
    int permutations = 199,
    int seed = 42,
    double alpha = 0.05,
    PopulationShiftLimits? limits = null,
    int? dimension = null,
    CancellationToken cancellationToken = default)

public static NivaraFrame PopulationShiftFrame(
    this NivaraFrame populationA,
    NivaraFrame populationB,
    string embeddingColumnName,
    NullEmbeddingReplacement? nullReplacementA,
    NullEmbeddingReplacement? nullReplacementB,
    double bandwidth = 1.0,
    int permutations = 199,
    int seed = 42,
    double alpha = 0.05,
    PopulationShiftLimits? limits = null,
    int? dimension = null,
    CancellationToken cancellationToken = default)
```

- `embeddingColumnName` is required in the new overload to disambiguate from the existing overload (existing 3rd arg is optional string; new requires 4th+5th delegates). No positional/named ambiguity with existing calls.
- New overload reads A with `nullReplacementA` / label `"population A"`, B with `nullReplacementB` / label `"population B"`.
- Existing single-`nullReplacement` overload remains: passes the same delegate for both populations (backcompat) but now also gets population-labeled messages via `ReadRowMajor`. Behavior unchanged.
- `PopulationShiftFrame` per-population overload delegates to the per-population `PopulationShiftRbfMmd` overload.
- XML docs: document both policies, state "population A"/"population B", and keep "nulls are never silently zero-filled; supply a policy or filter null rows out" wording.

### 3. Public API baseline

- Add the two new overload signatures to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
- No change to shipped `NullEmbeddingReplacement` entries.

### 4. Tests (`tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`)

- Replace/extend the stateful-order part of `PopulationShiftRbfMmd_Frame_MatchesListAndUsesLocalRowIndices` with a deterministic per-population-policy assertion using the new overload (A gets `a[1]`, B gets `b[1]` based on population identity, not call order). Keep parity with list/flat expected result.
- Add test: missing-policy error identifies population (A and B cases) and row/column.
- Add test: bad-replacement error (wrong length / null) identifies population and row/column/expected dimension.
- Keep existing single-policy behavior test coverage (existing test still exercises single-policy overload).
- Confirm nulls are never silently zero-filled (existing coverage remains).

## Blast radius

- **Code**: `src/Nivara.Extensions/AI/SpaceOps.Frame.cs` only (private `ReadRowMajor` + two public population-shift methods + their Frame wrappers). No core/storage/kernel changes.
- **Public API**: additive two new overloads in Nivara.Extensions; no signature/behavior change to existing overloads; no delegate change.
- **Callers**: existing callers of single-policy overload unaffected (source/binary compatible). Sample `SpaceOpsAIFunctions` uses flat-span overload (no null policy) — unaffected. `NivaraEmbeddingExtensions.ToGeneratedEmbeddings` and single-frame SpaceOps use `ReadRowMajor` private method (updated call sites in same file).
- **Tests**: `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs` (targeted). Docs snippet gate / DocsCoveragePins only if doc citations/counts change (not expected).

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests (AGENTS rule). Then targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- If docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing.
- Pack validation for both packages (public API change, additive): `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`.

## Planned commits

1. `docs: plan #1945 population-shift null policy in TODO.md`
2. `feat: add per-population null replacement for population shift frames` (code + public API + tests)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes / follow-ups

- Deferred work found during execution: create GitHub issue immediately and record in the log above.
- No push/PR without explicit human confirmation (skill default); this session's user requested push+PR after implementation is sorted.

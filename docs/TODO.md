# Plan: SpaceOps MEAI tool follow-ups (#1930 follow-up)

## GitHub issues log

- [ ] (none yet) — add entries immediately if deferred work/concerns arise during execution.

## Problem

PR #1955 (merged, #1930) wrapped `KnnOutlierScores` and `LeaveOneOutCentroidDistances` as sample-layer MEAI tools. Three follow-ups requested:

1. **Sample smoke invokes only `spaceNearestReference`** — `--space-ops-tools` registers/prints all 6 tools but invokes only `spaceNearestReference`; the two new tools are not exercised end-to-end by the sample.
2. **Result payload carries no in-band semantics** — the two new tools return bare `IReadOnlyList<double>` (JSON array). The "not a posterior / squared Euclidean / direction" caveat is only in the tool description, not the result payload. (Shape was pinned in #1930; this intentionally revisits it.)
3. **Validation message/owner drift** — wrappers pre-validate row count and `k` before calling core, duplicating core checks/messages. Core already validates the same invariants.

## Grounding (G1)

- Code-memory MCP: confirmed `SpaceOpsAIFunctions` (samples/Nivara.Samples/SpaceOpsAIFunctions.cs) now contains the 6 tools; `CreateKnnOutlierScoresTool`/`CreateLeaveOneOutCentroidDistancesTool` return `SpaceOps.*` directly and pre-validate row-count/k. Core (`SpaceOps.Knn.cs::KnnOutlierScores`, `SpaceOps.cs::LeaveOneOutCentroidDistances`) validates the same invariants with clear messages/param names (`vectors`, `k`, `rowCount`).
- Microsoft Learn MCP (prior grounding, #1930): `AIFunctionFactory.Create` serializes return values to JSON (camelCase via default options), excludes `CancellationToken` from schema. A record return type serializes as a JSON object with camelCase property names (consistent with existing result records like `NearestReferenceResult`/`MembershipResult`).
- Baseline: `main` includes merged #1955 (`4181f982`).

## Decisions / red flags (resolved)

- **#2 shape (breaking sample-tool contract, intentional):** return small result records with in-band semantics instead of bare arrays:
  - `KnnOutlierScoresResult(IReadOnlyList<double> Scores, string Semantics)` — `scores` array + `semantics` string.
  - `LeaveOneOutCentroidDistancesResult(IReadOnlyList<double> Distances, string Semantics)` — `distances` array + `semantics` string.
  Rationale: keeps per-row values in order while adding in-band caveat (not a posterior + squared Euclidean + direction). Minimal, self-describing. CamelCase JSON via MEAI defaults. This is a sample-layer contract change (acceptable; #1955 just merged and this is an explicit follow-up).
- **#3 cleanup (canonical owner = core):** remove wrapper-side duplicate row-count/`k` pre-checks and rely on core validation. Keep wrapper `ArgumentNullException.ThrowIfNull(vectorsFlat)` and `SplitVectors` (which owns flat-shape/dimensions/param-name for the tool input). Core owns row-count/k/domain validation. Update tests to assert the error type/message still clear (and accept core param names where they differ: `vectors`/`k`). This removes drift without losing clear errors.
- **No public package API / `PublicAPI.*.txt` changes.**

## Blast radius

- `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` — add result records, change 2 tool returns, remove duplicate row-count/k checks.
- `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs` — update parity tests for object shape + semantics; update invalid-input assertions where param name changes.
- `samples/NivaraVdm/Program.cs` — invoke the two new tools in `--space-ops-tools` block.
- `samples/NivaraVdm/README.md` / `docs/DECISION-MODELS.md` — update result-shape wording.
- No `src/` product code, no `PublicAPI.*.txt`, no CI workflow changes.

## Proposed changes

1. **Factory (follow-ups #2, #3)**
   - Add `public sealed record KnnOutlierScoresResult(IReadOnlyList<double> Scores, string Semantics);`
   - Add `public sealed record LeaveOneOutCentroidDistancesResult(IReadOnlyList<double> Distances, string Semantics);`
   - `CreateKnnOutlierScoresTool()`: keep null-check + SplitVectors; remove row-count/k pre-checks; return `new KnnOutlierScoresResult(SpaceOps.KnnOutlierScores(vectors, k, cancellationToken), KnnOutlierScoresDescription)`.
   - `CreateLeaveOneOutCentroidDistancesTool()`: keep null-check + SplitVectors; remove row-count pre-check; return `new LeaveOneOutCentroidDistancesResult(SpaceOps.LeaveOneOutCentroidDistances(vectors), LeaveOneOutCentroidDistancesDescription)`.

2. **Tests**
   - Update parity tests to assert JSON object with `scores`/`distances` array (values + order) and `semantics` containing "not a posterior" (and direction cue).
   - Update invalid-input tests: row-count and invalid-k now come from core; assert type + message contains "at least two rows"/"k must satisfy" (param name may be core's `vectors`/`k`). Keep null/dimensions/ragged assertions (wrapper-owned) unchanged.

3. **Sample (#1)**
   - In `--space-ops-tools` block, after nearest-reference invocation, invoke `spaceKnnOutlierScores` (using `referencesFlat`, `dimensions`, `k=1`) and `spaceLeaveOneOutCentroidDistances` (using `referencesFlat`, `dimensions`) and print results.

4. **Docs**
   - `docs/DECISION-MODELS.md`: update the outlier/centroid return-shape note to "result record with per-input-row scores/distances and semantics (not a posterior, squared Euclidean)".
   - `samples/NivaraVdm/README.md`: same.

## Verification

- `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release --no-restore`
- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release --no-restore`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- Docs gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual: `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash`

## Planned commits

1. `docs: plan SpaceOps MEAI tool follow-ups in TODO.md`
2. `Return structured results from SpaceOps outlier/centroid tools` (factory + tests + docs) — covers #2 and #3
3. `Invoke new SpaceOps tools in VDM sample smoke` — covers #1

(If review surfaces a gap, fix as an additional commit and re-run G2.)

## G2 checklist

- (a) Branch-as-a-whole: re-read follow-up intent vs diff; confirm minimal/sample-layer-only; confirm tests pin new shape + semantics + validation.
- (b) Against this plan: each item landed; verification run; blast radius matches reality; issue log accurate.
- Delete `docs/TODO.md` only after both reviews clear.

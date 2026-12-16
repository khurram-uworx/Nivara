# Plan: VDM ranking/batch decisions and outcome-logging propensities (#1893)

## Problem

Issue #1893 asks for a small, opt-in ranking/batch decision surface on the VDM
outcome path plus outcome-logging metadata for propensities, without adding an
off-policy estimator. `OutcomeStore` already ships epsilon-greedy action
metadata (`NearestOutcomeDecisionOptions.Epsilon`/`Random`, `Action`,
`ActionProbability`, `Exploratory`; #1896), but there is still no batch
decision API, no rank-over-candidates helper, no decision-log DTO, and no
documentation of the propensity/ranking semantics or the external-evaluation
boundary.

## Proposed changes

1. **Batch decisions** (`src/Nivara.Extensions/AI/OutcomeStore.cs`)
   - `DecideNearestOutcomeBatchAsync(IReadOnlyList<ReadOnlyMemory<float>> queryVectors, ...)`
   - `DecideNearestOutcomeBatchAsync(IReadOnlyList<string> stateTexts, ...)`
   - Shared options/goal/k/minSupport/decisionOptions; validates the list
     (1..128 states, mirroring reference VDM) and every item before executing;
     runs the existing single-decision path in a sequential in-memory loop and
     returns decisions in input order. The shared `Random` advances across
     items (deterministic with a seed and fixed input order).
   - Optional single-text overload taking `NearestOutcomeDecisionOptions`
     (k/minSupport/goal required, no defaults, to avoid overload ambiguity).
2. **Candidate rank helper** (`src/Nivara.Extensions/AI/VdmRanking.cs`)
   - `RankedCandidate(string CandidateId, double Score, double RankWeight)`
     and `CandidateRankingResult(IReadOnlyList<RankedCandidate> Candidates, string Semantics = ...)`.
   - `VdmRanking.RankCandidates(IReadOnlyList<string> candidateIds, ReadOnlySpan<double> scores)`.
   - 1..512 candidates (reference VDM cap), distinct non-empty IDs, matching
     non-negative finite scores. Ordering: `Score` descending, then
     `CandidateId` ordinal ascending. `Score` is the raw caller score;
     `RankWeight` is a convenience normalization (stable max-scaled sum,
     uniform when all scores are zero). Semantics documented explicitly:
     per-row scores are not a distribution over candidates, not a posterior,
     no mutual exclusivity; callers own option-set/scorer consistency and any
     `none`/abstention filtering. No `none` synthesis, no IPS/SNIPS/ESS.
3. **Outcome-logging DTO** (`src/Nivara.Extensions/AI/OutcomeRecord.cs`)
   - `OutcomeDecisionLog(string StateId, string Answer, string? Action,
     double? ActionProbability, bool Exploratory, string Goal,
     IReadOnlyDictionary<string, IReadOnlyList<string>> EvidenceIdsByOption)`
     with `FromDecision(string stateId, NearestOutcomeDecision decision)`.
   - Non-empty state id; copies decision metadata and per-option evidence IDs.
4. **Docs / sample**
   - `docs/DECISION-MODELS.md`: document epsilon-greedy metadata and propensity
     formula, batch order/RNG semantics, ranking caveats, decision log DTO, and
     the explicit external/offline evaluation boundary (no off-policy estimator).
   - `samples/NivaraVdm/README.md`: capability + limitation notes for the new
     surface and the external-evaluation boundary.
5. **Public API + tests**
   - Add new public symbols to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
   - Extend `tests/Nivara.Tests/Vdm/OutcomeStoreTests.cs` and add
     `tests/Nivara.Tests/Vdm/VdmRankingTests.cs` covering default unchanged,
     epsilon=0, explore/exploit propensities with a deterministic `Random`,
     greedy ties, unsupported/prior greedy, no-candidate case, invalid epsilon,
     batch ordering/settings/RNG/validation/caps, rank ordering/ordinal tie
     break/validation/weights/semantics, and log mapping.
   - Update `DocsCoveragePins` if the docs namespace test requires it.

## Grounding notes (G1)

- .NET APIs used are BCL primitives already used in this repo (`Random.NextDouble`/`Next`,
  `ReadOnlySpan<double>`, records). No new packages or experimental .NET types.
- Reference VDM semantics are taken from the issue body (captured reference
  behavior): epsilon-greedy propensity `eps/options + (1-eps)/greedyCount` when
  the sampled action is in the greedy set, else `eps/options`; rank ordering by
  descending per-row score with ordinal ID tie break; rank_weight uniform when
  all scores are zero; no off-policy estimator.
- No new decisions surfaced during grounding beyond the requested implementation.

## Blast radius

- `OutcomeStore` gets additive overloads only; existing single-vector/text
  behavior and `PickAction` semantics are unchanged. `VdmDecisionClient`
  untouched.
- New public API in `Nivara.Extensions` (`Nivara.AI`) captured in
  `PublicAPI.Unshipped.txt`; additive only against baseline 1.5.7.
- Docs edits may move `DocsCoveragePins.ExpectedDocumentReferenceCount` (or
  citation counts if symbol citations are added); run Docs tests and update the
  pin arithmetic with an explanatory comment.
- Tests affected: `tests/Nivara.Tests/Vdm/*` and `tests/Nivara.Tests/Docs/*`
  (after doc changes). No core `Nivara` project changes.

## Verification steps

1. `dotnet build Nivara.slnx -c Release` (or targeted Extensions + Tests build)
2. `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
3. `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
4. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
5. Review branch changes and revise `DocsCoveragePins` if required (#1893 instruction).
6. Push branch and open PR; test the branch/PR test plan; fix issues; update PR
   description and add concluding comment.

## Planned commits

1. `docs: plan VDM ranking/batch decisions in TODO.md`
2. `feat: add OutcomeStore batch nearest-outcome decisions (#1893)`
3. `feat: add deterministic VDM candidate ranking helper (#1893)`
4. `feat: add OutcomeDecisionLog for propensity logging (#1893)`
5. `test: pin VDM propensity, batch, rank and log behavior (#1893)`
6. `docs: document VDM propensity, ranking and logging boundaries (#1893)`
7. `chore: update public API declarations (#1893)`
8. `docs: remove TODO.md — plan executed`

(Additional fix commits may be added if reviews/tests surface issues.)

## GitHub issues log

- [ ] #1893 — the working issue (not created during this branch)

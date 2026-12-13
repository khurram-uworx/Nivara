# Plan: VdmDecisionClient nearest-outcome k/minSupport/goal options (#1831)

## Problem

Issue #1831 (follow-up to merged PR #1829): `VdmDecisionClient` nearest-outcome
decisions use per-client init defaults (`NearestK=5`, `MinSupport=1`,
`Goal="maximize"`) with no per-call override surface. Callers need to configure
evidence depth/support threshold and optimization goal per request (MEAI
`DecisionOptions` call path).

Scope clarification (grounded in current code): per-client knobs already exist as
init properties on `VdmDecisionClient` (`src/Nivara.Extensions/AI/VdmDecisionClient.cs`)
and are used by `samples/NivaraVdm/Program.cs` and tests. The real gap is
**per-call** configuration aligned with MEAI `DecisionOptions`.

## Proposed changes

1. **Add `VdmDecisionOptions : DecisionOptions`** (public sealed class, `Nivara.AI`,
   new file `src/Nivara.Extensions/AI/VdmDecisionOptions.cs`).
   - Nullable overrides: `int? NearestK { get; set; }`, `int? MinSupport { get; set; }`,
     `string? Goal { get; set; }` (`null` = use client default).
   - Public const AdditionalProperties keys for plain-`DecisionOptions` callers
     (namespaced, consistent with `VdmDecisionMetadata.AdditionalPropertiesKey = "nivara.vdm"`):
     `NearestKKey = "nivara.vdm.nearestK"`, `MinSupportKey = "nivara.vdm.minSupport"`,
     `GoalKey = "nivara.vdm.goal"`.
   - Rationale: satisfies both issue suggestions (dedicated options type + MEAI
     `AdditionalProperties` alignment). Typed `VdmDecisionOptions` is discoverable;
     keys allow plain `DecisionOptions` usage.

2. **Resolve effective nearest-outcome options per call** in
   `VdmDecisionClient.GetDecisionAsync` / `DecideDistributionAsync`.
   - Resolution priority per field: typed `VdmDecisionOptions` property (when
     options is `VdmDecisionOptions`) > `options.AdditionalProperties` key
     (`TryGetValue<T>`) > client init property (`NearestK`/`MinSupport`/`Goal`).
   - Pass resolved `(k, minSupport, goal)` to `OutcomeStore.DecideNearestOutcomeAsync`.
   - Head path remains unchanged (head does not use k/minSupport/goal); only the
     nearest-outcome fallback consumes them. No new validation beyond `OutcomeStore`
     (keeps semantics/behavior compatible; invalid values surface as store does).

3. **Tests** (`tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs`).
   - Per-call `VdmDecisionOptions` override: `Goal="minimize"` flips selection vs
     maximize (seed outcomes so maximize/minimize diverge).
   - Per-call `MinSupport`/`NearestK` override via `VdmDecisionOptions` changes
     outcome vs client default (e.g. client default MinSupport=2 refuses, per-call
     MinSupport=1 answers / or equivalent).
   - Per-call override via plain `DecisionOptions.AdditionalProperties` keys works.
   - Defaults remain behavior-compatible (no options => same as before).

4. **Docs / sample touch-up**.
   - Extend `GETTING-STARTED.md` VDM section with a small per-call options example
     (typed `VdmDecisionOptions`) and clarify per-client defaults vs per-call override.
   - Update `docs/DECISION-MODELS.md` to mention nearest-outcome knobs are configurable
     per client and per call (VdmDecisionOptions / AdditionalProperties keys).
   - Update `docs/research/MEAI-DECISION.md` "What's next" to mark the knob follow-up
     as addressed by #1831 (small factual note).

5. **Public API tracking**.
   - Add new public API entries to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`
     for `VdmDecisionOptions` and its members/constants (additions, no breaks).

## Blast radius

- Code: `src/Nivara.Extensions/AI/VdmDecisionClient.cs` (resolve + pass options),
  new `src/Nivara.Extensions/AI/VdmDecisionOptions.cs`.
- Public API (additive): new `VdmDecisionOptions` type; `PublicAPI.Unshipped.txt`
  updated. No existing signature/behavior break; `VdmDecisionClient` init props and
  defaults unchanged.
- Tests: `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs` (add cases).
- Docs: `GETTING-STARTED.md`, `docs/DECISION-MODELS.md`,
  `docs/research/MEAI-DECISION.md` (small). Docs gates: DocsCoveragePins may need no
  change (no new doc file, no new citation count expected) but must be reviewed.
- Sample: `samples/NivaraVdm/Program.cs` already shows per-client knobs; may add a
  brief comment/example only if it clarifies (optional, keep minimal).
- Downstream: only nearest-outcome fallback path in VdmDecisionClient; head path and
  OutcomeStore API unchanged.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- (ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~VdmDecisionClientTests"`
- (ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs touched)
- Review DocsCoveragePins / docs gates; revise if required.

## Planned commits

1. `docs: plan VDM nearest-outcome options in TODO.md` (this file)
2. `feat: expose VdmDecisionClient nearest-outcome per-call options`
3. `docs: document VDM decision options and update getting started` (if separate; else fold into feat if small)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1831 — VdmDecisionClient: expose nearest-outcome k/minSupport/goal options (this plan)

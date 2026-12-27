# Expose VDM batch, epsilon, and outcome logs through VdmDecisionClient (#1917)

PR #1916 added batch nearest-outcome decisions, epsilon-greedy action/propensity metadata, `VdmRanking.RankCandidates`, and `OutcomeDecisionLog` to `Nivara.AI`. It left `VdmDecisionClient` untouched. MEAI callers still cannot set epsilon, filters, or a deterministic random source, cannot read the sampled action without aliasing it to the MEAI answer, and cannot log or batch through the client.

Default/no-epsilon `GetDecisionAsync` must stay on the store overload that takes no `NearestOutcomeDecisionOptions`. That is what leaves `Action` null. `PickAction` uses `Random.Shared` whenever `Epsilon` is non-null, including `0`, so the client must not pass a bare epsilon through.

## GitHub issues log

- [ ] (none yet) — create an issue at discovery time with `gh issue create --repo khurram-uworx/Nivara` and record the number here. Do not hold follow-ups in memory until the plan ends.

As each task executes, if deferred work or a concern appears (known limitations, follow-ups, refactors) that is outside this plan, create a tracked issue immediately and record it here.

## Problem

- `VdmDecisionClient.GetDecisionAsync` resolves only `NearestK`, `MinSupport`, and `Goal`. It calls `OutcomeStore.DecideNearestOutcomeAsync` without `NearestOutcomeDecisionOptions`, so `Action`, `ActionProbability`, `Exploratory`, filters, and exact-match never reach the MEAI answer.
- `VdmNearestOutcomeChoiceHead` has the same hole. It is the documented "evidence before a semantic head" step. If policy stops at the client fallback, that composition silently drops epsilon, and a reused refusal was computed without the policy.
- `IDecisionClient` is one `DecisionRequest` (one state, many questions). Store batch is many states, one option list, one shared `Random`, 1 to 128, sequential. Stuffing batch into `DecisionRequest` / `DecisionResponse` would distort the MEAI contract.
- `VdmDecisionMetadata` already has three compatibility constructors. Adding action fields there would change equality for every existing answer. Action metadata needs its own additional-properties entry.
- `Answer` (best supported option, or `none`) and sampled `Action` must not alias. The MEAI selected value stays the evidence distribution from `VdmDecisionMapping.MapNearestDistribution`. A nearest `Answer` of `none` stays `UnansweredDecisionAnswer` with `Reason=Refusal` even if epsilon sampled an action.
- No IPS/SNIPS/ESS. No `Random` in MEAI `AdditionalProperties`. Ranking stays `VdmRanking.RankCandidates`; callers own abstention filtering.

## Proposed changes

### 1. Policy fields on `VdmDecisionOptions`

File: `src/Nivara.Extensions/AI/VdmDecisionOptions.cs`

Add typed, nullable, per-call members. No client-level `Epsilon` or `Random` (a client `Random` would be shared mutable state across concurrent calls).

- `Epsilon` (`double?`). Null means do not sample.
- `RandomSeed` (`int?`). Builds `new Random(seed)` for this call.
- `Random` (`Random?`). In-process source. Not serializable.
- `UnsupportedValue` (`double?`).
- `Filters` (`IReadOnlyDictionary<string, object?>?`). Typed only.
- `ExactMatch` (`bool?`). Null means the store default.
- `IncludeDecisionTrace` (`bool`, default false). Attaches action metadata even when no policy field is set.

Additional-properties keys, lowest per-call precedence, same pattern as `GoalKey`:

- `nivara.vdm.epsilon` (`double`)
- `nivara.vdm.unsupportedValue` (`double`)
- `nivara.vdm.randomSeed` (`int`)

No filters key. No random key. A `Random` instance in `AdditionalProperties` is ignored and does not satisfy the seed requirement. Typed properties win when set.

Validation before the store call, parameter name `options`, key phrases in the message (tests assert phrases, not full strings):

- `Epsilon` finite and in `[0, 1]`, or null.
- Any non-null `Epsilon` requires `Random` or `RandomSeed`. Do not use `Random.Shared`.
- `Random` or `RandomSeed` without `Epsilon` throws.
- Both `Random` and `RandomSeed` set throws. Do not pick a silent winner.
- `UnsupportedValue` finite or null.
- Filters: at most 32, non-empty keys, finite `float`/`double` values. Same rules as `OutcomeStore.ValidateFilters`.

Allocate `NearestOutcomeDecisionOptions` only when a policy field is actually set (`Epsilon`, `UnsupportedValue`, a non-empty `Filters` dictionary, or `ExactMatch` has a value). An empty filter dictionary is unset. `IncludeDecisionTrace` alone does not allocate options (`Action` stays null; evidence ids still come back on the decision). One options instance per `GetDecisionAsync`, shared across questions so one `Random` advances in question order. A semantic head success does not consume it.

Attach `VdmActionMetadata` when the caller opted in (`IncludeDecisionTrace` or any applied policy field) and that question actually ran nearest-outcome, including a refusal. Default answers keep a single `nivara.vdm` entry.

### 2. `VdmActionMetadata`

New file: `src/Nivara.Extensions/AI/VdmActionMetadata.cs`

```csharp
public sealed record VdmActionMetadata(
    string Answer,
    string? Action,
    double? ActionProbability,
    bool Exploratory,
    double? UnsupportedValue,
    string Goal,
    IReadOnlyDictionary<string, IReadOnlyList<string>> EvidenceIdsByOption)
{
    public const string AdditionalPropertiesKey = "nivara.vdm.action";
    public static bool TryGet(DecisionAnswer answer, out VdmActionMetadata? metadata);
    public OutcomeDecisionLog ToLog(string stateId);
    internal static VdmActionMetadata FromDecision(NearestOutcomeDecision decision);
    internal void AttachTo(DecisionAnswer answer);
}
```

`Answer` is `NearestOutcomeDecision.Answer`, not `ChoiceDecisionAnswer.SelectedCandidateId`. `ToLog` does not invent a state id. Evidence ids are a snapshot, copied the same way as `OutcomeDecisionLog.FromDecision`. Do not add fields to `VdmDecisionMetadata`.

### 3. Thread policy through the head seam

`VdmChoiceContext` constructor is internal. Add an optional trailing `NearestOutcomeDecisionOptions? nearestDecisionOptions = null` so the five existing `new VdmChoiceContext(...)` call sites keep compiling.

- Public getter `NearestDecisionOptions`. Semantic heads ignore it. Nearest-outcome heads pass it to the store.
- Internal `ProducedNearestDecision` and `ProducedNearestSearch` / `ProducedWithOptions`. The built-in nearest head sets them on both success and refusal.

`VdmNearestOutcomeChoiceHead.DecideAsync` passes `context.NearestDecisionOptions` into `DecideNearestOutcomeAsync` and stashes the decision. Refusal still sets `ReusableNearestRefusal` and returns null.

`TryReuseNearestRefusal` reuses only when that search used the same options instance (`ReferenceEquals`). A null-options cached refusal is not reused once policy is set, so the client searches again with the policy instead of returning an unsampled refusal. A matching reuse does not search again and does not sample twice.

On a head success, attach action metadata only from `ProducedNearestDecision`. A semantic head success has no produced decision, gets no action metadata, and does not sample.

MEAI selected id / binary probability / score stay on the existing distribution path. Never replace them with `Action`.

### 4. Batch helper, not an `IDecisionClient` method

```csharp
public sealed record VdmBatchedNearestOutcome(DecisionAnswer Answer, NearestOutcomeDecision Decision);

public Task<IReadOnlyList<VdmBatchedNearestOutcome>> DecideNearestOutcomeBatchAsync(
    IReadOnlyList<string> stateTexts,
    DecisionQuestion question,
    VdmDecisionOptions? options = null,
    CancellationToken cancellationToken = default);
```

One question shape applied to every state text. Uses the client's resolved `NearestK` / `MinSupport` / `Goal` and the same policy resolver. Calls `OutcomeStore.DecideNearestOutcomeBatchAsync` (1 to 128, sequential, shared `Random`). Maps each decision through the same answer builder as `GetDecisionAsync`. Does not run heads. Callers log with the existing `OutcomeDecisionLog.FromDecision(stateId, result.Decision)`. Action metadata is attached on the answer only when the caller opted in, matching `GetDecisionAsync`.

No new ranking type. Docs tell callers to filter refusals themselves and call `VdmRanking.RankCandidates`.

### 5. Docs, changelog, public API

- Prose only in `docs/DECISION-MODELS.md`, under the existing ranking/epsilon section. No new fenced `csharp` block (that file is ungated, but a new fence still moves `DocumentationSnippetInventoryTests`). No new `File.cs::` citations, so citation pins should not move.
- Do not change `samples/NivaraVdm`. The SystemOne wire must not gain an action field.
- One Unreleased Added bullet in `CHANGELOG.md`.
- New public symbols in `src/Nivara.Extensions/PublicAPI.Unshipped.txt` only. No shipped signature changes, no compatibility suppressions.

### 6. Tests

New fixture `tests/Nivara.Tests/Vdm/VdmDecisionPolicyTests.cs` (the existing client fixture is already ~1,300 lines). Reuse the store-test idea of a scripted `Random` locally; do not widen `OutcomeStoreTests.ScriptedRandom`.

- Default call: same selected id as today, `AdditionalProperties` has `nivara.vdm` and not `nivara.vdm.action`.
- Epsilon plus scripted explore: selected id matches the no-epsilon call while `Action` differs; propensity and `Exploratory` match the store.
- Insufficient evidence / unsupported prior: still `UnansweredDecisionAnswer` with `Reason=Refusal`; action metadata carries the sampled action and does not become a choice answer.
- Invalid epsilon, non-finite unsupported value, epsilon without a seed, both `Random` and `RandomSeed`, empty filter key.
- Additional-properties epsilon + seed works; a typed property overrides the key; a `Random` object in additional properties does not count as a seed.
- Semantic head success with epsilon set: no action metadata, scripted random is not consumed.
- `VdmNearestOutcomeChoiceHead` with epsilon: one sample, metadata present. Refusal reuse does not sample twice (scripted random throws if `NextDouble` is called again).
- Batch: two states, shared scripted random, action order matches the script. Heads are not consulted.
- `ToLog` copies evidence ids and keeps `Answer` distinct from the MEAI selected id.
- One filter case: a metadata filter changes which evidence supports the MEAI answer.

Assert message phrases, not exact exception strings.

## Blast radius

- `VdmDecisionClient.GetDecisionAsync` and the private answer/distribution path. Downstream: every MEAI caller, `samples/NivaraVdm` (unchanged wire), `VdmDecisionClientTests`, `SpaceOpsDecisionClientTests.SpaceOpsChoiceHead_ComposesWithVdmDecisionClient`.
- `VdmChoiceContext`: internal constructor plus one public getter. Call sites: `VdmDecisionClient`, and tests in `VdmLinearChoiceHeadTests`, `VdmDecisionClientTests`, `SilkVdmLinearChoiceHeadTests`, `SilkVdmCosineAbstentionChoiceHeadTests`, `CosineAbstentionChoiceHeadTests`. Optional parameter keeps them compiling. Public surface grows by `NearestDecisionOptions`.
- `VdmNearestOutcomeChoiceHead.DecideAsync`: now forwards policy. Tests that construct it without policy must stay on the null-options store overload.
- `VdmDecisionOptions`: additive properties and three consts. Existing `NearestK` / `MinSupport` / `Goal` resolution unchanged.
- `OutcomeStore` public signatures unchanged. Client calls the existing decision-options overloads.
- New public types: `VdmActionMetadata`, `VdmBatchedNearestOutcome`, `DecideNearestOutcomeBatchAsync`.
- Docs: `docs/DECISION-MODELS.md` prose, `CHANGELOG.md`. No sample README change. Citation and snippet pins should not move; confirm at G2 and revise `DocsCoveragePins` only if a pin actually shifts.
- Tests covering the touched surface: `VdmDecisionClientTests`, `OutcomeStoreTests` (must stay green; we do not change store behavior), new `VdmDecisionPolicyTests`.

## Verification

Targeted only. Do not start the full suite.

- `dotnet build Nivara.slnx -c Release` after the API/client commits. Public API analyzer failures are fixed in the same commit as the new symbols.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the last code commit, and again before G2 deletion if formatting drifted.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"` after tests land. The user authorized branch/PR test-plan runs; this filter is the changed area, not the full suite.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` after the docs commit. Re-measure the count; do not bump pins unless the arithmetic changes.

## Planned commits

1. `docs: plan VDM MEAI policy exposure in TODO.md` — this file.
2. `Add VDM action metadata and per-call decision policy options` — `VdmActionMetadata`, `VdmDecisionOptions` fields/keys, `PublicAPI.Unshipped.txt`. No client behavior change yet.
3. `Thread nearest-outcome policy through VdmDecisionClient` — resolver, answer/action split, head seam, refusal reuse by options identity.
4. `Add VdmDecisionClient nearest-outcome batch helper` — `VdmBatchedNearestOutcome` and `DecideNearestOutcomeBatchAsync`.
5. `Test VDM decision policy, refusal, and batch metadata` — `VdmDecisionPolicyTests`.
6. `Document MEAI epsilon, action metadata, and batch nearest-outcome` — `docs/DECISION-MODELS.md` and `CHANGELOG.md`.

Grounding (G1) runs after commit 1 and before commit 2. Implementation starts only if grounding raises no new decision or red flag. The human already asked to implement this plan on `khurram/1917`.

## Out of scope

- IPS/SNIPS/ESS or any off-policy estimator.
- A ranking wrapper that drops refusals or treats them as zero.
- Sample wire changes in `samples/NivaraVdm`.
- Client-level mutable `Random` or `Epsilon`.
- Changing `OutcomeStore` validation messages or public signatures.
- Making custom heads outside this assembly set `ReusableNearestRefusal` (the setter stays internal). A custom head that searches without reading `NearestDecisionOptions` can still ignore policy; that is documented, not papered over.

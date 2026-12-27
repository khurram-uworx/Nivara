# Issue #1922 — heterogeneous nearest-outcome batches

Per-item policy and named questions for `DecideNearestOutcomeBatchAsync`, plus an explicit empty-batch and uncapped-size contract.

## GitHub issues log

- No follow-ups yet. Create an issue at discovery time and record it here. Do not hold deferred work in memory.

## Decisions already made

The human settled these before this plan was written. Do not reopen them unless grounding finds a contradiction.

- Empty input returns an empty list. `null` still throws `ArgumentNullException`.
- The private 128 cap is removed. Any positive count is accepted. Do not replace it with a higher cap and do not chunk at 128.
- Scope is per-item policy and per-item option sets on `OutcomeStore`, plus a multi-question `VdmDecisionClient` batch. The reference 1..32 question cap is not adopted.
- `VdmRanking.MaxCandidates` stays 512. Ranking does not gain a streaming path.
- No new MEVD connector. Neither batch path runs a configured head.
- Branch: `khurram/1922`.

## Problem

`OutcomeStore.DecideNearestOutcomeBatchAsync` (query vectors and state texts) and `VdmDecisionClient.DecideNearestOutcomeBatchAsync` share one option list, one `k` / `minSupport` / `goal`, and one policy. Callers cannot express a different epsilon, filter set, or question per item.

The size contract is also implicit. `ValidateBatchSize` rejects `count < 1` with `ArgumentException` and `count > 128` with `ArgumentOutOfRangeException`. The 128 figure is a private API bound from `d3498b39`, not a kernel or connector width. The method is already a sequential loop over the single-item path, and that single-item path is uncapped.

`PickAction` does not consume `Random` when `Epsilon` is null, or when epsilon is set but there are no candidates. A null `Random` on the store path uses `Random.Shared`. The client rejects epsilon unless `Random` or `RandomSeed` is set and never uses `Random.Shared`.

## Proposed changes

### 1. Existing size contract

Remove `MaxBatchStates` and `ValidateBatchSize`. Keep every other check, and run those checks before the loop, including when the list is empty.

- `null` list: `ArgumentNullException`, even if the token is already canceled.
- Count 0: return `[]` after the other argument checks. Do not embed, search, or consume a `Random`. Do not observe cancellation.
- Count greater than 0: accept it, including 129 and above.
- Bad goal, bad `k` / `minSupport`, a null or duplicate option, an invalid epsilon, a bad vector, or a blank state text still throws before any decision. That throw still wins over a canceled token.
- The result remains one fully materialized list in input order. This is not a streaming API.

The existing client overload still requires a non-null question. `OptionIds` and policy resolution run before the empty return, so an unsupported question type still throws on an empty state list.

### 2. Store heterogeneous batch

New file `src/Nivara.Extensions/AI/NearestOutcomeBatchItem.cs`:

```csharp
public sealed record NearestOutcomeVectorBatchItem(
    ReadOnlyMemory<float> QueryVector,
    IReadOnlyList<string> Options,
    int K = 5,
    int MinSupport = 1,
    string Goal = "maximize",
    NearestOutcomeDecisionOptions? DecisionOptions = null);

public sealed record NearestOutcomeTextBatchItem(
    string StateText,
    IReadOnlyList<string> Options,
    int K = 5,
    int MinSupport = 1,
    string Goal = "maximize",
    NearestOutcomeDecisionOptions? DecisionOptions = null);
```

New `OutcomeStore` overloads take `IReadOnlyList<NearestOutcomeVectorBatchItem>` and `IReadOnlyList<NearestOutcomeTextBatchItem>`. Each item carries its own option list, bounds, goal, and policy. There is no shared-options parameter. Repeating the same list or the same `NearestOutcomeDecisionOptions` instance is how a caller shares them. Do not clone `Random` or the options object.

Validate every item before any embed or search: null item, non-whitespace text, finite profile-sized vector, `ValidateOptions`, `ValidateDecisionBounds`, `ValidateGoal`, `ValidateDecisionOptions`. Then the existing per-item loop: cancellation check, embed for the text overload, single-decision path. The same state text twice embeds twice.

RNG, in input order, same instance identity:

- `Epsilon == null`: that item does not consume any `Random`.
- Epsilon set and no candidates: no consumption.
- Otherwise one `NextDouble` and one `Next` on that item's `Random`, or on `Random.Shared` if `Random` is null.
- One shared `Random` instance continues. Two `new Random(seed)` instances each restart.

### 3. Client multi-question batch

New file `src/Nivara.Extensions/AI/VdmNearestOutcomeBatchItem.cs`:

```csharp
public sealed record VdmNearestOutcomeBatchItem(
    string StateText,
    DecisionQuestion Question,
    VdmDecisionOptions? Options = null);
```

New `VdmDecisionClient.DecideNearestOutcomeBatchAsync(IReadOnlyList<VdmNearestOutcomeBatchItem>, CancellationToken)` returns `IReadOnlyList<VdmBatchedNearestOutcome>` in input order. It is not an `IDecisionClient` method. It does not run a configured head and does not accept a `DecisionRequest`. `GetDecisionAsync` stays the one-state, head-aware path. `VdmBatchedNearestOutcome` is not extended. `Answer.QuestionId` is the name. Duplicate question ids are allowed.

Before any embed or search, resolve every item with the existing `OptionIds`, `ResolveNearestOutcomeOptions`, and `ResolveNearestPolicy`. Null `Options` uses the client `NearestK` / `MinSupport` / `Goal` and no epsilon policy. Client rules stay: epsilon requires `Random` or `RandomSeed`; do not set both; a seed or `Random` without epsilon throws; the client never uses `Random.Shared`. Resolve seeds to `Random` instances in that pass, then call the text-item store overload. Map each decision with the existing `MapNearestResult` / `Materialize`.

A shared `Random` advances in item order, with the store skip rules. The same `RandomSeed` on two separate `VdmDecisionOptions` objects builds two generators and does not continue one sequence.

### 4. Docs and public API

Prose only. No new fenced `csharp` block and no new `File.cs` citation, so the snippet gate and citation pins should not move. `docs/TODO.md` is excluded from the doc scan.

- XML docs on the existing store and client overloads, and on the new members.
- `docs/DECISION-MODELS.md`: empty returns empty, no item cap, per-item policy, multi-question client, no head, no 32-question cap. Ranking stays 512 and does not stream. Drop the sentence that uses the 128 batch cap as the reason.
- `samples/NivaraVdm/README.md`: replace "1–128" / "capped at 128" with the new contract. The sample program stays on the shared overload.
- `CHANGELOG.md`: one Changed bullet for empty-returns-empty and the removed cap. One Added bullet for the new overloads. Amend the unreleased sentence that still says the client maps 1 to 128, so Unreleased does not contradict itself.
- `PublicAPI.Unshipped.txt`: full record surface plus the three new methods. Shipped signatures do not change. No compatibility suppression.

## Blast radius

- `OutcomeStore.DecideNearestOutcomeBatchAsync` (both existing overloads) — behavior change for empty and for count greater than 128. Callers: `VdmDecisionClient.DecideNearestOutcomeBatchAsync`, `samples/NivaraVdm/Program.cs` (`--decision-log`, three states, unaffected), tests in `OutcomeStoreTests`.
- `ValidateBatchSize` / `MaxBatchStates` — private. Removing them has no other callers. Confirmed by code-memory: the only indexed caller of the store batch methods is the client overload.
- `VdmDecisionClient.DecideNearestOutcomeBatchAsync` — empty state list will return empty after question and policy validation, because it delegates to the store. More than 128 states will succeed. Head behavior of this overload is unchanged (it already skips the head).
- `GetDecisionAsync`, `VdmRanking`, single-item `DecideNearestOutcomeAsync` — not changed.
- Tests that pin the old contract: `OutcomeStoreTests.DecideNearestOutcomeBatchAsync_RejectsInvalidInputs` (empty and 129) and `DecideNearestOutcomeBatchAsync_CanceledToken_InvalidInputsStillFailValidation` (empty). No other test asserts the 128 cap. `VdmDecisionPolicyTests.DecideNearestOutcomeBatchAsync_SharedRandom_DoesNotConsultHead` uses two states and stays valid.
- Docs that state "1 to 128" or "capped at 128": `docs/DECISION-MODELS.md`, `samples/NivaraVdm/README.md`, `VdmDecisionClient` XML docs, the Unreleased changelog bullet. `VdmRanking` XML remarks say the batch producer is capped below `MaxCandidates`. That remark must be updated in the same change so it does not keep a false claim.

## Verification

Ask before `dotnet test`. Planned targeted run, Release:

`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~OutcomeStoreTests|FullyQualifiedName~VdmDecisionPolicyTests"`

Then `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.

Docs prose does not add a citation or a fence. If a citation is added by mistake, update `DocsCoveragePins` in the same commit and extend the pin arithmetic. Do not bump a pin without that arithmetic.

Build the Extensions project before committing code, so missing `PublicAPI.Unshipped.txt` entries fail locally.

## Planned commits

1. `docs: plan #1922 heterogeneous nearest-outcome batches in TODO.md`
2. Contract: empty returns empty, remove the 128 cap, update the tests and docs that state the old contract.
3. Store: per-item batch records and overloads, tests, `PublicAPI.Unshipped.txt`.
4. Client: multi-question batch item and overload, tests, docs, changelog, `PublicAPI.Unshipped.txt`.

## Grounding note

G1 runs after commit 1 and before commit 2. Tensor APIs are not on this path. Ground `ArgumentNullException`, cancellation-before-work, and record-shaped public API in Microsoft Learn, and re-check callers with code-memory. Stop if that pass surfaces a decision that is not already listed above.

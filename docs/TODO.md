# Harden VDM boundary tests for batch, ranking, and outcome logs (#1918)

Issue #1918 (code-quality, milestone 1.5.10) asks for the boundary cases left open by PR #1916. The contracts already exist in `OutcomeStore`, `VdmRanking`, and `OutcomeDecisionLog`. This work pins them. The only production edit is the state-text decide overload that embeds before it validates; the human chose "fix, then pin" so it matches the other decide and batch overloads.

## GitHub issues log

- [ ] (none yet) — create an issue at discovery time with `gh issue create --repo khurram-uworx/Nivara` and record the number here. Do not hold follow-ups in memory until the plan ends.

As each task executes, if deferred work or a concern appears (known limitations, follow-ups, refactors) that is outside this plan, create a tracked issue immediately and record it here.

## Problem

- Seeded `System.Random` repeatability across two separate batch calls is not pinned. Today's batch RNG test uses `ScriptedRandom` only.
- Batch cancellation is not pinned: pre-canceled token, cancellation between items, and cancellation forwarded into text embedding. Both the query-vector and state-text overloads.
- `VdmRanking.RankCandidates` rejects 513 candidates. The exact 512 acceptance boundary, with full expected order, is not pinned.
- `OutcomeDecisionLog.FromDecision` rejects blank state ids. Null `decision`, source-isolation of evidence-id lists and the options dictionary, and empty evidence for unsupported options are not pinned.
- Batch and single-text validation still has holes: null option entries, invalid goal / `k` / `minSupport` on the batch overloads, null text items.
- `DecideNearestOutcomeAsync(string stateText, ...)` without decision options calls `EmbedAsync` before `ValidateOptions` / `ValidateGoal` / `ValidateDecisionBounds`. Every other decide and batch overload validates first. A pre-canceled token on that overload fails in the embedder even when the arguments are invalid. Human decision: validate first, then pin that invalid args do not embed.

## Proposed changes

### 1. Validate the simple state-text overload before embedding

File: `src/Nivara.Extensions/AI/OutcomeStore.cs`

`DecideNearestOutcomeAsync(string, IReadOnlyList<string>, int, int, string, CancellationToken)` currently embeds, then delegates to the vector overload, which is where validation lives. Move the same three checks the decision-options overload already runs to before `EmbedAsync`:

```csharp
ArgumentException.ThrowIfNullOrWhiteSpace(stateText);
ValidateOptions(options);
ValidateGoal(goal);
ValidateDecisionBounds(k, minSupport);
var embedding = await EmbedAsync(stateText, ct);
return await DecideNearestOutcomeAsync(embedding, options, k, minSupport, goal, ct);
```

No signature change. No `PublicAPI.*.txt` edit. Do not reorder the batch overloads; they already validate before the loop, so a pre-canceled token with invalid args still throws the argument exception, not `OperationCanceledException`.

### 2. Boundary tests in the existing fixtures

NUnit 4: `[Test]`, `Assert.That`, `Method_Scenario_ExpectedBehavior`. No `[TestCase]` with null arrays. Extend `tests/Nivara.Tests/Vdm/OutcomeStoreTests.cs` and `tests/Nivara.Tests/Vdm/VdmRankingTests.cs`. Do not add a new test file.

`OutcomeStoreTests`:

- `DecideNearestOutcomeBatchAsync_SeededRandom_RepeatsAndAdvancesAcrossItems`. Two separate batch calls, each with its own `new Random(seed)` and identical vectors, options, and order, return the same actions and propensities. That batch matches sequential single decisions that share one `new Random(seed)`. Item 0 matches a fresh `new Random(seed)` single call; a later item does not, which shows the stream advanced. Epsilon is `1` so every item's action is the explored index from `Next(optionCount)`; a unique greedy option plus epsilon in `(0, 1)` can exploit every draw and record the same action even while the stream advances. Do not hard-code BCL draw values. Seed `17` (probed: later `Next(3)` differs from a restarted seed).
- `DecideNearestOutcomeBatchAsync_PreCanceledToken_ThrowsBeforeWork` for both overloads. Valid inputs, `CancellationTokenSource` already canceled, `Throws.InstanceOf<OperationCanceledException>()`. Text overload: a counting embedder is not called.
- `DecideNearestOutcomeBatchAsync_CancellationBetweenItems_StopsBeforeNextItem` for both overloads. A `Random` subclass cancels the token on the first item's `Next` (end of `PickAction`, which does not check the token). Item 0 finishes its RNG draws; the loop's `ThrowIfCancellationRequested` fails item 1. Text overload: embedder called once.
- `DecideNearestOutcomeBatchAsync_CanceledToken_InvalidInputsStillFailValidation`. Null option, bad goal, or empty batch with a pre-canceled token still throws `ArgumentException` / `ArgumentOutOfRangeException`, not `OperationCanceledException`.
- Extend `DecideNearestOutcomeBatchAsync_RejectsInvalidInputs` (or a sibling test, not `[TestCase]`) for a null option entry, a null state-text entry, bad goal, `k < 0`, `minSupport < 1`, and `minSupport > k`. Do not repeat empty batch, 129-item batch, or whitespace text; those are already asserted.
- `DecideNearestOutcomeAsync_StateText_InvalidInputs_DoesNotEmbed`. Counting embedder. Null option, bad goal, `k < 0`, `minSupport > k` throw and `GenerateAsync` is not called. Pre-canceled token plus a bad goal throws the argument exception, not `OperationCanceledException`.
- `OutcomeDecisionLog_FromDecision_RejectsNullDecisionAndIsolatesEvidence`. Null `decision` and null `stateId` throw. A mutable `List<string>` evidence-id list and a mutable options dictionary, mutated after `FromDecision`, do not change the log. An unsupported option with an empty evidence list, and one forced `null!` evidence-id list, both map to an empty list. One live store decision where one option has no records maps that option to an empty list.

`VdmRankingTests`:

- `RankCandidates_AcceptsExactly512CandidatesInScoreOrder`. 512 distinct ids, strictly descending scores. Full id order, raw scores preserved, weights sum to 1, semantics equal `VdmRanking.DefaultSemantics`. 513 stays in the existing reject test.
- Add `double.NegativeInfinity` to `RankCandidates_RejectsInvalidInputs` (`ArgumentOutOfRangeException`). `NaN` and `+Inf` are already there.
- `RankCandidates_OrdinalCaseDifferences_AreDistinctAndTieBreakByOrdinal`. `"A"` and `"a"` are accepted. Equal scores order `"A"` then `"a"`.
- Add a longer-than-ids score span to the reject test (`ArgumentException`). The shorter span is already there.

If a new assertion exposes a real bug, fix the implementation minimally. Do not weaken the test.

### 3. One sentence in the reader doc

File: `docs/DECISION-MODELS.md`, the batch bullet under "Ranking, epsilon-greedy propensities, and outcome logging".

State that the state-text decide overload validates options, goal, and bounds before embedding, same as the batch overloads. No new `File.cs` citation, so `DocsCoveragePins` citation counts do not move. `docs/TODO.md` is excluded from the document scan. Re-check the pins at G2 anyway; revise only if a citation or document count actually changed, and extend the arithmetic comment rather than bumping the number.

## Blast radius

- `OutcomeStore.DecideNearestOutcomeAsync(string, ...)` without decision options. Callers: samples and tests that pass valid args are unchanged. Invalid args now throw before the embedder runs. Downstream of that method is the vector overload, which still validates again. `find_related_code` on the batch overloads shows they call `ValidateOptions`, `ValidateGoal`, `ValidateDecisionBounds`, `ValidateDecisionOptions`, and `ValidateBatchSize` before the per-item loop; those paths are not edited.
- `VdmRanking.RankCandidates` and `OutcomeDecisionLog.FromDecision` are not edited unless a new test fails. Callers today are the two test fixtures (`sql_query` on `RelationshipRecord` joined to those symbols). `docs/DECISION-MODELS.md` describes both and is the only doc touch.
- No public signature change. No `PublicAPI.Unshipped.txt`. No Silk, AutoDiff, or query-engine files.

## Verification

Ask before any `dotnet test` during execution. Planned commands, Release, targeted:

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- If `docs/DECISION-MODELS.md` changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

Do not run the full suite unprompted.

## Planned commits

1. `docs: plan VDM boundary tests for #1918 in TODO.md` — this file.
2. `Validate state-text nearest-outcome args before embedding` — the `OutcomeStore` overload only.
3. `Pin seeded Random, cancellation, and batch validation boundaries` — `OutcomeStoreTests`.
4. `Pin ranking 512 acceptance and score edge cases` — `VdmRankingTests`.
5. `Document state-text validation before embedding` — the one sentence in `DECISION-MODELS.md`.
6. After G2 clears: `docs: remove TODO.md — plan executed`.

## Out of scope

- Exposing batch or ranking through `VdmDecisionClient` (that was #1917).
- A 128-item batch acceptance test. The reject-at-129 case is already pinned; 128 searches would not add a contract the issue asked for.
- Freezing the log dictionary against a cast-and-mutate of the log itself. The issue asks that mutating the source decision does not change the log.
- Hard-coding `System.Random` draw values. Repeatability is structural (two seeds match; shared stream matches sequential singles; a later item differs from a restarted seed).

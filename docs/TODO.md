# Plan: VdmRanking input ergonomics (#1921)

Branch: `khurram/1921`. Issue: https://github.com/khurram-uworx/Nivara/issues/1921 (milestone 1.5.10).

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory until the end of the plan.

## GitHub issues log

- No deferred issues yet.

## Problem

`VdmRanking.RankCandidates` accepts only `IReadOnlyList<string>` plus `ReadOnlySpan<double>`. Callers that already hold `IReadOnlyList<double>` or `IReadOnlyList<float>` must copy into a `double[]` before calling. The 512-candidate cap is enforced but not called out as an intentional non-goal next to the streaming/scorer questions in #1921.

The span overload, its validation, ordering, raw `Score`, `RankWeight`, tie-break, and `Semantics` must stay the implementation. No breaking change. No head dependence. No streaming path unless grounding shows a caller that needs one.

## Blast radius

- **Changed symbol:** `Nivara.AI.VdmRanking` in `src/Nivara.Extensions/AI/VdmRanking.cs`. The existing span method body stays the single validation/order/weight implementation. Two new public overloads delegate to it.
- **Downstream callers (code-memory impact):** only `Nivara.Tests.Vdm.VdmRankingTests` (nine methods). No production symbol calls `RankCandidates`.
- **Unindexed caller:** `samples/NivaraVdm/Program.cs` top-level statement `RankCandidates(["ship-3", "bill-3", "acct-3"], [0.4, 0.9, 0.9])`. Collection expressions must keep binding to the span overload.
- **Docs:** `docs/DECISION-MODELS.md` ranking bullet. Sample README only if a sentence would become incomplete. Prose only — no new fenced csharp block, no new `File.cs` citation, so `DocsCoveragePins` should not move. Re-check at G2.
- **Public API:** additive entries in `src/Nivara.Extensions/PublicAPI.Unshipped.txt`. Span signature stays in `PublicAPI.Shipped.txt`.
- **Tests:** extend `tests/Nivara.Tests/Vdm/VdmRankingTests.cs`. Do not retarget existing span assertions.
- **Out of blast radius:** VDM heads, `VdmChoiceDecision`, MEVD, Silk, batch decision path. Do not edit them.

## Proposed changes

### Overloads

Add, and only these:

```csharp
public static CandidateRankingResult RankCandidates(
    IReadOnlyList<string> candidateIds,
    IReadOnlyList<double> scores)

public static CandidateRankingResult RankCandidates(
    IReadOnlyList<string> candidateIds,
    IReadOnlyList<float> scores)
```

Both are adapters:

1. `ArgumentNullException.ThrowIfNull(candidateIds)`, then the same for `scores`.
2. If `candidateIds.Count` is outside 1..512, call the span overload with `default(ReadOnlySpan<double>)`. The span method checks count before score length, so the exception type and message stay identical and a 513-element list is not copied.
3. If counts differ, throw the same `ArgumentException` the span method throws (`Score count {n} does not match candidate count {m}.`, `nameof(scores)`).
4. Copy at most 512 values into a `stackalloc` buffer (512 doubles is 4 KB; under the ArrayPool threshold) and call the span overload. Float values are promoted with a straight cast. Finite float values are exact in double, so `Score`, order, `RankWeight`, and `Semantics` match the span overload called with those promoted values.

Do not change the span method body. Do not expose `MaxCandidates`. Do not add `[OverloadResolutionPriority]` unless the G1 compile probe shows collection expressions or `double[]` stop binding to the span overload.

### Overload resolution (must be probed before the signatures land)

C# spec, better collection conversion: when element types match, a conversion to `ReadOnlySpan<E>` is better than a conversion to an array or array-interface type, and `IReadOnlyList<E>` is an array-interface type. Expected bindings:

- `[0.2, 0.9]` and `double[]` keep the span overload. Existing tests and the sample stay there.
- `List<double>` / `IReadOnlyList<double>` bind only to the double list overload.
- `float[]` / `IReadOnlyList<float>` / `[0.2f]` bind to the float list overload. A float literal collection is a better element conversion to `float` than to `double`, so it must not become ambiguous with the span overload.

No open generic `IReadOnlyList<T>`. No `IEnumerable<T>`. No `IReadOnlyDictionary<string, double>`.

### Recorded non-goals

Write both into `VdmRanking` XML docs and the ranking bullet in `docs/DECISION-MODELS.md`. No ADR.

- **No streaming, paged, or larger-than-512 API.** `CandidateRankingResult` materializes the full order. `DecideNearestOutcomeBatchAsync` is capped at 128. No caller hits 512. A top-k or paged API is a later issue if a real caller exceeds the cap.
- **No probability-map or head scorer hook.** `VdmChoiceDecision.Probabilities` is a softmax over one row's options, not candidate scores. A dictionary overload would accept that map and rank `none` as a candidate. Selecting confidence versus a named option, stripping `none`, and filtering abstentions stays caller policy.

### Docs and changelog

- `docs/DECISION-MODELS.md`: extend the existing ranking bullet with the list overloads, the intentional 512 cap, and the two non-goals. Keep the non-posterior / not-a-distribution / caller-owns-filtering caveats.
- `CHANGELOG.md` Unreleased Added: one bullet for the two overloads and the recorded non-goals. No public break.
- `samples/NivaraVdm/README.md`: one clause that list overloads exist, only if the current "1–512" sentence would otherwise omit a caller-facing fact. Do not change `Program.cs`.

### Tests

Extend `VdmRankingTests`. No `[TestCase]`.

- `List<double>` and `IReadOnlyList<double>` match the span overload exactly: order, raw `Score`, `RankWeight`, `Semantics`. Include a tie, all-zero, and an extreme finite pair. Compare overload to overload with `Is.EqualTo`, not a tolerance.
- `List<float>` / `float[]` match the span overload after promotion, including `float.MaxValue` and a non-finite float.
- Null `scores` throws `ArgumentNullException`. That is the reachability proof for the list overloads.
- Count mismatch, duplicate id, blank id, 512 accept, 513 `ArgumentOutOfRangeException` on the list overloads.
- Existing collection-expression tests stay unchanged so the span binding remains pinned.

## Verification

Ask before any `dotnet test` that is not the targeted filter below. Planned checks:

- Throwaway compile probe (temp, not committed) for the four binding cases before the overloads are committed. Delete the temp project after.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.VdmRankingTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` because `docs/` changes
- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release` so the collection-expression call is compiled

## Planned commits

1. `docs: plan VdmRanking input ergonomics in TODO.md` (this file)
2. `feat: add VdmRanking list overloads that delegate to the span path` — source, PublicAPI.Unshipped, tests
3. `docs: record VdmRanking cap and non-goals` — DECISION-MODELS, CHANGELOG, sample README if needed
4. Fix commits only if review or tests find a gap
5. `docs: remove TODO.md — plan executed` after G2

## G1 notes

Grounded 2026-12-27. No new decision. The human already cleared this plan; implementation proceeds.

- Microsoft Learn, C# spec §12.6: a collection conversion to `ReadOnlySpan<E>` is a better collection conversion than one to an array or array-interface type (`IReadOnlyList<E>` included) when the element type is identical. A non-collection argument prefers an implicit span conversion over a non-span conversion when the argument matches neither parameter exactly. `OverloadResolutionPriority` is documented as a last resort and is not needed if those rules hold.
- Compile-and-run probe at `C:\Users\khurram\AppData\Local\Temp\opencode\vdm-rank-probe` (throwaway, left for cleanup, not incorporated): `collection-double=span`, `array-double=span`, `list-double=list-double`, `iro-double=list-double`, `collection-float=list-float`, `array-float=list-float`, `list-float=list-float`, `iro-float=list-float`. No ambiguity. No attribute.
- Code-memory impact of the span method is still only `tests/Nivara.Tests/Vdm/VdmRankingTests.cs`. `Nivara.Samples.Chat.Helpers.RankedCandidate` is a different symbol and is out of scope. The sample call remains the unindexed top-level statement.

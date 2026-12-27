# Plan: publish the ranking cap and accept paired candidate scores

Branch: `khurram/1921`. Updates PR #2113. No new GitHub issues: the human asked to close these two gaps on this branch instead of filing them.

## GitHub issues log

- No new issues. The two gaps below are the work. Streaming and a `VdmChoiceDecision.Probabilities` overload stay non-goals.

## Problem

Callers cannot read the 512 cap without catching `ArgumentOutOfRangeException`. `MaxCandidates` is a private const.

Callers who already hold id/score pairs must zip them into two lists before `RankCandidates`. A paired input should rank through the same span implementation.

## Blast radius

- `Nivara.AI.VdmRanking` and a new `Nivara.AI.CandidateScore` in `src/Nivara.Extensions/AI/VdmRanking.cs`.
- Code-memory: no `CandidateScore` symbol. `MaxCandidates` is the private field at `VdmRanking.cs`. Downstream callers of `RankCandidates` are still only `VdmRankingTests`, plus the unindexed sample collection-expression call. That call must keep compiling.
- Additive public API in `PublicAPI.Unshipped.txt`. Span overload body behavior and exception parameter names stay `candidateIds` / `scores`.
- Docs: `docs/DECISION-MODELS.md`, `CHANGELOG.md`, a short clause in `samples/NivaraVdm/README.md`. Prose only. `DocsCoveragePins` should not move.

## Proposed changes

### Public cap

```csharp
/// <summary>Maximum candidate count accepted by <see cref="RankCandidates"/>.</summary>
public const int MaxCandidates = 512;
```

Value stays 512. Existing literal 512/513 tests stay. Add a test that the public const is 512 and that `MaxCandidates + 1` is the enforced rejection. Unshipped entry: `const Nivara.AI.VdmRanking.MaxCandidates = 512 -> int`.

### Paired input

```csharp
public sealed record CandidateScore(string CandidateId, double Score);

public static CandidateRankingResult RankCandidates(IReadOnlyList<CandidateScore> candidates)
```

`CandidateScore` is an input row. It is not `RankedCandidate` and it has no rank weight. Score is a finite, non-negative per-row value, not a posterior and not `VdmChoiceDecision.Probabilities`.

One argument, so it does not compete with the span or list overloads. No float `CandidateScore`; float scores stay on the existing list overload.

Implementation:

- Null list throws `ArgumentNullException` named `candidates`.
- A null element throws `ArgumentException` named `candidates` ("Candidate score must not be null."). A class record can be null; do not switch to a struct just to avoid that.
- Build an id array and a score span of at most 512, then call a private core.
- Move the current span body into that core, passing parameter names. The public span method calls it with `candidateIds` and `scores`, so its exceptions do not change. The paired overload passes `candidates` for both, so blank ids, duplicates, bad scores, an empty list, and an over-cap list name `candidates`.
- The core remains the only ordering and weight implementation. Paired results must be bit-identical to the span overload for the same ids and scores.
- Do not use `default` when calling a `RankCandidates` overload. Empty span stays explicit.

### Docs

Extend the ranking bullet with `VdmRanking.MaxCandidates` and `CandidateScore`. Changelog Added bullet. README clause only. No streaming and no probability-map overload.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.VdmRankingTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` after the doc edit
- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release`
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Planned commits

1. `docs: plan ranking cap and paired scores in TODO.md`
2. `feat: publish VdmRanking.MaxCandidates`
3. `feat: rank CandidateScore rows through the span core`
4. `docs: document the public ranking cap and paired scores`
5. `docs: remove TODO.md — plan executed` after G2

## G1 notes

Grounded after the plan commit. No new decision. The human already asked for these two gaps, so implementation proceeds.

- Code-memory: no `CandidateScore` symbol. `MaxCandidates` is the private field on `VdmRanking`. Impact of the span overload is this file and `VdmRankingTests`.
- Shipped public consts use `const Namespace.Type.Name = value -> int`. `MaxCandidates = 512` matches that shape.
- `ArgumentNullException.ThrowIfNull` names the argument expression, so the paired overload must null-check `candidates` itself. A private core can take explicit parameter-name strings for the other exceptions without changing the span overload's names.

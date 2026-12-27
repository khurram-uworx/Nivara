# Plan: #1919 compile-checked VDM batch, ranking, and outcome-log example

Issue #1919. PR #1916 shipped the public VDM decision surface, but the library-user sketches are not compile-checked and `samples/NivaraVdm` never calls them. Future API changes can make those sketches stale.

## GitHub issues log

- No follow-ups yet. Create an issue at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold deferred work in memory.

## Problem

`OutcomeStore.DecideNearestOutcomeBatchAsync`, `NearestOutcomeDecisionOptions`, `OutcomeDecisionLog.FromDecision`, and `VdmRanking.RankCandidates` exist and are unit-tested. `samples/NivaraVdm` documents them and never runs them. `docs/DECISION-MODELS.md` describes them in prose and is ungated, so a new fence there would not be compiled.

## Proposed changes

No `src/` change. No public API change. Default demo, benchmark, space-ops, and `/v1/systemone` stay as they are.

### 1. Opt-in `--decision-log` mode

In `samples/NivaraVdm/Program.cs`, after the store is built and before head training, same early-return shape as `--space-ops`:

- Fixed state texts (two or three of the existing seed/query strings), shared `k: 3`, `minSupport: 1`, `goal: "maximize"`.
- `NearestOutcomeDecisionOptions { Epsilon = 0.2, Random = new Random(14) }`. Seed 14 is fixed so the first batch item explores (action differs from the evidence answer) and the later items exploit. Seed 1 only exploits, which would hide the exploratory flag. No `--epsilon` or `--seed` flags. Same-runtime repeatability only; do not publish the propensity numbers as a cross-runtime contract.
- State-text `DecideNearestOutcomeBatchAsync` only. The vector overload stays covered by `OutcomeStoreTests`. Calling both would share one `Random` and make the second call look nondeterministic.
- For each result, in input order, `OutcomeDecisionLog.FromDecision($"state-{i}", decision)`.
- Print `StateId`, `Answer`, `Action`, `ActionProbability`, `Exploratory`, and evidence ids in option order (`account`, `billing`, `shipping`), not dictionary order.
- `VdmRanking.RankCandidates` on fixed ids and scores with a tie: `ship-3`/`bill-3`/`acct-3` scores `0.4`/`0.9`/`0.9`. Ordinal tie break is `acct-3`, `bill-3`, `ship-3`. Print that order and `Semantics`.
- Do not catch library validation exceptions.
- Return before training and before serve. `--benchmark` still returns first if both flags are set. `--silk` is still constructed at startup and still fails closed without OpenCL; this mode does not use it.

Stable print shape (timings stay off these lines):

```text
decision-log state=state-0 answer=... action=... propensity=... exploratory=... evidence=account:[...];billing:[...];shipping:[...]
decision-log ranking: acct-3:0.9, bill-3:0.9, ship-3:0.4 | <VdmRanking.DefaultSemantics>
--decision-log: demo complete.
```

### 2. Docs

`samples/NivaraVdm/README.md`: hash command next to `--space-ops`; flag bullet (early exit, no head, no endpoint, hash is the deterministic path, fixed epsilon `0.2` and `Random(14)`); point the existing API-table rows at the mode; keep the no-estimator / not-a-posterior caveats.

`docs/DECISION-MODELS.md`: one prose sentence in the sample section naming `--decision-log`. No new fenced `csharp` block. No new `docs/*.md` link. No `File.cs` citation. Snippet inventory, citation pins, and reference pins should not move.

`CHANGELOG.md`: one Unreleased Added bullet. Sample-only, not a package break.

### 3. CLI test

`tests/Nivara.Tests/Samples/NivaraVdmCliArgumentTests.cs` on `SampleCliProcess`:

- Missing `--embedder` is still the existing required-embedder failure (non-zero exit, stderr contains the message). Do not pin a specific exit code; top-level `ArgumentException` is not an explicit `Environment.Exit`.
- `--decision-log --embedder hash` exits 0, does not print `Serving decision endpoint`, prints one log line per state in input order, and prints the ranking in tie-break order plus `VdmRanking.DefaultSemantics`.
- Two runs produce the same log and ranking lines. Do not pin propensity numbers. `Random(seed)` is same-runtime, same-call-order only.
- Assert action, a finite propensity, exploratory, and evidence ids are present. That is the contract.

Do not duplicate `OutcomeStoreTests` / `VdmRankingTests` invalid-input cases in the process test.

## Out of scope

No off-policy estimator, no reference-VDM head parity, no vector-store connector, no `vdm_compare.py` change, no `PublicAPI.*.txt` edit, no gated snippet. `docs/DECISION-MODELS.md` stays ungated.

## Blast radius

- `samples/NivaraVdm/Program.cs` — new early-return branch. No change to `DecideNearestOutcomeAsync`, head training, or the endpoint. Downstream: the sample host only.
- `samples/NivaraVdm/README.md` — reader docs. Not in the snippet-gate scan (`MarkdownFiles` is repo-root `*.md` plus `docs/`).
- `docs/DECISION-MODELS.md` — one sentence. Already ungated. No fence, citation, or new markdown path.
- `CHANGELOG.md` — Unreleased note.
- `tests/Nivara.Tests/Samples/NivaraVdmCliArgumentTests.cs` — new fixture. Depends on a built `NivaraVdm.dll` via `SampleCliProcess.AssertBuilt`.
- Symbols touched, not changed: `Nivara.AI.OutcomeStore.DecideNearestOutcomeBatchAsync`, `Nivara.AI.OutcomeDecisionLog.FromDecision`, `Nivara.AI.VdmRanking.RankCandidates`, `Nivara.AI.NearestOutcomeDecisionOptions`. Callers today are tests and `VdmDecisionClient`; the sample becomes a new caller. No signature change, so no downstream break.

## Verification

Ask before `dotnet test`. Planned commands, not the full suite:

- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release` before the CLI fixture (the fixture requires a built DLL).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraVdmCliArgumentTests|FullyQualifiedName~Nivara.Tests.Vdm"`
- Docs filter only if a `docs/` edit adds a citation, a fence, or a new markdown path. The planned sentence should not. Re-check at G2 and revise `DocsCoveragePins` only if the diff actually moves a pin.

## Planned commits

1. `docs: plan #1919 decision-log sample mode in TODO.md` (this file)
2. `Add NivaraVdm --decision-log mode for batch decisions, ranking, and outcome logs`
3. `Document NivaraVdm --decision-log and cover the flag in a CLI test`
4. `docs: remove TODO.md — plan executed` after G2

Commit 2 is the sample mode. Commit 3 is README, the one-line doc pointer, changelog, and the CLI test. Split so the mode and its coverage are reviewable separately. If the CLI test cannot be written without the README phrases it asserts, keep the test with the docs commit and do not assert README text from the process test.

## Grounding note

G1 runs after this commit, before implementation. Microsoft Learn for `Random` seed determinism and sample-host argument handling; code-memory for the three public symbols and their callers. If grounding surfaces a decision, stop.

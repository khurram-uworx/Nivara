# Sample CLI process follow-ups (PR #1993 follow-up)

## GitHub issues log

- [ ] (none yet — create immediately if a new out-of-scope concern is found)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log.

## Problem

PR #1993 addressed #1991/#1992 but left accepted/optional gaps noted during review:

1. Freshness check is sample-source-timestamp only (`*.cs`/`*.csproj` under the sample project dir). It misses staleness caused only by transitive dependency changes (e.g. `Nivara.dll`/`Nivara.Extensions.dll` rebuilt but sample sources unchanged, so sample DLL is older than dependency DLLs). This is the main real-world stale case after library changes.
2. Freshness inputs ignore shared build props/targets (`Directory.Build.props`/`Directory.Build.targets`) that can affect sample builds (called out as optional in #1992).
3. No opt-out for unusual layouts/CI flows where freshness proves noisy (issue #1992 mentioned "consider opt-out/env escape hatch only if it proves noisy; default should be safe").

## Grounding (G1) / decisions

- Code-memory/grep confirmed: `SampleCliProcess.AssertFresh` is the single freshness hook (`tests/Nivara.Tests/SampleCliProcess.cs`), called by `AssertBuilt`; all 6 fixtures route through `AssertBuilt`.
- Sample csproj refs (e.g. `samples/NivaraInference/NivaraInference.csproj`) reference `Nivara`, `Nivara.Extensions`, and sometimes `Nivara.Samples`. Built dependency DLLs sit beside the sample DLL in output dirs.
- No new .NET/tensor API surface; test infra only.
- Decisions (small blast radius):
  1. **Transitive deps:** also treat sample DLL as stale when a known dependency DLL present in the same directory (`Nivara.dll`, `Nivara.Extensions.dll`, `Nivara.Samples.dll`) has a newer last-write UTC than the sample DLL. This catches "library rebuilt, sample not rebuilt" without deep project-graph scanning.
  2. **Props/targets:** include `*.props` and `*.targets` in sample-project source inputs; also consider `Directory.Build.props`/`Directory.Build.targets` in the parent `samples/` directory and repo root when present (cheap explicit checks).
  3. **Opt-out:** support `NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK=1` (or `true`) to skip freshness only (existence check remains). Default remains safe/enforced.
  4. **Message:** keep actionable rebuild command; mention the triggering dependency/prop when it is the stale reason.

## Blast radius

- **Code changed:** `tests/Nivara.Tests/SampleCliProcess.cs`, `tests/Nivara.Tests/SampleCliProcessTests.cs`.
- **Behavior surface:** all 6 sample CLI fixtures through `AssertBuilt`. Existence/missing-message behavior unchanged.
- **Risk:** false positives from dependency timestamp heuristic; mitigated by checking only known Nivara library dependency DLL names in the same output directory. Opt-out available.

## Proposed changes

1. Extend `AssertFresh` to check:
   - shared build props/targets (sample dir patterns + explicit samples/repo Directory.Build props/targets)
   - known dependency DLL timestamps in sample DLL directory
2. Add env opt-out (`NIVARA_SKIP_SAMPLE_FRESHNESS_CHECK`).
3. Add/adjust focused tests.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- Targeted tests (confirmation already given): `SampleCliProcessTests` and affected CLI fixtures.

## Planned commits

1. `docs: plan sample CLI freshness follow-ups in TODO.md`
2. `test: harden sample CLI DLL freshness checks`
3. `docs: remove TODO.md — plan executed`

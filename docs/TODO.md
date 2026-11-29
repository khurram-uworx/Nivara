# TODO: Remove NU5104 suppression for prerelease deps (#1509)

## Problem

Issue #1509: both `src/Nivara/Nivara.csproj` and `src/Nivara.Extensions/Nivara.Extensions.csproj` suppress NU5104 (`A stable release of a package should not have a prerelease dependency`). The suppression was added when Parquet.Net was a prerelease (`6.1.1-pre.1`) and the .NET 11 dependency set was RC. Parquet.Net is now stable `6.1.0` (`Directory.Packages.props:34`, commit `6831508f`), and no `-pre/-alpha/-beta/-rc` package versions were found in `Directory.Packages.props` or `src/Nivara/packages.lock.json` / `src/Nivara.Extensions/packages.lock.json`. `dotnet pack -c Release` for both projects succeeds with no NU5104 warning emitted, confirming the suppression is unnecessary.

## Proposed changes

1. **`src/Nivara/Nivara.csproj`** — remove the stale NU5104 comment (lines 17-19) and `<WarningsNotAsErrors>$(WarningsNotAsErrors);NU5104</WarningsNotAsErrors>` (line 20). The comment references Parquet.Net `6.1.1-pre.1` and .NET 11 RC, which is no longer accurate.
2. **`src/Nivara.Extensions/Nivara.Extensions.csproj`** — remove `<WarningsNotAsErrors>$(WarningsNotAsErrors);NU5104</WarningsNotAsErrors>` (line 8).

No dependency version changes; no code changes.

## Blast radius

- **Files:** `src/Nivara/Nivara.csproj`, `src/Nivara.Extensions/Nivara.Extensions.csproj` only.
- **Components/symbols:** MSBuild packaging property `WarningsNotAsErrors`; no runtime/code symbols affected.
- **Downstream:** NuGet pack/publish behavior for `Nivara` and `Nivara.Extensions`. Package validation baseline is unchanged (`1.5.4`). No API surface changes.
- **Tests/coverage:** No C# behavior change. DocsCoveragePins/ADR gates unaffected (no docs/citations/ADRs added or removed). Release artefact files under `release/` contain historical NU5104 text but are excluded from doc-reference/citation scans per AGENTS.md; they are not modified.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (pre-PR hygiene; no C# changes expected, but run as standard gate).
- `dotnet pack src/Nivara/Nivara.csproj -c Release -o <temp>` — succeeds, no NU5104 warning.
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release -o <temp>` — succeeds, no NU5104 warning.
- `git grep NU5104` should return only historical `release/` artefacts (if any) and no live csproj suppressions.
- Ask before running `dotnet test` or any long-running verification command.

## Planned commits

1. `docs: plan NU5104 suppression removal in TODO.md` (this file)
2. `build: remove NU5104 prerelease-dependency suppression`

## GitHub issues log

- [ ] #1509 — Remove NU5104 suppression for prerelease deps once stable (track and revert) (the issue being resolved by this plan)

## Reminder

As each task executes, if you find deferred work or a concern, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the log — don't rely on memory or wait until the end of the plan, as compaction during execution can lose important items.

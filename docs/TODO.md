# Plan: #1532 XML doc burn-down (param/paramref/cref parameter warnings)

## Problem

Issue #1532 tracks remaining XML documentation parameter warnings in shipping source projects after #1164 cleared CS1591:
- `CS1573` parameter has no matching `<param>` tag
- `CS1572` XML comment has a `<param>` tag for a non-existent parameter
- `CS1734` `paramref` has invalid cref
- `CS1735` param tag has invalid cref
- `CS1580` invalid type for parameter in XML comment cref attribute

Baseline (issue, 2026-11 snapshot, pre-#1164): `src/Nivara` 114 hits (78/24/4/4/4), `src/Nivara.Extensions` 172 hits (128/24/8/8/4).

These codes remain globally suppressed in `Directory.Build.props` (line 12) together with the #1533 set (`CS0419;CS1571;CS1574;CS1587`), with comment `Remaining XML-doc warnings tracked: #1532, #1533.`

## Grounding / current evidence (G1 input)

- Fresh verification (2026-12-06, this branch): building `src/Nivara` and `src/Nivara.Extensions` with #1532 codes re-enabled (other NoWarn kept) produced `0 Warning(s)` each.
- Whole-solution build with `NoWarn` cleared (`dotnet build Nivara.slnx -c Release -p:TreatWarningsAsErrors=false -p:NoWarn=`) produced `0 Warning(s), 0 Error(s)`. This means both #1532 and #1533 warning sets are currently clean across src/tests/samples.
- #1531 was burned down the same way in `0311da2e` (removed CS1570/CS1584/CS1658 from `Directory.Build.props` NoWarn and fixed the actual docs). That commit confirms the pattern: remove codes from global NoWarn once clean.
- `GenerateDocumentationFile` is already `true` globally (`Directory.Build.props:10`); `TreatWarningsAsErrors` is `true` (`Directory.Build.props:4`). No csproj changes needed.

## Decision (needs human confirmation if disagreed)

Scope to #1532 only: remove `CS1572;CS1573;CS1580;CS1734;CS1735` from the global NoWarn and update the comment to track only #1533. Do **not** remove #1533 codes in this PR even though they are also currently clean, because #1533 is a separate issue not requested here. (If desired, #1533 can be burned down next with the same mechanical change.)

## Proposed changes

1. **`Directory.Build.props`** (only production/code change)
   - Remove `CS1572;CS1573;CS1580;CS1734;CS1735;` from `<NoWarn>`.
   - Update comment from `Remaining XML-doc warnings tracked: #1532, #1533.` to `Remaining XML-doc warnings tracked: #1533.`
   - Resulting NoWarn: `$(NoWarn);CS0419;CS1571;CS1574;CS1587`.

No source/doc-code changes expected; warnings are already clean.

## Blast radius

- **Files changed:** `Directory.Build.props` only (global MSBuild property). Affects build warning suppression for all projects in the solution (src, tests, samples) because it is imported by the SDK-style build.
- **Risk:** low. Removing suppressions can only surface warnings; a clean solution build proves none surface today. `TreatWarningsAsErrors=true` means any future regression of these 5 warning types will fail the build (desired).
- **Symbols/APIs:** none.
- **Docs/citations/ADRs:** none. No `docs/*.md` reader-facing doc changes; `docs/TODO.md` is the plan file (excluded from doc scan). No DocsCoveragePins change expected.
- **Downstream:** no runtime/package/API behavior change; packaging metadata unaffected.

## Planned commits

1. `docs: plan #1532 XML doc warning burn-down in TODO.md` (this file)
2. `Remove #1532 XML doc param warning suppressions` (Directory.Build.props)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Verification

- `dotnet build Nivara.slnx -c Release` (with normal props, no overrides) — must succeed with 0 warnings.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` — must pass.
- Confirm no DocsCoveragePins update required (no docs/citation/ADR/count-surface change). If review shows otherwise, update pins in same PR.
- Ask before running `dotnet test` (per AGENTS.md/skill). Targeted test not obviously required (no code behavior change), but full/smoke build is the real gate; will confirm with human before any test run.

## GitHub issues log

- [ ] #1532 — burn down CS1573/CS1572/CS1734/CS1735/CS1580 suppressions (this plan)
- [ ] #1533 — sibling; CS0419/CS1571/CS1574/CS1587 also clean per whole-solution build but out of scope for this PR (existing issue, no duplicate)

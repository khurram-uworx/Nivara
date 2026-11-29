# Plan: Document PowerShell 7.7.0+ MSIX spawn limitation (#1511)

## Problem

Issue #1511 (`khurram-uworx/Nivara`, OPEN, milestone 1.5.5) tracks intermittent `pwsh` spawn/command execution failures on Windows during release prep. Root cause reported by maintainer: MSIX-based PowerShell 7.7.0+ can exhibit spawn/instance limitations in this environment (only one instance spawnable), causing shell/tooling failures. Rolling back to an MSI-based PowerShell 7.6.x resolves it. Current verified working version in this environment: `PowerShell 7.6.6`.

`AGENTS.md` already contains a "Shell environment (Windows with GNU coreutils)" section with Windows/shell guidance; it does not mention the MSIX 7.7.0+ spawn limitation or the recommended MSI 7.6.x workaround.

## Proposed changes

1. **`AGENTS.md`** — add a short note in `## Shell environment (Windows with GNU coreutils)`, after the GNU coreutils paragraph and before the `/dev/null` note. Proposed text:

   ```md
   **PowerShell version (issue #1511):** MSIX-based PowerShell 7.7.0+ can exhibit `pwsh` spawn/instance limitations in this Windows environment, causing intermittent shell/tooling failures. Prefer an MSI-based PowerShell 7.6.x install (7.6.6 verified here). Check with `pwsh --version`; if you are on 7.7.0+ MSIX and see spawn failures, roll back to an MSI-based 7.6.x release.
   ```

   No code changes. No new `docs/*.md` files, no citations (`File.cs::Symbol`), no `docs/*.md` references added.

## Blast radius

- **Files changed:** `AGENTS.md` only (prose addition in existing section). `docs/TODO.md` created/removed as plan workflow artifact.
- **Downstream impact:** None at runtime/build. Documentation-only; consumed by humans and AI agents reading repo guidance.
- **Docs coverage pins:** AGENTS.md is in the widened/repository scan scope used by doc gates. The planned addition contains no `::` symbol citations, no `docs/...md` references, and no fenced C# gate blocks. `DocsCoveragePins` are not expected to change; G2 review will verify and revise pins only if required.
- **Tests:** No code tests affected. Doc-coverage tests may be run as targeted verification if needed (ask before running).

## Verification steps

1. Confirm `AGENTS.md` renders clearly and the note is placed in the Shell environment section.
2. `git diff --check` / whitespace sanity.
3. Run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing (ask before long-running commands as needed; format is usually quick).
4. If any doc-gate concern: ask before running targeted docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
5. G2: review branch as a whole and against this plan; confirm DocsCoveragePins unchanged or update with deliberate arithmetic.

## Planned commits

1. `docs: plan #1511 PowerShell MSIX spawn note in TODO.md`
2. `docs: note PowerShell 7.7.0+ MSIX spawn limitation (#1511)`
3. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1511 — Reduce Windows/shell release friction (pwsh spawn failures) (existing issue; this plan documents the MSIX 7.7.0+ spawn limitation/workaround in AGENTS.md)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. Don't rely on memory or wait until the plan finishes — compaction can lose it.

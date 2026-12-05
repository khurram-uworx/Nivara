# Plan: Close out #1685 — v1.5.6 docs refresh (Step 2 / Step 6)

## Problem

Issue #1685 (`[release v1.5.6] Docs refresh (Step 2/Step 6)`, open) tracks the required full docs refresh for release v1.5.6 (policy: #1507). PR #1687 (merged) performed the release prep and included a per-file doc-refresh confirmation table referencing #1685, but did not close the issue. Two checklist items remain unchecked on the issue:

- "PR links this issue and includes doc-refresh confirmation listing each file with named owner/status." (PR #1687 refs #1685 and includes the table, but the issue remains open / checkbox not updated; this PR will close it.)
- "Manual markdown/table rendering sanity check."

The user asked to complete the closeout on branch `khurram/1685`, review changes, revise `DocsCoveragePins` if required, push/create PR, test the PR test plan, and report back.

## Source of truth / grounding (G1)

- Issue: `gh issue view 1685 --repo khurram-uworx/Nivara` (open, no comments; inventory all reviewed, 2 unchecked items).
- Policy: #1507 (closed).
- Release PR: #1687 merged (`Refs #1685`; closingIssuesReferences empty).
- Docs changed in `v1.5.5..HEAD`: `AGENTS.md`, `ARCHITECTURE.md`, `RELEASING.md`, `docs/AUTODIFF.md`, `docs/adr/012-native-training-mixed-precision-contract.md` (matches issue notes). Unchanged listed docs: `README.md`, `GETTING-STARTED.md`, `EXAMPLES.md`, `samples/README.md`.
- Doc gates (code-memory symbols): `Nivara.Tests.Docs.DocsCoverageTests.Coverage_IsAccountedForAcrossTheRepositoryAndWidenedScope` (`tests/Nivara.Tests/Docs/DocsCoverageTests.cs`) pins 5 counts in `DocsCoveragePins` (`tests/Nivara.Tests/Docs/DocsCoveragePins.cs`); ADR index gate `AdrIndexTests`; snippet gate `DocSnippetCompiler`/`DocSnippetExtractor`. Docs test filter: `FullyQualifiedName~Nivara.Tests.Docs` (issue reports 66/66).
- No .NET/Tensor API behavior changes in scope; no microsoft-learn API grounding required. Grounded against repo source of truth (issue/PR/git diff/code-memory/doc-gate code).
- Blast radius: `docs/TODO.md` only (temporary plan file, excluded from doc scan per `DocSnippetExtractor.ScanExcludedDocuments`). If sanity check finds a real markdown defect, blast radius extends to the specific doc(s) fixed and, only if counts move, `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`. No runtime/library code.

## Proposed changes

1. **Manual markdown/table rendering sanity check** (the remaining unchecked item):
   - Inspect the 9 listed docs for malformed tables, broken fenced blocks, broken headings/links, and obvious rendering glitches.
   - Focus on docs changed in range: `AGENTS.md`, `ARCHITECTURE.md`, `RELEASING.md`, `docs/AUTODIFF.md`, `docs/adr/012-native-training-mixed-precision-contract.md`; also sanity-check unchanged listed docs (`README.md`, `GETTING-STARTED.md`, `EXAMPLES.md`, `samples/README.md`) at table/fence level.
   - If a real defect is found, fix it minimally and record it. If no defect, no doc-content change.
2. **DocsCoveragePins review**: only revise if a fix changes citation/reference/document counts or doc scope (not expected).
3. **Closeout PR**: PR will reference/close #1685 and include the per-file doc-refresh confirmation table + sanity-check result.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit / before PR).
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (66/66 expected) — ask/confirm before running long test command per skill/AGENTS; user has explicitly requested testing the PR test plan.
- Manual markdown/table rendering sanity check evidence recorded in PR comment/body.

## Planned commits

1. `docs: plan #1685 v1.5.6 docs refresh closeout in TODO.md`
2. (only if needed) `docs: fix <doc> markdown rendering issue found during #1685 sanity check` (+ pins only if required)
3. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] #1685 — v1.5.6 docs refresh (Step 2/Step 6) closeout (this task); PR will close it.

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory.

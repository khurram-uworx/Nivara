# Plan: Implement GitHub issue #1613 (Docs refresh Step 2/Step 6 for v1.5.5)

## Problem
Track and finalize the v1.5.5 docs refresh (Step 2/Step 6) as specified in GitHub issue #1613 (repo `khurram-uworx/Nivara`, ref #1507). The issue enumerates a doc inventory with owners/statuses and a verification checklist. Goal on branch `khurram/1613` (from `main`): review the listed docs for accuracy against current code/state, apply any necessary corrections (especially around ADR-011/public-surface internalization notes already called out), ensure docs/tests/formatting gates are satisfied, then prepare changes for PR that links #1613.

## Context (from issue #1613, fetched 2026-12-03)
- Title: `[release v1.5.5] Docs refresh (Step 2/Step 6)`
- State: OPEN; no labels/comments in snapshot.
- Notes from issue: “release prep branch: release/v1.5.5, prep commit 8793e331”. This branch (`khurram/1613`) is created from `main` now; we must be mindful not to assume files are identical to that prep branch unless verified.
- Inventory (as recorded in issue):
  1. `README.md` — owner khurram-uworx, status updated, source-of-truth checked yes (removed stale public-surface claim for QueryPlan/QueryPlanAnalyzer/QueryDiagnostics/ExecutionEngine per ADR-011/#1529)
  2. `GETTING-STARTED.md` — reviewed, yes
  3. `ARCHITECTURE.md` — updated, yes (query-planning types internal per ADR-011/#1529; corrected IQueryOperation examples)
  4. `docs/AUTODIFF.md` — reviewed, yes
  5. `EXAMPLES.md` — reviewed, yes
  6. `samples/README.md` — reviewed, yes
  7. `AGENTS.md` — updated, yes (noted v1.4.0 fact updated re query-planning/execution helpers internalized ADR-011/#1529)
  8. `RELEASING.md` — reviewed, yes
  9. `docs/adr/` (as applicable) — reviewed, yes (ADR-011 present; no new ADR required for 1.5.5 prep changes)

Verification checklist items from issue (relevant to this branch work): formatting clean via `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`; Docs tests `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (66/66). PR must link issue and include doc-refresh confirmation listing each file with named owner/status; manual markdown/table rendering sanity check is part of PR test plan.

## Proposed changes
- Re-verify the 9 inventory items against current repo state on `khurram/1613`:
  - Confirm `README.md`, `ARCHITECTURE.md`, `AGENTS.md` reflect ADR-011/internalization messaging consistently (no stale mentions of `QueryPlan`/`QueryPlanAnalyzer`/`QueryDiagnostics`/`ExecutionEngine` as public surface where the issue says removed/updated). Use code-memory + direct file inspection.
  - Skim `GETTING-STARTED.md`, `EXAMPLES.md`, `samples/README.md`, `RELEASING.md`, `docs/AUTODIFF.md` for any obvious drift introduced since last review (focus on query-planning public API claims, ADR references).
  - Confirm `docs/adr/011-public-api-gate-and-planning-surface.md` exists and is accurate (already read). Confirm ADR index in `AGENTS.md` mentions ADR-011 (it does).
- If any doc changes are needed, make minimal, targeted edits (keep style consistent).
- If docs changes touch `docs/*.md` citations/counts or add/remove docs in ways that affect `DocsCoveragePins`, update `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` in the same commit (and any other coupled test files per AGENTS.md). **Review required before concluding.**
- Run verification:
  - `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (ask human before running if desired, but this is a standard check; AGENTS.md says “run locally before PR”). 
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (per issue). Ask human before long test runs if needed, but this is the scoped docs suite (~25s per AGENTS note). 
- After changes are sorted: push branch `khurram/1613`, open PR that links #1613 (use `gh pr create ... --repo khurram-uworx/Nivara`), include doc-refresh confirmation table/listing in PR body. Then run PR test plan checks (format + docs tests) and fix any issues; update PR description to “dandy” and add a concluding comment summarizing what was tested/how.

## Blast radius (G1 assessment)
- Likely touched files (documentation): `README.md`, `ARCHITECTURE.md`, `GETTING-STARTED.md`, `EXAMPLES.md`, `samples/README.md`, `docs/AUTODIFF.md`, `RELEASING.md`, `AGENTS.md` (and possibly `docs/adr/*` only if inconsistencies found; ADR-011 already present). 
- Possible test coupling: `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` and related Docs tests if doc file set/citation counts change. Also `tests/Nivara.Tests/Docs/AdrIndexTests.cs` validates ADR index text in `AGENTS.md` matches `docs/adr/` files (we must not break that).
- Code files: unlikely unless we discover incorrect code references in docs; prefer doc-only fixes.
- Risk: low-to-moderate if only doc text tweaks; moderate if pin counts change (must update pins carefully per AGENTS.md arithmetic notes).

## Verification steps (planned)
1. `git status` / inspect current state on `khurram/1613`.
2. Review each inventory doc for stale public-surface claims (QueryPlan/QueryPlanAnalyzer/QueryDiagnostics/ExecutionEngine exposure) and ADR-011 consistency.
3. If edits needed: apply minimal changes; run `dotnet format Nivara.slnx whitespace` (or verify) as appropriate.
4. Run: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
5. Run: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
6. If any DocsCoveragePins affected, update pins and re-run Docs tests.
7. Commit changes in logical units (per iterative-work rules).
8. Push branch and create PR linking #1613; update PR body with doc-refresh confirmation.
9. After PR created, re-run PR test plan checks if needed; fix issues; finalize PR description + comment.

## Planned commits (initial)
- `docs: add TODO plan for issue #1613 (docs refresh v1.5.5)` (this file)
- (optional) `docs: <targeted fix>` commits if inconsistencies found
- (if pins change) `test(docs): update DocsCoveragePins for <reason>`

## GitHub issues log
- [ ] #1613 — [release v1.5.5] Docs refresh (Step 2/Step 6) (tracking issue; will link PR to it)
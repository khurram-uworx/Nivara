# Plan: #1510 — require final changelog review against git log before tagging

## Problem

Issue [#1510](https://github.com/khurram-uworx/Nivara/issues/1510): `CHANGELOG.md` can omit important user-visible changes if not cross-checked against commit/PR history before release. Release retros recommended a final changelog review against the git range before tagging.

## Grounding / evidence (G1 input)

- Reviewed `git log v1.5.4..HEAD --reverse` (39 commits, `cd7d7cf2..82810639`) on 2026-11-29.
- Source changes in range: only `src/Nivara.Extensions/Silk/SilkKernels.cs`, `SilkLauncher.cs`, `SilkLlamaLoRATrainer.cs`, `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs`, plus csproj dev-line version bumps. No `src/Nivara` runtime change.
- `CHANGELOG.md` `## [Unreleased]` already contains the #1457 user-visible entry added by `0ba7dc75`; it matches the landed chunked CE approach and is not stale/superseded.
- No other missed user-visible package change identified in the range; remaining commits are docs/process/release-template/test-pin/cleanup/dev-line.
- Code-memory MCP `sql_query` confirmed `RELEASING.md` and `CHANGELOG.md` are indexed Text chunks.

## Proposed changes

### 1) `RELEASING.md` — explicit changelog-vs-git-history review

Add the review at draft time, PR checklist, and pre-tag confirmation (issue asks for "before tagging" and "record in release PR/checklist"; user requested the RELEASING note).

- **Step 1 — Draft the changelog**: after the existing paragraph, add guidance to review `git log <previous-tag>..HEAD --oneline` (and merged PRs/issues) against the draft; add missed user-visible changes; revise/remove entries made stale because later work enhanced, narrowed, or replaced an earlier approach; record the review in the release PR/checklist with the actual previous tag and outcome.
- **Step 6 — PR description must include**: add a required bullet requiring a changelog review note naming the actual previous tag/range and whether missed/stale/superseded entries were found and updated.
- **Step 8 — Tag and push**: before creating the tag, add a short pre-tag guard to re-check `CHANGELOG.md` against `git log <previous-tag>..HEAD` if commits landed after the review, and update changelog + PR/checklist note before tagging.

### 2) `CHANGELOG.md`

- No content change required now. Unreleased #1457 entry is accurate and covers the only user-visible package change since `v1.5.4`.
- Keep the review discipline in RELEASING.md so future releases catch missed/stale/superseded entries.

## Blast radius

- **Files changed:** `RELEASING.md` (docs/process). `docs/TODO.md` plan lifecycle only.
- **No runtime/package code changes.** No csproj, no src, no tests expected unless doc pins/citations require update.
- **Potential doc-gate impact:** `RELEASING.md` is referenced by docs coverage/reference tests; adding plain markdown text should not change citation counts or fenced csharp blocks. `DocsCoveragePins`/doc reference tests will be checked after branch review; revise only if required by evidence.
- **Downstream:** release operators following `RELEASING.md`; no API/behavior consumers.

## Verification

- `git diff --check` / whitespace sanity.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (touched docs; cheap gate).
- Ask before running tests. If confirmed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs namespace, covers pins/citations/references/snippets as applicable).
- Branch review (G2): review branch as whole and against this TODO before deleting TODO.

## Planned commits

1. `docs: plan #1510 changelog review gate in TODO.md`
2. `docs: require changelog review against git history before tagging` (RELEASING.md)
3. `docs: remove TODO.md — plan executed` (only after G2 clears; if doc pins need update, add fix commit before removal and re-review)

## GitHub issues log

- [x] #1510 — Require a final changelog review against git log before tagging (this task)

Reminder: as each task executes, if I find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory.

## G1 status

- Grounded with git history (`v1.5.4..HEAD`), code-memory MCP SQL query, and issue #1510.
- Microsoft-learn MCP: not directly applicable (release-process doc change, not .NET API/tensor behavior); no external API assumption requires Microsoft docs grounding.
- **No red flags / decisions / assumptions requiring human escalation identified.** Blast radius trivial (docs-only). User explicitly requested implementation.

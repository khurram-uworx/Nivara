# Issue #1980 — release v1.5.8 docs refresh (Step 2/Step 6) close-out

## GitHub issues log

- [ ] #1980 — [release v1.5.8] Docs refresh (Step 2/Step 6) (this task; close/reconcile the tracking issue)

Deferred work discovered during execution: create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not rely on memory or wait until the end of the plan.

## Problem

Issue #1980 tracks the full Step 2/Step 6 docs refresh for release v1.5.8. PR #1982 (merged 2026-12-19) performed the release-prep docs refresh and linked #1980; `release/v1.5.8/RELEASE-REVIEW.md` records the outcome. A follow-up `docs` commit (`128c52c8`, 2026-12-20) landed on `main` after the merge and touched docs plus doc-gate test/pin code (`tests/Nivara.Tests/Docs/DocReferences.cs`, `DocSnippet.cs`, `DocsCoveragePins.cs`, `DocumentationSnippetTests.cs`). Issue #1980 remains OPEN with its verification/PR-test-plan checkboxes unchecked.

The remaining work is to verify the current branch state satisfies the issue's gates, fix any real gap found, then reconcile/close #1980 with evidence.

## Proposed changes

1. **No product/code changes expected.** This is a docs-release tracking close-out.
2. **Verify gates on current branch state** (post-`128c52c8`):
   - `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
   - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs changed, so the docs gate is in scope per AGENTS/issue).
3. **If a gate fails:** diagnose root cause (see iterative-work "When a test fails"); fix properly (code/test/pin as appropriate) as an additional commit, then re-run gates.
4. **Reconcile #1980:** update issue checkboxes/body or add an evidence comment, then close the issue (or link closure via PR). Record what was verified.
5. **PR flow (human-confirmed by task instructions):** push branch, create PR referencing #1980, run PR test plan, fix issues if any, update PR description, add concluding "tested/how" comment. Add a "newly unlocked/showcase" comment only if something genuinely new was unlocked (not expected for a close-out).

## Blast radius

- Files/components: none expected to change (verification-only). If a gate fails, blast radius is limited to the failing doc/gate file(s) (`tests/Nivara.Tests/Docs/*`, or a specific `docs/*.md` formatting issue) — to be confirmed by the failure.
- Downstream impact: none (no API/runtime behavior changes).
- Tests covering this area: `Nivara.Tests.Docs` namespace (DocsCoverageTests/DocumentationSnippetTests/AdrIndex/DocReferences/etc., per AGENTS ~66 tests).

## Verification

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` passes.
- [ ] Confirm RELEASING.md PASS_PARTIAL claim matches `release/run-benchmarks.cmd` (already spot-checked; re-confirm if touched).
- [ ] Issue #1980 reconciled/closed with evidence.

## Planned commits

1. `docs: plan issue #1980 close-out in TODO.md`
2. (only if needed) fix commit for any gate failure uncovered by verification
3. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Notes / constraints

- Do not use skills other than iterative-work for the work itself (user instruction). (This plan was created under that instruction.)
- Do not push before the human-confirmed workflow point in this task; user explicitly asked to push/create PR after review is sorted.
- Do not run full test suite; run targeted docs gate + format only (PR test plan).
- One logical change per commit; no unrelated changes.

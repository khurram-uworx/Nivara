# Plan: Issue #1596 — Silk parity evidence device-free Gpu-folder categorization ambiguity

## Problem

Issue [#1596](https://github.com/khurram-uworx/Nivara/issues/1596) (milestone 1.5.5, follow-up from #1588/#1569) reports ambiguity: device-free tests under `tests/Nivara.Tests/Gpu/` (e.g. `SilkLayaHeadKernelRegistrationTests`) may lack `[Category("Gpu")]`, creating CI eligibility vs "GPU suite" confusion and risking confusion with numeric parity evidence.

Requested:
- Decide: move to a non-Gpu test location vs document an explicit exception (and apply consistently).
- Update `docs/SILK-PARITY-EVIDENCE.md` and any related contributor guidance if the policy changes.

## Current findings (pre-grounding)

Investigation shows the stated gap appears already resolved by #1590 (CLOSED, merged PR #1600, `dcc2b774`):
- `SilkLayaHeadKernelRegistrationTests.cs`, `SilkApiConsistencyTests.cs`, `SilkKernelsCatalogTests.cs` are in `tests/Nivara.Tests/Silk/` with no `[Category("Gpu")]`; device-free reflection/source-string/static-dispatch tests.
- `SilkGemvGeometryTests.cs` and `SilkPartialTrainingPolicyTests.cs` were also moved by #1590.
- `tests/Nivara.Tests/Gpu/` has no `[Test]`-bearing file missing `[Category("Gpu")]`; only `SilkBertBf16Fixtures.cs` and `SilkLayaHeadBf16Fixtures.cs` lack the category and they contain no `[Test]` methods (already documented exception).
- `docs/SILK-PARITY-EVIDENCE.md` lines 21-26 document the folder/category consistency rule and record the #1590 resolution.
- `tests/README.md` line 12 gives consistent contributor guidance.

Potential remaining work to confirm during G1/execution:
- Verify there is no other device-free/non-OpenCL test under `Gpu/` missing `Category("Gpu")` (beyond fixtures) and no stale doc refs to old `Gpu/` paths for moved tests.
- Confirm `docs/SILK-PARITY-EVIDENCE.md` and `tests/README.md` are unambiguous after #1590; update only if a real ambiguity remains.
- Decide whether #1596 should be closed as already resolved by #1590 or whether a small doc/traceability tweak is warranted.

## Proposed changes

1. **G1 grounding / verification** — use code-memory MCP and targeted greps/reads to confirm:
   - no test-bearing Gpu file missing `[Category("Gpu")]`;
   - no stale references to old moved test paths in docs/tests;
   - policy in `docs/SILK-PARITY-EVIDENCE.md` and `tests/README.md` matches AGENTS/tests conventions and is unambiguous.
   - If grounding finds a real remaining gap, fix it minimally; if it finds a decision/red flag, stop and involve the human.
2. **Minimal fix only if needed** — if any ambiguity/gap remains, apply the smallest consistent fix (move/re-categorize/doc update). Do not churn files for no reason.
3. **DocsCoveragePins review** — if any `docs/*.md` or citation-bearing doc changes occur, revise `DocsCoveragePins` per its arithmetic comments; if no doc changes, record "no change required".
4. **G2 review** — review branch as a whole and against this TODO before deleting TODO.
5. **Delete TODO, push, PR** — after G2 clears and human confirmation as required by skill/user request.

## Blast radius

- Expected: none to small. Likely no source changes. Possible touched files only if gap found: `docs/SILK-PARITY-EVIDENCE.md`, `tests/README.md`, `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` (only if doc/citation counts change), and/or test file moves/categories under `tests/Nivara.Tests/Gpu|Silk/`.
- Downstream: CI category filters (`Category!=...&Category!=Gpu`), ReleaseReadiness docs gates if docs changed, contributor guidance. No runtime/product code expected.
- Risk: low. Main risk is accidental category change making device-dependent tests run in CI, or unnecessary doc-count churn.

## Verification steps

- `git status` clean after each commit.
- Targeted scan: Gpu test files with `[Test` but missing `Category("Gpu")`; Silk files with `Category("Gpu")`.
- `rg` for stale old paths of the three moved tests.
- If docs changed: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` and `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running tests).
- If no code/docs changed, report verification evidence and skip unnecessary test runs.

## Planned commit list

1. `docs: plan issue #1596 Gpu-folder categorization ambiguity check`
2. (only if needed) `docs/test: resolve remaining #1596 categorization ambiguity`
3. (only if needed) `test/docs: revise DocsCoveragePins for #1596`
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- [ ] #1596 — Silk parity evidence: resolve device-free Gpu-folder test categorization ambiguity (this plan). Check if already satisfied by #1590; close or comment as appropriate only with human confirmation.

Reminder: as each task executes, if deferred work or a concern outside this plan is found, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Don't rely on memory or wait until the end of the plan.

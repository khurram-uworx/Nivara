# Plan: Issue #1637 — Refactor Wave 6 validate and close out CLI-reference removal plan

## Problem

Issue #1637 (`khurram-uworx/Nivara`, OPEN) is the final Wave 6 validation/closeout for `docs/plan/REFACTORING.md` after Wave 5 merged (PR #1664 / #1636). Waves 1-5 and follow-up #1625 are closed. The remaining work is to prove the refactor preserved behavior, confirm structural invariants, and close out tracking without bundling namespace/path cleanup.

## Scope / discipline

- Validation only unless a defect is found.
- Do not start namespace/path cleanup in the same pass unless explicitly scoped (plan calls it out as separate follow-up).
- Keep changes minimal and evidence-based.

## Blast radius

- **Files/components affected (expected):** `docs/TODO.md` (temporary plan), possibly `docs/plan/REFACTORING.md` only if a factual status note is needed; no product code expected.
- **Code areas validated (no intended edits):** `tests/Nivara.Tests/Nivara.Tests.csproj` (ProjectReferences), `samples/Nivara.Samples/Nivara.Samples.csproj` + CLI sample csproj compile include/exclude pattern, promoted helpers (`QwenHelpers`, `QwenToolLoop`, `NivaraTypeSafeLayaMapping`, `QwenTooling`), process-spawning tests (`InferenceCliArgumentTests`, classifier CLI tests).
- **Downstream / risk:** none expected if validation-only; any defect found would expand blast radius and require a scoped fix + review.
- **Tests covering invariants:** `Nivara.Tests.Inference.InferenceCliArgumentTests` (path-based CLI spawn), `Nivara.Tests.Inference.NivaraTypeSafeClientTests`, `Nivara.Tests.Qwen/*`, Samples/Inference/Docs test namespaces.

## Proposed changes (execution steps)

1. **Task 1 — Run plan validation gates (evidence capture).**
   - Build: `dotnet build Nivara.slnx -c Release`.
   - Format gate: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
   - Docs gates (safety check, docs touched during refactor waves): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
   - Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Samples|FullyQualifiedName~Qwen|FullyQualifiedName~Inference"`.
   - Run additional targeted suites affected by promoted helpers if gaps appear (classifier/benchstats/type-safe/tokenize/sampling/parser) — only as needed.

2. **Task 2 — Confirm plan invariants (static + test evidence).**
   - Confirm `Nivara.Tests.csproj` has no compile-time ProjectReferences to `NivaraChat`/`NivaraClassifier`/`NivaraInference`.
   - Confirm process-spawning CLI tests still work by path (covered by Inference CLI tests; no compile-time dependency).
   - Confirm promoted code kept namespaces/paths stable where plan required (linked compile ownership pattern).
   - Confirm no duplicate compile-owned files/types remain across CLI and sample projects.
   - Identify residual cleanup (namespace/path cleanup) as follow-up only, not bundled.

3. **Task 3 — Close out tracking.**
   - Record gate results in PR description / PR comment.
   - Confirm `docs/plan/REFACTORING.md` reflects reality or add a minimal factual status note/follow-up issue (no silent stale state). Prefer minimal note only if needed; avoid namespace/path cleanup.
   - Closeout note for #1637 to be posted via PR/issue workflow (human-confirmed push/PR already requested).

## Verification steps

- [ ] `dotnet build Nivara.slnx -c Release` passes.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` passes.
- [ ] Docs namespace tests pass (`FullyQualifiedName~Nivara.Tests.Docs`).
- [ ] Targeted tests pass (`FullyQualifiedName~Samples|FullyQualifiedName~Qwen|FullyQualifiedName~Inference`).
- [ ] Static invariants confirmed (csproj refs, compile include/exclude pattern, no duplicate compile ownership).
- [ ] Branch review (G2): whole-branch review + review against this TODO before deleting TODO.

## Planned commit list

1. `docs: plan issue #1637 wave 6 validation in TODO.md`
2. (only if needed) `docs: record wave 6 refactor closeout status` (minimal, no namespace/path cleanup)
3. `docs: remove TODO.md — plan executed` (only after G2 passes)

## GitHub issues log

- [ ] #1637 — Wave 6 validation/closeout (this task). No new deferred issues identified during planning; create immediately if discovered during execution.

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log.

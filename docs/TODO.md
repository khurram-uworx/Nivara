# TODO: Silk release checklist + draft release-notes (issue #1571)

## Problem
Issue #1571 (“Silk release checklist and release-notes support statement”) asks for a usable Silk release checklist and a drafted release-notes support statement that match the parity matrix and known limits, without duplicating the canonical per-claim evidence bundle template.

## Scope (from #1571)
- Add a checklist (in `docs/plan/SILK-CPU-PARITY.md` or a dedicated `docs/SILK-RELEASE-CHECKLIST.md` linked from it) covering: matrix published, claimed rows have evidence, #1548 and blocking TODOs resolved or excluded, benchmarks/evidence captured per plan, CLI/sample inventory complete, “no silent CPU fallback” verified for in-scope `--silk` paths, docs consistent.
- Draft release-notes wording: “Silk support in vX.Y.Z” listing supported models/modes/precisions/training workflows and linking to parity matrix + limitations (honest about hardware/driver assumptions).
- Verify links and that the matrix is the single source of truth referenced.
- Update `docs/plan/SILK-CPU-PARITY.md` with final issue states/links if needed.

Constraints: packaging/communication only; no new product features.

## Proposed changes
1. **`docs/plan/SILK-CPU-PARITY.md`**
   - Add a new section near the end (e.g. after “References”) titled: `## Silk release checklist (driver) — #1571`.
   - Include a checkbox-style checklist covering all required items from #1571, and explicitly state: per-claim metadata is canonical in `docs/SILK-PARITY-EVIDENCE.md` (“Release-claim evidence bundle template (canonical)”) — do not duplicate.
   - Add a subsection `### Draft release-notes support statement (template)` with the drafted “Silk support in vX.Y.Z…” text, pointing to `docs/SILK-PARITY.md` as single source of truth and to key docs (`SILK.md`, `ACCELERATION.md`, model docs linked from the matrix).
   - Ensure SILK-PARITY-09 row note remains consistent (already references the canonical template).
2. **No new file by default** (prefer in-place in the plan doc). If needed later, can create `docs/SILK-RELEASE-CHECKLIST.md` and link it — but plan starts with in-place edit.
3. **Docs link sanity check**: skim links added/mentioned (relative links) for correctness.

## Verification steps
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (repo rule when touching docs contextually; run before PR)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs namespace tests)
- Manual review: checklist matches #1571 acceptance criteria; draft text matches `docs/SILK-PARITY.md` status language (no overclaim).

## Blast radius
- Docs only: `docs/plan/SILK-CPU-PARITY.md` (primary). Possibly no other files.
- Downstream: anyone following the plan doc for release packaging will use the new checklist/draft; references point to existing docs (`SILK-PARITY.md`, `SILK-PARITY-EVIDENCE.md`).
- Tests affected: Docs tests (DocsCoveragePins/citation/snippet gates) may be sensitive if we add/remove docs files or change citation counts — we are only editing an existing file, so counts should not change. Still run the Docs filter.

## Planned commits
1. `docs: plan Silk release checklist and notes for #1571`
2. `docs: add Silk release checklist and draft release notes to plan (#1571)`

## GitHub issues log
- [ ] #1571 — Silk release checklist and release-notes support statement (this work)

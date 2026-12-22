# Plan: repair SILK-PARITY.md structure (issue #1874)

## GitHub issues log

- [ ] #1874 — `docs: restore SILK-PARITY.md contract structure mangled by PR #1867` (structural mangling confirmed still present; original baseline-restore recipe is stale because 20 commits landed on top; this plan repairs in place on current content).

## Problem

Commit `3ee63b1b` ("Silk Parity", PR #1867) mangled `docs/SILK-PARITY.md` (the published Silk CPU/parity contract): headings glued to prose/table rows, tables not rendering, empty link text `[](...)`, and the CLI/sample coverage inventory heading/intro lost. 20 subsequent commits revised content substantively, so restoring `3ee63b1b^` would discard legitimate work. Structural damage remains.

Evidence (current file):
- Only 3 real `##` headings remain (`Inference parity` mangled, `Known residuals`, `References`); baseline had 9 `##` + 6 `###`.
- Glued headings: `## Parity axes (contract)`, `## Status labels`, `## Non-goals / out-of-scope (explicit)`, `## Sample knob parity contract`, `## Training parity`, `## How to use this matrix` (all concatenated onto previous lines/rows).
- `## CLI/sample coverage inventory (#1563)` heading and its intro prose missing; `### NivaraInference` heading missing; `### NivaraFineTuning` heading/prose/table header glued to previous table row.
- Inference parity heading glued to table header (line 32); training parity heading glued to last inference-table row (line 44).
- 56 empty markdown links `[](https://github.com/khurram-uworx/Nivara/issues/N)`.
- Stray leading space before TinyShakespeare table header breaks that table.

## Proposed changes (in place, no baseline restore)

1. **Unglue/split structure (top-to-bottom, manual):**
   - Split line 1 into `# Silk parity matrix (source of truth)` + intro paragraph + 4-bullet list.
   - Break out `## Parity axes (contract)`, `## Status labels`, `## Non-goals / out-of-scope (explicit)`, `## Sample knob parity contract` onto their own heading lines with proper list formatting.
   - Split line 32 into `## Inference parity (seeded from current codebase surfaces)` heading + prose + blank line + table header + separator.
   - Split line 44 blob: end inference table row cleanly, add `## Training parity (seeded from current codebase surfaces)` + table header/separator.
   - Split line 51 mega-blob: end training table row cleanly, add `## CLI/sample coverage inventory (#1563)` heading + restored intro prose (status-vocabulary mapping / evidence rule / automated contract gate note) verified still accurate against current code/gates, add `### NivaraInference (\`samples/NivaraInference\`)` + Sources/notes prose + table header/separator.
   - Split line 66: end NivaraInference inventory row cleanly, add `### NivaraFineTuning (\`samples/NivaraFineTuning\`)` + prose + table header/separator.
   - Fix stray leading space before TinyShakespeare table header.
   - Split `## How to use this matrix` off the end of the Library analytics table row.

2. **Repair empty link text (mechanical):** replace `[](https://github.com/khurram-uworx/Nivara/issues/<N>)` with `[#<N>](https://github.com/khurram-uworx/Nivara/issues/<N>)` (all occurrences; verify no non-issue empty links).

3. **No content/claim changes:** keep all current rows, statuses, issue refs, and notes added after 3ee63b1b. No new fenced C# blocks. No file add/remove.

## Blast radius

- `docs/SILK-PARITY.md` only (markdown structure/whitespace/link-text repair).
- No source code changes. No API changes. No `DocsCoveragePins` count change expected (same file, same citations/refs; only link display text changes inside existing URLs).
- Gates that exercise this doc: `tests/Nivara.Tests/Docs/*` (citation/reference/snippet/ADR/index coverage) and `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (contract tokens/section content). Both are CI-safe.

## Verification

- `grep -n "^## \|^### " docs/SILK-PARITY.md` — headings restored (axes, status, non-goals, sample-knob, inference, training, CLI inventory, NivaraInference, NivaraFineTuning, NivaraChat, TinyShakespeare, Other samples, Library analytics, How to use, Known residuals, References).
- `grep -c "\[\](" docs/SILK-PARITY.md` -> 0.
- `git diff --word-diff -- docs/SILK-PARITY.md` review: structural + link-text only; key current rows still present.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (targeted; ask-before-run satisfied by user request to test PR plan)
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"`

## Planned commits

1. `docs: plan SILK-PARITY.md structural repair in TODO.md` (this file)
2. `docs: repair SILK-PARITY.md structure mangled by 3ee63b1b` (in-place structural repair + empty-link fix)
3. `docs: remove TODO.md — plan executed` (after G2 review clears)

## Notes / decisions

- Judgment call (defaulted, low-risk): re-add the missing `## CLI/sample coverage inventory` intro prose (status vocabulary mapping / evidence rule / automated contract gate note) using baseline wording verified still accurate. This restores readability/contract context dropped by mangling; no stale claims.
- #1874 original recipe (restore from `3ee63b1b^`) is intentionally not followed; 20 commits of real content landed after it.
- If repair exposes a need for a structural doc gate (headings/table/link-text), capture as a follow-up issue (do not scope-creep into this repair).

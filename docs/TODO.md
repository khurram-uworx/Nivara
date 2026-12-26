# Close the remaining doc-gate gaps

The compile stays `ReleaseReadiness`. It runs once a day, not on every push. `adr/`, `plan/`, and real `release/` markdown paths become references. Placeholders do not.

## GitHub issues log

None yet. As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

1. `AGENTS.md` says `EveryGatedBlock_CompilesWithoutErrors` stays in the filtered PR suite. It does not. The fixture is `ReleaseReadiness`, and that workflow is `workflow_dispatch` only. The human decided: keep the compile there, and schedule the workflow once every 24 hours.
2. `adr/`, `plan/`, and `release/` markdown paths are still not references. A wrong relative ADR link and a backtick that names a file in the wrong folder stay green. `release/vX.Y.Z/` is a template token, not a missing file.

## Decision (human)

Keep the snippet compile in Release Readiness. Schedule `.github/workflows/release-readiness.yml` once a day. Do not move the compile into the PR filter.

## Proposed changes

1. Add `schedule: cron: "0 6 * * *"` (06:00 UTC) beside `workflow_dispatch`. Scheduled workflows run from the default branch only, so this takes effect after merge. Say that in the workflow comment and in `tests/README.md`.
2. Rewrite the `AGENTS.md` snippet-gate paragraph so it no longer claims the compile is in the filtered suite. It stays `ReleaseReadiness`, runs on the daily job and on CD, and a green PR CI run does not compile the fences. The inventory count still does.
3. Count `adr/`, `plan/`, and `release/` markdown paths. A link target resolves only relative to the containing document, so `](../adr/001-....md)` from `docs/AUTODIFF.md` fails. A backtick may also resolve under `docs/`. Do not match a path that contains `vX.Y.Z`.
4. Fix the references that are wrong, do not tolerate them:
   - `docs/AUTODIFF.md` link `../adr/001-autodiff-nonnullable-domain.md` becomes `adr/001-autodiff-nonnullable-domain.md`.
   - Backticks of `release/vCurrent/embeddinggemma2-inference.md` become `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md`, which exists.
5. Three prescribed staging names have no file yet (`release/vCurrent/bert-inference.md`, `laya-inference.md`, `modernbert-inference.md`). Tolerate those exact targets, with the existing allowlist test so the entry rots when the file appears. Do not invent empty evidence files.
6. Set `ExpectedDocumentReferenceCount` from the extractor. Extend the arithmetic. Do not touch the other pins unless they move.

## Blast radius

- `.github/workflows/release-readiness.yml`, `AGENTS.md`, `tests/README.md`.
- `DocReferences.cs`, `DocsCoveragePins.cs`, `docs/AUTODIFF.md`, the embeddinggemma2 backticks, the tolerance list.
- No production code, no public API. The compile stays out of the PR job. The daily job is the new cost, and only after merge to `main`.

## Grounding (G1)

Cleared. No plan amendment except the minute.

Microsoft Learn and [GitHub's schedule event](https://docs.github.com/en/actions/using-workflows/events-that-trigger-workflows#schedule): cron is UTC, quote the string, and the shortest interval is 5 minutes. The start of every hour is a high-load slot and queued jobs may be dropped. Use `17 6 * * *` (06:17 UTC), not `0 6`. A schedule runs only from the default branch, and only after the workflow file is on that branch. `workflow_dispatch` stays.

## Verification

The human already asked for the PR to be updated, which includes the targeted Docs run. After the extractor change, run `FullyQualifiedName~Nivara.Tests.Docs` in Release and set the pin from that count if the estimate is off. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before pushing.

## Planned commits

1. `docs: plan the remaining doc-gate gaps in TODO.md` (this file).
2. `ci: run Release Readiness once a day` (workflow, `AGENTS.md`, `tests/README.md`).
3. `test: resolve adr, plan, and release markdown paths` (extractor, link fixes, pin, tolerance).
4. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

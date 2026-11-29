# TODO — #1515 Keep regen_perf_table.py correct and in sync

## Problem

Issue #1515 reports release-retro 1.5.2 defects in `regen_perf_table.py` copies (dropped headers, wrong `Δ%` vs shifted Prev, missing new scenarios) and subsequent fixes. The code defects were fixed in `f8e1db46`, but three identical copies remain:

- `samples/NivaraInference/Python/regen_perf_table.py` (canonical per existing docs)
- `samples/NivaraIncident/Python/regen_perf_table.py`
- `samples/NivaraFineTuning/Python/regen_perf_table.py`

Copies create drift risk and are misleading because NivaraIncident/NivaraFineTuning perf READMEs currently use different table schemas than the script's hardcoded 6-column core-perf schema (`Scenario | Prev | Current | Δ% | B/op | gen0/op`, JSON `results[].{name,opsPerSec,bytesPerOp,gen0PerOp}`). Docs point in multiple directions and sample READMEs have no regeneration clue.

## Decisions (confirmed with human)

- Consolidate to one canonical script at `release/regen_perf_table.py`; delete sample copies (reduce pollution).
- Add a brief regeneration clue in sample READMEs; agents can pick it up.
- Add a short comment/summary/overview in the first lines of `release/regen_perf_table.py` describing what it does.
- Document a `release/vCurrent` staging workflow: iterate benchmark captures in `release/vCurrent/`, promote to `release/vX.Y.Z/` when ready/releasing, regenerate perf tables from the chosen versioned artefact. Document in AGENTS.md (brief agent-facing note) and in RELEASING/release docs (authoritative detail).

## Proposed changes

### 1. Canonical script in `release/`

- Move `samples/NivaraInference/Python/regen_perf_table.py` to `release/regen_perf_table.py`.
- Add a top-of-file summary comment block covering:
  - purpose: regenerate README benchmark results table between `<!--hidden-start-->` / `<!--hidden-end-->` markers from a captured perf JSON;
  - supported schema: 6-column `Scenario | Prev | Current | Δ% | B/op | gen0/op`; JSON `results[].{name,opsPerSec,bytesPerOp,gen0PerOp}`;
  - behavior: preserve header/separator, shift old Current to Prev, compute Δ% against shifted Prev, append new scenarios with `Prev=—, Δ%=—`, write `.bak`;
  - workflow: wrap with `release/wrap-table.py` -> regen -> review `.bak` -> update recording/machine line -> remove markers.
- Keep script behavior unchanged except path/doc updates in usage/docstring.

### 2. Delete sample copies

- `git rm samples/NivaraInference/Python/regen_perf_table.py` (moved)
- `git rm samples/NivaraIncident/Python/regen_perf_table.py`
- `git rm samples/NivaraFineTuning/Python/regen_perf_table.py`

### 3. Update release/docs references

- `RELEASING.md`: replace per-sample copy/canonical-template language with `release/regen_perf_table.py`; document supported schema and schema-divergence rule; add `release/vCurrent` staging workflow (mutable staging, not canonical release evidence; promote to `release/vX.Y.Z/` before release; never overwrite prior versioned release folders).
- `release/README.md`: list `regen_perf_table.py` as a helper script; fix awkward regen path example; document `vCurrent` staging convention and that `run-benchmarks.cmd Current` targets `release\vCurrent\`.
- Grep for old paths (`samples/*/Python/regen_perf_table.py`, old regen path examples) and update all references.

### 4. Sample README clues

Add a brief "Regenerating benchmark tables" / Release Benchmark note in:

- `samples/NivaraInference/README.md`
- `samples/NivaraIncident/README.md`
- `samples/NivaraFineTuning/README.md`

Each note should point to `release/wrap-table.py` + `release/regen_perf_table.py` and `RELEASING.md` / `release/README.md`. Note that the canonical script supports the 6-column core-perf schema; tables with different schemas need a schema-specific regenerator.

### 5. AGENTS.md note

Add a brief agent-facing note documenting `release/vCurrent` as mutable in-repo benchmark staging (overwrite allowed), with promotion to `release/vX.Y.Z/` as immutable canonical evidence before release. Keep RELEASING authoritative.

## Blast radius

- **New/moved file:** `release/regen_perf_table.py` - release tooling only, no runtime/library impact.
- **Deleted files:** three sample Python scripts - no code imports; only docs/release workflow references.
- **Docs:** `RELEASING.md`, `release/README.md`, `samples/NivaraInference/README.md`, `samples/NivaraIncident/README.md`, `samples/NivaraFineTuning/README.md`, `AGENTS.md`. `release/` is excluded from widened doc-reference/citation scan (AGENTS.md says `release/` excluded; intentional coverage reduction #1508). Sample READMEs are outside `docs/*.md` coverage pins.
- **DocsCoveragePins:** no `docs/*.md` added/removed, no citations added/removed; unlikely to require pin changes. Verify during G2.
- **Tests:** no C# production/test code changes expected. Any check should be targeted (script smoke check if added) and require human confirmation before long-running commands.

## Verification steps

- `git grep -n "samples/.*/Python/regen_perf_table.py\|regen_perf_table.py"` - confirm no stale old-path references remain except intentional historical/changelog context if any.
- `python release/regen_perf_table.py --help` (or equivalent smoke) to confirm script runs.
- Optional smoke test with a temp markdown+json fixture: header preserved, old Current shifted to Prev, Δ% against shifted Prev, new scenario appended, `.bak` written. Ask before running anything long/unusual; this is fast/local.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` if no C# touched should be clean; still run before push/PR per AGENTS.md.
- Review DocsCoveragePins / docs coverage tests impact: expect none; confirm with targeted reasoning and, if needed, `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` only with human confirmation.
- Branch review (G2): whole-branch review + review against this TODO.

## Planned commits

1. `docs: plan #1515 regen perf table consolidation in TODO.md`
2. `refactor: move regen perf table script to release/`
3. `docs: update release and sample regen perf table workflow`
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1515 — Keep regen_perf_table.py (and copies) correct and in sync (this plan)

Reminder: as each task executes, if I find deferred work or a concern outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory or wait until plan end.

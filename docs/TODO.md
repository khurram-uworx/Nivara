# Plan: align compose leg map with benchmark runner (#2067)

## GitHub issues log

- [ ] #2067 — Compose leg map is behind the benchmark runner (`incident-silk` missing; waived legs drop present evidence)

## Problem

`release/compose-benchmarks.py` owns `LEG_ORDER` / `OWNED_ARTIFACTS` independently of `release/run-benchmarks.cmd`. The runner has 11 legs including `incident-silk` (`nivaraincident-silk.txt`); compose has 10 and rejects `--allow-missing incident-silk` as an unknown leg (exit 2). Separately, `leg_complete()` requires all owned artefacts of a leg, so a baseline with 5 of the 6 `pytorch-refs` files makes the leg `MISSING`/`WAIVED_MISSING` and `copy_leg_artifacts()` (only called for `FRESH`/`CARRIED`) drops the five present files. v1.5.9 had to hand-copy them after compose (`release/v1.5.9/RELEASE-REVIEW.md`).

Acceptance from #2067:
1. Compose knows every runner leg, including `incident-silk`.
2. A baseline with a subset of a leg's owned files is either copied with the missing names recorded, or the waiver path copies the files that exist; present evidence is not dropped, and `PASS` / `PASS_COMPOSED` is not forged.

## Proposed changes

1. **Leg map alignment** in `release/compose-benchmarks.py`:
   - Insert `incident-silk` after `incident` in `LEG_ORDER` and add `"incident-silk": ["nivaraincident-silk.txt"]` to `OWNED_ARTIFACTS`, matching runner dispatch order (`run-benchmarks.cmd:174-184`) and artefact ownership (`:335`, `:360`, `:417-422`). Keep `DEFAULT_REQUIRED = ["core", "incident"]` (runner marks `incident-silk` as `applicable`, not required).
   - Add a startup leg-map guard that parses `call :maybe_run_leg <leg> <class>` and `:leg_artifacts_complete` / `:prepare_leg` lines from `release/run-benchmarks.cmd` and verifies that `LEG_ORDER` and `OWNED_ARTIFACTS` match. On drift, print the differing legs/artefacts and return 2 rather than silently dropping a runner leg. This fixes the root cause (two hand-maintained maps) rather than only the current missing entry.

2. **Waiver path copies present evidence** in `release/compose-benchmarks.py`:
   - Complete legs keep the existing whole-leg `FRESH` / `CARRIED` semantics (one source, no file mixing).
   - When a leg is explicitly waived (`--allow-missing <leg>`) and is not fresh/carried complete, gather per-file source for every owned artefact that exists and is non-empty: prefer `--from` unless `must_be_fresh` forbids baseline carry (then only `--from` files are eligible). Copy those present files to the target, record `present`, `copied_files` (name → source), and `missing` (owned names not copied) in the manifest and summary. Status stays `WAIVED_MISSING` — no new `CARRIED_PARTIAL` status (rejected for v1.5.9) and no `CARRIED`/`FRESH` claim for an incomplete leg.
   - Do not forge `PASS` / `PASS_COMPOSED`: `status.txt` / `overall` still follow the documented contract (`PASS_COMPOSED` only when `missing_count == 0`, i.e. no required/unwaived leg missing), with `waived_missing` count and the missing/copied file names explicitly recorded in manifest and summary. `benchmark-manifest.json` schema stays `nivara.benchmark-compose/v1` with additive fields only.

3. **Docs / test updates**:
   - Update `release/README.md` composition rules: list `incident-silk`, replace "files are never mixed within a leg" with the FRESH/CARRIED whole-leg vs waived partial-copy contract, and document that waiver keeps `WAIVED_MISSING` + missing names.
   - Add `release/test_compose_benchmarks.py` (Python `unittest`, no new NuGet dependency) pinning:
     - runner leg-map guard matches `run-benchmarks.cmd` and detects an injected drift;
     - `--allow-missing incident-silk` is recognized (not exit 2) and missing leg is waived without forging `PASS_COMPOSED` when required;
     - 5/6 `pytorch-refs` baseline under `--allow-missing pytorch-refs` copies the five present files, records `pytorch-distilbert-sst.txt` as missing, and never writes `PASS`/`PASS_COMPOSED` for an incomplete *required* leg;
     - `--require-fresh` still blocks baseline carry;
     - complete `FRESH`/`CARRIED` legs still copy whole from one source.
   - DocsCoveragePins: verify via `DocsCoverageTests`; `release/` is excluded from the doc reference/citation scan, so no pin revision is expected.

## Verification

- `python -m unittest discover -s release -p "test_*.py" -v` (new compose tests)
- `python release/compose-benchmarks.py --target 1.5.9-check --from <fixture> --baseline <fixture> --dry-run --allow-missing incident-silk,pytorch-refs` against fixture folders (covered by tests)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (pins + snippet gate)
- Review `git diff main...khurram/2067` (G2 against plan and issue acceptance) before push/PR.

## Planned commits

1. `docs: plan compose leg alignment for #2067 in TODO.md`
2. `Add incident-silk to compose leg map and guard against runner drift`
3. `Copy present owned artefacts on waived compose legs and record missing names`
4. `Document compose waiver partial-copy contract and add regression tests`
5. `docs: remove TODO.md — plan executed` (after G2 review)

## Blast radius

Only release tooling: `release/compose-benchmarks.py`, `release/README.md`, and new `release/test_compose_benchmarks.py`. No `src/`, no public API, no `docs/*.md` citations/fences, no NuGet packages. Downstream consumers are release prep commands in `RELEASING.md`, `release/README.md`, and historical `release/vX.Y.Z/RELEASE-REVIEW.md` (read-only history, untouched). Existing composed folders are not rewritten; a re-run of compose with `--force` on v1.5.9 would now copy the five pytorch files under `WAIVED_MISSING` instead of dropping them (an intentional improvement, still non-forging).

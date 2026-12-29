# Plan: #2067 follow-ups on khurram/2067

## GitHub issues log

- [ ] #2067 — Compose leg map is behind the benchmark runner (base fix already on branch/PR #2121; follow-ups folded into the same PR per human direction)

## Follow-ups to address in this PR

1. **CI wiring** — `release/test_compose_benchmarks.py` currently runs only locally. Add a CI step to `.github/workflows/ci.yml` running `python -m unittest discover -s release -p "test_*.py" -v` so compose/runner leg-map drift and waiver regressions fail PR CI.
2. **Strict required-leg waiver policy** — currently `--allow-missing <required-leg>` can still yield `PASS_COMPOSED` with only `WAIVED_MISSING` recorded. Add an explicit `--waive-required` opt-in gate: when any of `--require` is in `--allow-missing`, require `--waive-required` (else exit 2 with the offending legs), and record `waived_required` in manifest, summary, and `status.txt`. Non-required waivers are unchanged.
3. **RELEASING.md contract** — document the compose startup drift guard, waived partial-copy provenance (`copied_files`, `missing`, `waived_copied_files`), and the `--waive-required` gate in `RELEASING.md` alongside `release/README.md`.

## Verification

- `python -m unittest discover -s release -p "test_*.py" -v` (extend tests for `--waive-required` gate and `waived_required` provenance)
- `python release/compose-benchmarks.py --target 1.5.9-check --from vCurrent --baseline v1.5.8 --dry-run --allow-missing incident-silk,pytorch-refs`
- `python release/check-benchmark-rules.py`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (pins + snippet gate)
- Push branch and re-run PR test plan; update PR body and add conclusion/unlock comments reflecting follow-ups.
- G2 branch review against #2067 acceptance and this plan before deleting `docs/TODO.md`.

## Planned commits

1. `docs: plan #2067 follow-ups in TODO.md`
2. `Run release compose unittest in CI`
3. `Gate waived required legs behind --waive-required and record waived_required`
4. `Document compose waiver gating and partial-copy contract in RELEASING.md`
5. `docs: remove TODO.md — follow-up plan executed`

## Blast radius

`.github/workflows/ci.yml` (one new step on PR/push to main), `release/compose-benchmarks.py` (CLI gating for waived required legs only; non-required waivers and complete FRESH/CARRIED legs unchanged), `release/test_compose_benchmarks.py` (new tests), `RELEASING.md` (prose only, outside `docs/` citation scan). No `src/`, no public API, no NuGet packages, no `docs/*.md` citations/fences, so `DocsCoveragePins` should stay unchanged.

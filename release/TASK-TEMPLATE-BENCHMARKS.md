# Benchmark README refresh task template

Use this template when creating a release benchmark-table-refresh GitHub issue (the 1506-like task). It keeps the refresh scope explicit, auditable, and deterministic.

## How to use

1. Replace placeholders: `<X.Y.Z>`, `<YYYY-MM-DD>`, `<machine>`, `<owner>`, `<issue-url>`.
2. Confirm `release/v<X.Y.Z>/` contains the benchmark artefacts, `run-summary.txt`, and `status.txt` (`PASS` for a full runner pass, or `PASS_COMPOSED` for a valid composed evidence set). Missing `status.txt` or a non-zero runner exit means the run is incomplete; follow the recovery/composition procedure before refreshing tables.
3. Create the issue: `gh issue create --repo khurram-uworx/Nivara --title "[release v<X.Y.Z>] Refresh benchmark README tables from release/v<X.Y.Z> artefacts" --body-file <temp-body>.md`.
4. Link the issue from the release PR. Close it only when every inventory table is refreshed from committed artefacts or explicitly carried/blocked with reason.

## Issue body template

```md
## Goal

Refresh benchmark README tables once using committed artefacts from `release/v<X.Y.Z>/`. This is a data refresh, not a benchmark rerun on a non-comparable machine.

## Rules

- Source of truth: committed files under `release/v<X.Y.Z>/` only.
- No fabricated numbers. No cross-machine/cross-session ratio recomputation.
- Any carried/cross-session/cross-machine number must be marked `—` or `(carried)` and MUST NOT have a computed ratio/Δ% against a different session/machine. State the caveat in the table footnote and in this issue.
- If data is unavailable, **skip that table/row**, leave existing values, add an explicit carried/not-refreshed reason with date/cause, and record it here.
- Do not defer refresh as the normal path; incomplete refresh means release prep incomplete unless an explicit maintainer waiver is recorded.
- Do not run benchmarks on a different/older/non-comparable machine. If captures are missing, run them later on the original benchmark machine and update this issue.
- **Runner/composition contract:** `run-benchmarks.cmd` writes `status.txt` as `PASS` only on full success. `release/compose-benchmarks.py` may compose fresh + carried leg artefacts and writes `status.txt` as `PASS_COMPOSED` only when required/unwaived legs are present, with `benchmark-manifest.json` recording per-leg provenance. Missing `status.txt` or non-zero runner exit means failed/incomplete. Use `run-summary.txt`/manifest to identify missing/carried legs. Recovery: rerun legs (`--only-missing`/`--legs`) or compose with an explicit baseline + waiver; do not overwrite unrelated artefacts; regenerate/copy only selected leg-owned artefacts. If a required leg remains unfetched, record gap/reason/owner/follow-up in this issue and the release PR.

## Artefacts

- [ ] `release/v<X.Y.Z>/status.txt` (`PASS` or `PASS_COMPOSED`; missing = failed/incomplete)
- [ ] `release/v<X.Y.Z>/run-summary.txt`
- [ ] `release/v<X.Y.Z>/benchmark-manifest.json` (required for composed/carry-forward runs)
- [ ] `release/v<X.Y.Z>/nivara-perf.json`
- [ ] `release/v<X.Y.Z>/nivaraincident.txt`
- [ ] `release/v<X.Y.Z>/nivaraincident-1m-nivara.txt` (if 1M dataset available)
- [ ] `release/v<X.Y.Z>/nivaraincident-1m-polars.txt` (if Python/Polars + 1M dataset available)
- [ ] `release/v<X.Y.Z>/nivarainference-cpu.txt`
- [ ] `release/v<X.Y.Z>/nivarainference-silk.txt`
- [ ] `release/v<X.Y.Z>/nivarainference-blas.txt`
- [ ] `release/v<X.Y.Z>/nivarafinetuning.txt`
- [ ] PyTorch refs present as needed (`pytorch-*.txt`)
- [ ] Any missing artefact listed below with owner/reason and recovery command used

## Table inventory

| Area | File | Table/section | Source artefact(s) | Status | Notes |
|---|---|---|---|---|---|
| Core perf | `tests/Nivara.PerformanceTests/README.md` | `## Results` | `nivara-perf.json` | pending | Roll Current->Prev, set Current from vX.Y.Z, recompute Δ%, update B/op/gen0, recording line |
| Incident | `samples/NivaraIncident/README.md` | Nivara-only analysis timings | `nivaraincident.txt` | pending | Roll Current->Prev, update medians/Ratio/Δ%/recording |
| Incident | `samples/NivaraIncident/README.md` | Nivara vs Polars | Polars capture + Nivara same-basis capture | pending | Skip/carry if no same-basis Polars artefact; no cross-basis ratios |
| Inference | `samples/NivaraInference/README.md` | OpenBLAS settings/end-to-end + main perf table | `nivarainference-*.txt`, `pytorch-*.txt` | pending | Refresh available rows; keep `(carried)` with reason for missing captures; update footnote to vX.Y.Z artefacts |
| FineTuning | `samples/NivaraFineTuning/BERT-TUNING.md` | Main benchmark table | `nivarafinetuning.txt` | pending | Refresh measured ms/batch and slowdowns; update recording line |
| FineTuning | `samples/NivaraFineTuning/BERT-TUNING.md` | Estimated full-run table | derived from refreshed main table | pending | Recompute estimates from refreshed measurements; keep disclaimer |
| FineTuning | `samples/NivaraFineTuning/BERT-TUNING.md` | Paired CPU vs Silk #1003 B=2/4/8 | dedicated paired capture if present | pending | Skip/carry with reason if not in artefact; no fabricated matrix |

## Missing data / carry-forward

| Table/row | Reason | Artefact missing | To be captured on | Owner |
|---|---|---|---|---|
| <table/row> | <why unavailable> | <file/command> | original benchmark machine | <owner> |

## Verification

- [ ] Every refreshed number traces to a `release/v<X.Y.Z>/` artefact.
- [ ] Carried/skipped rows have explicit reason/date.
- [ ] Δ%, ratios, slowdowns, derived estimates recomputed.
- [ ] No cross-machine/cross-session ratios; carried rows marked `—`/`(carried)` with caveat and no computed ratio/Δ%.
- [ ] `python release/check-benchmark-rules.py` passes (or any violation explained/waived).
- [ ] `git diff --check` clean.
- [ ] Docs coverage/pins checked if docs/release files affect gates.
- [ ] PR links this issue and includes artefact paths.

## PR test plan

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (if doc/code formatting scope requires)
- [ ] Targeted doc/gate tests as needed
- [ ] Manual markdown/table rendering sanity check
```

## Notes

- Release retrospective/review belongs in `release/v<X.Y.Z>/RELEASE-REVIEW.md`, not `docs/`.
- If `release/run-benchmarks.cmd` is missing a capture needed by a table, fix the runner in the same release-prep cycle and note it in the issue/PR.
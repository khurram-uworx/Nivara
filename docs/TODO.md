# Plan: Issue #1614 — refresh benchmark README tables from `release/v1.5.5/` artefacts

## Problem

Issue [#1614](https://github.com/khurram-uworx/Nivara/issues/1614) (`[release v1.5.5] Refresh benchmark README tables from release/v1.5.5 artefacts`) asks to refresh benchmark README tables from committed artefacts under `release/v1.5.5/`. This is a data refresh, not a benchmark rerun on a non-comparable machine.

Release prep for v1.5.5 was partially completed on `release/v1.5.5` (merged via PR #1616, prep commit `8793e331` per issue). `release/v1.5.5/RELEASE-REVIEW.md` records: benchmark run manually terminated; `status.txt` missing; core perf and NivaraIncident refreshed; inference/fine-tuning README refresh intentionally skipped by maintainer decision; follow-up tracked in #1614/#1615.

## Rules (from issue, binding)

- Source of truth: committed files under `release/v1.5.5/` only.
- No fabricated numbers. No cross-machine/cross-session ratio recomputation.
- Any carried/cross-session/cross-machine number must be marked `—` or `(carried)` and MUST NOT have a computed ratio/Δ% against a different session/machine. State caveat in table footnote and in this issue.
- If data unavailable, **skip that table/row**, leave existing values, add explicit carried/not-refreshed reason with date/cause, and record it here/issue.
- Do not defer refresh as normal path; incomplete refresh means release prep incomplete unless an explicit maintainer waiver is recorded.
- Do not run benchmarks on a different/older/non-comparable machine.
- Runner contract: `status.txt` written only on full success. Missing `status.txt` or non-zero runner exit means failed/incomplete. Recovery: `run-benchmarks.cmd 1.5.5 --only-missing` or `--legs ...`; do not overwrite unrelated artefacts.

## Artefact inventory (`release/v1.5.5/`)

Present:
- `nivara-perf.json`, `core.txt`
- `nivaraincident.txt`, `nivaraincident-1m-nivara.txt`, `nivaraincident-1m-polars.txt`
- `nivarainference-cpu.txt`, `nivarainference-silk.txt`, `nivarainference-blas.txt`
- `run-summary.txt`, `filtered-suite.txt/.trx`, `RELEASE-REVIEW.md`

Missing/incomplete:
- `status.txt` **missing** (incomplete run by contract).
- `nivarafinetuning.txt` **missing**.
- `pytorch-*.txt` **missing**.
- `run-summary.txt`: `core`, `incident`, `incident-1m-nivara`, `incident-1m-polars`, `inference-cpu`, `inference-silk` = PASS. `inference-blas` has commands with `rc=0` but no leg `result=PASS/FAIL` (ends after `inference-blas-laya` command) — **incomplete**. No `pytorch-refs` or `finetuning` legs recorded.
- `nivarainference-blas.txt` ends mid-capture: Laya has choice2/choice13 only, missing score4/noul and overall median summary row; no leg PASS in run-summary.

Machine context from run-summary: `THINKPAD`, `Intel64 Family 6 Model 197 Stepping 2, GenuineIntel`, 2026-12-02/03 UTC timestamps. Same machine class as prior v1.5.4 captures (Intel Core Ultra 7 255H, 16 logical processors) — same-machine, but different session/date.

## Proposed changes

### 1) Core perf — `tests/Nivara.PerformanceTests/README.md` (`## Results`)

**Status:** Already refreshed in `3afdb186` from `release/v1.5.5/nivara-perf.json`. Verify numbers/recording line match artefact; confirm Δ%/B/op/gen0 unchanged as expected; no row fabrication. Keep as-is unless verification finds drift.

**Blast radius:** doc-only, one table.

### 2) Incident Nivara-only — `samples/NivaraIncident/README.md`

**Status:** Already refreshed in `3afdb186` from `release/v1.5.5/nivaraincident.txt`. Prev set to `—` due to setup change (1 iter vs 5 median) — compliant (no cross-setup ratio). Verify.

### 3) Incident Nivara vs Polars — `samples/NivaraIncident/README.md`

**Status:** Already refreshed in `3afdb186` from `release/v1.5.5/nivaraincident-1m-nivara.txt` + `nivaraincident-1m-polars.txt`. Same-session 1M capture. Verify.

### 4) Inference — `samples/NivaraInference/README.md`

**Target sections:** "OpenBLAS settings/end-to-end + main perf table" (issue table). Also covers the "OpenBLAS acceleration (opt-in)" small settings table and end-to-end BLAS table above Performance benchmarks, plus footnote/sources.

**Available v1.5.5 data:**

CPU (`nivarainference-cpu.txt`):
- MobileNetV2: avg 561.1 ms (min 418.5, max 874.8)
- ResNet-18: avg 112.9 ms (min 100.5, max 138.0)
- MiniLM: avg 118.6 ms (min 50, max 172)
- DistilBERT: avg 268.3 ms (min 164, max 336)
- DistilBERT SST-2: avg 278.9 ms (min 199, max 317), NEGATIVE 99.3%
- SmolLM BF16 storage/F32 compute: median 1373 ms (32 tok, 23.31 tok/s, prefill 81 ms, decode 1292 ms, 24.77 tok/s)
- SmolLM F32: median 804 ms (32 tok, 39.80 tok/s, prefill 108 ms, decode 696 ms, 45.98 tok/s)
- SmolLM BF16 compute: median 1714 ms (32 tok, 18.67 tok/s, prefill 113 ms, decode 1601 ms, 19.99 tok/s)
- Qwen tool-call: median 31478 ms for 19 tokens (diagnostic, non-comparable) — not in main table
- Qwen plain: median 5618 ms for 7 tokens (comparable with Silk plain prompt) — not in main table
- ModernBERT: seq128 median 2300.0 ms (min 2237.3), seq256 median 2243.0 ms (min 2227.1)

Silk (`nivarainference-silk.txt`):
- MiniLM: avg 13.1 ms (min 13, max 14)
- DistilBERT: avg 34.5 ms (min 34, max 36)
- DistilBERT SST-2: avg 34.3 ms (min 34, max 36)
- Laya: choice2 1036 ms, choice13 1103 ms, score4 1059 ms, noul 1035 ms (range 1035-1103 ms)
- ModernBERT: seq128 median 224.4 ms, seq512 948.7 ms, seq2048 8689.3 ms, seq4096 27871.8 ms
- Qwen plain: two blocks, medians 936 ms and 878 ms (same protocol/prompt/cap; both in committed artefact — use last/canonical block? **decision needed**)
- SmolLM BF16 (native, Silk): median 1371 ms (32 tok, 23.34 tok/s, prefill 29 ms, decode 1342 ms, 23.85 tok/s)

BLAS (`nivarainference-blas.txt`, leg incomplete in run-summary):
- MiniLM: avg 86.5 ms (2t 1bt)
- DistilBERT: avg 194.0 ms (2t 1bt)
- DistilBERT SST-2: avg 175.1 ms (2t 1bt)
- ModernBERT: seq128 median 1145.6 ms, seq256 1931.4 ms (4t 1bt)
- Laya: choice2 126636 ms, choice13 131639 ms only — **incomplete capture; no score4/noul/overall median**. Carry prior value as `(carried, v1.5.4; v1.5.5 blas leg incomplete)` with no ratio recomputation.

Missing: all `pytorch-*.txt` refs in `release/v1.5.5/`. PyTorch columns and Slowdown columns in main table cannot be refreshed same-session.

**Proposed approach (needs G1/human confirmation):**

- Refresh Nivara CPU/BLAS/Silk measured values from v1.5.5 artefacts where present.
- For rows/cells where PyTorch reference is missing in v1.5.5, mark PyTorch and dependent Slowdown cells as `(carried, v1.5.4)` / `—` with no computed ratio/Δ%. This is required by `release/check-benchmark-rules.py` (carried/cross-session row cannot contain computed ratio/% in non-allowed cells).
- Update OpenBLAS small settings/end-to-end table to v1.5.5 numbers where available; recompute Speedup as managed/BLAS from same v1.5.5 Nivara numbers (same session) — OK.
- Update footnote to cite v1.5.5 artefact files; explicitly state which values/rows are carried from v1.5.4 and why (no pytorch refs, incomplete blas leg for Laya). No cross-session ratio.
- For Laya BLAS main-table value: carry prior `(carried, v1.5.4; v1.5.5 blas leg incomplete, partial choice2/choice13 only in nivarainference-blas.txt)`.
- Keep Qwen footnote accurate; cite v1.5.5 Qwen captures present in cpu/silk files.

**Alternative considered:** carry entire inference main table unchanged. Rejected as default because issue says "Refresh available rows..." and "Do not defer refresh as normal path"; but partial refresh has ratio/carry complexity — needs human confirmation.

### 5) FineTuning — `samples/NivaraFineTuning/BERT-TUNING.md`

**Missing artefacts:** `release/v1.5.5/nivarafinetuning.txt` absent; no pytorch refs; no paired B=2/4/8 capture for v1.5.5.

Proposed:
- **Main benchmark table:** cannot refresh — carry existing values with explicit reason/date/cause (`(carried, v1.5.4; no v1.5.5 nivarafinetuning/pytorch refs; benchmark run manually terminated before finetuning leg)`). Mark slowdowns as carried/no recompute per rule. Add caveat.
- **Estimated full-run table:** "Recompute estimates from refreshed main table" per issue — but main table not refreshed. Carry with explicit reason; do not recompute from stale numbers as if fresh.
- **Paired CPU vs Silk #1003 B=2/4/8:** no v1.5.5 artefact; carry with reason/date.

This requires either explicit maintainer waiver in issue/PR or later capture on original machine. I will record gap in issue comment and PR.

### 6) Release metadata / issue bookkeeping

- Update issue #1614 inventory table statuses/notes via `gh issue comment` (body-file) summarizing what was refreshed/carried/missing, with artefact paths and reasons.
- Do **not** fabricate `status.txt` or missing artefacts.
- Record missing artefacts/gaps with owner/reason/recovery command.

## Blast radius

- Docs only: `tests/Nivara.PerformanceTests/README.md`, `samples/NivaraIncident/README.md`, `samples/NivaraInference/README.md`, `samples/NivaraFineTuning/BERT-TUNING.md`.
- Plan file: `docs/TODO.md` (deleted before PR push/after G2 per skill — but user asked to push/PR; I will follow skill G2 before removal/push).
- No production code, no tests, no public API changes.
- Possible doc-gate impact: adding/removing `docs/*.md` no (none). Citations no. Gated csharp blocks unlikely. `release/` files excluded from widened doc-reference/citation scan by AGENTS note; README changes may not affect DocsCoveragePins. I will verify with `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` and check pins.
- `release/check-benchmark-rules.py` must pass.

## Verification

- [ ] `python release/check-benchmark-rules.py` passes.
- [ ] `git diff --check` clean.
- [ ] Every refreshed number traces to a `release/v1.5.5/` artefact; spot-check key values against files.
- [ ] Carried/skipped rows have explicit reason/date; no cross-session computed ratio/Δ%.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (doc-only change; should be clean, but run).
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (66 tests expected per AGENTS snapshot, but re-measure).
- [ ] Manual markdown/table rendering sanity check.
- [ ] PR test plan from issue: format/doc/gate tests/manual sanity.

## Planned commits

1. `docs: plan issue #1614 benchmark README refresh` — this file.
2. `docs: refresh inference benchmark tables from v1.5.5 artefacts` (if G1 cleared) — NivaraInference README; carried PyTorch/slowdowns where refs missing.
3. `docs: mark finetuning benchmark tables carried for v1.5.5` (if G1 cleared) — BERT-TUNING.md explicit carry/reason/caveat.
4. `docs: record #1614 refresh gaps and verification` — issue comment / any final doc touchups.
5. `docs: remove TODO.md — plan executed` — after G2 clears.

## Decisions / red flags (G1 — human clearance required before implementation)

1. **PyTorch refs missing in `release/v1.5.5/` but Nivara inference artefacts exist.** Refreshing Nivara columns and keeping old PyTorch/slowdowns creates cross-session ratios, which violates issue rules and `check-benchmark-rules.py`. Proposed: refresh Nivara CPU/BLAS/Silk values; mark PyTorch and dependent Slowdown cells as `(carried, v1.5.4; no v1.5.5 pytorch ref)` with no computed ratio; add footnote caveat. **Please confirm this is acceptable**, vs carrying entire inference rows unchanged.
2. **`nivarainference-blas.txt` is incomplete** (Laya cut off at choice2/choice13; run-summary has no inference-blas PASS). Use present MiniLM/DistilBERT/SST2/ModernBERT values (they are in committed artefact) but carry Laya BLAS as incomplete. **Confirm.**
3. **Two Qwen plain-prompt Silk blocks in `nivarainference-silk.txt`** (medians 936 ms and 878 ms, same protocol). Which is canonical for footnote? Proposed: cite both and note the file contains two runs; do not invent a single canonical number beyond what file shows.
4. **Finetuning main/estimated/paired tables cannot be refreshed** — no `nivarafinetuning.txt`, no pytorch refs, no paired capture. Issue says "incomplete refresh means release prep incomplete unless an explicit maintainer waiver is recorded". Proposed: carry with explicit reason/date/cause and caveat; record waiver/gap in issue comment and PR. **Please confirm waiver is acceptable for v1.5.5**, or direct alternate action.
5. **`status.txt` missing / inference-blas incomplete / pytorch-refs+finetuning legs not run.** I will not fabricate. I will document gaps in issue comment and PR and include recovery commands. **Confirm this satisfies the bookkeeping requirement** given manual termination noted in RELEASE-REVIEW.

## GitHub issues log

- [ ] #1614 — this issue (refresh benchmark README tables from release/v1.5.5 artefacts)
- [ ] #1615 — referenced by RELEASE-REVIEW as benchmark-burden follow-up (existing; do not duplicate)
- No new deferred issues identified during planning yet; create immediately if discovered during execution.

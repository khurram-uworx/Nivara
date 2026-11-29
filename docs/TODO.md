# TODO: Complete #1506 benchmark refresh (carried v1.5.4 gaps)

## Problem

Issue #1506 ([10] Refresh all benchmark README tables from committed artefacts in every release (no deferrals)) is **OPEN (REOPENED)**. PR #1517 merged the one-time v1.5.4 refresh and added template/runner fixes, but intentionally carried rows/tables where v1.5.4 artefacts were missing. The author comment (https://github.com/khurram-uworx/Nivara/issues/1506#issuecomment-7190893845) recorded missing captures to be taken on the original benchmark machine. User confirmed **this is that machine**.

## Environment (observed 2026-11-29)

- Windows, .NET 11.0.100, Python 3 + PyTorch 2.13.0+cpu
- Intel(R) Graphics present (iGPU)
- `lib/libopenblas.dll` present
- `samples/data/incident-lab` and `samples/data/benchmark-1m` present
- Model weights present: minilm, distilbert, distilbert_sst, smollm-135m, qwen2.5-0.5b-instruct, modernbert, laya, mobilenet_v2, resnet18 under `samples/data/`
- `release/v1.5.4/status.txt` = `DONE` (not `PASS`); `release/v1.5.4/run-summary.txt` missing

## Carried gaps to close

| # | Gap | Missing artefact / capture | Target README/table |
|---|---|---|---|
| 1 | NivaraIncident Nivara vs Polars 1M | `release/v1.5.4/nivaraincident-1m-nivara-v1.5.4.txt`, `release/v1.5.4/nivaraincident-1m-polars-v1.5.4.txt` (same 1M basis) | `samples/NivaraIncident/README.md` "Nivara vs Polars" table (currently carried, 2026-08-21, #1506 note) |
| 2 | SmolLM F32 Nivara CPU row | Missing `smollm --precision f32 benchmark` in v1.5.4 CPU capture; need Nivara F32 CPU number; PyTorch f32 ref exists (`pytorch-smollm-f32-v1.5.4.txt`) | `samples/NivaraInference/README.md` SmolLM F32 row/footnote (currently carried pair) |
| 3 | MobileNetV2/ResNet-18/DistilBERT SST-2 PyTorch refs | No v1.5.4 PyTorch benchmark artefacts for these rows | `samples/NivaraInference/README.md` PyTorch cells currently carried |
| 4 | BERT-TUNING paired CPU vs Silk #1003 B=2/4/8 matrix | Not present in `nivarafinetuning-v1.5.4.txt`; dedicated paired capture needed | `samples/NivaraFineTuning/BERT-TUNING.md` #1003 matrix (carried) |

## Proposed changes

1. **Capture missing artefacts** (human-run/agent-run per AGENTS benchmark procedure, background, no timeout, output to files). Use canonical runner where it fits; use targeted commands where runner would overwrite unrelated aggregate artefacts unnecessarily.
   - Gap 1: run `incident-1m-nivara` and `incident-1m-polars` legs (or equivalent commands) capturing to `release/v1.5.4/` named files expected by runner.
   - Gap 2: run `dotnet run --project samples/NivaraInference -c Release -- smollm --precision f32 benchmark` and capture to a dedicated artefact file; decide how to represent in v1.5.4 CPU aggregate without blind duplication.
   - Gap 3: run PyTorch benchmark scripts for mobilenet_v2, resnet18, distilbert_sst and capture artefacts; update README cells.
   - Gap 4: capture paired CPU vs Silk B=2/4/8 matrix for BERT-TUNING #1003 if script/capability exists; otherwise record exact gap and keep carried with reason.
2. **Refresh README tables** from newly captured artefacts only. No fabricated numbers; no cross-session/cross-machine ratios. Recompute Δ%/ratios/slowdowns/derived estimates where same-basis data exists.
3. **Update recording/footnote lines** with date, machine, .NET, AC/power/OpenCL driver as applicable. For Silk captures, include OpenCL device/vendor and driver version (or `OpenCL driver: unavailable`).
4. **Run guards**: `python release/check-benchmark-rules.py`; `git diff --check`; whitespace format verify; targeted docs/gate tests. Revise `DocsCoveragePins` if doc/reference/citation counts change.
5. **Close #1506** only when carried gaps are resolved or explicitly waived/recorded with owner/reason.

## Decisions / red flags (G1 - need human clearance before implementation)

1. **Artefact destination**: add missing files to existing `release/v1.5.4/` (completes the v1.5.4 refresh; does not overwrite existing files) vs stage in `release/vCurrent/` or a new release folder. AGENTS says "Never overwrite or repurpose a prior versioned release folder..." - adding missing files is not overwriting, but I need confirmation.
2. **SmolLM F32 CPU capture shape**: `inference-cpu` leg owns aggregate `nivarainference-cpu.txt` and runner regenerates it for that leg. Running full inference-cpu leg is expensive and would replace v1.5.4 aggregate with a new session's data (cross-session). Better: capture only missing command to `release/v1.5.4/nivarainference-cpu-smollm-f32-v1.5.4.txt` (or similar) and update the README row from it, noting the separate capture; do **not** rewrite the v1.5.4 aggregate. Need confirmation.
3. **PyTorch refs for MobileNetV2/ResNet-18/DistilBERT SST-2**: check whether benchmark scripts exist under `samples/NivaraInference/Python/` or `samples/NivaraIncident/...`; if absent, we may need to create minimal capture scripts or mark as blocked. I must not fabricate.
4. **BERT-TUNING #1003 paired matrix**: `nivarafinetuning-v1.5.4.txt`/runner does not include this. Need to locate the capture command/procedure; if unavailable, carry with explicit reason.
5. **Benchmark execution**: user gave broad go-ahead and said "this is that machine". AGENTS benchmark procedure requires background/no-timeout/artefact capture and no polling. I will follow that procedure and report file paths for review before table refresh. Any benchmark I cannot run will be recorded, not faked.
6. **Issue #1506 scope**: issue is policy-level and reopened; PR #1517 did one-time refresh. Closing after filling carried gaps is reasonable, but confirm preferred close/outcome wording.

## Blast radius

- `docs/TODO.md` (plan, removed before PR/push per skill unless still pending)
- `release/v1.5.4/*` (add missing artefact files only; no overwrite of existing files unless explicitly decided)
- `samples/NivaraIncident/README.md` (1M Nivara vs Polars table + recording line)
- `samples/NivaraInference/README.md` (SmolLM F32 CPU row, MobileNetV2/ResNet-18/DistilBERT SST-2 PyTorch cells, footnotes/recording)
- `samples/NivaraFineTuning/BERT-TUNING.md` (#1003 paired matrix or explicit carry reason)
- Possibly `DocsCoveragePins` tests if doc reference/citation counts change (unlikely for table-only edits)
- Possibly `release/run-benchmarks.cmd` / `release/check-benchmark-rules.py` only if gaps found (runner already has fixes from #1517)

## Verification

- [ ] Human confirms decisions/red flags (G1 clearance)
- [ ] Each new number traces to a committed `release/v1.5.4/` (or agreed) artefact
- [ ] No fabricated numbers; no cross-session/cross-machine ratios; carried rows marked `—`/`(carried)` with caveat
- [ ] `python release/check-benchmark-rules.py`
- [ ] `git diff --check`
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (targeted; ask before running)
- [ ] Review branch changes and revise DocsCoveragePins if required

## Planned commits

1. `docs: plan #1506 carried benchmark refresh in TODO.md`
2. `chore: capture missing v1.5.4 benchmark artefacts for #1506` (or split by leg/area)
3. `docs: refresh carried benchmark README tables from new artefacts (#1506)`
4. `docs: remove TODO.md — plan executed` (after G2 review clears)

## GitHub issues log

- [ ] #1506 — complete carried v1.5.4 benchmark refresh gaps (this plan)

## Probe/harness lifecycle

- No new perf probe expected; use existing benchmark runner/scripts. If a missing PyTorch capture script is needed, stage in temp first, evaluate reuse, then incorporate into `samples/NivaraInference/Python/` or appropriate location per skill.

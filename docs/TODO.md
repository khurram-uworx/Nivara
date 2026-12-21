# TODO: #1864 follow-ups — NivaraIncident Silk knobs/evidence/docs

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issues created during execution here)

## Problem

PR #2003 addressed #1864 core scope. Remaining gaps (user-directed, this branch):
1. Device-side release evidence (OpenCL device available now) — capture real `--silk` analyze/benchmark output.
2. Expose profitability/force knobs as explicit CLI knobs (SilkProfitability/GpuOffloadDecision exist but not wired).
3. Expose rolling minPeriods as explicit knob for Silk rolling demos.
4. Add "What works better where" gear guidance to other Silk/BLAS sample READMEs (discoverability).

## Proposed changes

### 1) Device evidence (release/vCurrent)
- Run NivaraIncident CPU and `--silk` analyze/benchmark on Scenario A (small generated dataset) on the available OpenCL device.
- Save outputs under `release/vCurrent/` (staging, mutable) with command + device info.
- Do not invent numbers.

### 2) Profitability/force knob (explicit, no silent fallback)
- Add `--gpu-force` (or `--silk-policy force|auto`) to NivaraIncident grouped-aggregation path; wire to existing `SilkProfitability.Decide/CalibrateCpuMs/EstimateCpuMs/EstimateGpuMs` and `GpuOffloadDecision`.
- Keep default explicit: `--silk` means run Silk kernel (current behavior) unless policy says auto; `--gpu-force`/force means force Silk (and fail loud if unavailable). Auto uses profitability gate.
- Update CLI help/README.

### 3) minPeriods knob
- Add `--min-periods <N>` (or `--rolling-min-periods`) for Silk rolling demos (degradation RollingMean, saturation RollingMax). Default preserves current behavior (60/1 as currently chosen) but make it explicit.
- Plumb into Analysis methods with defaulted args.

### 4) Other sample READMEs
- Add brief "What works better where" sections to samples that expose Silk/BLAS knobs: NivaraInference, NivaraFineTuning, NivaraChat, NivaraClassifier (and others only if they have real knobs). Keep factual.

## Grounding (G1)
- Use code-memory for `SilkProfitability`, `GpuOffloadDecision`, Program arg parsing.
- No new .NET tensor/BCL unstable API usage.
- Blast radius: samples/NivaraIncident (+ Nivara.Samples Incident Analysis), sample READMEs, release/vCurrent evidence files, incident tests. No core library API changes.

## Planned commits
1. docs: plan #1864 follow-up gaps on PR branch
2. feat(incident): add explicit silk profitability/force and minPeriods knobs
3. test(incident): cover new incident knob parsing/surface
4. docs(samples): add what-works-better-where guidance to silk/blas samples
5. docs: record NivaraIncident device evidence in release/vCurrent
6. docs: remove TODO.md — follow-ups executed

## Verification
- Ask before running tests / long commands? (user gave explicit permission to test and run benchmarks/evidence commands).
- Build sample + run targeted Incident tests.
- Run device evidence commands (OpenCL available) and capture outputs.

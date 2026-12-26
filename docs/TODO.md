# The fix for the three follow-ups will be done on khurram/clblast

Update PR #2076 in place. Do not open issues. A/C is plugged in; the human approved the benchmark runs.

## GitHub issues log

- (none — the human asked to fix these here instead of filing them)

## Problem

1. The knob table in `samples/NivaraIncident/README.md` says `not measured`. The incident dataset exists. Capture `analyze --benchmark --compare` and `streamix --compare` sequentially into `release/vCurrent/`, then fill only cells the artefacts contain.
2. `ClBlastLinearStep` still downloads the weight gradient and uploads updated weights every batch so host `Adam` can run. That is the copy the resident path was supposed to avoid.
3. `SilkProfitability` constants are first-pass placeholders. Recalibrate only from a measurement taken in this change. Do not reuse the old README kernel table as if it were new evidence.

## Proposed changes

### Device Adam

CLBlast has no elementwise kernel. Keeping weights resident requires an explicit OpenCL update on the device buffers, not an `IGemmProvider` adapter. ADR-013 still holds: no hidden upload inside `MultiplyCore`.

- Add moment buffers (`m`, `v`) on `ClBlastLinearStep`, zeroed once.
- Add a float OpenCL kernel whose formula matches `Adam.ApplyAdam_Kernel_Float`: bias-corrected moments, optional weight decay, `w = w - update`.
- `AdamStep(lr, beta1, beta2, eps, weightDecay, step)` submits that kernel against the resident weight and `dWeight` buffers. It does not download or upload weights.
- The sample device path calls it instead of host `Adam` plus `UploadWeights`. Predictions are still downloaded because the loss is computed on the host. Say that.
- A test with the DLL compares one device step to `ApplyAdam` on the same floats, or skips when CLBlast is absent. No invented tolerance wider than the existing GEMM test (`1e-5` is too tight for `sqrt`; use `1e-4` only if a measured max-abs requires it, and record the actual max-abs).

### Profitability

- Run a Release measurement of the grouped-aggregation Silk kernel at more than one size. Fit `fixed + bytes/bandwidth + ms/row` to those points. If the fit is worse than the noise, leave the constants and say why in the README instead of publishing a fake calibration.
- The printed estimate must be labeled as an estimate. Already done for the decision line.

### README capture

- Commands, sequential, output under `release/vCurrent/`:
  - `dotnet run --project samples/NivaraIncident -c Release -- analyze --benchmark --compare --dataset ./samples/data/benchmark-1m --scenario A`
  - `dotnet run --project samples/NivaraIncident -c Release -- streamix --compare --dataset ./samples/data/benchmark-1m --scenario A`
- Fill `x ms (~yx)` only where both sides were measured on that row. Analytics OpenBLAS/CLBlast stay non-cells if submits are zero. Silk online stays a non-cell.
- Footer names the machine, the convention (one warmup plus 5 timed passes for analyze; streamix compare is one epoch), and the artefact path.

## Blast radius

- `ClBlastInterop` gains program/kernel P/Invoke used only by the Adam kernel.
- `ClBlastLinearStep` gains moment buffers and `AdamStep`. Existing forward/backward tests must still pass.
- `StreamixScenarios.TrainDeviceBatch` stops calling host `Adam` on the device path.
- `SilkProfitability` constants change only if a measurement supports it.
- README and `release/vCurrent/` captures. No new `File.cs:NN` citation unless a pin update is committed with it.

## Verification

- Targeted: `ClBlastLinearStepTests`, `IncidentCliArgumentTests` if the CLI text changes, `DocsCoverageTests` if a docs reference is added.
- The two compare commands above, one after the other. Do not run them in parallel.

## Planned commits

1. `docs: plan the resident Adam step and the Incident capture in TODO.md`
2. Device Adam kernel and the sample switch.
3. Profitability recalibration, only if measured.
4. README cells from the artefacts.
5. `docs: remove TODO.md — plan executed` after both reviews clear.

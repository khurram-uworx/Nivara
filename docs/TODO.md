# NivaraVdm: print calibration diagnostics and align the Python reference

Issue #1911 follow-up on `khurram/1911` / PR #2094. Do not open new issues. The human asked to close two gaps on this branch and update the existing PR.

## GitHub issues log

- No new issues. The human chose to fix the gaps here instead of filing them.

## Decision already made

Human choice: stay on `khurram/1911` and update PR #2094. Address both gaps:

- Print `EvaluateCalibration` next to the served head so `Calibrated=true` is not easy to misread as a certified threshold.
- Make `samples/NivaraVdm/Python/vdm_compare.py` use the same six/three split, temperature fit, and threshold report. It is a workload comparison, not a bit match with Nivara. PyTorch Adam on a full batch is not Nivara's per-example Adam, and `torch.manual_seed(42)` is not `weightSeed` 1.

## Problem

- The hash demo prints fitted `T` and a coverage threshold, then `Calibrated=true`. `bill-3` is answered and wrong. `EvaluateCalibration` already reports ECE, Brier, mean NLL, coverage, and answered accuracy. The sample never calls it.
- `vdm_compare.py` still trains on all nine seeds, uses seed 42, and does not fit a temperature or abstain. Its benchmark comment still says the workload matches the hash demo. The C# demo no longer is that workload. The C# benchmark still is.

## Proposed changes

### 1. Sample diagnostics

In `samples/NivaraVdm/Program.cs`, after the served threshold is applied and before the billing-query predict, call `head.EvaluateCalibration(heldOut)`. Print example count, answered count, coverage, answered accuracy, ECE, Brier, and mean NLL. Print only bins with `Count > 0`. State that the numbers are held-out diagnostics, that they do not change `IsCalibrated`, and that they are not a certification.

Do not change the split, the seed, the floor rule, or the with-none head.

### 2. Python reference

In `samples/NivaraVdm/Python/vdm_compare.py`:

- Demo trains on `acct-1`, `acct-2`, `bill-1`, `bill-2`, `ship-1`, `ship-2`. Holds out `acct-3`, `bill-3`, `ship-3`.
- Fit temperature on the held-out logits with the same deterministic rule as `VdmTemperatureFit.Solve`: inverse temperature in `[exp(-5), exp(5)]`, 60 bisection steps on the derivative sign, keep `T=1` when the fitted NLL is not better. This fits the PyTorch model's logits. It does not reproduce Nivara weights.
- Select a min-coverage `1/3` threshold the same way as the C# head: candidates are `0.0` plus distinct top confidences; maximize answered accuracy, then prefer a higher threshold. Apply it only when it is strictly above 0. Otherwise keep a floor of `0.5`.
- Print fitted `T`, both NLLs, the threshold, the query decision (`choice`, confidence, abstained), each held-out decision, and the same diagnostic fields as the C# print.
- Print a with-none head at threshold `1.0` that is not the compared head. Label it as not the comparison head.
- Benchmark stays nine examples, 300 epochs, uncalibrated, `torch.manual_seed(42)`. Update the comment so it matches the C# benchmark, not the calibrated demo.

### 3. README

`samples/NivaraVdm/README.md`: the demo prints the diagnostics and says they are not certification. The Python reference uses the same split and reports, and is not a numeric match. The Python benchmark remains the nine-example uncalibrated workload.

No `docs/*.md` reader file other than this plan. No citation. No fenced `csharp` block. `DocsCoveragePins` should not move.

## Out of scope

- Changing `EvaluateCalibration` or `VdmTemperatureFit`.
- Making PyTorch weights match Nivara.
- New CLI flags.
- The sample HTTP host test.

## Verification

- `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release`
- `dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder hash` and read the new diagnostic lines. The previous calibration and refusal lines should stay the same, because this does not change the head.
- `python samples/NivaraVdm/Python/vdm_compare.py` if PyTorch is installed. If it is not, say so and do not claim the script ran.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Ask before a full suite. The VDM filter is unchanged library code; run it only if a library file changes. This plan does not change `src/`.

## Blast radius

- `samples/NivaraVdm/Program.cs` print path only.
- `samples/NivaraVdm/Python/vdm_compare.py` demo path. Benchmark shape stays nine/uncalibrated.
- `samples/NivaraVdm/README.md` prose.
- No public API, package validation, or CHANGELOG edit.

## Planned commits

1. `docs: plan calibration diagnostics and Python alignment in TODO.md`
2. `docs: record G1 grounding for the VDM demo gaps` if grounding adds notes and does not change the plan.
3. `Print held-out calibration diagnostics in the NivaraVdm demo`
4. `Align the Python VDM reference with the held-out calibration demo`
5. `docs: describe the diagnostic print and the Python workload`
6. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Grounding (G1)

Cleared. No new decision. The human already named both gaps and this branch.

- `EvaluateCalibration` is an existing Nivara method. It does not change `IsCalibrated`. Microsoft Learn has no calibration-diagnostics API involved. `Math.Log` is the ordinary BCL log. No Tensor, Half, or BFloat16 member. No compile probe.
- Code-memory: `VdmCalibrationDiagnostics` and `VdmReliabilityBin` are the records the print will use. `Program.cs` remains top-level statements and is not in the symbol index.
- The Python fit mirrors the published rule in `VdmTemperatureFit.Solve` (bisection on inverse temperature, keep `T=1` when NLL does not improve). It fits PyTorch logits. It is not a claim of numeric parity with Nivara.

## Reminder

As each task executes, if deferred work appears outside this plan, stop and ask. Do not open a GitHub issue unless the human asks.

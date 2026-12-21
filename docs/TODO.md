# Issue #1912 follow-ups — VDM threshold/diagnostics polish

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is discovered during execution)

## Problem

PR #1996 (branch `khurram/1912`) implements #1912. Three follow-ups were identified during review:

1. **XML doc tie-break/edge semantics**: `SelectAbstentionThreshold` tie-break rules and `AnsweredCount==0` / empty-bin behavior are deterministic in code/tests but not fully spelled out in XML docs.
2. **Diagnostics richness (optional, needs confirmation)**: `VdmCalibrationDiagnostics` currently reports coverage/answered accuracy/ECE/reliability bins. Add Brier score and/or mean NLL over answered rows as plain held-out diagnostics?
3. **Validation-message consistency (tiny)**: new shared validation uses generic messages ("At least two examples are required." / "At least two distinct target labels are required.") while `CalibrateTemperature` keeps temperature-specific messages. Decide whether to unify.

## Proposed changes

### 1) XML docs (no behavior change)
- Expand XML docs on `SelectAbstentionThreshold`, `VdmThresholdSelection`, `EvaluateCalibration`, `VdmCalibrationDiagnostics`, `VdmReliabilityBin` to state:
  - candidate set and `confidence >= t` rule (inverse of Predict strict-below abstention);
  - none-win rows excluded from answerable pool but counted in `ExampleCount`;
  - minAccuracy objective: max coverage, tie max answered accuracy, then lower threshold; requires at least one answered row;
  - minCoverage objective: max answered accuracy, tie higher threshold;
  - not-found => `Found=false, Threshold=null, Applied=false`, baseline metrics reported;
  - `AnsweredCount==0` => `AnsweredAccuracy=0`, `ExpectedCalibrationError=0`, bins returned with empty-bin zeros.

### 2) Diagnostics richness (if confirmed)
- Add `BrierScore` (multiclass, answered rows): mean over answered rows of `sum_k (p_k - y_k)^2` where `y_k` is 1 for the labeled option else 0. Range [0,2].
- Add `MeanNegativeLogLikelihood` (answered rows): mean `-log(p_label)` over answered rows (using current temperature softmax probs).
- Update `VdmCalibrationDiagnostics` record, constructor/public API (Unshipped only - new in this PR), tests, docs.
- Edge case: `AnsweredCount==0` => 0.0 (or NaN?) — needs decision.

### 3) Validation-message consistency
- Either keep as-is (generic messages are fine, CalibrateTemperature has its own path) or make `CalibrateTemperature` use the same validation helper/messages. Prefer minimal/no behavior change.

## Decisions / red flags (G1)

- **D1:** Include #2 (Brier/NLL) in this PR? If yes, confirm shape: add both `BrierScore` and `MeanNegativeLogLikelihood` to `VdmCalibrationDiagnostics` (answered rows only), default 0.0 when no answered rows. This changes an Unshipped record signature (safe, same PR).
- **D2:** For #3, keep existing `CalibrateTemperature` messages unchanged (recommended; avoids churn) or unify to generic messages.

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- Targeted VDM tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~VdmLinearChoiceHeadTests"` (and full VDM filter)
- Docs gate if docs touched.
- Whitespace format gate before commit/push.

## Planned commits

1. `docs: plan VDM #1912 follow-ups`
2. `docs: clarify VDM threshold/diagnostics XML semantics (#1912)` (or combined with code)
3. `feat/test: extend VDM calibration diagnostics` (only if D1 confirmed)
4. `docs: remove TODO.md — plan executed`

## Blast radius

- `src/Nivara.Extensions/AI/VdmChoiceHead.cs` (XML docs; maybe record/method additions)
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (only if record signature changes)
- `tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs`
- `docs/DECISION-MODELS.md`, `samples/NivaraVdm/README.md` (minor wording only if needed)

## Grounding notes (G1)

- Code-memory: `EvaluateCalibration` currently computes bins/ECE over answered rows only; no Brier/NLL exists. `CalibrateTemperature` still owns its own validation/messages.
- microsoft-learn: no new .NET APIs needed; Brier/NLL are plain math.

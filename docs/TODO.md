# Follow-ups for #1914 (PR #1998) — cosine calibration + linear abstention-choice opt-in

## GitHub issues log

- [ ] #1914 — parent issue (already fixed/aligned in PR #1998; this continues follow-ups on same branch)

## Problem

PR #1998 aligned abstention/confidence semantics. Two follow-ups remain (user requested 1A + 2C):

1. **1A (cosine calibration-fitting path):** `VdmCosineAbstentionChoiceHead` is heuristic/uncalibrated (`Calibrated=false`) with only per-call `calibrationTemperature`. Add a real post-hoc temperature-scaling fit (same claim level as linear): fit `choiceTemperature` on held-out examples, apply only when requested, mark calibrated only when applied. No fake ECE/certification.
2. **2C (linear threshold abstention when no explicit none option exists):** keep default behavior (pinned by #1914: `Abstained=true`, `Choice` stays argmax, `NoneProbability=0`) but add an opt-in way to resolve threshold abstention to a canonical choice label when no none option is modeled.

## Grounding (G1)

- Code-memory: `VdmLinearChoiceHead.CalibrateTemperature` (`VdmChoiceHead.cs:136-200`) fits log-temperature by grid+golden-section refinement minimizing NLL; sets `temperature` and `isCalibrated` only when `apply=true`; requires >=2 examples and >=2 distinct labels. `EvaluateCalibration` exists for linear. `VdmCosineAbstentionChoiceHead` currently has readonly `choiceTemperature`, `Score` uses `effectiveCalibrationTemperature = calibrationTemperature ?? choiceTemperature`.
- Linear abstention path (`VdmChoiceHead.cs:100-108`): `choice = belowThreshold && noneIndex >= 0 ? Options[noneIndex] : bestOption;` — no-none case keeps argmax.
- Public API: linear head and cosine head are shipped. New members go to `PublicAPI.Unshipped.txt`. Constructor signature changes would be compat-risky; property/additive method is safer.
- Microsoft-learn: not required for domain/API shape here (no new BCL/tensor API). Grounding based on existing in-repo linear calibration pattern and shipped API constraints.

## Decisions (concrete defaults; escalate if unwanted)

- **D1 (1A example shape):** Add `VdmCosineCalibrationExample(ReadOnlyMemory<float> State, ReadOnlyMemory<float> Question, IReadOnlyList<ReadOnlyMemory<float>> OptionEmbeddings, IReadOnlyList<string> OptionLabels, string CorrectOption)`. Cosine needs state/question/options (unlike linear's single embedding). This is the minimal real shape.
- **D2 (1A fit target):** Fit `choiceTemperature` (softmax temperature) only, by NLL grid+golden refinement over log-temperature (same pattern/range as linear). Do not fit none intercept/head temperature in this pass (keeps claim honest/minimal).
- **D3 (1A API):** Add `IsCalibrated` property + `CalibrateTemperature(IReadOnlyList<VdmCosineCalibrationExample> examples, bool apply = true)` returning a new `VdmCosineTemperatureCalibration` record (or reuse a shape) with Temperature/ExampleCount/NLL/BaselineNLL/Applied. Make `choiceTemperature` mutable; `Score` reports `Calibrated = isCalibrated`.
- **D4 (2C API):** Add additive `public string? ThresholdAbstentionChoice { get; init; }` on `VdmLinearChoiceHead` (default null = current behavior). When threshold triggers and no explicit none option exists, use `ThresholdAbstentionChoice ?? bestOption`. No constructor signature change. Public API unshipped addition.

## Proposed changes

1. **`src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs`**
   - Make `choiceTemperature` mutable; add `isCalibrated` + `IsCalibrated`.
   - Add `CalibrateTemperature(IReadOnlyList<VdmCosineCalibrationExample> examples, bool apply = true)`.
   - Extract/internalize logits computation for reuse by scoring/calibration (private helper) without changing Score behavior.
   - `Score` sets `Calibrated: isCalibrated`.
   - Keep per-call `calibrationTemperature` override behavior.
2. **`src/Nivara.Extensions/AI/VdmChoiceHead.cs`** (or new small file) 
   - Add `VdmCosineCalibrationExample` record and `VdmCosineTemperatureCalibration` result record (names TBD but clear).
   - Add `ThresholdAbstentionChoice` init property to `VdmLinearChoiceHead`; use it in `Predict`.
3. **`src/Nivara.Extensions/PublicAPI.Unshipped.txt`**
   - Add new public members/types.
4. **Tests**
   - `CosineAbstentionChoiceHeadTests`: calibration fit applies temperature, marks calibrated, apply=false does not mutate, invalid examples throw, calibrated decision reports `Calibrated=true`.
   - `VdmLinearChoiceHeadTests`: threshold abstention with no explicit none option keeps default behavior; when `ThresholdAbstentionChoice` set, choice resolves to configured label while confidence/noneProbability/abstained semantics remain canonical.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted VDM tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"` (ask before running)
- Pack validation for both packages if PublicAPI changes (`Nivara` and `Nivara.Extensions`)

## Planned commits

1. `docs: plan VDM follow-ups for calibration and abstention choice`
2. `Add cosine temperature calibration fitting` (code + API + tests)
3. `Add linear threshold abstention choice opt-in` (code + API + tests)
4. `docs: remove TODO.md — plan executed`

## Notes

- No fake calibration/ECE claims.
- Do not run full test suite without asking.
- User explicitly requested push/PR update after completion.
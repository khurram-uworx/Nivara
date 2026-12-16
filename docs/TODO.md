# Plan: honest calibration and abstention controls for VDM linear choice head (#1895)

## Problem

`VdmLinearChoiceHead` returns raw softmax probabilities with `Calibrated=false` hard-coded,
has no temperature scaling, no confidence threshold/abstention control, and no metadata
distinguishing raw scores from a calibrated temperature transform. Reference Hyperplane
(`TemperatureCalibration.Fit`, `DecisionService.Answer`, `LinearChoiceFamily.Fit`) confirms the
shape: logits / tau softmax, strict `<` threshold abstention, confidence stays the top
probability, and `calibrated` is a report-gated claim in the reference (this slice intentionally
uses the weaker, issue-literal meaning: "a temperature transform was fitted and applied", never
ECE/report-certified).

Decisions locked with the human (after reading `E:\github\Hyperplane`):

- **D1 (threshold semantics):** `Abstained = IsNone(argmax) || (threshold.HasValue && topP < threshold)`
  (strict `<`). `Confidence` is always the top probability; `NoneProbability` is always the real
  explicit-none mass (0 when absent). Threshold trigger + explicit none option => `Choice` becomes
  that none label (reference `Answer()` behavior; `Probabilities[Choice] == Confidence` no longer
  holds in that case, documented). Threshold trigger without a none option => `Choice` stays the
  argmax label, `Abstained=true`, no fabricated `none`.
- **D2 (calibrated flag, issue-literal):** `Calibrated`/`IsCalibrated` true only after
  `CalibrateTemperature(examples, apply: true)`. Never set by ctor temperature or threshold.
  XML docs explicitly say "calibrated temperature applied; not ECE/report-backed certification".
- Leave `VdmCosineAbstentionChoiceHead` untouched (it already reports `Calibrated=false`, which
  matches the reference's conservative stance for an uncalibrated head).
- `VdmDecisionMetadata` shape unchanged; XML-doc wording only.
- `VdmDecisionClient` needs **no code change**: `DecideDistributionAsync` already refuses when
  `headDecision.Abstained` is true and propagates `Calibrated`/`NoneProbability`.

## Proposed changes

### `src/Nivara.Extensions/AI/VdmChoiceHead.cs`

- Ctor gains `double temperature = 1.0` and `double? abstentionThreshold = null`; validates
  temperature finite and `> 0`, threshold finite in `[0, 1]` inclusive.
- Properties: `Temperature` (active, read-only), `AbstentionThreshold` (read-only),
  `IsCalibrated`.
- `Softmax` becomes double-precision with temperature: `exp((logit / T) - max)`; `ArgMax` over
  `double[]`.
- `Predict` applies D1 semantics and sets `Calibrated: isCalibrated`.
- `CalibrateTemperature(IReadOnlyList<LabeledExample> examples, bool apply = true)`:
  - Guards: `examples` non-null; at least 2 examples; each embedding dim == `Dimensions`; each
    label is a known option; at least 2 distinct target labels.
  - Computes logits via `ForwardLogits`; baseline NLL at `T = 1`.
  - Grid over `log tau` in `[-5, 5]` (201 points, includes `log tau = 0` => `T = 1`) then
    golden-section refinement inside the bracket around the best grid point; result bounded by
    the grid incumbent so fitted NLL <= baseline NLL structurally.
  - `apply: true` sets `temperature` and `isCalibrated = true`; `apply: false` mutates nothing.
  - Returns `VdmTemperatureCalibration(Temperature, ExampleCount, NegativeLogLikelihood,
    BaselineNegativeLogLikelihood, Applied)`.
  - XML docs say to pass held-out examples and that temperature is inference-only (`Train` is
    unchanged).
  - Note: the reference's "informative logits" guard is not added because the head computes its
    own logits from trained weights; constant logits make NLL constant in `T`, in which case the
    grid keeps `T = 1`.
- `VdmChoiceDecision` XML docs spell out `Choice`/`Confidence`/`Abstained`/`Calibrated`
  semantics (no positional field changes).

### `src/Nivara.Extensions/AI/VdmDecisionMetadata.cs`

- XML-doc wording only: `Calibrated` means a temperature calibration transform was applied; it
  is not an ECE/bootstrap/report-backed certification.

### `src/Nivara.Extensions/PublicAPI.Unshipped.txt`

- Add new members/changed ctor signature (analyzer emits exact lines).

### Tests

- New `tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs`:
  default T=1 matches unscaled double softmax; default not calibrated; temperature law
  `log(p_i/p_j) == (l_i - l_j)/T` for T in {0.5, 2, 5}; higher T flattens the same logits and
  argmax is unchanged; invalid T / threshold throw; threshold 0 never abstains, 1 always
  abstains; below-threshold without none keeps argmax + `Abstained`; below-threshold with none
  resolves `Choice` to the none label, keeps `Confidence` = top prob and `NoneProbability` =
  real none mass; threshold-rule consistency across {0.25, 0.5, 0.75}; explicit none regression;
  threshold-only config stays uncalibrated; `CalibrateTemperature(apply:true)` sets calibrated
  and fitted NLL <= baseline; `apply:false` mutates nothing; invalid examples throw (empty,
  single, wrong dims, unknown option, single distinct label).
- Extend `tests/Nivara.Tests/Vdm/VdmDecisionClientTests.cs`:
  `GetDecisionAsync_HeadThresholdAbstention_ReturnsRefusalWithMetadata` (and with-none variant)
  and `GetDecisionAsync_HeadCalibrated_PropagatesCalibratedMetadata`.

### Docs / sample

- `samples/NivaraVdm/README.md`: update limitation line (temperature scaling, abstention
  threshold, honest calibrated meaning: temperature applied, not ECE/report-backed; note the
  linear head's trained none option differs from Hyperplane's constant `-1e4` none logit).
  No `docs/...md` links or source citations added, so doc pins stay.
- `docs/DECISION-MODELS.md`: prose-only mention on the trained head bullet (no fences, no
  citations, no `docs/*.md` references added).
- `samples/NivaraVdm/Program.cs`: add `calibrated=` to `PrintHeadDecision` output; no new CLI
  flags.

## Blast radius

- `Nivara.AI.VdmLinearChoiceHead` (public, unshipped): new optional ctor parameters, three new
  properties, one new method; `Predict` behavior changes only when temperature/threshold are
  configured or after calibration; default behavior identical except probabilities now computed
  in double.
- `Nivara.AI.VdmChoiceDecision` (public, unshipped): no shape change; docs only.
- `Nivara.AI.VdmDecisionMetadata` (public, unshipped): docs only.
- Existing callers (`VdmDecisionClient`, `samples/NivaraVdm/Program.cs`, tests,
  `samples/NivaraVdm/Python/vdm_compare.py` reference only) keep source compatibility.
- No core Nivara changes; no doc pin changes expected (TODO.md is excluded from the doc scan).

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (because `docs/DECISION-MODELS.md` is touched; check pins)

## Planned commits

1. `docs: plan VDM calibration and abstention controls in TODO.md`
2. `feat: add temperature scaling and abstention threshold to VdmLinearChoiceHead`
3. `test: cover VDM head temperature, threshold, and calibration honesty`
4. `docs: document VDM head calibration and abstention controls`
5. `docs: remove TODO.md — plan executed`

## GitHub issues log

(none captured yet)

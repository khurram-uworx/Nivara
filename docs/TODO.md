# Issue #1912 — VDM: add held-out threshold selection and calibration diagnostics

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concern is discovered during execution)

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1912 (open, `enhancement`, `medium`)

PR #1907 added `VdmLinearChoiceHead.CalibrateTemperature(examples, apply)` to fit a post-hoc temperature on held-out examples and an `abstentionThreshold` constructor knob. Two gaps remain:

1. Choosing a sensible abstention threshold is manual; callers have no deterministic helper to select one for a stated objective on held-out data.
2. Callers have no diagnostics to see how calibrated/selective the head is on held-out data (ECE / reliability bins / answered accuracy / coverage).

Constraints from the issue (must hold):
- Threshold selection deterministic, validates inputs, `apply: false` leaves head unchanged.
- Unattainable targets return a clear "not found" result (no silent mutation).
- Diagnostics are tested on known synthetic logits/labels and docs explicitly say they do not claim ECE/report-backed calibration.
- Existing `CalibrateTemperature` behavior/tests remain unchanged.
- Keep temperature fitting's structural guarantee (fitted NLL <= T=1 baseline) and deterministic behavior.
- Document that callers should use held-out examples distinct from training data.
- Out of scope: scoped calibration store, report certification policy, Platt, Noul, Silk/GPU.

## Current state (code-memory grounded)

- Core: `src/Nivara.Extensions/AI/VdmChoiceHead.cs` (`VdmLinearChoiceHead`, sealed, implements `IVdmChoiceHead, IDisposable`).
  - `CalibrateTemperature` (135-199) computes logits once via `ForwardLogits`, validates examples (null, >=2, dim match, known option, >=2 distinct labels), grid+golden-section over `log(T)` in [-5,5], structural guarantee `fittedNll <= bestNll` and baseline at T=1, `apply` mutates only `temperature` + `isCalibrated`.
  - Prediction path: `ForwardLogits` -> `Softmax(logits, temperature)` -> argmax; abstains when argmax is none/no_match OR `confidence < AbstentionThreshold`; below-threshold with explicit none resolves Choice to none but keeps Confidence as top probability.
  - Helpers available for reuse: `ForwardLogits`, `IndexOfOption`, `Softmax`, `NegativeLogLikelihood`, `ArgMax`, `IsNone`, validators.
- Contract: `src/Nivara.Extensions/AI/IVdmChoiceHead.cs` (context/options seam; no change expected).
- Tests: `tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs` (temperature/threshold/CalibrateTemperature coverage) + `VdmDecisionClientTests.cs` (Calibrated metadata propagation).
- Docs mentioning calibration semantics: `docs/DECISION-MODELS.md` (line ~141), `samples/NivaraVdm/README.md` (line ~228 / limitations).
- Public API: existing VDM symbols shipped in `src/Nivara.Extensions/PublicAPI.Shipped.txt`; new public additions go to `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (issue instruction).

## Proposed changes (with code sketches)

### 1) Threshold selection (deterministic, no mutation unless apply)

Add a public method on `VdmLinearChoiceHead`:

```csharp
public VdmThresholdSelection SelectAbstentionThreshold(
    IReadOnlyList<LabeledExample> examples,
    double? minAccuracy = null,
    double? minCoverage = null,
    bool apply = false)
```

Result record (new public record in `VdmChoiceHead.cs`, same file as existing VDM records):

```csharp
public sealed record VdmThresholdSelection(
    double? Threshold,
    int ExampleCount,
    int AnsweredCount,
    double Coverage,
    double AnsweredAccuracy,
    bool Found,
    bool Applied,
    double? TargetAccuracy,
    double? TargetCoverage);
```

Semantics (deterministic):
- Validate `examples` like `CalibrateTemperature` (null, >=2, dim match, known option, >=2 distinct labels) so the held-out set is well-formed. Validate objective: exactly one of `minAccuracy`/`minCoverage` must be specified; each must be finite and in `[0, 1]`.
- Build per-example evaluation rows once: `(topConfidence, isCorrect, isNoneWin)` using `ForwardLogits` + current `temperature` + `Softmax`/`ArgMax`/label match. "Correct" = argmax option equals the labeled option. Rows where argmax is none/no_match are excluded from the answerable pool for threshold search (Hyperplane reference shape: exclude rows where none wins) but still count in `ExampleCount`.
- Candidate thresholds: deterministic set derived from answerable rows' confidences (e.g. `0.0` union sorted distinct top confidences ascending) so the search is finite and stable; evaluation at threshold `t` means "answered" iff not-none-win AND `confidence >= t` (note: `>=` makes threshold 0 answer all non-none rows; consistent with "strictly below abstains" in Predict? see decision below).
- Objective:
  - `minAccuracy` set: among candidates with `answeredAccuracy >= minAccuracy` on answered rows, pick the one with maximum coverage; break ties by lower threshold (more permissive / deterministic). If none -> `Found=false`, `Threshold=null`, `Applied` false regardless of `apply`, no mutation.
  - `minCoverage` set: among candidates with `coverage >= minCoverage`, pick the one with maximum answered accuracy; break ties by higher threshold (more selective / deterministic) then by lower? (define and test).
- If `Found && apply`: set a private `abstentionThreshold` backing field (currently auto-property get-only) to `Threshold`; do **not** set `isCalibrated` and do not touch temperature.
- Return record with achieved metrics for the selected threshold (or the zero-threshold/no-threshold baseline metrics when not found? see decision below).

### 2) Calibration diagnostics (plain values, not certification)

Add a public method:

```csharp
public VdmCalibrationDiagnostics EvaluateCalibration(
    IReadOnlyList<LabeledExample> examples,
    int binCount = 10)
```

New public records:

```csharp
public sealed record VdmCalibrationDiagnostics(
    int ExampleCount,
    int AnsweredCount,
    double Coverage,
    double AnsweredAccuracy,
    double ExpectedCalibrationError,
    IReadOnlyList<VdmReliabilityBin> Bins);

public sealed record VdmReliabilityBin(
    double RangeStart,
    double RangeEnd,
    int Count,
    double AverageConfidence,
    double Accuracy);
```

Semantics:
- Validate examples same as CalibrateTemperature (null, >=2, dim match, known option, >=2 distinct labels). Validate `binCount >= 1`.
- Evaluate using current head settings (current `temperature`; abstention uses current `AbstentionThreshold` semantics as in Predict: answered = not abstained by none-win and not below threshold). "Correct" among answered = predicted `Choice` equals label (so threshold-abstained rows that resolve to none are abstained, not answered-correct).
- ECE: weighted mean over bins of `|avgConfidence - accuracy| * count / answeredCount` (or over exampleCount? see decision). Use fixed equal-width bins over [0,1]; bins report range/count/avgConfidence/accuracy; empty bins have count 0 and NaN/0 averages? (define plainly).
- Reliability bins are plain values; no mutation; does not set `IsCalibrated` or claim certification.
- XML docs explicitly: diagnostics are plain held-out measurements, not ECE/report-backed certification, do not mean `IsCalibrated`.

### 3) Make abstention threshold mutable internally for apply

Change `AbstentionThreshold` from auto-property-only to backing field + public get (and internal/private set path used by selection apply). Public surface remains get-only (no public setter) unless we decide otherwise (decision: issue says "apply" like temperature calibration applies; temperature is applied internally - OK to keep setter non-public).

### 4) Docs (minimal, no fenced csharp / no new source citations)

- `docs/DECISION-MODELS.md` (~line 141): add a sentence that held-out threshold selection / calibration diagnostics helpers exist, return plain values, and do not claim ECE/report-backed certification / do not set `Calibrated`.
- `samples/NivaraVdm/README.md` (~line 228): same clarification.
- Keep wording consistent with existing "Calibrated means..." text.

### 5) Public API

Add new public method/record signatures to `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (Nivara.Extensions). XML docs on all new public APIs.

## Decisions / red flags to clear (G1 — human must confirm before implementation)

1. **Objective shape:** issue says "e.g. target empirical accuracy on answered rows, or target coverage". Proposed single method takes `minAccuracy` OR `minCoverage` (exactly one). Alternative: two named methods. Which shape do you prefer? (Recommended: single method with exactly-one-of validation — smallest surface, extensible, deterministic.)
2. **Threshold comparison & candidate set:** Predict abstains when `confidence < threshold` (strictly below). For selection, evaluating "answered when confidence >= t" is the natural inverse. Candidate set = `{0.0} ∪ distinct top confidences of non-none rows (sorted)`. This makes selection align with Predict semantics. OK?
3. **"None wins" rows:** reference says "excludes rows where none wins". Proposed: exclude none-win rows from answerable-pool metrics (they cannot be made "answered correct" by threshold) but keep them in `ExampleCount`; coverage = answered / ExampleCount. OK? (Alternative: exclude from denominator too — would inflate coverage.)
4. **ECE denominator/scope:** compute ECE over answered rows only (the ones the head actually answered at the evaluated threshold) using predicted-confidence bins — this matches "answered accuracy/coverage" diagnostics. Empty answered set => ECE 0 or NaN? (Recommend: `0.0` with `AnsweredCount=0` / empty bins, but flag clearly.) 
5. **Not-found result content:** when target unattainable, return `Found=false, Threshold=null, Applied=false` and report metrics for the "no threshold" baseline (`threshold=null` / answered=all non-none rows)? Or report zeros? (Recommended: report baseline metrics so caller sees why.)
6. **Coverage-target tie-break:** for minCoverage objective, ties on accuracy — pick higher threshold (more selective) or lower? (Recommend: higher threshold, then stable.)

## Verification steps

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Ask-before-tests note: targeted VDM tests can run autonomously per AGENTS; full suite requires confirmation.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Whitespace gate before commit/push: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Pre-PR: confirm DocsCoveragePins unchanged (no new docs files, no new `File.cs:NN` citations, no new fenced csharp blocks added in docs). Snippet gate covered by Docs namespace run.
- Full suite: only with explicit human confirmation (`dotnet test -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"`).

## Planned commits

1. `docs: plan VDM threshold selection and calibration diagnostics (#1912)` (this file)
2. `feat: add VDM abstention threshold selection on held-out examples` (method + result record + PublicAPI.Unshipped + tests)
3. `feat: add VDM calibration diagnostics (ECE/reliability bins)` (method + records + PublicAPI.Unshipped + tests)
4. `docs: document VDM threshold selection and diagnostics` (DECISION-MODELS.md + samples/NivaraVdm/README.md; only if needed/clean)
5. (if review finds gaps) fix commits
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

Commits 2/3 may be combined if smaller than expected; keep one logical change per commit.

## Blast radius

- **Code:** `src/Nivara.Extensions/AI/VdmChoiceHead.cs` (new public methods/records; small internal backing-field change for `AbstentionThreshold` to allow apply; no behavior change to existing methods). `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (additive entries).
- **No change expected:** `IVdmChoiceHead.cs` contract, `VdmDecisionClient.cs` behavior, `CalibrateTemperature` logic/guarantees, prediction semantics.
- **Tests:** `tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs` (new tests) or a new focused test file under `tests/Nivara.Tests/Vdm/`.
- **Docs:** `docs/DECISION-MODELS.md`, `samples/NivaraVdm/README.md` (small wording additions; no new citations/fenced csharp).
- **Downstream callers/risk:** `CalibrateTemperature` has no indexed callers outside tests (code-memory SQL). New methods are additive. Existing tests remain the guardrail. Risk is low/contained to VDM head; main regression risk is accidentally mutating state / changing `IsCalibrated` meaning / breaking Predict.

## Grounding notes (G1)

- Code-memory MCP: mapped `VdmLinearChoiceHead` symbols/relationships; confirmed `CalibrateTemperature` call graph (ForwardLogits, IndexOfOption, NegativeLogLikelihood, RefineLogTemperature; refs VdmTemperatureCalibration) and no indexed external callers.
- microsoft-learn MCP: to be used to confirm any .NET numeric/collection API choices if needed during implementation (none exotic planned; `Math`, `List`, `IReadOnlyList`, `double.IsFinite` are stable). No new unstable .NET types required.
- Reference behavior (from issue): Hyperplane `ThresholdCalibration.Search` — sort confidence desc, max coverage where empirical accuracy among answered rows >= target accuracy, exclude rows where none wins, return nil if unattainable. (Hyperplane repo not present locally; shape captured from issue.)

## Execution reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log at the top of this file. Do not rely on memory.

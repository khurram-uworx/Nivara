# Plan: #1260 Optional joint representation learning for Laya act + choice paths

## Problem

Issue [#1260](https://github.com/khurram-uworx/Nivara/issues/1260) (follow-up from #1205 / PR #1261):

> Current #1205 implementation deliberately detaches the pooled row so act-head gradients reach only `actInput`/`actOut`. This keeps routing training isolated from relevance training. A future opt-in mode could allow action gradients into `typeEmb`/head layers with joint optimizer weighting and regression tests, but it is out of scope for #1205.

Current contract:

- `LayaDecisionHead.ForwardActLogits` / `ForwardActionLogits` (`src/Nivara.Extensions/AI/LayaHeadModel.cs:396-433`) detach pooled row (`Gather(withType,[0]).Detach()`) and build act features from host-computed values; gradients reach only `actInput`/`actOut`.
- `AdaptiveTraining.ActParameters` (`samples/NivaraChat/Helpers/AdaptiveTraining.cs:360-366`) optimizes only `actInput`/`actOut`; `UpdateAction` uses `ForwardActLogits`.
- `AdaptiveTraining.ChoiceParameters`/`Update` optimize `typeEmb + HeadLayers + scorerNorm/scorerHidden/scorerOut`.
- Tests pin isolation: `LayaDecisionHeadTests.ForwardActLogits_PreservesInferenceValuesAndTracksOnlyActionPath` and `ForwardChoiceLogits_PreservesInferenceValuesAndTracksOnlyChoicePath`.
- GPU trainer `SilkLayaHeadTrainer.Backward(dScorerLogits, dActLogits)` (`src/Nivara.Extensions/Silk/SilkLayaHeadTrainer.cs:301-399`) backprops act into `ActIn*/ActOut*` only and does not scatter act gradient into shared `dCur`/pooled/head stack/typeEmb; scorer branch propagates through shared stack.

## Proposed changes

### 1) Managed head: opt-in joint representation

Add opt-in joint mode to the managed act forward path. Default behavior remains detached/isolated.

**API sketch (decision point - see G1):**

```csharp
public ReverseGradTensor<TModel> ForwardActLogits(
    ReverseGradTensor<TModel> hidden,
    LayaQuestionType type,
    IReadOnlyList<int> markerPositions,
    int validLength,
    bool detachSharedRepresentation = true)
{
    var (scored, withType) = ScoreChoices(hidden, type, markerPositions, validLength);
    // ... compute probabilities/features as today (host-computed, detached) ...
    var pooled = detachSharedRepresentation
        ? ReverseGradOperations.Gather(withType, [0]).Detach()
        : ReverseGradOperations.Gather(withType, [0]);
    // ... build actInputTensor, return act logits ...
}
```

- `ForwardActionLogits` gains same parameter and delegates.
- Default `true` preserves existing behavior and all existing tests.
- When `false`, pooled row is not detached so action gradients flow through `withType` into `typeEmb` and head layers. Features remain host-computed/detached (they are derived from `scored` logits converted to floats; making them differentiable is a larger change and is not explicitly requested by #1260). I will state this explicitly in docs/tests.
- Gradient reach in joint mode (expected): `actInput/actOut` **and** `typeEmb/head layers` receive grads; `scorer*` does **not** receive grads through the act path because scorer is on marker rows, not pooled row, and features are detached. (Confirm this is the intended contract at G1.)

### 2) Silk GPU trainer: opt-in joint propagation

Extend `SilkLayaHeadTrainer.Backward` to optionally propagate act gradients into shared representation.

**API sketch:**

```csharp
public void Backward(ReadOnlySpan<float> dScorerLogits, ReadOnlySpan<float> dActLogits, bool propagateActToShared = false)
```

Implementation when `propagateActToShared`:

- After computing `dActTmp` (grad into actHidden pre-gelu, currently line ~320) and before/after ActIn weight grads, compute grad w.r.t. `actRow` input: `GemmNt(dActTmp, ActInW, dActRow, 1, actHidden, actInDim)`.
- Add first `hiddenDim` elements of `dActRow` into `dCur` at row 0 (pooled row). Ignore feature-gradient tail (`hiddenDim..actInDim`) because features are detached/host-computed.
- Existing scorer propagation already flows `dCur` through shared stack/typeEmb; combined gradients naturally accumulate.

Default `false` preserves current behavior.

### 3) AdaptiveTraining: joint optimizer weighting

Add opt-in joint training helpers. Keep existing choice-only and act-only helpers unchanged.

**API sketch (decision point - see G1):**

```csharp
public static void UpdateJoint(
    LayaDecisionHead<float, float> head,
    IReadOnlyList<AdaptiveTrainingExample> choiceExamples,
    IReadOnlyList<AdaptiveTrainingExample> actionExamples,
    float choiceWeight = 1f,
    float actionWeight = 1f,
    int epochs = DefaultEpochs,
    float learningRate = DefaultLearningRate)

public static AdaptiveJointTrainingReport TrainJointAndCompare(...)
public static AdaptiveJointMetrics EvaluateJoint(...) // or reuse existing metrics
```

- Joint update optimizes union of parameters needed by both paths. At minimum: `ChoiceParameters(head)` ∪ `ActParameters(head)`. Because joint act forward will flow into typeEmb/head layers, those shared params get gradients from both losses (weighted).
- Loss: `total = choiceWeight * choiceLoss + actionWeight * actionLoss` (or mean-normalized per batch). Need to be explicit about normalization/weighting semantics.
- `choiceWeight`/`actionWeight` default 1f; validate finite and >= 0; require at least one positive.
- Joint mode must call `ForwardActLogits(..., detachSharedRepresentation: false)`.
- Report/metrics shape needs a decision - either a new record or extend existing report. Keep it simple and explicit.

### 4) Docs

- Update `docs/LAYA.md` to describe the opt-in joint representation mode, what "joint" means (pooled row attached; features remain detached; scorer not reached through act path), and the optimizer-weighting training helper.
- Update `docs/LAYA.md` and/or `docs/AUTODIFF.md` only as needed; keep claims grounded in code.

### 5) Tests / regression

- `LayaDecisionHeadTests`: new test proving joint mode allows act gradients into `typeEmb` and head layers while preserving inference values; existing isolation tests remain unchanged and passing.
- `LayaDecisionHeadTests`: test that default behavior is still detached (regression guard) - existing test already covers this.
- `AdaptiveTrainingTests`: joint update/training changes shared params and can improve/report metrics; verify choice-only and act-only helpers unchanged.
- `SilkLayaHeadTrainerTests` (GPU, category Gpu): if Silk joint propagation is implemented, add parity/regression test showing act gradients propagate to shared weights when enabled and not when disabled. Will require explicit human confirmation before running GPU tests.
- Docs tests: `Nivara.Tests.Docs` if docs snippets/citations touched.

## Verification steps

Ask before running tests (AGENTS.md / iterative-work rule 6).

1. `dotnet build Nivara.slnx -c Release`
2. Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LayaDecisionHeadTests|FullyQualifiedName~AdaptiveTrainingTests" --logger "trx;LogFileName=1260-targeted.trx" --results-directory TestResults`
3. Docs gate if docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
4. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
5. Before PR: review branch as a whole + against this plan (G2); revise `DocsCoveragePins` if required (docs/citation counts changed).
6. PR test plan: targeted tests above; GPU Silk test only if requested/available and explicitly confirmed.

## Planned commit list

1. `docs: plan #1260 in TODO.md`
2. `feat: add opt-in joint representation mode to Laya act path`
3. `feat: add joint optimizer weighting helpers for Laya adaptive training`
4. `feat: propagate act gradients to shared Silk Laya head when joint mode enabled` (if in scope after G1)
5. `docs: document Laya joint representation learning mode`
6. `test: cover joint representation regressions` (may be folded into feat commits if small; prefer one logical change per commit)
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Blast radius

- **Managed API/source**: `src/Nivara.Extensions/AI/LayaHeadModel.cs` (`ForwardActLogits`, `ForwardActionLogits` signatures/behavior). Public API surface changes (optional parameter) - check PublicApiAnalyzers/baselines.
- **Silk trainer**: `src/Nivara.Extensions/Silk/SilkLayaHeadTrainer.cs` (`Backward` signature/behavior). Public in Extensions.
- **Samples**: `samples/NivaraChat/Helpers/AdaptiveTraining.cs` (new helpers; existing helpers unchanged). Sample code, not packaged public API, but used by tests/samples.
- **Tests**: `tests/Nivara.Tests/AutoDiff/LayaDecisionHeadTests.cs`, `tests/Nivara.Tests/Samples/AdaptiveTrainingTests.cs`, possibly `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerTests.cs`.
- **Docs**: `docs/LAYA.md`, possibly `DocsCoveragePins`/doc citation counts if citations added/changed.
- **Downstream callers**: all existing callers use default args; should be source-compatible. Binary compatibility: adding optional parameter is a binary-breaking change in .NET; acceptable if early and we control consumers, but should be called out.
- **Risk**: low-medium. Default path unchanged; opt-in path touches shared gradient flow. Main risk is incorrect joint gradient propagation (especially Silk) or unintended changes to existing detached behavior.

## Grounding (G1)

- [ ] Ground with microsoft-learn MCP (relevant .NET/API behavior, tensor/grad patterns as applicable).
- [ ] Navigate codebase with code-memory MCP (done initial: `LayaDecisionHead.ForwardActLogits`, `ScoreChoices`, `AdaptiveTraining`, `SilkLayaHeadTrainer.Backward`).
- [ ] Confirm decisions/red flags with human before implementation.

### Decisions / red flags for human (must clear before implementation)

1. **Joint gradient reach through scorer?** Issue says "action gradients into typeEmb/head layers". Un-detaching pooled row gives grads to `typeEmb` + head layers, but **not** to `scorer*` (scorer sits on marker rows; features are detached host-computed). Is that the intended "joint representation learning" contract, or should act loss also flow through scorer/marker path?
2. **Feature differentiability**: features are host-computed from scorer logits (detached). Keeping them detached is simple and matches "pooled row detached" as the stated mechanism. Making features differentiable is possible but larger. OK to keep features detached in this opt-in mode?
3. **API shape**: optional bool parameter `detachSharedRepresentation = true` on `ForwardActLogits`/`ForwardActionLogits`, and `propagateActToShared = false` on `SilkLayaHeadTrainer.Backward`? Alternative: options enum/record. Bool default preserves source compatibility; adding optional param is a binary-breaking change for external compiled consumers (acceptable early?).
4. **Joint optimizer weighting semantics**: issue asks for "joint optimizer weighting and regression tests". Proposed: `UpdateJoint(..., float choiceWeight=1f, float actionWeight=1f, ...)` computing weighted sum of choice/action losses over union params, with act forward using `detachSharedRepresentation:false`. Is loss-weighted sum the expected meaning of "optimizer weighting"? Any specific parameter-group weighting needed?
5. **Silk scope**: #1205 excluded Silk trainer work; #1260 does not mention Silk. Extending `SilkLayaHeadTrainer.Backward` is natural and low-risk. Include Silk joint propagation in this PR, or track separately?
6. **AdaptiveTraining report shape**: add new `AdaptiveJointTrainingReport`/metrics, or reuse existing records? I propose a small dedicated record for clarity.

## GitHub issues log

- [ ] #1260 — Optional joint representation learning for Laya act + choice paths (this plan)
- [ ] (add any deferred/follow-up issues discovered during execution here immediately)

# Validate VDM option labels and finite logits (#1915)

Follow-up edge hardening for the linear choice head after PR #1907. Base is `main` (`a416f4b0`), which already extracted shared scoring into `VdmChoicePolicy` and added the Silk twins. Branch: `khurram/1915`.

## GitHub issues log

- [ ] #1915 — validate option labels and finite logits/embeddings (this plan)

Create any newly discovered follow-up with `gh issue create --repo khurram-uworx/Nivara` at discovery time and record it here. Do not hold it in memory.

## Problem

`VdmLinearChoiceHead` and `SilkVdmLinearChoiceHead` copy the option list, optionally append `"none"`, and require at least two labels. They do not reject null, empty, whitespace, or ordinal duplicates. `Predict` then builds an ordinal dictionary, so a duplicate name overwrites the earlier probability. `noneIndex` is the last `VdmChoicePolicy.IsNone` hit, while `IsNone(argmax)` is true for any alias, so `"none"` plus `"no_match"` (or `"None"` plus `"none"`) resolves ambiguously when the threshold fires.

`Predict`, `Train`, and `CalibrateTemperature` do not reject non-finite embeddings or computed logits. The float `VdmChoicePolicy.Softmax` has no non-finite mass guard; the double overload does. `VdmTemperatureFit.Solve` falls back to `T=1` when the candidate NLL is non-finite, and if the baseline NLL is also non-finite it returns NaNs.

The strict `<` threshold is already implemented (`confidence < threshold`). No test pins equality. A zero embedding is an exact pin: `Linear<float>` bias is a zero array and no bias initializer is passed, so two options have probability exactly `0.5`.

## Decision

Reject ambiguous option sets. Do not document last-wins. Last-wins is the bug the two none paths already disagree on.

Rules, applied after the existing `includeNone` append:

- Reject null, empty, and whitespace labels. Do not trim. `" none "` stays a distinct non-none label.
- Uniqueness is ordinal, matching the dictionary and `IndexOfOption`. `"A"` and `"a"` stay distinct.
- At most one `IsNone` alias, using the existing ordinal-ignore-case check. One alias, including one supplied by `includeNone`, stays valid.

Cosine heads already reject caller-supplied none aliases and add one implicit none. Align them on empty, whitespace, and ordinal duplicates only. Do not change their none rule, threshold comparison, or zero-norm rejection.

## Proposed changes

### Shared option validation

Add `VdmChoicePolicy.ValidateLinearOptions(IReadOnlyList<string> options, bool includeNone)` that returns the stored label array (includeNone append, then the checks, then count >= 2). Both linear constructors call it before allocating weights. Silk must not validate only by falling into the CPU seed constructor: that allocates device buffers first.

Add `VdmChoicePolicy.ValidateCosineLabels(IReadOnlyList<string> labels, string paramName)` for null, empty, whitespace, ordinal duplicates, and the existing none rejection. Call it from `VdmCosineAbstentionChoiceHead.Score`, its `CalibrateTemperature` label loop, and `SilkVdmCosineAbstentionChoiceHead.Validate`. Keep the current none message.

Messages match `OutcomeStore` where the rule matches (`"Option must not be empty."`, `"Duplicate option '{label}' is not allowed."`). Do not call `OutcomeStore.ValidateOptionName`: it reserves ordinal `"none"`, which the linear head allows. Exceptions are `ArgumentException` with `paramName` `options` or `optionLabels` / `examples`. A null list stays `ArgumentNullException` at the existing call site.

Update the linear constructor remarks. No new public member. `PublicAPI.Unshipped.txt` does not change.

### Finite values

Add `VdmChoicePolicy.ValidateFinite(ReadOnlySpan<float> values, string paramName)` using `TensorPrimitives.IsFiniteAll`, with the empty-span vacuous-true shape `OutcomeStore.IsFinite` already uses. Zeros are finite and legal on the linear head. Do not copy cosine's zero-norm rejection.

Call it with the public parameter name:

- `ForwardLogits`: `embedding`, on both linear heads, before the matmul.
- `PrepareExamples`, `CalibrateTemperature`, and `EvaluateExamples`: `examples` (or the `paramName` already passed), before `ForwardLogits`, so the public name wins.

After the linear forward, non-finite logits throw `InvalidOperationException` before softmax, NLL, or the optimizer step. That is head state, not a bad argument. In `Train`, the throw is before that example's step. Earlier steps in the epoch are not rolled back.

Give the float `Softmax` the same non-finite mass guard the double overload already has. Both linear heads call that overload.

In `VdmTemperatureFit.Solve`, if the NLL that would be returned is non-finite, throw `InvalidOperationException` and do not apply. Keep the existing fallback: a non-finite or worse candidate still returns `T=1` when the baseline NLL is finite. Do not mark `Calibrated` on the throw. This covers CPU and Silk calibration without changing the `T=1` contract.

### Equality pin

CPU test: two options, `new float[dimensions]`, `abstentionThreshold: 0.5`. Assert `Confidence == 0.5` exactly, `Abstained` is false, and `Choice` is `Options[0]` (`ArgMax` uses `>`). Silk uses the same comparison; do not add a GPU test for this pin.

## Blast radius

- `VdmChoicePolicy` — new validators and the float softmax guard. Callers: both linear heads, both cosine heads, `VdmTemperatureFit` is separate.
- `VdmLinearChoiceHead` constructor, `ForwardLogits`, `PrepareExamples`, `CalibrateTemperature`, `EvaluateExamples`, train loops. Downstream: `VdmDecisionClient` only sees decisions from a successfully constructed head. Existing valid tests must keep passing.
- `SilkVdmLinearChoiceHead` constructor and the same entry points. Its seed path constructs a CPU head with `includeNone: false` and the already expanded labels, so the CPU constructor must accept that list.
- `VdmCosineAbstentionChoiceHead` and `SilkVdmCosineAbstentionChoiceHead` label checks only. `NormalizeInPlace` stays the finite/zero-norm gate.
- `VdmTemperatureFit.Solve` — both heads. The `T=1` comparison stays.
- Tests: `VdmLinearChoiceHeadTests`, `CosineAbstentionChoiceHeadTests`. Silk label rejection can be asserted without a device if the constructor throws before `Allocate`; if the runtime null-check is first, pass a substitute only if one already exists, otherwise cover Silk by the shared policy test and the CPU constructor. Do not start a GPU run for this.
- Docs pins do not move. `docs/TODO.md` is scan-excluded. No new `docs/*.md` citation.

## Out of scope

No public signature change, no label trimming, no case-folding of ordinary labels, no change to `ThresholdAbstentionChoice`, no change to the `T=1` / `Calibrated` contract, no Silk GPU equality test, no learning-rate validation on the CPU head (Silk already checks it; not this issue).

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Ask before the full suite. The issue's filter is the changed area.

## Planned commits

1. `docs: plan option and finite validation for VDM choice heads in TODO.md`
2. Reject invalid and ambiguous VDM option labels.
3. Reject non-finite embeddings, logits, and calibration NLL, and pin threshold equality.
4. `docs: remove TODO.md — plan executed` after G2.

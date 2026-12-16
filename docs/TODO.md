# TODO: Generic cosine-abstention VDM choice head (#1897)

Branch: `khurram/vdm-cos-abstention` (off `khurram/vdm-outcome-store`, PR target `khurram/vdm-outcome-store`).

## Problem

`VdmLinearChoiceHead` (`src/Nivara.Extensions/AI/VdmChoiceHead.cs`) is a task-trained linear choice family (learned `Linear<float>` + Adam + cross-entropy) over a single state embedding. It is not a generic zero-shot/question-aware scorer. Issue #1897 asks for a second generic head that scores choices from pre-embedded vectors using reference-VDM-style centered-cosine + temperature + abstention (`none`), without replacing the trained head.

## Grounding (G1)

- Codebase (code-memory): existing VDM surface is `VdmLinearChoiceHead`/`VdmChoiceDecision`/`LabeledExample`/`TrainingSummary` (`VdmChoiceHead.cs`), `VdmDecisionClient` (holds `VdmLinearChoiceHead?`, predicts from state embedding only; no question), `VdmDecisionMetadata/Options`, tests under `tests/Nivara.Tests/Vdm/`, sample `samples/NivaraVdm/`. No existing `*Cosine*Abstention*` symbol. `Nivara.Extensions` already references `System.Numerics.Tensors` (TensorPrimitives available); no new package dep needed.
- Reference semantics captured in #1897: centroid-center options+question, L2-normalize centered option/question vectors; option logits = `dot(state_norm, option_hat) / Temperature`; none logit = constant `NoneIntercept = baselineNoneLogit / baselineTemperature` in heuristic (zero MLP) or optional MLP over `[state; qhat]` with exact/erf GELU; softmax over `[option logits..., none] / calibrationTemperature`; abstention when none wins / threshold. Heuristic defaults (reference): `baselineTemperature=0.067`, `baselineNoneLogit=0.075`, `choiceTemperature=1.050`; heuristic is uncalibrated.
- Microsoft-learn grounding (BCL): `System.Numerics.Tensors.TensorPrimitives` provides span-based numeric primitives (dot/norm-like operations) suitable for cosine/centering without new deps; .NET tensor APIs remain the preferred span-first path per AGENTS. (No new/unstable BCL type assumptions beyond float/double math.)
- Blast radius: additive only. New public type in `Nivara.Extensions.AI` + PublicAPI.Unshipped entry + new tests. No changes to `VdmLinearChoiceHead` behavior, no `VdmDecisionClient` behavior change, no core changes. Risk limited to new API surface/pack validation.

## Decisions (resolved for implementation; defensible defaults)

- **Name:** `VdmCosineAbstentionChoiceHead` (valid C# identifier; matches `Vdm*` family. Issue text used a hyphenated sketch name.)
- **None slot:** head always models an implicit `none` outcome (K+1 logits/probabilities). `Probabilities` includes supplied option labels plus canonical `"none"` (so `NoneProbability` is observable). Caller-supplied labels that are `none`/`no_match` are rejected (`ArgumentException`) to avoid duplicate/ambiguous none-slot semantics.
- **Formula:** centroid = mean(option vectors) (float64 accumulator). Center question/options by centroid; L2-normalize centered vectors. State is L2-normalized before scoring. Option logits = `dot(stateHat, optionHat_i) / HeadTemperature`. Heuristic none logit constant = `baselineNoneLogit / baselineTemperature` (zero MLP). Final probabilities = softmax(`logits / calibrationTemperature`) where `calibrationTemperature` defaults to configured choice temperature. `Calibrated=false` for heuristic.
- **Abstention threshold:** implemented (`double? abstentionThreshold`); when provided, value must be in [0,1]. Abstain when none wins OR (threshold provided and best-option confidence < threshold).
- **No client integration:** `VdmDecisionClient` remains typed to `VdmLinearChoiceHead` / no question input; integration deferred. A future weighted/loaded mode can be added via internal weights/factory seam without breaking heuristic.

## Proposed changes

1. **`src/Nivara.Extensions/AI/VdmCosineAbstentionChoiceHead.cs`** (new)
   - `sealed class VdmCosineAbstentionChoiceHead` in `Nivara.AI`.
   - `static Heuristic(int dimensions, double baselineTemperature=0.067, double baselineNoneLogit=0.075, double choiceTemperature=1.050)` validates args and returns heuristic instance.
   - `Score(ReadOnlySpan<float> state, ReadOnlySpan<float> question, IReadOnlyList<ReadOnlyMemory<float>> optionEmbeddings, IReadOnlyList<string> optionLabels, double? calibrationTemperature = null, double? abstentionThreshold = null) -> VdmChoiceDecision`.
   - Convenience overload accepting `ReadOnlyMemory<float>` state/question (trivial wrappers) only if helpful; keep small.
   - Private helpers: validation, centroid/centering (span/TensorPrimitives), L2 normalize (zero-norm => `ArgumentException`), dot-product cosine logits, stable softmax.
   - Internal seam for future weighted MLP/loaded weights (private fields/ctor), not public.

2. **`src/Nivara.Extensions/PublicAPI.Unshipped.txt`** - add new public API entries.

3. **`tests/Nivara.Tests/Vdm/CosineAbstentionChoiceHeadTests.cs`** (new)
   - Heuristic deterministic probabilities sum to ~1 (includes `none`), stable.
   - Centering/prewarm effect (common-offset shift handled by centroid centering).
   - Abstention when options weakly aligned / none dominates; `Abstained` and choice `none`.
   - Threshold maps low-confidence to none.
   - Dimension mismatch throws (state/question/option/label count).
   - Zero-norm option/question/state throws deterministic ArgumentException.
   - Existing linear-head tests remain unchanged.

4. **DocsCoveragePins / docs** - no new docs file added. No citation/count changes expected; verify before PR.

## Planned commits

1. `docs: plan cosine-abstention VDM choice head (#1897)`
2. `feat: add cosine-abstention VDM choice head (#1897)`
3. `test: cover cosine-abstention VDM choice head (#1897)` (may be combined with feat if small; prefer one logical unit)
4. `docs: remove TODO.md — plan executed` (only after G2 clear)

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Vdm"`
- Pack validation (before push): `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` (and core if affected; core not expected)
- G2: review branch as a whole + against this TODO; confirm DocsCoveragePins unaffected.

## GitHub issues log

- [ ] #1897 — Add generic cosine-abstention VDM choice head (this work)

## Deferred / follow-ups

- (none yet; create issue immediately if discovered during execution)

# Close the two VDM validation gaps on khurram/1915

Update PR #2097. Do not open issues. The two gaps left after #1915:

- `VdmLinearChoiceHead` does not reject a non-finite or non-positive learning rate. `SilkVdmLinearChoiceHead` already does, before it allocates.
- Linear `DecideAsync` calls `Predict`, so a non-finite state embedding throws with `paramName` `embedding`. The public parameter is `context`. Cosine `DecideAsync` has the same miss: `Score` names `state`.

## GitHub issues log

- [x] #1915 — this branch. No new issue. The human asked to close these gaps here.

## Proposed changes

### Learning rate

Add `VdmChoicePolicy.ValidateLearningRate(float value, string paramName)`. Same rule Silk already uses: finite and `> 0`, `ArgumentOutOfRangeException`, message `Learning rate must be finite and positive.`, and pass the value. Call it from the CPU private constructor before `new Linear` / `new Adam`, and replace Silk's inline check with the same call. A bad rate must not build weights.

### DecideAsync parameter name

After the existing applicability returns (`null` when the head does not cover the request), and before `Predict` or `Score`, call `ValidateFinite(context.StateEmbedding.Span, nameof(context))`. Do this on both linear heads and both cosine heads. Direct `Predict` / `Score` / `ForwardLogits` keep their own parameter names. An inapplicable request still returns `null` even if the embedding is non-finite.

## Tests

- CPU constructor: `NaN`, both infinities, `0`, and a negative rate throw `ArgumentOutOfRangeException` with `paramName` `learningRate`.
- CPU `DecideAsync`: covered options plus a non-finite state embedding throw `ArgumentException` with `paramName` `context`. Uncovered options still return `null`.
- Cosine `DecideAsync`: same `context` name when the request is applicable. Do not add a GPU test. Silk calls the same helpers.

## Out of scope

Dimension-mismatch messages that already omit a parameter name. Adam's own step-time check. No public signature change.

## Verification

- Release build of Extensions.
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.VdmLinearChoiceHeadTests|FullyQualifiedName~Nivara.Tests.Vdm.CosineAbstentionChoiceHeadTests"`
- Whitespace format gate.
- Update the PR body and add a comment. Push is required because the human asked to update PR #2097.

## Planned commits

1. `docs: plan the two remaining VDM validation gaps in TODO.md`
2. Reject a non-finite or non-positive VDM learning rate.
3. Name `context` when `DecideAsync` rejects a non-finite state embedding.
4. `docs: remove TODO.md — plan executed` after G2.

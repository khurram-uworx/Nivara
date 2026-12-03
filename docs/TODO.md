# TODO: #1560 Mixed Linear/Embedding trainable-native backward path

## Problem

Issue: #1560 (milestone 1.5.6, `enhancement, high, tensors`). Blocked by #1557 (ADR-012, CLOSED) and #1558 (CLOSED). Blocks #1561. Coordinate with #1559 (OPEN).

`Linear<TModel,TWeight>` and `Embedding<TModel,TWeight>` currently compute mixed-dtype weight grads in `TModel` and narrow them per-micrograd into `TWeight` via `TWeight.CreateChecked(...)` before `AccumulateGradient` into `weight.Tensor` (`Linear.cs:175-193`, `Embedding.cs:219-235`). ADR-012 Tier A forbids this for **trainable** native weights: F32/TModel master is authoritative; grads accumulate in master; narrowing happens only at explicit sync boundaries (post-optimizer-step via `Parameter.OnStepped -> PostStepSync`, already wired by #1558/#1559 commits).

Current mixed registration is `RegisterMixedParameters(weight)` (frozen/non-trainable mixed storage). Trainable mixed must use `RegisterTrainableMixedParameters` with a `TrainableMixedParameter<TModel,TWeight>` (master `Parameter<TModel>`, native `Parameter<TWeight>`). `Module.GetParameters()` already returns masters.

## Decisions / red flags (G1 - escalate before implementing if unresolved)

1. **Tier A contract change for existing mixed training tests**: `MixedPrecisionTrainingTests.cs` currently trains by stepping `Parameter<BFloat16>` directly with `SGD<BFloat16>`. Tier A means stepping the float master with `Optimizer<float>`; native is synced by PostStepSync. I will update these two tests to the ADR-012 pattern (master stepped via `SGD<float>`/module.GetParameters(), assert loss decrease/no NaN/Inf). This is an intentional contract alignment, not a silent regression. **Need human confirmation if the old BFloat16-direct stepping path must remain supported.**
2. **BindWeight/LoadStateDict on trainable mixed**: ADR-012 says "Native weight loaded/bound for inference - Master not required unless trainable. Parameter becomes trainable native - Materialized/initialized from native weight..." For a trainable mixed Linear/Embedding, BindWeight(TWeight tensor) should materialize/update master from native and keep native synced. I will keep zero-copy bind for same-dtype; for mixed trainable I will copy into native/master as needed (zero-copy impossible across dtype). `LinearLoadPathTests.LoadStateDict_OnUninitialized_MixedDtype_DefaultsRequiresGradTrue` expects `Weight.Tensor.RequiresGrad == true` - under Tier A the native tensor is not grad-tracked (master is). I will update this expectation to assert master trainability/native synced semantics, documenting the ADR-012 reason. **Confirm.**
3. **#1559 is OPEN**: post-step sync hook exists (`Parameter.OnStepped`, optimizers call it). 1560 should not reimplement optimizer semantics; it only needs backward to accumulate into master and correct registration/sync.

## Proposed changes

### A. Linear<TModel,TWeight> (`src/Nivara/AutoDiff/Nn/Linear.cs`)

- Add field `TrainableMixedParameter<TModel, TWeight>? trainableWeight;` (or track master/native pair). Keep `weight` as native `Parameter<TWeight>?` for `Weight` property / BindWeight / gather compatibility.
- Construction (mixed, `!skipWeightInitialization`): create native weight tensor (TWeight, requiresGrad:false - native storage) and master tensor (TModel, requiresGrad:true, initialized from native values converted to TModel). Create `TrainableMixedParameter` with name "Weight", master, native. Register with `RegisterTrainableMixedParameters`. Set `weight = trainableWeight.Native`. Apply weight initializer to **master**? Careful: initializers are `IInitializer<TWeight>` today. For Tier A, initialize native then materialize master from native, or initialize master and sync native. Prefer initializing native with existing TWeight initializer then copying to master + syncing, to preserve initializer behavior.
- Same-dtype path unchanged (`RegisterParameterObject`).
- `Uninitialized`: unchanged shape (weight null). BindWeight/LoadStateDict will materialize.
- `BindWeight`: if `trainableWeight != null`, update native tensor and rebuild master from bound native (TWeight->TModel copy), sync native, preserve trainability. If `weight is null` and mixed dtype, create trainable mixed pair from bound native tensor (default trainable). If same-dtype, keep current zero-copy behavior.
- `Forward`: `shouldTrack` should include `trainableWeight?.Master.Tensor.RequiresGrad ?? weight?.Tensor.RequiresGrad ?? false`. Backward weight grad: if `trainableWeight` exists and master.RequiresGrad, compute dW in TModel (`GradKernels.MatMul` into TModel buffer) and `AccumulateGradient<TModel>(trainableWeight.Master.Tensor, NivaraColumn<TModel>.CreateFromOwnedArray(bGradArr))` - NO narrowing. If frozen/non-trainable mixed (old RegisterMixedParameters path, if any) or same-dtype, keep existing behavior. Ensure OpNode inputs include master when it participates? OpNode inputs are the graph edge set; master grad is accumulated directly (like bias through AddBias path? No - look up AddBias: it creates its own node). Here we accumulate into master tensor directly inside Linear's backward lambda; master must be reachable for ZeroGrad/graph. Safest: include master tensor in nodeInputs when trainable mixed and master requires grad.
- `StateDict`: for trainable mixed, master is already exposed by Module.StateDict via GetParameters; but Linear overrides StateDict and adds Weight converted from TWeight. Need to avoid duplicate/conflicting "Weight" key. Since Module.StateDict now includes masters (trainable mixed) via GetParameters(), Linear should not overwrite with TWeight-converted value for trainable mixed case; instead return base.StateDict() or ensure it contains master. For frozen mixed/same-dtype keep current behavior.
- `LoadStateDict`: when loading "Weight" key (TModel tensor), for trainable mixed create/update master from source and sync native. For same-dtype keep zero-copy/clone bind. For frozen mixed keep convert-to-TWeight. Must work with Module.LoadStateDict's final SyncTrainableMixedParameters().

### B. Embedding<TModel,TWeight> (`src/Nivara/AutoDiff/Nn/Embedding.cs`)

- Mirror Linear: add trainable mixed pair for mixed dtype default trainable. Weight property returns native.
- `ShouldTrack()` -> `GradientUtils.IsGradEnabled && (trainableWeight?.Master.Tensor.RequiresGrad ?? weight!.Tensor.RequiresGrad)`.
- `ForwardCore`: when trainable mixed master requires grad, accumulate `gAcc` (TModel) directly into `trainableWeight.Master.Tensor` via `AccumulateGradient<TModel>` - no narrowing. Keep reshape behavior. Include master in nodeInputs.
- `BindWeight/StateDict/LoadStateDict`: same compatibility rules as Linear.
- `GatherRows`: reads from native weight span - unchanged (native stays synced).

### C. Module / Parameter / shared

- No new public API expected beyond what #1558 added (already in PublicAPI.Unshipped.txt). Verify.
- `Module.LoadStateDict` already syncs trainable mixed params - good.
- `GetParameters()` already returns masters - good.
- Ensure `Freeze/Unfreeze/SetRequiresGrad` interact correctly with Linear/Embedding trainable mixed (Module.SetRequiresGrad already handles trainableMixedParameters; but Linear/Embedding also register weight as native - avoid double handling). Register trainable mixed only in trainableMixedParameters, not in mixedParameters.

### D. Tests

- Update `MixedPrecisionTrainingTests.cs` to Tier A pattern:
  - `LinearMixed_Bf16Weights_TrainingLossDecreases`: use `SGD<float>` (or AdamW<float>) on `model.GetParameters().Values`; zero grads via `GradientUtils.ZeroGrad(model.Parameters().Values)` (masters included). Assert loss decreases, finite, no NaN/Inf.
  - `EmbeddingMixed_Bf16Weights_TrainingLossDecreases`: same pattern.
  - Keep StateDict round-trip tests; adjust if semantics changed (master round-trip through TModel dict is natural).
- Add trainable Half coverage (Linear and/or Embedding) as issue requests.
- Add freeze/requires-grad/no-grad tests for mixed trainable Linear/Embedding (frozen weight remains non-updated, inference behavior unchanged).
- Update `LinearLoadPathTests.LoadStateDict_OnUninitialized_MixedDtype_DefaultsRequiresGradTrue` if contract changes (native not grad-tracked, master is) - document reason.
- Add targeted tests in MixedPrecisionTrainingTests or NnTests for BindWeight/LoadStateDict with trainable mixed.

### E. Docs / cleanup

- Update `docs/plan/NATIVE-TRAINING.md` issue index #1560 status when done (if appropriate) - small traceability.
- Do not change ADR-012.

## Blast radius

- **Direct:** `Linear<TModel,TWeight>`, `Embedding<TModel,TWeight>` - constructors, Forward, BindWeight, StateDict, LoadStateDict, ShouldTrack/shouldTrack, backward lambdas.
- **Indirect callers:** any module containing Linear/Embedding mixed (LoRA, Llama, BERT, ModernBERT, Laya, samples). Same-dtype path unchanged. Frozen mixed inference path should be unchanged if we preserve RegisterMixedParameters for frozen cases; but need to be careful with default trainable construction.
- **Tests covering:** `MixedPrecisionTrainingTests`, `LinearLoadPathTests`, `EmbeddingLoadPathTests`, `BFloat16Tests`, `HalfTests`, `NnTests`, `LoRALinearTests`, `TrainableMixedParameterTests`, `OptimizerTests`, `SerializationTests`, model tests. Targeted first.
- **Public API:** no new public types/methods expected; existing signatures unchanged. Weight property still returns `Parameter<TWeight>?`.

## Verification

1. `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
2. Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~MixedPrecisionTrainingTests|FullyQualifiedName~TrainableMixedParameterTests|FullyQualifiedName~LinearLoadPathTests|FullyQualifiedName~EmbeddingLoadPathTests|FullyQualifiedName~NnTests.Linear|FullyQualifiedName~NnTests.Embedding|FullyQualifiedName~LoRALinearTests"`.
3. Broader AutoDiff if green: `--filter "FullyQualifiedName~Nivara.Tests.AutoDiff"`.
4. BFloat16/Half targeted: `--filter "FullyQualifiedName~BFloat16Tests|FullyQualifiedName~HalfTests"`.
5. Docs snippet gate only if docs touched.

## Planned commits

1. `docs: plan #1560 mixed trainable-native backward in TODO.md`
2. `feat(autodiff): add Tier A trainable-native master backward for Linear mixed`
3. `feat(autodiff): add Tier A trainable-native master backward for Embedding mixed`
4. `test(autodiff): cover mixed trainable-native Linear/Embedding Tier A behavior`
5. `docs: update native-training plan status for #1560` (if needed)
6. `docs: remove TODO.md — plan executed` (after G2 clears)

## GitHub issues log

- [ ] (none yet - create immediately if deferred work/concern found during execution)

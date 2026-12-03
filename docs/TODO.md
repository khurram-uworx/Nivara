# TODO: #1559 - Optimizer master-weight stepping and native sync

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1559
ADR: `docs/adr/012-native-training-mixed-precision-contract.md` (Tier A, #1557)
Plan: `docs/plan/NATIVE-TRAINING.md`

#1558 delivered the trainable mixed parameter surface (`ITrainableMixedParameter`,
`TrainableMixedParameter<TModel,TWeight>`, `Module.RegisterTrainableMixedParameters`,
`GetTrainableMixedParameters`, `SyncTrainableMixedParameters`, masters included in
`GetParameters()/StateDict()/LoadStateDict()`). Existing optimizers can already step
F32 masters because masters are normal `Parameter<TModel>` entries.

Gap: **native storage is not synced after optimizer `Step()`**. ADR-012 requires
post-optimizer-step sync by default and states "Forward passes for trainable native
parameters must not observe stale native storage after a completed optimizer step.
Implementations may add explicit sync APIs, but must not make correctness depend on
an undocumented sync point." `TrainableMixedMaster_CanBeSteppedByExistingOptimizer`
proves master stepping works but does not assert native sync.

#1559 must also ensure optimizer state save/load round-trips for mixed/native-weight
training flows (ADR-scoped behavior) and validate BF16/Half as `TWeight` with F32
compute/master path end-to-end for at least one optimizer, with no regression in
existing optimizer/BFloat16/Half tests.

## Grounding / decisions (G1 - resolve before implementation)

- [ ] Ground via microsoft-learn MCP: `IFloatingPointIeee754`, `BFloat16`/`Half`
      conversion/narrowing behavior, `TensorPrimitives`/generic math patterns relevant
      to optimizer kernels and type conversion. Confirm no .NET 11 API assumption is wrong.
- [ ] Verify ADR-012 sync boundary against issue wording: optimizer step must leave
      native storage consistent. Preferred mechanism: internal `Parameter<T>` post-step
      sync callback wired by `TrainableMixedParameter`, invoked by optimizers after
      parameter update/touch. This avoids extending public `Optimizer` surface (issue asks
      to document/get approval before merging if public surface extension is needed).
- [ ] Confirm no other sync boundary is required by #1560/#1561 contract (TrainingLoop
      may also call `Module.SyncTrainableMixedParameters()`; idempotent is fine).
- [ ] **Decision/red flag check:** if any of the above reveals a contract conflict or
      requires public Optimizer API extension, STOP and involve human before implementing.

## Proposed changes

### 1. Parameter post-step sync hook (internal, no public API change)

File: `src/Nivara/AutoDiff/Nn/Parameter.cs`

- Add internal post-step sync callback, e.g. `internal Action? PostStepSync { get; set; }`.
- Add internal method `internal void NotifyStepped()` that bumps version/touch semantics as
  today **or** is called after Touch; alternatively invoke callback from optimizer via
  a helper. Preferred: keep `Touch()` semantics unchanged; add
  `internal void InvokePostStepSync()` or have optimizer call callback after `Touch()`.
  Need to be careful not to change existing Touch behavior.

Sketch:

```csharp
internal Action? PostStepSync { get; set; }

internal void OnStepped()
{
    Touch();
    PostStepSync?.Invoke();
}
```

Optimizers would call `param.OnStepped()` instead of `param.Touch()` in Step paths.
This keeps the step+sync boundary atomic from the optimizer perspective.

### 2. Wire TrainableMixedParameter master callback

File: `src/Nivara/AutoDiff/Nn/TrainableMixedParameter.cs`

- In constructor / when master is assigned, set `Master.PostStepSync = SyncNativeFromMaster`.
- In `Dispose()`, clear callback if still pointing to this instance to avoid dangling refs.
- In `SetRequiresGrad`/freeze/unfreeze paths, ensure callback remains correct.
- Consider `SyncNativeFromMaster()` allocation cost (already present) - correctness first.

### 3. Optimizers invoke post-step boundary

Files: `src/Nivara/AutoDiff/Optimizer/SGD.cs`, `Adam.cs`, `AdamW.cs`

- Replace `param.Touch()` with `param.OnStepped()` (or equivalent) after successful
  in-place update. This triggers sync for trainable mixed masters; no-op for regular params.
- Verify all Step() sites: SGD (momentum/no-momentum), Adam, AdamW.
- No change to ZeroGrad(), StateDict(), LoadStateDict() semantics expected; state buffers
  remain F32/T for masters as normal Parameter<T>.

### 4. Tests

Files: `tests/Nivara.Tests/AutoDiff/OptimizerTests.cs` (or new focused test file if cleaner),
`tests/Nivara.Tests/AutoDiff/TrainableMixedParameterTests.cs`, possibly targeted additions.

- Assert native storage is synced after optimizer Step for SGD/Adam/AdamW with
  `TrainableMixedParameter<float, BFloat16>` master (no manual Sync call).
- Validate BF16 and Half as `TWeight` with F32 compute/master path Tier A end-to-end for
  at least one optimizer (issue requirement) - include both dtypes where practical.
- Optimizer StateDict/LoadStateDict round-trip for mixed/native-weight training flow:
  step, save state, new optimizer, load state, continue stepping; verify deterministic
  continuation and native sync remains correct.
- Verify ZeroGrad/param-group behavior unchanged for mixed masters.
- Keep existing `TrainableMixedMaster_CanBeSteppedByExistingOptimizer` passing (it should).

## Blast radius

| Area | Files | Risk | Notes |
|---|---|---:|---|
| Parameter | `src/Nivara/AutoDiff/Nn/Parameter.cs` | Medium | Sealed public type; adding internal callback only. Touch/Version semantics must remain unchanged for existing callers. |
| TrainableMixedParameter | `src/Nivara/AutoDiff/Nn/TrainableMixedParameter.cs` | Medium | Wires callback; dispose/replace safety important. |
| Optimizers | `Optimizer.cs`, `SGD.cs`, `Adam.cs`, `AdamW.cs` | High | Step() is the hot training boundary; all three must sync. Abstract Step() contract means subclasses must cooperate; in-repo subclasses updated. |
| Module | `Module.cs` | Low | No planned change; existing SyncTrainableMixedParameters remains for explicit/manual/training-loop use. |
| Public API | `src/Nivara/PublicAPI.Unshipped.txt` | Low | No public API extension planned; confirm no PublicApiAnalyzers delta. |
| Tests | `OptimizerTests.cs`, `TrainableMixedParameterTests.cs`, `BFloat16Tests.cs`, `HalfTests.cs`, `MixedPrecisionTrainingTests.cs` | Low | Targeted additions; no contract-relaxing edits to existing tests. |

Downstream: all optimizer users, training loops, samples using optimizers. Behavior change is
additive (extra sync for trainable mixed masters that previously were stale); regular params
see no callback.

## Verification

- Ask before running any `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted Release tests:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~OptimizerTests|FullyQualifiedName~TrainableMixedParameterTests|FullyQualifiedName~BFloat16Tests|FullyQualifiedName~HalfTests|FullyQualifiedName~MixedPrecisionTrainingTests"`
- Broader AutoDiff if needed after targeted pass (ask before running).
- No full suite unprompted.

## Planned commits

1. `docs: plan #1559 optimizer master-weight sync in TODO.md`
2. `feat(autodiff): sync trainable mixed native storage after optimizer step` (Parameter hook + TrainableMixedParameter wiring + SGD/Adam/AdamW Step)
3. `test(autodiff): cover optimizer mixed-master sync and state round-trip` (targeted tests for #1559 acceptance)
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] None yet. As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record it here.

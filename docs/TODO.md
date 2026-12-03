# TODO: #1558 Mixed trainable parameter surface and master-weight contract

## Problem

Issue [#1558](https://github.com/khurram-uworx/Nivara/issues/1558) (High, milestone 1.5.6, labels `enhancement, high, tensors`) asks for the API contract for trainable native-dtype (`TWeight`) parameters (e.g. BF16/F16 stored weights) so they are usable with the existing training/optimizer story without breaking `Module<TModel>` semantics.

Current state:
- `Module<T>` exposes `GetParameters()/Parameters()/StateDict()/LoadStateDict()` as same-T `Parameter<T>` / `ReverseGradTensor<T>` only (`src/Nivara/AutoDiff/Nn/Module.cs:168-278`).
- Mixed-typed weights are registered via `RegisterMixedParameters<TWeight>` and stored as `List<object>`; exposed only as internal `MixedParameterObjects` (`Module.cs:14,155-161,218`). Not optimizer-facing.
- `Parameter<T>` is a sealed single-tensor wrapper with `Name`, `Tensor`, `Version`, `Touch`, `Dispose` — no master/native dual representation (`src/Nivara/AutoDiff/Nn/Parameter.cs`).
- `Optimizer<T>` parameter groups take only `Parameter<T>` (`src/Nivara/AutoDiff/Optimizer/Optimizer.cs:50-163`).
- Mixed `Linear<TModel,TWeight>` / `Embedding<TModel,TWeight>` register weight as mixed when `TWeight!=TModel`, and backward narrows grads via `TWeight.CreateChecked` into native weight tensor (`Linear.cs:175-188`, `Embedding.cs:219-235`) — lossy for trainable native weights (addressed by #1560, but #1558 must enable it).
- `MixedPrecisionTrainingTests.cs` shows current workaround: reach into `model.Weight!` (Parameter<BFloat16>), use separate `SGD<BFloat16>`, manually zero mixed grad.
- `ModelSerializer`/`Checkpoint`/`TrainingLoop` are single-T; checkpoint format is `nivara-ss-v2`/`nivara-ckpt-v2` (`ModelSerializer.cs:37-38`). #1561 owns checkpoint integration; #1558 must not break existing behavior.

Blocked by #1557 / ADR-012 (merged, PR #1633; ADR status "Proposed"). Blocks #1559, #1560, #1561.

## Grounding / decisions (G1 - requires human clearance before implementation)

ADR-012 decisions that constrain this work:
- Tier A: F32 master + F32 optimizer state authoritative for trainable native weights; native `TWeight` storage synced from master at defined boundaries; no per-micrograd narrowing. Post-step sync default.
- Master ownership in parameter/module trainable-native representation, not optimizer-only side tables.
- Extend existing APIs; no parallel mixed-training types. Preserve single-T behavior.
- `GetParameters()` remains canonical trainable optimizer surface unless a deliberately reviewed additive API is introduced; must not silently change meaning for f32 modules.
- Separate registered mixed storage from trainable mixed parameter. `RegisterMixedParameters<TWeight>` remains valid for frozen/storage ownership/disposal; do not overload with ambiguous trainable behavior.
- Trainable native weights need explicit logical identity visible to module state, optimizer registration, and checkpoints.
- Freeze/unfreeze: frozen native no master/optimizer state. Trainable native: freezing disables grad accumulation/optimizer updates; master may be retained or released by documented policy, but native storage must be left consistent/synced. Unfreezing recreates/reattaches required trainable state.
- Backward accumulates into F32 master/grad buffers for trainable native; narrowing only on sync/export/save. `CreateChecked` narrowing removed/bypassed for trainable-native by #1560.
- Checkpoint format simple, consistent, versioned; legacy backward compat not required. #1561 owns format.

### Key design decisions to confirm

**D1 - Representation:** Add a new sealed `TrainableMixedParameter<TModel, TWeight>` (name TBD; XML-documented public type in `Nivara.AutoDiff.Nn`) that owns:
- `Parameter<TModel> Master` — F32/TModel authoritative trainable parameter (optimizer-facing, grad accumulation).
- `Parameter<TWeight> Native` — native storage parameter used by forward/read paths; synced from master.
- `string Name`, `int[] Shape`, dtype metadata as needed.
- `SyncNativeFromMaster()` (narrow master->native; explicit sync boundary for #1559).
- `bool IsFrozen` / `SetRequiresGrad(bool)` / `Freeze()` / `Unfreeze()` semantics consistent with module.
- `Dispose()` releases master+native.

This keeps `Parameter<T>` sealed/single-T and avoids parallel training types. It gives explicit logical identity.

**D2 - Optimizer discoverability / GetParameters() contract:** Register the `Master` (`Parameter<TModel>`) in module's same-T parameter list so `GetParameters()/Parameters()/optimizers` see it naturally, AND track the trainable-mixed pair in a dedicated module-owned collection for sync/freeze/disposal/state-dict. `GetParameters()` continues returning only `Parameter<TModel>` entries — master qualifies; no behavioral regression for existing modules. This makes masters canonical optimizer surface without changing GetParameters() return type.

*Risk to confirm:* `GetParameters()` will include master params for trainable-mixed registrations. That is intended by ADR ("canonical trainable parameter surface for optimizers"). Existing f32 modules unaffected. Existing mixed-frozen modules (RegisterMixedParameters) unaffected.

**D3 - Registration API:** Add explicit additive API on `Module<TModel>`, e.g. `RegisterTrainableMixedParameters<TWeight>(params TrainableMixedParameter<TModel,TWeight>[] parameters)` where `TWeight : struct, IFloatingPointIeee754<TWeight>`. Do **not** overload `RegisterMixedParameters<TWeight>` with trainable semantics. `RegisterMixedParameters<TWeight>` remains frozen/storage-only and its XML docs are clarified.

**D4 - Enumeration/inspection:** Add additive module API to enumerate trainable mixed params, e.g. `IReadOnlyList<TrainableMixedParameter<TModel, TWeight>> GetTrainableMixedParameters<TWeight>()` is awkward because TWeight varies; better a non-generic read-only view or typed enumeration pattern. Options:
- `IReadOnlyList<object> TrainableMixedParameterObjects` (internal, like existing) + typed `GetTrainableMixedParameters<TWeight>()` / `TryGetTrainableMixedParameter`? Or
- an `ITrainableMixedParameter` non-generic interface exposing Name, Shape, Sync, Freeze/Unfreeze, Dispose, DTypes, Master/Native as non-generic accessors/object? 
- simplest: `IReadOnlyList<ITrainableMixedParameter>` public/internal as needed + typed master/native accessors.

I need to pick the smallest ADR-compliant surface. I'll propose a non-generic `ITrainableMixedParameter` interface (or abstract base) for enumeration/sync/disposal and a generic `TrainableMixedParameter<TModel,TWeight>` implementation. Module exposes `IReadOnlyList<ITrainableMixedParameter> TrainableMixedParameters { get; }` (or Get method) for sync/inspection. Optimizers do not need it; they use masters via ParameterGroups/GetParameters().

**D5 - StateDict/LoadStateDict:** Current StateDict returns `Dictionary<string, ReverseGradTensor<T>>` cloned from same-T `Parameters()`. If master is registered in same-T params, StateDict will naturally include it — OK for master state. Native storage also needs to be restorable/syncable. ADR allows additive, versioned representation for mixed/trainable-native modules; exact key schema for #1558/#1561.

Proposal for #1558 (minimal, compatible):
- Keep existing `StateDict()/LoadStateDict(IReadOnlyDictionary<string, ReverseGradTensor<T>>)` behavior unchanged for existing keys. Masters appear as normal TModel params when registered.
- Add additive API for trainable-mixed state if needed, or include native state under a documented key scheme (e.g. `<name>.native` / `<name>.master`?) — needs care not to break strict loading. Alternatively, provide `SyncTrainableMixedParameters()` and let #1561 define checkpoint format; module StateDict remains same-T and trainable-mixed native state handled by additive method.

*This is a real decision point; I will flag at G1.*

**D6 - Freeze/unfreeze master policy:** On Freeze, sync native from master, set master/native RequiresGrad false (or rebuild as today), disable grad accumulation. Retain master by default (simpler, deterministic) unless policy says release; ADR allows either if documented. On Unfreeze, ensure master requiresGrad true and native synced/consistent. I propose retain master.

**D7 - Sync boundary:** `SyncNativeFromMaster()` on trainable-mixed param and `SyncTrainableMixedParameters()` on Module. #1559 will call after optimizer step. Forward for trainable native must not observe stale native storage after completed optimizer step — enforced by #1559 calling sync; #1558 provides the mechanism.

## Blast radius

| Area | Files | Risk |
|---|---|---|
| Module contract | `src/Nivara/AutoDiff/Nn/Module.cs` | High - core API; GetParameters/StateDict/Freeze/Dispose behavior must not regress. |
| Parameter | `src/Nivara/AutoDiff/Nn/Parameter.cs` | Medium - may need small additive helpers/versioning hooks; sealed class shape unchanged. |
| New trainable-mixed type | `src/Nivara/AutoDiff/Nn/TrainableMixedParameter.cs` (new) or similar | Medium - new public API, needs XML docs, disposal, sync. |
| Linear/Embedding | `src/Nivara/AutoDiff/Nn/Linear.cs`, `Embedding.cs` | Medium - not required to fully implement trainable-native backward (#1560), but may need awareness/helpers; avoid unnecessary churn due to #1560 hotspot. |
| Optimizer | `src/Nivara/AutoDiff/Optimizer/Optimizer.cs` | Low - should consume masters as normal Parameter<TModel>; likely no change needed. |
| Training/Serialization | `TrainingLoop.cs`, `DataParallelTrainer.cs`, `ModelSerializer.cs`, `Checkpoint.cs` | Low for #1558 - no public API changes; #1561 owns integration. Verify no regressions. |
| Tests | `tests/Nivara.Tests/AutoDiff/NnTests.cs`, `MixedPrecisionTrainingTests.cs`, possibly new test file | Medium - add coverage; avoid brittle changes. |
| Public API | `src/Nivara/PublicAPI.*.txt` if tracked / PublicApiAnalyzers | Medium - new public type/members will require analyzer updates. |
| Docs | `docs/` | Low unless API docs/snippets added; check DocsCoveragePins if doc files/citations change. |

Downstream callers: all `Module<T>` subclasses, optimizer consumers, serialization, training loops, samples. Same-T path must remain unchanged.

## Proposed changes (draft)

1. **Add trainable-mixed parameter abstraction**
   - New file `src/Nivara/AutoDiff/Nn/ITrainableMixedParameter.cs` (or name per convention): non-generic interface for module-level enumeration/sync/dispose/freeze. Exposes `string Name`, `int[] Shape`, `bool IsFrozen`, `void SyncNativeFromMaster()`, `void SetRequiresGrad(bool)`, `void Freeze()`, `Unfreeze()`, `Dispose()`, and maybe dtype info.
   - New file `src/Nivara/AutoDiff/Nn/TrainableMixedParameter.cs`: `public sealed class TrainableMixedParameter<TModel, TWeight> : ITrainableMixedParameter, IDisposable` with `Parameter<TModel> Master`, `Parameter<TWeight> Native`. Constructor validates shapes/names/dtypes, initializes master/native as specified. `SyncNativeFromMaster()` copies master values narrowed to TWeight into native tensor storage and bumps native version as needed.
   - Master is `Parameter<TModel>` with RequiresGrad=true by default; Native is `Parameter<TWeight>` with RequiresGrad=false (storage). Sync writes native data in-place or rebuilds tensor carefully preserving version semantics.

2. **Extend Module<TModel>**
   - Add `List<ITrainableMixedParameter> trainableMixedParameters` (or typed tracking). 
   - Add `RegisterTrainableMixedParameters<TWeight>(params TrainableMixedParameter<TModel, TWeight>[] parameters)`:
     - validate not null, validate TModel matches module T (natural by generic signature),
     - for each: register `param.Master` into same-T `parameters` list (so GetParameters()/Parameters()/optimizers see it), add to trainable-mixed tracking, ensure native disposed with module.
     - Do not add native to same-T params. Native may be registered in mixedParameters for disposal ownership? Or owned by trainable wrapper - avoid double-dispose.
   - Add `IReadOnlyList<ITrainableMixedParameter> GetTrainableMixedParameters()` (or property) for enumeration/sync.
   - Add `void SyncTrainableMixedParameters()` to sync all.
   - Update `SetRequiresGrad`: for trainable-mixed params, apply freeze/unfreeze policy (sync native before freeze; set master/native requiresGrad appropriately; retain master by default). Ensure no double-handling of master if it is in `parameters` list.
   - Update `Dispose(bool)`: dispose trainable-mixed wrappers (which dispose master+native) carefully without double-disposing masters already in `parameters`. Probably remove master from parameters disposal responsibility or track ownership. *Needs careful design.*
   - Update `StateDict/LoadStateDict`: decide D5. Minimal: masters already included as normal params; native state may need additive API. I will propose keeping StateDict same-T compatible and adding additive accessors; document limitation for #1561.

3. **Clarify RegisterMixedParameters docs**
   - XML doc: explicitly frozen/non-trainable storage ownership; not optimizer-facing; for trainable native use `RegisterTrainableMixedParameters`.

4. **Parameter helpers if needed**
   - `Parameter<T>` may need internal helper for rebuilding tensor with same shape/requiresGrad while preserving name/version semantics? Existing SetParameterRequiresGrad already does rebuild. Maybe add `SetRequiresGrad`/internal support? Keep minimal.

5. **Tests**
   - New tests in `MixedPrecisionTrainingTests.cs` or `NnTests.cs` / new `TrainableMixedParameterTests.cs`:
     - Registration makes master discoverable via `GetParameters()`/`Parameters()`; native not in GetParameters().
     - `RegisterMixedParameters` behavior unchanged for frozen storage.
     - `SyncNativeFromMaster()` narrows master values to native and updates native storage.
     - Freeze/unfreeze on module affects trainable mixed param: frozen => master/native no grad, native synced; unfrozen => master requiresGrad restored.
     - `SetRequiresGrad` toggles behave correctly.
     - Disposal releases master and native buffers (double-dispose safe or guarded).
     - StateDict includes master; LoadStateDict restores master; native sync behavior documented/tested.
     - Single-T module behavior unchanged.
   - Targeted existing suites: `NnTests`, `MixedPrecisionTrainingTests`, optimizer/training/serialization smoke as needed.

6. **Public API / analyzer updates**
   - Update PublicApiAnalyzers baselines if present for new public type/members.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after formatting).
- Ask before running tests. Targeted Release tests:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~MixedPrecisionTrainingTests|FullyQualifiedName~NnTests|FullyQualifiedName~OptimizerTests|FullyQualifiedName~TrainingTests|FullyQualifiedName~SerializationTests"`
  - Narrow first if needed: `--filter "FullyQualifiedName~TrainableMixedParameter|FullyQualifiedName~MixedPrecisionTrainingTests"`
- If docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` and check DocsCoveragePins.
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits

1. `docs: plan #1558 mixed trainable parameter contract` (this file)
2. `feat(autodiff): add trainable mixed parameter contract` (new type/interface + Module registration/enumeration/sync/freeze/dispose + docs)
3. `test(autodiff): cover trainable mixed parameter module contract` (targeted tests)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

May split 2 into smaller commits if needed (type + module wiring). Any deferred work gets a GitHub issue immediately.

## GitHub issues log

- [ ] None yet. As each task executes, if deferred work/concern is outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Do not rely on memory.

## Blast radius summary (G1)

Core: `Module<T>` (all NN modules, optimizers, training, serialization depend on it). New public API in Nivara.AutoDiff.Nn. Same-T behavior must remain identical. Mixed-frozen `RegisterMixedParameters` behavior must remain identical. Optimizer/TrainingLoop/DataParallel/ModelSerializer should see no behavioral change; masters appear as normal Parameter<TModel> when registered through new API only.

## Notes

- #1560 owns removing lossy `TWeight.CreateChecked` narrowing in Linear/Embedding backward for trainable-native params.
- #1561 owns TrainingLoop/DataParallel/checkpoint integration.
- #1559 owns optimizer master-weight stepping and post-step sync call.
- Do not claim Silk/native training parity.
- Follow AGENTS.md: no commit/PR trailers, targeted tests only unless prompted, run `dotnet format Nivara.slnx whitespace` before committing.

# ADR-012: Native training mixed-precision contract

**Status:** Proposed
**Date:** 2026-12-03
**Issue:** #1557
**Plan:** [docs/plan/NATIVE-TRAINING.md](../plan/NATIVE-TRAINING.md)

## Context

Nivara already supports native-weight *inference* through the `TModel` compute / `TWeight` storage split. Mixed generic forms exist for core NN modules and model families (`Linear<TModel,TWeight>`, `Embedding<TModel,TWeight>`, `LoRALinear<TModel,TWeight>`, BERT/ModernBERT/Laya/Llama-family models). `SafeTensorsLoader` provides memory-mapped, dtype-aware, zero-hop reads for same-dtype F32/F16/BF16 weights, and `StateDictLoader` provides mixed-target bind/slice/widen overloads that preserve `TWeight` storage.

Training is mostly single-T f32 today:

- `Module<T>` exposes `GetParameters()`/`Parameters()` as `Dictionary<string, Parameter<T>>`/`ReverseGradTensor<T>` and `StateDict()`/`LoadStateDict()` as single-T. Mixed-typed weights are registered through `RegisterMixedParameters<TWeight>()` but stored as `List<object>` and exposed only as internal `MixedParameterObjects`; they are not optimizer-facing.
- `Parameter<T>` wraps one `ReverseGradTensor<T>` with `Version`/`Touch()`; there is no master/native dual representation.
- `Optimizer<T>` manages `ParameterGroup` values containing `Parameter<T>` only. `Step()`, `ZeroGrad()`, `StateDict()`, and `LoadStateDict()` are single-T. Adam/AdamW have SIMD kernels for float/double/Half and scalar fallback for BFloat16; SGD uses generic `TensorPrimitives` paths.
- `TrainingLoop<T>` and `DataParallelTrainer<T>` are single-T and own model+optimizer lifecycles. Training-loop checkpoint restore rebuilds parameters as `requiresGrad: true` from `ParameterData<T>.Values`.
- `ModelSerializer` writes `nivara-ss-v2` / `nivara-ckpt-v2` single-T JSON files with base64 binary parameter blobs and `Dictionary<string, T[]>` optimizer state. There is no per-parameter dtype metadata and no master/native split.
- `TypeConverter` provides `ToFloat`/`ToDouble`/`ToHalf` but no `ToBFloat16`.
- `TypeValidator` supports `float`, `double`, `Half`, and `BFloat16`.

Existing mixed-precision seed: LoRA SFT trains as `Train<float,BFloat16>` (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`) with frozen BF16 base weights, F32 LoRA adapters, and `AdamW<float>`. This proves the inference-native mixed-storage direction but not a general trainable-native-weight contract.

Known gaps:

- **Lossy trainable-native backward**: mixed `Linear<TModel,TWeight>` and `Embedding<TModel,TWeight>` compute grads in the model/accumulator path and narrow to `TWeight` with `TWeight.CreateChecked(...)` before accumulating into the native-weight gradient (`src/Nivara/AutoDiff/Nn/Linear.cs:186`, `src/Nivara/AutoDiff/Nn/Embedding.cs:230`). This is acceptable only when the native weight is frozen/non-trainable; it is lossy for trainable native weights.
- **No master-weight pattern**: no F32 master copy, no sync boundary, and no optimizer state for trainable native weights.
- **Mixed params not trainable surface**: `RegisterMixedParameters<TWeight>` is ownership/freeze/disposal plumbing, not a trainable optimizer/checkpoint contract.
- **Checkpoint gap**: no native dtype metadata, no master/optimizer-state representation for mixed/native trainable params, and no documented compatibility rule beyond current single-T formats.
- **Optimizer completeness**: Adam/AdamW BFloat16 scalar fallback exists, but BFloat16/Half training completeness and `TypeConverter.ToBFloat16` remain follow-up work (#1562).

Without a contract, #1558-#1565 would make incompatible choices across modules, optimizers, training loops, and serialization.

## Decision

### 1. Tier boundary

**Tier A (this campaign, default, approved by this ADR): mixed-precision native-weight training.**

- Weights may be stored at rest in native dtype `TWeight` (`BFloat16`, `Half`, or `F32` where applicable).
- Compute runs in `TModel` (normally F32).
- Any *trainable* native-weight parameter uses an F32 master weight and F32 optimizer state.
- Native `TWeight` storage is synced from master at defined boundaries; narrowing happens only on sync, never as the grad-accumulation representation for trainable native weights.
- Existing f32 training behavior remains unchanged.
- Existing inference-native loading paths remain unchanged.

**Tier B (deferred, separate campaign unless explicitly approved): true narrow-compute training.**

- Forward/backward/optimizer math executed in narrow dtype (BF16/Half) as the primary compute path.
- Requires loss scaling/stability policy, narrow kernel coverage/perf validation, and explicit parity gates.
- Tier B must not be silently folded into Tier A issues/PRs. Any Tier B work requires its own ADR amendment or follow-up ADR.

### 2. Master-weight ownership and sync boundaries

**Decision:** F32 master weights for trainable native parameters are owned by the **parameter/module trainable-native representation**, not by ad-hoc optimizer-only side tables. The optimizer consumes trainable parameter state through the existing optimizer parameter-group flow; optimizer state (momentum/variance/etc.) remains optimizer-owned and keyed by the same logical trainable parameter identity.

Rationale:

- Module/parameter ownership keeps `StateDict`/`LoadStateDict`/freeze/unfreeze/checkpoint semantics coherent with existing Nivara module patterns.
- Optimizer-only masters would couple checkpoint correctness to optimizer internals and make model save/load incomplete.
- The LoRA SFT seed already treats F32 trainable adapters as normal trainable parameters; Tier A generalizes that principle to trainable native weights.

**Sync rules (Tier A):**

| Event | Master (F32) | Native `TWeight` storage | Optimizer state |
|---|---:|---:|---:|
| Native weight loaded/bound for inference | Not required unless trainable | Source of truth at rest | None |
| Parameter becomes trainable native | Materialized/initialized from native weight (or explicit initializer) | Read-only until first sync | Created lazily by optimizer as today |
| Backward/grad accumulation | Receives F32 grads | Not narrowed per micro-grad | N/A |
| Optimizer step | Updated in F32 | Stale until sync | Updated in F32 |
| Post-step sync (default) | Source of truth | Overwritten by narrowed copy from master | Unchanged |
| Checkpoint save | Saved when required by format/option | Saved according to checkpoint contract | Saved as optimizer state |
| Checkpoint load | Restored before training resumes | Restored or re-synced from master per contract | Restored |
| Export/inference handoff | Optional source for sync | Must be synced and consistent | Not exported as model weights |

Tier A default is **post-optimizer-step sync** for trainable native weights. Implementations may add explicit sync APIs, but must not make correctness depend on an undocumented sync point.

Frozen native weights keep current behavior: no F32 master, no optimizer state, no grad accumulation.

### 3. API shape

**Decision:** Extend existing APIs; do not introduce parallel mixed-training types.

- Keep `Optimizer<TModel>`, `Module<TModel>`, `TrainingLoop<TModel>`, `DataParallelTrainer<TModel>`, and `ModelSerializer` as the primary APIs.
- Preserve existing single-T `Module<T>`, `Parameter<T>`, `Optimizer<T>`, training loop, and checkpoint behavior.
- Do not add `NativeTrainingLoop`, `MixedPrecisionOptimizer`, or a competing third generic pattern without a new ADR.
- New public APIs must have XML docs, follow `.editorconfig`, preserve generic naming patterns, and be reviewed through the public API gate.

**Compatibility constraints:**

- Existing f32 call sites compile and behave the same.
- Existing single-T checkpoints load unchanged.
- `GetParameters()` remains the canonical trainable parameter surface for optimizers unless a deliberately reviewed additive API is introduced; it must not silently change meaning for existing f32 modules.
- Any additive mixed-trainable API must be explicit about dtype, trainability, and master/sync semantics.

### 4. Mixed-parameter surface

**Decision:** separate "registered mixed storage" from "trainable mixed parameter".

- `RegisterMixedParameters<TWeight>` remains valid for ownership/freeze/disposal and non-trainable mixed storage unless explicitly deprecated by a later reviewed API change. Its current semantics must be documented.
- Trainable native weights must be represented as explicit trainable parameters/state with logical identity visible to module state, optimizer registration, and checkpoints. Implementation may use an additive API (for example a trainable mixed-parameter registration/path) but must not overload frozen-storage registration with ambiguous trainable behavior.
- `Freeze/Unfreeze`/`SetRequiresGrad`:
  - Frozen native weights: no master/optimizer state required; preserve current no-grad behavior.
  - Trainable native weights: freezing disables grad accumulation and optimizer updates; master may be retained or released by documented policy, but native storage must be left in a consistent synced state. Unfreezing recreates/reattaches required trainable state.
- `StateDict`/`LoadStateDict` must expose enough information to restore trainable-native state correctly. For single-T modules, existing keys/values remain compatible. For mixed/trainable-native modules, the ADR allows an additive, versioned representation; implementation issue must specify exact key schema and compatibility behavior.
- Optimizer parameter groups may target trainable native parameters only through the approved trainable parameter identity; they must not require users to reach into internal mixed object lists.

### 5. Backward and gradient semantics

**Decision:** F32 master is the grad-accumulation domain for trainable native weights.

- For trainable native weights, forward may read native `TWeight` storage (or a synced master view) as needed for `TModel` compute, but backward accumulates gradients into F32 master/grad buffers.
- Narrowing to `TWeight` occurs only when syncing native storage from master, or when explicitly exporting/saving native weights per checkpoint contract. No per-micrograd narrowing into trainable native storage.
- Frozen native weights may keep current backward behavior (no grad accumulation / no trainable master).
- `TWeight.CreateChecked` narrowing in `Linear`/`Embedding` backward is a known lossy path and must be removed or bypassed for trainable-native parameters by #1560.
- Numeric parity tests for Tier A must compare against F32 reference behavior with dtype-appropriate tolerances; structural checks (shape, dtype, sync state, no NaN/Inf) should be exact where possible.

### 6. Checkpoint format

**Decision:** additive, versioned, backward-compatible checkpoint evolution.

- Existing `nivara-ss-v2` / `nivara-ckpt-v2` f32 checkpoints must remain loadable.
- Mixed/native-trainable checkpoints must record enough metadata to restore: parameter logical name, shape, compute/storage dtype(s) where applicable, trainable-native/master state, and optimizer state.
- Preferred direction: additive fields/version bump in `ModelSerializer` formats (or a clearly documented new format version) with explicit loader behavior. The loader must reject ambiguous/incomplete mixed-trainable payloads with actionable errors.
- Optimizer state serialization must not assume all state arrays are `TModel` parameter element arrays when trainable-native masters are present; keys/entries must be unambiguous.
- Model-only export for inference may omit optimizer/master state only when the exported native weights are synced and the omission is explicit.

### 7. First proving ground

**Decision:** staged acceptance, LoRA SFT first.

1. **Canonical seed/proof:** LoRA SFT (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`) remains green and becomes the canonical mixed-training example for Tier A semantics.
2. **Full trainable-native proof:** one full fine-tune/trainable-native-weight proof (DistilBERT or small Llama) must pass Tier A acceptance gates before the campaign is considered complete.
3. Silk/OpenCL native training is not implied by these proofs; CPU reference remains authoritative unless parity gates are added.

## Consequences

### Positive

- Provides a single contract for #1558-#1565, reducing drift across module/optimizer/training/serialization work.
- Preserves existing f32 training and native inference behavior while creating a safe path for trainable native weights.
- Makes lossy narrowing explicit and confines it to sync/export boundaries.
- Aligns with existing Nivara patterns (`TModel/TWeight`, module-owned parameters, optimizer parameter groups, checkpoint APIs).

### Negative / costs

- Trainable native weights add memory overhead (native storage + F32 master + F32 optimizer state).
- Parameter/module APIs become more complex because storage dtype, compute dtype, and trainability must be represented explicitly.
- Checkpoint format evolution requires careful compatibility tests and migration tooling.
- Optimizer and serialization implementations will need careful keying/identity rules to avoid silent state corruption.

### Risks / red flags

- **Ambiguous mixed-param semantics**: if `RegisterMixedParameters<TWeight>` is reused for trainable-native params without an explicit contract, frozen and trainable paths will drift. Implementation must make trainability explicit.
- **Checkpoint ambiguity**: loading old f32 checkpoints into new mixed-aware code must not misinterpret missing dtype/master metadata. Loader behavior must be strict and well-tested.
- **Sync bugs**: stale native storage after optimizer step can make inference/export diverge from trained master. Sync boundaries need targeted tests.
- **BFloat16/Half numeric expectations**: exact equality is rarely valid; parity tests must define tolerances and assert structural invariants exactly.
- **Public API surface growth**: new APIs must pass PublicApiAnalyzers/package validation gates and avoid unnecessary broadening.

## Migration / compatibility

- **Existing f32 training**: no migration. Behavior and checkpoints remain valid.
- **Existing native inference models**: no migration. Frozen native weights remain supported.
- **Existing LoRA SFT mixed path**: remains supported; may gain clearer APIs but must not regress.
- **Old checkpoints**: `nivara-ss-v2` and `nivara-ckpt-v2` files remain loadable. New mixed-trainable checkpoints use additive/versioned metadata; loaders must provide actionable errors for unsupported/malformed payloads.
- **Public API**: no breaking change without explicit approval. Any new public types/members require XML docs and PublicApiAnalyzers/package-validation updates as part of implementation PRs.
- **Docs/AGENTS**: implementation completion must update capability matrix/docs and stale AGENTS quick-ref notes (for example BFloat16 support statements) only when behavior is actually implemented.

## Acceptance gates for implementation issues

These gates apply to #1558-#1565 and any follow-up PR claiming Tier A progress.

### API compatibility

- Existing single-T `Module/Parameter/Optimizer/TrainingLoop/DataParallelTrainer/ModelSerializer` tests remain green.
- No breaking public API without explicit approval; PublicApiAnalyzers/package validation updated deliberately.
- New APIs follow existing generic naming/patterns and include XML docs.

### Correctness / parity

- Trainable native weights accumulate in F32 master/grad path; no lossy per-step narrowing.
- Post-step sync produces native storage consistent with master within documented dtype conversion rules.
- Frozen native behavior unchanged.
- CPU reference is authoritative. Any Silk/native-training claim requires explicit parity gates.

### Checkpoint compatibility

- Old f32 checkpoints load unchanged.
- Mixed-trainable checkpoints round-trip model, master/trainable-native state, and optimizer state as specified.
- Malformed/ambiguous mixed metadata fails with actionable errors.

### Performance / diagnostics

- No avoidable hot-path allocations in steady-state training steps beyond documented sync/copy boundaries.
- BFloat16/Half kernel gaps are documented; scalar fallback correctness is tested before perf claims.
- Any timing/perf tests follow AGENTS rules (`[Category("Performance")]`, Release guard, not in default filtered suite).

### Docs / traceability

- `docs/plan/NATIVE-TRAINING.md` updated as issues land.
- Capability matrix/docs updated only when implemented behavior exists.
- ADR amendments required if Tier boundary, master ownership, checkpoint compatibility, or public API shape changes.

## Current-state inventory (key files/symbols)

| Area | Key files / symbols | Notes |
|---|---|---|
| AutoDiff core | `src/Nivara/AutoDiff/GradTensor.cs`, `ReverseGradTensor.cs`, `OpNode.cs`, `ComputationGraph.cs` | IFloatingPointIeee754 non-nullable domain |
| NN/modules | `src/Nivara/AutoDiff/Nn/Module.cs`, `Parameter.cs`, `Linear.cs`, `Embedding.cs`, `LoRALinear.cs` | Mixed storage exists; trainable-native contract missing |
| Optimizers | `src/Nivara/AutoDiff/Optimizer/Optimizer.cs`, `SGD.cs`, `Adam.cs`, `AdamW.cs` | Single-T parameter groups/state |
| Training | `src/Nivara/AutoDiff/Training/TrainingLoop.cs`, `DataParallelTrainer.cs` | Single-T loops/checkpoint restore |
| Serialization | `src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`, `Checkpoint.cs` | v2 single-T formats |
| Utilities | `src/Nivara/AutoDiff/Utilities/TypeConverter.cs`, `TypeValidator.cs` | No `ToBFloat16`; BFloat16/Half supported types |
| Native loading/inference | `src/Nivara.Extensions/AI/SafeTensorsLoader.cs`, `StateDictLoader.cs` | Zero-hop native load, mixed-target bind/slice/widen |
| Sample seed | `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs` | `Train<float,BFloat16>` LoRA SFT seed |
| Tests | `tests/Nivara.Tests/AutoDiff/*` | BFloat16/Half, mixed precision, optimizer, training, serialization suites |

## References

- #1557 Native Training ADR / mixed-precision contract
- [docs/plan/NATIVE-TRAINING.md](../plan/NATIVE-TRAINING.md)
- [ADR-001: AutoDiff is a Non-Nullable Domain](001-autodiff-nonnullable-domain.md)
- [ADR-002: AutoDiff uses span-based boundaries](002-autodiff-span-boundary.md)
- [ADR-011: Public API gate and planning surface](011-public-api-gate-and-planning-surface.md)

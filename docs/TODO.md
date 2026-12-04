# #1561: TrainingLoop, DataParallel, and checkpoint integration for mixed training

## Problem

Issue [#1561](https://github.com/khurram-uworx/Nivara/issues/1561) (milestone 1.5.6, `enhancement, medium, tensors`) integrates Tier A native/mixed trainable-weight support into `TrainingLoop<T>`, `DataParallelTrainer<T>`, checkpointing, and `ModelSerializer`, while preserving existing single-T training behavior.

Dependencies #1557 (ADR-012, proposed/contract), #1558, #1559, #1560 are closed/merged on `main`. Tier A contract (ADR-012): mixed storage / master-weight native training - native `TWeight` storage at rest, F32/TModel compute, F32 master authoritative for trainable native weights, F32 optimizer state, native storage synced from master at defined boundaries (post-optimizer-step default; forward must not observe stale native storage). Legacy checkpoint-format backward compatibility is **not required**; new checkpoints must be one simple, consistent, versioned format.

## Grounding / contract anchors

- ADR-012: `docs/adr/012-native-training-mixed-precision-contract.md` - Tier A boundary, master ownership (module/parameter), sync boundaries, API shape (extend existing APIs), checkpoint format (simple, consistent, versioned; no legacy compat), proving ground staged.
- Plan: `docs/plan/NATIVE-TRAINING.md` - #1561 scope.
- AGENTS: no breaking changes to existing `TrainingLoop.Run/Continue/SaveCheckpoint/LoadCheckpoint` signatures unless explicitly approved; DataParallel ordering sensitive; deterministic tests where practical; targeted Release tests only; no full suite unprompted.

## Blast radius

| Area | Files/symbols | Why | Tests/coverage |
|---|---|---|---|
| Checkpoint DTOs | `src/Nivara/AutoDiff/Serialization/Checkpoint.cs` (`Checkpoint<T>`, `ParameterData<T>`) | Must represent master/trainable-native state and metadata; current shape is single-T only (`Shape, Values`, `OptimizerState<string,T[]>`). Public API in `PublicAPI.Unshipped.txt`. | `SerializationTests`, new round-trip tests. |
| Model serializer | `src/Nivara/AutoDiff/Serialization/ModelSerializer.cs` (`Save/Load`, `StateDictToJson/JsonToStateDict`, `SaveCheckpoint/LoadCheckpoint`, format constants, internal file DTOs) | Replace `nivara-ss-v2`/`nivara-ckpt-v2` with one versioned format; add metadata validation and actionable errors. | `SerializationTests` (format assertions will change). |
| Training loop checkpoint | `src/Nivara/AutoDiff/Training/TrainingLoop.cs` (`SaveCheckpoint`, `LoadCheckpoint`) | Must preserve model/master/trainable-native/optimizer state and epoch resume. Signatures unchanged. | `TrainingTests`, new mixed-native resume test. |
| DataParallel | `src/Nivara/AutoDiff/Training/DataParallelTrainer.cs` | Uses `model.Parameters()` (masters included) and optimizer step (PostStepSync via `OnStepped`). Shared-model parallel forward may be unsafe for trainable mixed params; must be correctly supported for Tier A or explicitly guarded with clear error and tracked follow-up. | `DataParallelTests`, new mixed-native/guard test. |
| Public API | `src/Nivara/PublicAPI.Unshipped.txt` | Checkpoint/ParameterData/ModelSerializer public surface changes. | PublicApiAnalyzers/package validation build. |
| Tests | `tests/Nivara.Tests/AutoDiff/SerializationTests.cs`, `TrainingTests.cs`, `DataParallelTests.cs` | Update format expectations; add mixed-native smoke/round-trip/resume/malformed/guard tests. | Targeted Release filter. |

Downstream callers: `TrainingLoop.SaveCheckpoint/LoadCheckpoint` call `ModelSerializer.SaveCheckpoint/LoadCheckpoint`; `ModelSerializer` is public; `Checkpoint<T>`/`ParameterData<T>` are public DTOs consumed by callers and tests. No other `src/` callers found by grep outside serialization/training. Samples using checkpoints may be affected by file format change (acceptable per ADR; legacy compat not required).

## Proposed changes

### 1. Checkpoint format/schema (ADR-012)

Replace `nivara-ss-v2` / `nivara-ckpt-v2` with a single versioned format (e.g. `nivara-checkpoint-v1` or similar clear name; exact string decided in implementation, but one format). The format must be simple and unambiguous.

**Parameter entry metadata (minimum):**
- logical name (string key)
- shape (`int[]`)
- kind/trainability: `model` same-T parameter / `trainableMixedMaster` / `trainableMixedNative` / other explicit kind as needed (no ambiguous defaults)
- compute dtype and storage/native dtype where applicable (explicit type names, e.g. `Single`, `BFloat16`, `Half`, `Double`)
- values as base64 binary payload with explicit element count/byte length validation
- master/native linkage for trainable mixed params (same logical name / explicit pair id)

**Checkpoint payload:**
- `Format` (string), `Version` (int) or single unambiguous version field
- `Type` / model compute type metadata as needed for clarity
- `Epoch`, `Loss`
- `Parameters` entries (model state, including trainable mixed master/native state as defined)
- `OptimizerState` entries with unambiguous keying and dtype/length metadata; must not assume all optimizer state arrays are `TModel` parameter element arrays when trainable-native masters are present (ADR-012)

**DTO shape:**
- Keep `Checkpoint<T>` and `ParameterData<T>` public; evolve carefully. `ParameterData<T>` currently has `Shape` and `T[] Values` - insufficient for native BF16/Half entries in a `Checkpoint<float>`. Plan: introduce a clear representation (e.g. `ParameterData<T>` gains explicit dtype/kind metadata and raw/base64-or-byte representation, or add a new DTO while keeping compatibility shims only where signatures require). **Red flag / decision:** changing `ParameterData<T>.Values` type or semantics is a public API change; I will prefer an additive, explicit shape that keeps the format unambiguous and update PublicAPI.Unshipped.txt. Any decision with non-trivial blast radius escalated before implementation.

**Validation:**
- Reject missing/unknown format, unknown version, missing required metadata, unknown dtype/kind, shape/length/byte-size mismatch, duplicate ambiguous keys, malformed base64/binary payloads.
- Errors must be actionable (`InvalidOperationException`/`ArgumentException` with parameter/name/expected/actual).

### 2. ModelSerializer

- `Save<T>(Module<T>, path)` / `Load<T>(Module<T>, path)`: use the same versioned format for model state. For mixed trainable modules, save logical training-capable model state needed by ADR-012; at minimum masters and synced native state as required by contract. `Load` should restore through module APIs and leave trainable mixed native storage synced.
- `StateDictToJson<T>` / `JsonToStateDict<T>`: currently single-T tensor dictionary. Keep signatures. For modules with trainable mixed params, JSON must carry metadata or the API must be explicitly documented/guarded; I will inspect call sites/tests and choose the simplest unambiguous behavior. **Decision:** if `JsonToStateDict<T>` cannot represent native-dtype entries without ambiguity, either extend format with metadata while keeping method signature, or throw a clear error for mixed-native entries and route checkpoint/mixed cases through checkpoint APIs. Need to confirm during implementation; escalate if it affects public behavior unexpectedly.
- `SaveCheckpoint<T>` / `LoadCheckpoint<T>`: signatures unchanged. `SaveCheckpoint` should capture model state including trainable mixed master/native state and optimizer state per new schema. `LoadCheckpoint` returns `Checkpoint<T>` populated with enough info for TrainingLoop/consumers.
- Remove `nivara-ss-v2`/`nivara-ckpt-v2` constants and legacy readers.

### 3. TrainingLoop

- `SaveCheckpoint` signature unchanged. Continue saving through `ModelSerializer.SaveCheckpoint`.
- `LoadCheckpoint` signature unchanged. Load checkpoint, restore model via `ModelSerializer`/module-aware path that handles trainable mixed params and syncs native storage; restore optimizer state; set `maxEpoch = checkpoint.Epoch`. Avoid assuming all params are `requiresGrad:true` if checkpoint carries trainability metadata; for existing f32 behavior, preserve current semantics.
- No changes to `Run/Continue/Dispose` signatures.

### 4. DataParallelTrainer

- Audit Tier A correctness: `model.Parameters()` includes trainable mixed masters (confirmed). `CloneGradients`/`SumAndApplyGradients` operate on those masters. `optimizer.Step()` calls `OnStepped()` -> PostStepSync syncs native. This is the expected Tier A path.
- **Main risk:** parallel forward in `Parallel.For` uses the same `model` instance and creates independent `GradientUtils.Grad()` scopes, but forward may mutate/read shared state in modules not designed for concurrent forward. For mixed trainable native params, synced native storage is read during forward - read-only after sync is fine, but shared module internal buffers/caches may not be thread-safe. Existing trainer already does this; issue requires correctness or explicit guard.
- **Plan:** if the model has trainable mixed parameters (`GetTrainableMixedParameters().Count > 0`) or if parallel forward is unsafe, either run sequentially for correctness or throw an explicit, actionable `NotSupportedException` stating Tier A mixed trainable DataParallel forward is not supported yet and track follow-up. I will prefer correctness: detect trainable mixed params and fall back to sequential chunk processing (keeping grad-sum/step semantics) unless/until proven safe. I will add a deterministic test. **Decision/red flag:** this changes parallelism behavior for mixed models; it is safer than silent corruption. I'll confirm with code inspection and escalate if ambiguous.

### 5. Tests

Targeted tests in files named by issue, plus small additions only where needed:

- `SerializationTests.cs`: replace v2 format string assertions with new format assertions; add checkpoint round-trip for mixed trainable native model (small `Linear<float,BFloat16>` or custom module with `RegisterTrainableMixedParameters`); assert model weights, master values, native storage synced/consistent, optimizer state restored; add malformed/ambiguous payload tests (missing format, bad version, shape mismatch, byte-size mismatch, unknown dtype/kind, duplicate/ambiguous keys as applicable) with actionable error checks.
- `TrainingTests.cs`: add `TrainingLoop` mixed-native smoke test - train small mixed model for multiple epochs, finite/decreasing loss, save checkpoint, load into fresh model/optimizer/loop, continue/resume, assert epoch numbering and state restored.
- `DataParallelTests.cs`: add mixed-native behavior test - either correct supported Tier A path or explicit guard/fallback test as decided; deterministic.
- Keep existing f32 tests green.

## Verification

- Ask before running tests.
- Targeted Release run:
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SerializationTests|FullyQualifiedName~TrainingTests|FullyQualifiedName~DataParallelTests|FullyQualifiedName~MixedPrecisionTrainingTests|FullyQualifiedName~TrainableMixedParameterTests"`
- If DataParallel/optimizer behavior touched, include `OptimizerTests` as needed.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release` (or as required by test command)
- Public API analyzers will run with build; update `PublicAPI.Unshipped.txt` deliberately.
- Do not run full suite unprompted.

## Planned commits

1. `docs: plan #1561 mixed training/checkpoint integration in TODO.md`
2. `feat(autodiff): replace checkpoint format with versioned mixed-training schema` (Checkpoint DTOs, ModelSerializer, PublicAPI, serialization tests)
3. `feat(autodiff): restore mixed trainable state in TrainingLoop checkpoints` (TrainingLoop load/save behavior + training tests)
4. `feat(autodiff): handle mixed trainable params in DataParallelTrainer` (support or explicit guard/fallback + tests)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- [ ] #1561 — this issue (implementation target)

## Execution reminders

- As each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log in `docs/TODO.md`. Don't rely on memory or wait until the plan finishes — compaction can lose it.
- Decisions/red flags are escalated to the human before assuming.
- Push and PRs only with explicit human confirmation (user has given explicit confirmation for this session's requested flow; still report clearly before pushing).

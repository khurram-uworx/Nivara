# Native Training - Task Breakdown

## Purpose

Break the "native training" campaign into execution-ready GitHub issues for coding agents.

Native training extends Nivara's existing **native-weight inference** story (`TModel` compute / `TWeight` storage, BF16/F16 weights at rest) to training. The goal is a consistent, API-stable training stack where models that already load native weights for inference can also be trained/fine-tuned without forcing everything back to f32-only paths.

This document is the traceability companion for the GitHub issues. Each issue should be pickable in a separate session; this file holds shared context so issues can stay focused.

**ADR:** [ADR-012: Native training mixed-precision contract](../adr/012-native-training-mixed-precision-contract.md) (#1557, Proposed) defines the Tier A/B boundary, master-weight ownership, API shape, mixed-parameter surface, backward/grad semantics, checkpoint format, and proving-ground acceptance gates.

## Current state (verified)

- **AutoDiff domain**: `IFloatingPointIeee754<T>` across `GradTensor/ReverseGradTensor/ForwardGradTensor/OpNode/ComputationGraph`, ops/kernels, `Module<T>`, `Parameter<T>`, losses, optimizers, training loops, serialization (`TypeValidator.IsSupportedType` = `float,double,Half,BFloat16`). See `src/Nivara/AutoDiff/Utilities/TypeValidator.cs`.
- **Native-weight inference exists**: `Linear<TModel,TWeight>`, `Embedding<TModel,TWeight>`, `LoRALinear<TModel,TWeight>`, `LlamaDecoderBlock/LlamaCausalAttention/LlamaForCausalLM<TModel,TWeight>`, `Bert*<TModel,TWeight>`, `ModernBert*<TModel,TWeight>`, `Laya*<TModel,TWeight>`. `SafeTensorsLoader.Read<T>` is memory-mapped, dtype-aware, zero-hop for same-dtype F32/F16/BF16. `StateDictLoader` has same-type conversion and mixed-target bind/slice/widen overloads preserving `TWeight` storage.
- **Training is mostly f32, with mixed-precision seeds**: `TrainingLoop<T>`, `DataParallelTrainer<T>`, `Optimizer<T>` are single-T. `NivaraFineTuning` LoRA SFT already trains as `Train<float,BFloat16>` (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`): frozen BF16 base, F32 LoRA adapters, `AdamW<float>`. `Module.RegisterMixedParameters<TWeight>` exists for ownership/freeze/disposal but mixed params are not optimizer-facing `Parameter<T>`.
- **Known gaps**: mixed `Linear/Embedding` backward narrows trainable `TWeight` grads via `TWeight.CreateChecked` (lossy for trainable native weights); no master-weight pattern; no mixed-parameter optimizer surface; Adam/AdamW have float/double/Half SIMD kernels and scalar fallback for BFloat16; `TypeConverter` has no `ToBFloat16`; checkpoint/serialization are single-T; AGENTS quick ref is stale on BFloat16.

## Scope definition (Tier A default)

**Tier A (this campaign, default):** mixed-storage / master-weight native training.

- Weights may be stored at rest in native dtype (`TWeight` = BF16/F16/F32).
- Compute runs in `TModel` (normally F32). Tier A is a memory/storage contract, not a narrow-compute throughput contract.
- Any trainable native-weight parameter uses an F32 master/optimizer state; the F32 master is authoritative and native `TWeight` storage is synced from master at defined boundaries (post-optimizer-step by default; forward must not observe stale native storage).
- Existing f32 training behavior remains unchanged.
- Existing inference-native loading paths remain unchanged.
- BF16 is the preferred narrow storage dtype for Tier A; FP16/Half narrow-compute or loss-scaling policy is Tier B unless explicitly approved.

**Tier B (deferred, separate campaign unless explicitly pulled in):** true end-to-end BF16/Half compute training (forward/backward/optimizer in narrow compute dtype), loss scaling/stability policy, narrow kernel coverage. Do not silently fold Tier B into Tier A issues.

## Non-goals

- No breaking change to existing `Module<T>`, `Optimizer<T>`, `TrainingLoop<T>`, `Parameter<T>` public behavior unless explicitly approved and documented.
- No claim of Silk/OpenCL native training parity unless parity gates exist; CPU reference remains authoritative.
- No automatic dtype-cast magic that hides loss of precision.
- No new dependency in `Nivara` core.

## API consistency rules

- Preserve existing `T`/`TModel,TWeight` patterns; do not introduce a third competing generic pattern without ADR approval.
- Keep `GetParameters()`, `StateDict()`, `LoadStateDict()`, `Freeze/Unfreeze`, `RegisterParameters`, `RegisterMixedParameters`, optimizer parameter groups, and checkpoint APIs behavior-compatible at the API level; checkpoint file-format backward compatibility is not required (ADR-012).
- New APIs must have XML docs (public supported surface) and follow `.editorconfig` conventions.
- Prefer extending existing optimizers/training loops over parallel "NativeTrainingLoop" / "MixedPrecisionOptimizer" types unless ADR justifies it.

## Suggested execution order

1. #1557 — **[Decision Gate] Native training ADR/contract** (High)
2. #1558 — **Mixed trainable parameter surface & master-weight contract** (High)
3. #1559 — **Optimizer master-weight stepping & sync** (High)
4. #1560 — **Mixed Linear/Embedding trainable-native backward path** (High)
5. #1561 — **TrainingLoop/DataParallel/checkpoint serialization integration** (Medium)
6. #1562 — **BFloat16/Half optimizer & TypeConverter completeness** (Medium)
7. #1564 — **End-to-end proving grounds: LoRA SFT + full fine-tune proof** (Medium)
8. #1565 — **Docs, capability matrix, and API/AGENTS cleanup** (Low)

## Coordination notes

- **Decision gate**: #1557 (ADR/contract) must settle master-weight ownership, optimizer API shape, checkpoint format (simple, consistent, versioned; legacy checkpoint-format backward compatibility not required), and Tier A/B boundary before implementation issues merge.
- **Parallel-safe after ADR**: #1562 (optimizer completeness) can run in parallel with #1559/#1560 once the contract is clear; keep it focused on correctness/perf, not new mixed-param semantics.
- **Shared-file conflict risk**: `Module.cs`, `Parameter.cs`, `Linear.cs`, `Embedding.cs`, `Optimizer.cs`, `Adam*.cs`, `TrainingLoop.cs`, `DataParallelTrainer.cs`, `ModelSerializer.cs`, tests under `tests/Nivara.Tests/AutoDiff/**` are likely hotspots. Coordinate by rebasing frequently and keeping PRs narrow.
- **Do not start docs/capability-matrix finalization** until implementation behavior is settled; draft notes are fine.
- **Silk**: if touched, CPU reference is parity oracle; no unsupported native-training claims.

## Issue index

| # | Title | Priority | Depends on | Status |
|---:|---|---|---|---|
| #1557 | [Decision Gate] Native training ADR and contract | High | - | Closed (ADR-012 proposed, PR #1633) |
| #1558 | Mixed trainable parameter surface and master-weight contract | High | #1557 | Closed |
| #1559 | Optimizer master-weight stepping and native sync | High | #1557, #1558 | Closed |
| #1560 | Mixed Linear/Embedding trainable-native backward path | High | #1557, #1558 | Closed (PR #1639) |
| #1561 | TrainingLoop, DataParallel, and checkpoint integration for mixed training | Medium | #1558, #1559, #1560 | Closed |
| #1562 | BFloat16/Half optimizer and TypeConverter completeness for training | Medium | #1557 | Closed |
| #1564 | End-to-end native training proving grounds | Medium | #1561 | Closed |
| #1565 | Native training docs, capability matrix, and cleanup | Low | #1564 | In progress (this branch/PR) |

## Key files / symbols (starting points)

| Area | Files / symbols |
|---|---|
| AutoDiff core | `src/Nivara/AutoDiff/GradTensor.cs`, `ReverseGradTensor.cs`, `OpNode.cs`, `ComputationGraph.cs` |
| NN/modules | `src/Nivara/AutoDiff/Nn/Module.cs`, `Parameter.cs`, `Linear.cs`, `Embedding.cs`, `LoRALinear.cs` |
| Optimizers | `src/Nivara/AutoDiff/Optimizer/Optimizer.cs`, `SGD.cs`, `Adam.cs`, `AdamW.cs` |
| Training | `src/Nivara/AutoDiff/Training/TrainingLoop.cs`, `DataParallelTrainer.cs`, `DataLoader.cs`, `TensorDataset.cs` |
| Serialization | `src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`, `Checkpoint.cs` |
| Utilities | `src/Nivara/AutoDiff/Utilities/TypeConverter.cs`, `TypeValidator.cs`, `GradientUtils.cs` |
| Native loading / inference | `src/Nivara.Extensions/AI/SafeTensorsLoader.cs`, `StateDictLoader.cs`, `BertModel.cs`, `ModernBertModel.cs`, `LayaHeadModel.cs` |
| Samples | `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`, `samples/Nivara.Samples/LlamaForCausalLM.cs` |
| Tests | `tests/Nivara.Tests/AutoDiff/*` (especially `BFloat16Tests.cs`, `HalfTests.cs`, `MixedPrecisionTrainingTests.cs`, `OptimizerTests.cs`, `TrainingTests.cs`, `SerializationTests.cs`) |

## Verification expectations

- Targeted tests first (`dotnet test -c Release --filter ...`), then broader AutoDiff suite as needed; do **not** run full suite unprompted (AGENTS.md).
- Any timing/wall-clock/allocation/ >2s test must be `[Category("Performance")]` and guarded by `TimingGuards.RequireOptimizedBuildForTiming()` where appropriate.
- BFloat16/Half comparisons need dtype-appropriate tolerances unless asserting bit-exact structural behavior.
- New public APIs require XML docs and consistent naming/generic patterns.

## Decision log

| Decision | Status | Issue / ADR | Notes |
|---|---|---|---|
| Tier A/B boundary | Proposed | #1557 / ADR-012 | Tier A default (mixed-storage/master-weight: native BF16/F16 storage at rest, F32 compute, F32 master/optimizer for trainable native weights; memory/storage contract, not narrow-compute speedup); Tier B (true narrow-compute training) deferred unless explicitly approved |
| Master-weight ownership | Proposed | #1557 / ADR-012 | F32 master owned by parameter/module trainable-native representation; optimizer owns optimizer state; post-step sync default |
| Optimizer API shape | Proposed | #1557 / ADR-012 | Extend existing `Optimizer<TModel>` / `Module<TModel>` / `TrainingLoop<TModel>` flow; no parallel mixed-training types |
| Mixed-param public surface | Proposed | #1557, #1558 / ADR-012 | Separate registered mixed storage from trainable mixed parameter; preserve existing behavior; make trainable-native path explicit |
| Checkpoint format for mixed/native weights | Proposed | #1557, #1561 / ADR-012 | Simple, consistent, versioned format; legacy checkpoint-format backward compatibility not required; old `nivara-ss-v2`/`nivara-ckpt-v2` layouts may be replaced |
| First proving ground | Proposed | #1557, #1564 / ADR-012 | LoRA SFT canonical seed first, then one full fine-tune/trainable-native-weight proof (DistilBERT or small Llama) |

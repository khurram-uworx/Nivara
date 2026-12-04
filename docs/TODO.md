# Plan: #1565 Native training docs, capability matrix, and cleanup

## Problem

Issue: `khurram-uworx/Nivara#1565` (milestone 1.5.6, documentation/low).  
Branch: `khurram/1565` (created off `main` at `30624fa3`).

Native training (Tier A mixed-storage/master-weight, ADR-012) shipped across #1557-#1564, but docs and AGENTS quick refs still mostly describe native-weight *inference* or pre-campaign behavior. This leaves “native weights” and “native training” easy to conflate, and the native-training plan index is stale relative to closed issues.

The issue asks for docs/capability-matrix cleanup only; no new design decisions. If behavior differs from ADR-012, update ADR first or in same PR with explicit note.

## Grounding / source-of-truth (G1)

- **Contract:** `docs/adr/012-native-training-mixed-precision-contract.md` (ADR-012, Proposed, #1557). Tier A = mixed-storage/master-weight: native BF16/F16/F32 storage at rest, F32 compute, F32 master/optimizer state for trainable native weights; memory/storage contract, not narrow-compute throughput. Post-step sync default. Tier B narrow-compute training deferred.
- **Code anchors (verified via code-memory/sql + reads):**
  - `TypeValidator.IsSupportedType` supports `float,double,Half,BFloat16` (`src/Nivara/AutoDiff/Utilities/TypeValidator.cs`).
  - Mixed trainable surface: `ITrainableMixedParameter`, `TrainableMixedParameter<TModel,TWeight>` (`src/Nivara/AutoDiff/Nn/*TrainableMixedParameter*`), `Module.RegisterMixedParameters<TWeight>` (frozen/non-trainable mixed storage), `Module.RegisterTrainableMixedParameters<TWeight>`, `Module.GetTrainableMixedParameters()`, `Module.SyncTrainableMixedParameters()`, `Module.StateDict()/LoadStateDict()` include/sync trainable mixed masters per module comments.
  - Sync boundary: `Parameter.PostStepSync` invoked by `Parameter.OnStepped()` (`src/Nivara/AutoDiff/Nn/Parameter.cs`); `TrainableMixedParameter` wires master `PostStepSync = SyncNativeFromMaster`.
  - Serialization/checkpoint: `ModelSerializer` versioned JSON, `FormatVersion = 1`, `Kind = nivara-ss`/`nivara-ckpt`, roles `parameter`/`trainableMixedMaster`, native metadata for trainable mixed masters, optimizer state entries (`src/Nivara/AutoDiff/Serialization/ModelSerializer.cs`).
  - Proving grounds: `tests/Nivara.Tests/AutoDiff/NativeTrainingProvingGroundTests.cs`, `MixedPrecisionTrainingTests.cs`, `TrainableMixedParameterTests.cs`.
  - Sample: `samples/NivaraFineTuning/WorklogLoraSftTrainer.cs` (LoRA SFT seed, `Train<float,BFloat16>` pattern per plan).
- **Existing docs state (rg scan):** only `docs/LORA.md:85` mentions Tier A/native-training proving-ground smoke. No Tier A/native-training/master-weight/training-native/inference-native coverage in `docs/AUTODIFF.md`, `docs/BFLOAT16.md`, `docs/HALF-F16.md`, `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`, `samples/NivaraFineTuning/README.md`.
- **AGENTS quick ref check:** `AGENTS.md:185` already includes BFloat16 (`IFloatingPointIeee754<T> (float, double, Half, BFloat16) - ADR-001`). Issue scope item “Fix stale AGENTS quick ref…” appears already satisfied; I will verify there is no other stale float/double/Half-only AGENTS quick-ref before editing. No churn if already correct.

## Blast radius

Docs-only change set (expected):

- `docs/AUTODIFF.md` — add native training/Tier A section + capability/matrix or link; update architecture/module/serialization/training descriptions as needed for accuracy.
- `docs/BFLOAT16.md` — add training capability rows/matrix; clearly separate inference-native vs training-native (Tier A).
- `docs/HALF-F16.md` — same for Half/F16.
- `docs/LORA.md` — canonical native-training commands/constraints; distinguish inference-native weights vs Tier A training.
- `docs/SMOLLM.md`, `docs/QWEN.md`, `docs/DISTELBERT.md` — native-training notes/constraints where relevant; avoid unsupported claims.
- `samples/NivaraFineTuning/README.md` — canonical native-training commands/constraints.
- `AGENTS.md` — verify/fix AutoDiff quick ref only if stale; update plan/status references only if appropriate (unlikely).
- `docs/plan/NATIVE-TRAINING.md` — update issue statuses/links to reflect closed/merged work.

No production code changes expected. No new public API. Risk is documentation drift / inaccurate claims / snippet-gate failures / DocsCoveragePins drift if doc counts/citations change.

## Proposed changes

1. **`docs/AUTODIFF.md`**  
   - Add a “Native training (Tier A mixed precision, ADR-012)” section near training/module/serialization areas. Cover: inference-native vs Tier A training distinction; master weights authoritative (F32/TModel); native `TWeight` storage synced at defined boundaries (post-step via `Parameter.OnStepped()`/`PostStepSync`, and explicit module sync APIs); forward must not observe stale native storage after completed optimizer step; supported dtypes; mixed `TModel,TWeight` training behavior; `RegisterMixedParameters` (frozen/non-trainable storage) vs `RegisterTrainableMixedParameters`/`TrainableMixedParameter` (trainable master+native pair); `GetTrainableMixedParameters`/`SyncTrainableMixedParameters`; optimizer/training-loop integration at high level; checkpoint/ModelSerializer format notes (versioned, simple, legacy-format compat not required per ADR-012).  
   - Add or link a compact capability matrix (float/fp16/bf16) covering inference and Tier A training-relevant paths. Do not claim Tier B narrow-compute training.  
   - Keep examples copy-pasteable; gate any new snippet per ADR-005.

2. **`docs/BFLOAT16.md` and `docs/HALF-F16.md`**  
   - Add training capability rows/matrix separating inference-native and Tier A training-native support.  
   - State Tier A semantics clearly: BF16/F16 storage at rest, F32 compute, F32 master/optimizer state for trainable native weights; sync boundary; not a narrow-compute throughput contract.  
   - Keep existing inference content intact; add cross-links to AUTODIFF/ADR-012.

3. **`docs/LORA.md`**  
   - Add/strengthen canonical native-training commands and constraints for LoRA SFT (seed proving ground). Distinguish frozen BF16 base/native-weight inference from Tier A trainable-native/master-weight behavior where applicable.  
   - Reference `samples/NivaraFineTuning/README.md` and proving-ground tests as appropriate.

4. **`docs/SMOLLM.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`**  
   - Add concise native-training notes/constraints consistent with implemented behavior. Avoid unsupported Tier B claims. Keep model-specific inference-native guidance intact.

5. **`samples/NivaraFineTuning/README.md`**  
   - Add canonical native-training/Tier A LoRA SFT command(s), constraints, and inference-native vs training-native distinction.

6. **`AGENTS.md`**  
   - Verify AutoDiff quick ref; fix only if stale. Current line 185 already includes BFloat16 — expected no change unless another stale ref found.

7. **`docs/plan/NATIVE-TRAINING.md`**  
   - Update issue index statuses/links for closed/merged issues (#1561, #1562, #1564, etc. as verified), and mark #1565 status appropriately once PR created/merged? Plan says “update ... as issues close”; keep factual.

8. **DocsCoveragePins / docs gates**  
   - If any `docs/*.md` file is added/removed, update `DocsCoveragePins.ExpectedDocumentCount` per its arithmetic comment. No new top-level docs planned; prefer adding matrix to AUTODIFF or linking existing doc to avoid count churn.  
   - If citations added/removed, update citation pins.  
   - Run docs-targeted tests before commit/PR as AGENTS requires.

## Verification

- Ask before running `dotnet test` / long-running commands.
- Targeted docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (and fix if needed).
- Snippet gate is included in docs tests; ensure new fenced csharp blocks compile or are properly gated per ADR-005.
- Review `DocsCoveragePins` if any gated doc/citation count changes; update arithmetic comments.
- Manual sanity: grep for contradictory claims (“BFloat16 not supported for training”, “Tier B supported”, stale plan statuses).

## Planned commits

1. `docs: plan #1565 native training docs cleanup` — this TODO + initial grounding.
2. `docs: document Tier A native training in AUTODIFF and dtype guides` — AUTODIFF/BFLOAT16/HALF-F16 capability matrix and semantics.
3. `docs: add native-training guidance to model docs and fine-tuning sample` — LORA/SMOLLM/QWEN/DISTELBERT/samples/NivaraFineTuning/README.
4. `docs: refresh native-training plan status and AGENTS quick refs` — plan index, AGENTS verification/fix if needed, any DocsCoveragePins adjustment.
5. `docs: remove TODO.md — plan executed` — only after G2 reviews clear.

(Commit boundaries may be adjusted if a logical unit is smaller/larger; keep one logical change per commit.)

## GitHub issues log

- [ ] None identified during planning. Create via `gh issue create --repo khurram-uworx/Nivara` immediately if discovered during execution and record here.

## G1 decision/red flags

- **AGENTS quick ref already includes BFloat16** (`AGENTS.md:185`, `AGENTS.md:8`). The issue’s “Fix stale AGENTS quick ref…” may already be satisfied. I will not churn it unless I find a stale/contradictory AGENTS statement. If you want it reworded anyway, confirm.
- **Native-training implementation details must be documented from merged behavior, not plan intent.** I will verify key public APIs (`RegisterTrainableMixedParameters`, `GetTrainableMixedParameters`, `SyncTrainableMixedParameters`, checkpoint roles/format) against code before writing examples. If I find behavior diverging from ADR-012, I will stop and escalate before documenting.
- **No Tier B claims.** I will explicitly mark narrow-compute BF16/Half training as deferred/unsupported where relevant.
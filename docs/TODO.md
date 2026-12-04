# Plan: #1564 End-to-end native training proving grounds

## Problem

Issue #1564 asks for end-to-end proving grounds for Tier A native training (ADR-012). Unit primitives exist (#1557-#1562, #1561 closed), but we need canonical smoke/proving tests that exercise real flows: LoRA SFT on native-base models and one trainable-native-weight (non-LoRA-only) case with master-weight sync, checkpoint save/load/resume, and sample/docs snippets.

## Grounding (G1) - cleared

- Grounded via microsoft-learn MCP (BFloat16/Half/IFloatingPointIeee754/CreateChecked semantics in .NET 11) and code-memory MCP (Module trainable mixed APIs, Linear/Embedding, TrainingLoop, ModelSerializer, WorklogLoraSftTrainer, LlamaForCausalLM, existing mixed-training tests).
- Blast radius confirmed below.
- **Human clearance received:** A2 selected (minimal additive resume support to WorklogLoraSftTrainer/sample flow for LoRA proving-ground checkpoint save/load/resume), with B1 (explicit proving-ground B smoke test) and tiny synthetic fixtures (no downloads).

## Proposed changes

### A. Proving ground A - LoRA SFT native-base (CPU, tiny fixture)

Add a deterministic CPU smoke test that exercises `WorklogLoraSftTrainer.Train<float,BFloat16>` with a tiny synthetic `LlamaForCausalLM<float,BFloat16>` and synthetic tokenized worklog examples (no model download, no external data).

Planned coverage:
- Build tiny model (small vocab/hidden/layers/heads/kv/intermediate/maxPos) with `requiresGrad: false` semantics as trainer expects for frozen base.
- Attach LoRA (`Q|V`, small rank/alpha), seed deterministic init as trainer does.
- Run short training (few epochs, few examples, small maxLen) via `WorklogLoraSftTrainer.Train(...)` with injected model/tokenizer/trainTok/valTok/eval examples.
- Verify native-weight storage semantics: base model weights remain `BFloat16` storage/frozen; LoRA A/B are F32 trainable params; optimizer updates LoRA params only.
- Verify loss/metrics are finite; training completes; adapter snapshot/best restore path works.
- Verify checkpoint/save-load/resume aspect for proving ground flow: save adapter bundle, load into fresh same-shape model, confirm adapted logits/eval loss match within dtype-appropriate tolerance; optionally verify resumed training step/eval after reload if feasible. (Need to confirm exact resume expectation against issue text; see Decisions/Red flags.)

Files likely:
- `tests/Nivara.Tests/AutoDiff/NativeTrainingProvingGroundTests.cs` (new, or split by area) - keep fast, deterministic, no `[Category("Performance")]` unless >2s.
- Possibly small test helper inside test file; avoid production changes unless required.

### B. Proving ground B - trainable native weights, non-LoRA-only

Add explicit proving-ground smoke test for trainable native weights with master-weight sync and parameter updates, not only frozen-base LoRA.

Planned coverage:
- Use tiny `Linear<float,BFloat16>` or small composed module registered via trainable mixed parameter path / existing mixed Linear behavior.
- Train for a few steps with optimizer; assert loss decreases/finite and params update.
- Assert master-weight sync: after optimizer step, native BFloat16 storage is synced from F32 master (inspect via model/native tensor APIs / `GetTrainableMixedParameters` / `Weight` as appropriate).
- Checkpoint save/load/resume via `TrainingLoop`/`ModelSerializer` path; resume continues epoch numbering and preserves master/native/optimizer state.

Existing tests already cover much of this (`MixedPrecisionTrainingTests`, `TrainableMixedParameterTests`, `TrainingTests.TrainingLoop_MixedTrainableNative_CheckpointResume_PreservesState`, `SerializationTests.SaveCheckpoint_MixedTrainableLinear_RoundTripsStateAndOptimizer`). I will avoid redundant duplication; either add a clearly named proving-ground test that composes the flow or extend existing tests only if it makes the proving-ground explicit and still readable.

Files likely:
- `tests/Nivara.Tests/AutoDiff/NativeTrainingProvingGroundTests.cs` or existing AutoDiff test files if more natural.

### C. Sample/docs snippet for #1565 handoff

Update/draft concise snippet documenting Tier A native-training proving grounds:
- `docs/LORA.md` and/or `samples/NivaraFineTuning/README.md` / `LORA-TUNING.md` - add small "Native training proving ground (Tier A, CPU)" note/commands; keep claims narrow (CPU/native storage semantics, no Silk parity claim).
- If needed, `docs/plan/NATIVE-TRAINING.md` status note for #1564 can be updated carefully; avoid stepping on #1565 final doc ownership.

### D. Regression guard

Run targeted Release tests for LoRA/fine-tuning/AutoDiff mixed-training areas. Fix any regression caused by this work.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit / pre-PR).
- Targeted Release tests (ask before running long commands per AGENTS; user gave broad go-ahead for this task):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NativeTrainingProvingGroundTests|FullyQualifiedName~MixedPrecisionTrainingTests|FullyQualifiedName~TrainableMixedParameterTests|FullyQualifiedName~TrainingTests|FullyQualifiedName~SerializationTests|FullyQualifiedName~DataParallelTests"`
  - Targeted LoRA/fine-tuning related tests if present in Nivara.Tests / sample tests (search first).
  - If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` as needed; check DocsCoveragePins/citations if doc files/counts/citations changed.
- Confirm no full suite run unprompted.

## Planned commits

1. `docs: plan #1564 native training proving grounds in TODO.md`
2. `test: add native training proving ground smoke tests` (A/B, as needed)
3. `docs: add native training proving ground snippets` (C) - may split if large
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Blast radius

- **New tests:** `tests/Nivara.Tests/AutoDiff/*` (new test file or additions). Low production risk; validates existing behavior.
- **Possible sample/test helpers:** only if needed for tiny synthetic fixture; prefer test-local helpers.
- **Docs:** `docs/LORA.md`, possibly `samples/NivaraFineTuning/README.md` / `LORA-TUNING.md`, maybe `docs/plan/NATIVE-TRAINING.md` status. Doc snippet gate/citation pins may be affected if fenced csharp blocks/citations/docs counts change.
- **Production code:** ideally none. If a gap is found (e.g., trainer resume/checkpoint hook), keep fix minimal, additive, covered by tests, and escalate if blast radius is non-trivial.
- **Downstream:** no expected public API changes. Existing LoRA/fine-tuning and AutoDiff training tests must remain green.

## GitHub issues log

- [ ] None yet. Create issues immediately if deferred work/concerns discovered during execution (`gh issue create --repo khurram-uworx/Nivara`) and record number here.

## Decisions / Red flags (G1 - escalate before implementing)

1. **"Checkpoint save/load/resume for the proving-ground flow" scope:** For trainable-native proving ground B, TrainingLoop/ModelSerializer resume is already covered by existing tests; I can add an explicit proving-ground case. For LoRA SFT proving ground A, `WorklogLoraSftTrainer` saves adapter bundles but has no training-state resume. Do we satisfy with adapter bundle save/load + eval equivalence, add adapter-load resume into trainer, or add a TrainingLoop-based LoRA resume smoke test? I need human confirmation on expected meaning.
2. **Proving ground B form:** Existing Linear<float,BFloat16> smoke tests may already satisfy acceptance literally. Should I add a clearly named proving-ground test (possibly same shape, explicit name/assertions) or treat existing coverage as sufficient and only add missing LoRA/A flow? I prefer an explicit, readable proving-ground test with no redundant bloat.
3. **Tiny Llama fixture construction:** building a very small `LlamaForCausalLM<float,BFloat16>` in tests should be possible via public/internal constructor; confirm it is stable and fast enough for default test suite. If not, fallback to small composed module.

## Reminder

As each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log in `docs/TODO.md`. Don't rely on memory or wait until the plan finishes - compaction can lose it.

# TODO: #1568 Silk training parity decisions for non-LoRA trainers

> Plan-first workflow: this file is the saved plan. Reminder: as each task executes, if you find
> deferred work or a concern outside this plan, create a GitHub issue immediately
> (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log.
> Don't rely on memory or wait until the end of the plan.

## Problem

Issue [#1568](https://github.com/khurram-uworx/Nivara/issues/1568) (SILK-PARITY-06, milestone 1.5.5, `enhancement, medium`) asks for explicit training parity decisions for Silk trainers not covered by the Qwen/SmolLM LoRA path (#1566). For each evaluated workflow: either CPU↔Silk parity with evidence, or explicit "not claiming CPU parity" (documented behavior), recorded in `docs/SILK-PARITY.md` and relevant docs.

Blocker comment said blocked by #1556; #1556 is CLOSED. The parity matrix exists (`docs/SILK-PARITY.md`, #1556 contract) but rows 52-55 and 57 are still TBD.

## Scope (candidates from issue, confirmed in repo)

Silk `*Trainer` classes in `src/Nivara.Extensions/Silk/` (code-memory `sql_query` on SymbolRecord):

| Trainer | Files | #1566? | In scope |
|---|---|---:|---|
| `SilkDistilBertTrainer` | `.cs`, `.Bf16.cs`, `.Bf16True.cs`, `.Fp16.cs` | No | Yes |
| `SilkLayaHeadTrainer` | `.cs`, `.Bf16.cs` | No | Yes |
| `SilkModernBertHeadTrainer` | `.cs` | No | Yes |
| `SilkTinyShakespeareTrainer` | `.cs` | No | Yes |
| `SilkLlamaLoRATrainer` | `.cs` | Yes (Qwen/SmolLM LoRA / #1566, row 56) | No - exclude, cross-reference |

Matrix rows tagged #1568: 45 (GPU text classifiers, training-adjacent note), 52-55 (the 4 trainers), 57 (GPU text classifier training/prediction). Row 56 is LoRA/#1566-primary; keep boundary explicit.

## Grounding / evidence snapshot (G1 input)

- **DistilBERT**: `SilkDistilBertTrainer` has forward/backward/Adam/export, partial training (`TrainableLayerCount`), Bf16/Fp16/Bf16True paths. Code-memory downstream refs: `samples/NivaraFineTuning/Program.cs::RunTrainSilk`, GPU tests `SilkDistilBertTrainerTests`, Bf16/Bf16True smoke/parity, perf probe. `docs/SILK.md` §13e documents parity ("forward logits within 2e-4 and every parameter gradient within 5e-4 against `DistilBertForSequenceClassification<float>`...") and paired CPU/Silk baseline. CPU training path exists in NivaraFineTuning CPU mode; matrix row 52 says "CPU training paths in samples/tests per repo history".
- **Laya head**: `SilkLayaHeadTrainer` has forward/backward/Adam/export, Bf16 path. Downstream refs: `samples/NivaraInference/Laya.Train.cs::RunTrainGpu` (CPU counterpart `RunTrain` at :69, "CPU AutoDiff counterpart"), `samples/NivaraChat/Modes/RagAdaptiveEvalMode.cs::SilkUpdate`, GPU tests `SilkLayaHeadTrainerTests`, Bf16 parity/smoke. `docs/MODERNBERT.md`/`docs/DECISION-MODELS.md`/SILK parity matrix have Laya training rows; `docs/SILK.md` lacks a dedicated LayaHeadTrainer section.
- **ModernBERT head**: `SilkModernBertHeadTrainer` small head trainer (cls->logits), forward/backward/Adam/export. Downstream refs: `samples/NivaraInference/ModernBert.TrainHeadGpu.cs::RunTrainHeadGpu`; CPU counterpart `ModernBert.TrainHead.cs::RunTrainHead`. `docs/MODERNBERT.md` §"Fine-tuning (head-only, frozen encoder)" documents CPU and Silk head training. No `SilkModernBertHeadTrainer`-named GPU tests found by grep (evidence gap).
- **TinyShakespeare**: `SilkTinyShakespeareTrainer` mirrors `BatchedTransformer<T>` CPU training path. Downstream refs: `samples/NivaraChat/Transformer/TransformerMode.cs::TrainSilk`, `tests/Nivara.Tests/Gpu/SilkTinyShakespeareTrainerTests.cs` (forward/grad/step/save-load parity). `docs/SILK.md` §13g documents parity and causal attention backward kernel.
- **GPU text classifiers (row 57)**: `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier`, seams `ITextClassifierGpuTrainer`/`ITextClassifierGpuPredictor`. Not `*Trainer` classes; training-adjacent. Matrix already tags #1568. Need explicit decision/rationale.

## Proposed changes

1. **`docs/SILK-PARITY.md`** — update training rows 52-55, 57 (and clarify 45/56 boundary notes as needed) with explicit status + rationale + evidence + 1.6 target language. Use contract labels only. Keep "not listed => not a release claim" intact. Add short rationale/evidence text per row; avoid overclaiming release certification.
2. **`docs/SILK.md`** — add/adjust training parity notes for Laya head trainer and ModernBERT head trainer (concise sections), and add a small "Training parity decisions (#1568)" note linking to SILK-PARITY matrix. Keep existing 13e/13g accurate; align language with matrix.
3. **`docs/DISTELBERT.md`** — add brief training/fine-tuning parity note pointing to SILK-PARITY and NivaraFineTuning/SilkDistilBertTrainer evidence; keep inference-focused.
4. **`docs/DECISION-MODELS.md`** — add brief Laya head training parity note (CPU AutoDiff vs SilkLayaHeadTrainer, evidence, limits) aligned with matrix.
5. **`docs/MODERNBERT.md`** — align fine-tuning section with matrix decision (evidence/limits, no release certification overclaim).
6. **Sample READMEs (as applicable)** — check `samples/NivaraFineTuning/README.md`, `samples/NivaraInference/README.md`, `samples/NivaraChat/README.md`; add/adjust one-line parity-status pointers only where needed to avoid drift.
7. **Follow-up issues** — create GitHub issues for any agreed parity implementation work not completed here (e.g. ModernBertHeadTrainer parity tests/gates if missing, classifier training parity evidence/tests, any CPU-vs-Silk training parity harness gaps). Record in log.

## Blast radius

- Docs-only expected: `docs/SILK-PARITY.md`, `docs/SILK.md`, `docs/DISTELBERT.md`, `docs/DECISION-MODELS.md`, `docs/MODERNBERT.md`, possibly sample READMEs, `docs/TODO.md` (temporary).
- No public C# API changes planned. No runtime behavior changes planned.
- Risk: docs citation/pin drift (`DocsCoveragePins`), snippet gate if fenced C# added (avoid adding gated C#; if added, follow ADR-005), wording overclaiming parity.
- Tests/gates to consider: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`; `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running). No full suite.

## Verification

- [ ] `git status` clean before commits except intended files.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after doc edits, before commit/push).
- [ ] Ask human before running tests; then run targeted docs tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- [ ] If DocsCoveragePins fails due to citation/file/reference count changes caused by this work, update pins with documented arithmetic in the same change.
- [ ] G2: review branch as a whole and against this TODO before deleting TODO.

## Planned commits

1. `docs: plan #1568 training parity decisions in TODO.md`
2. `docs: record #1568 non-LoRA training parity decisions` (matrix + SILK/DISTELBERT/DECISION-MODELS/MODERNBERT/sample README alignment)
3. `test/docs: align DocsCoveragePins and doc gates for #1568` (only if required)
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1568 — Silk training parity decisions for non-LoRA trainers (this work)
- [ ] #1581 — Silk ModernBERT head trainer: add dedicated CPU↔Silk parity/smoke tests (follow-up, created during #1568)

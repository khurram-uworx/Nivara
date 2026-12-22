# Plan: Silk training rows — CPU/Silk parity contracts + release-evidence scaffolding (#1863)

## GitHub issues log

- [ ] #1863 — promote all Silk trainer rows to full CPU/Silk parity with release evidence (this work)

## Problem

Issue #1863 (OPEN): all 6 Silk training rows are `Supported (best-effort / documented limits)` with GPU-gated synthetic/smoke/parity tests but no release-certified cross-hardware evidence bundles, and some scope/precision limits. Rows:
1. DistilBERT fine-tuning (SST-2 / trainer flows) — `SilkDistilBertTrainer`
2. Laya head training — `SilkLayaHeadTrainer` / `SilkLayaHeadWeights`
3. ModernBERT head training — `SilkModernBertHeadTrainer` / `SilkModernBertHeadWeights`
4. TinyShakespeare training — `SilkTinyShakespeareTrainer`
5. Causal LM LoRA (Llama-family, Qwen2.5-0.5B / SmolLM-135M) — `SilkLlamaLoRATrainer` + `LoraAdapterBundle/IO`
6. GPU text classifier training/prediction — `GpuTextConvClassifier` / `GpuTextLinearClassifier` / `GpuTokenClassifier`

Acceptance (#1863): per-row CPU-parity contract (modes, dtypes, checkpoints, optimizer/export semantics) and meet it on Silk; real-checkpoint or justified reference parity gates + standardized device/driver evidence bundles; promote to release-claim only when evidence is complete, else keep gaps explicit.

## Grounding (G1) / source-verified facts

- Code surfaces (code-memory `SymbolRecord`): all 6 trainer/class families exist with Forward/Backward/Train/Adam/Export/Save/Load surfaces as documented; CPU counterparts exist (`NivaraFineTuning` DistilBERT flows, `samples/NivaraInference/Laya.Train.cs` RunTrain/RunTrainGpu, `samples/NivaraInference/ModernBert.TrainHead*.cs` RunTrainHead/RunTrainHeadGpu, `samples/NivaraChat/Transformer/TransformerMode.cs` Train/TrainSilk, CPU AutoDiff `TextClassifierModel`/sample `ConvTextClassifierModel`/`TokenClassifierModel`, CPU LoRA per `docs/LORA.md`).
- Tests (all `[Category("Gpu")]` except CI-safe loader/contract tests): DistilBERT has F32/bf16/true-bf16 forward+grad+train-loss+frozen-subset parity tests; Laya has forward/logits/step/joint-grad CPU-ref parity + bf16 smoke/parity; ModernBERT has forward/backward+Adam+export+GeluExact-step CPU-ref parity; TinyShakespeare has forward/grad/step/weights/save-load CPU-ref parity; LoRA has synthetic forward/loss/grad/1-step Adam parity + explicit real-checkpoint forward/loss smoke (Qwen/SmolLM) + CI-safe loader contracts; classifiers have forward/grad/train-loss CPU-ref parity + CPU-layout roundtrip + CLI numeric parity oracle + CI-safe contract gate.
- Evidence gaps (docs/SILK-PARITY-EVIDENCE.md): no standardized device/driver release-evidence bundles for training rows (only gpu-text-classifiers manifest exists); real-checkpoint parity not captured/release-claimed; GPU tests excluded from CI by design. "Justified reference parity gates" exist for all 6 (synthetic CPU-reference) and LoRA additionally has explicit real-checkpoint forward+loss smoke; classifier has deterministic CLI oracle.
- Constraint: cannot fabricate device/driver release evidence or claim release certification in this session. Promotion to `Supported (release claim)` happens only when evidence is complete. This change makes contracts/gates/manifests explicit and standardized; it does NOT promote rows.

## Proposed changes

1. **Per-row CPU-parity contract (docs)** — add a `## Training CPU/Silk parity contracts (#1863)` section to `docs/SILK-PARITY-EVIDENCE.md` defining, source-verified: supported workflow/modes, CPU reference, Silk surface, dtype/precision scope, checkpoint/export semantics, optimizer semantics, parity gate(s) present, and explicit release-claim boundary / required evidence to promote. Keep claims factual (no promotion).
2. **Standardized staging evidence manifests** — create per-row staging manifests under `release/vCurrent/silk-parity-evidences/` for the 5 training rows missing them:
   - `distilbert-finetuning.md`
   - `laya-head-training.md`
   - `modernbert-head-training.md`
   - `tinyshakespeare-training.md`
   - `causal-lm-lora-training.md`
   (gpu-text-classifiers already exists; update only if needed for contract cross-ref.)
   Each manifest follows the canonical template (claim boundary, evidence commands, canonical metadata fields to capture, artifacts/limits, "not a release claim" status).
3. **Wire matrix/docs to contracts + manifests** — update `docs/SILK-PARITY-EVIDENCE.md` training matrix rows to reference manifests/contracts explicitly; update `docs/SILK-PARITY.md` training rows Gap/follow-up to reference #1863 contract/manifests (keep status best-effort). Update `docs/SILK.md` training table note if needed.
4. **CI-safe contract gate** — add a small device-free NUnit test asserting the 5 new training evidence manifests exist and contain required boundary/metadata markers (and gpu-text-classifiers already contains them), so the standardized bundle contract doesn't drift. Place in `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` or a focused new test class under `tests/Nivara.Tests/Inference/` following existing patterns.
5. **Docs coverage pins / gates** — if a new doc file is added, update `DocsCoveragePins.ExpectedDocumentCount` arithmetic; re-run docs gate and adjust pins only with evidence.

## Blast radius

- Docs only for contracts/manifests/matrix: `docs/SILK-PARITY-EVIDENCE.md`, `docs/SILK-PARITY.md`, `docs/SILK.md` (small), `release/vCurrent/silk-parity-evidences/*.md` (new staging manifests). No runtime code changes.
- One small CI-safe test file/method addition under `tests/Nivara.Tests/Inference/` (device-free, no GPU). No public API changes.
- Possible `DocsCoveragePins` update only if doc count/citation counts change (verify with docs gate).
- No dependency changes. No GPU tests required for the code change itself; GPU runs remain human-run evidence capture.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted docs gate: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; >2 min).
- Targeted new/affected contract test: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (ask before running).
- No full suite unless human confirms.

## Planned commits

1. `docs: plan Silk training parity contracts and evidence manifests (#1863)`
2. `docs: define CPU/Silk training parity contracts for #1863 rows`
3. `docs: add training evidence staging manifests for #1863`
4. `test: add CI-safe gate for training evidence manifest contract`
5. (if needed) docs/pin fixups from gate results
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Residual / human-run

- Actual device/driver evidence capture (GPU runs, TRX/logs, metadata) is human-run on OpenCL-capable hardware with local checkpoints; cannot be fabricated here. Manifests standardize capture.
- Promotion to `Supported (release claim)` remains blocked until captured evidence satisfies the contract.
# Silk parity matrix (source of truth)

This document is the **published contract** for Silk/OpenCL parity against CPU paths in Nivara. It is maintained as part of the Silk CPU/parity consistency effort (see [`docs/plan/SILK-CPU-PARITY.md`](plan/SILK-CPU-PARITY.md)).

- **Not listed => not a release claim.** Any model, workflow, precision path, or feature not listed here is **not** a release claim.
- **Scope (1.6 target):** 100% CPU/Silk parity across the full claimed surface for **inference, training, supported data types, and native weights**. Delivery is phased through 1.5.x releases; “no rush”, but the target is explicit.
- **Honesty rule:** do not claim release certification where evidence does not exist. Use the status labels below and `TBD` with follow-up issue links when unknown.

## Parity axes (contract)

1. **API/ergonomics parity** — comparable entrypoints, naming, ownership/disposal, configuration patterns between CPU and Silk for the same capability (where both exist).
2. **Feature/capability parity** — same user-facing modes/flags/features on Silk as CPU, or an intentional documented exception.
3. **Numerical/behavioral parity** — defined tests/tolerances/rules (argmax equality, bounded logit/delta rules, loss/grad expectations, etc.) with stated scope.
4. **Precision/quant/feature matrix** — documented, test-backed support per model/workflow (F32/BF16/FP16, INT8/block quant, flash decode, LoRA adapter rules on Silk inference/training, native weight expectations, etc.).
5. **Training parity** — for each claimed training workflow, either a Silk equivalent with parity evidence or explicit `Not supported (by design)` / out-of-scope labeling.
6. **Release evidence** — benchmarks/gates/docs/samples exist and are current for claimed surfaces.

## Status labels

- **Supported (release claim)** — evidence-backed parity (tests/gates/docs/samples as appropriate) exists and claims are explicit.
- **Supported (best-effort / documented limits)** — works in practice but limits/hardware/driver assumptions or evidence gaps mean it is not a blanket release claim.
- **Not supported (by design)** — intentionally not provided; documented exception.
- **TBD** — not yet assessed; requires follow-up (see “Gaps / follow-up issue” column / linked issues).

## Non-goals / out-of-scope (explicit)

- Anything **not listed** in the tables below is out of scope for release claims.
- Device-specific evidence is not universal certification; release notes must state hardware/driver assumptions where applicable.
- This document coordinates parity status; it does **not** implement missing Silk features.

## Inference parity (seeded from current codebase surfaces)

Seeded from Silk code under `src/Nivara.Extensions/Silk/` (runners/sessions, classifiers) and AI seams (`src/Nivara.Extensions/AI/GpuSeam.cs`, `src/Nivara.Extensions/AI/GpuTrainingSeam.cs`). CPU entrypoints are indicative (samples/APIs) and must be refined during #1563 where needed.

| Surface | CPU path (indicative) | Silk path (code) | Data types / native weights (notes) | API/ergonomics | Feature/capability | Numeric/behavioral evidence | Release evidence / gates | Current status | 1.6 target | Phase/milestone | Gaps / follow-up |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BERT-family encoder (MiniLM / DistilBERT / DistilBERT+SST-2) | `samples/NivaraInference` / CPU encoder paths (see `docs/DISTELBERT.md`) | `SilkBertEncoderRunner` (`SilkBertEncoderRunner*.cs`), seam `IBertEncoderRunner` | F32 default; BF16/FP16 partial support via runner files (`.Bf16.cs`/`.Fp16.cs`) — see `docs/SILK.md`, `docs/HALF-F16.md`; native-weight handling per loader docs (TBD) | Comparable entrypoints via seams/runners; `docs/SILK.md` documents patterns | TBD (modes/flags parity vs CPU sample) | TBD (reference tests/gates in repo — enumerate) | `docs/SILK.md`, `docs/ACCELERATION.md`, `docs/DISTELBERT.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| ModernBERT | `samples/NivaraInference` / CPU paths (see `docs/MODERNBERT.md`) | `SilkModernBertGpuRunner`, `SilkModernBertSession` (`IModernBertGpuSession`) | F32 default; BF16/FP16 partials present — TBD details | Session-based API per `docs/SILK.md` | TBD | TBD | `docs/MODERNBERT.md`, `docs/SILK.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| Laya (decision head) | `samples/NivaraInference` / CPU paths (see `docs/DECISION-MODELS.md`) | `SilkLayaHeadGpuRunner`, `SilkLayaSession` (`ILayaGpuSession`) | F32/BF16/Half variants in code; native weights TBD | Session pattern per `docs/SILK.md` | TBD | TBD | `docs/DECISION-MODELS.md`, `docs/SILK.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| SmolLM (causal LM) | `samples/NivaraInference` / CPU paths (see `docs/SMOLLM.md`) | `SilkSmolLMGpuRunner`, `SilkSmolLMSession`, `SmolLMConfig` | Precision/quant and LoRA notes TBD; see `docs/LORA.md`, `docs/SILK.md` | TBD (CLI modes) | TBD | TBD | `docs/SMOLLM.md`, `docs/SILK.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1566, #1567 |
| Qwen2.5 (causal LM) | `samples/NivaraInference` / CPU paths (see `docs/QWEN.md`) | `SilkQwenGpuRunner` (`.cs`/`.Bf16.cs`/`.F16.cs`), `SilkQwenSession`, `QwenSilkConfig` | BF16/F16 device paths exist in codebase; native weights expectations TBD (see `docs/QWEN.md`) | TBD | TBD (including tool/benchmark modes per `docs/QWEN.md`) | TBD | `docs/QWEN.md`, `docs/SILK.md`, `docs/ACCELERATION.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1566, #1567 |
| TinyShakespeare (causal LM) | CPU paths per `samples/NivaraInference` / docs as applicable | `SilkTinyShakespeareGpuRunner`, `SilkTinyShakespeareSession`, `TinyShakespeareConfig` | TBD | TBD | TBD | TBD | `docs/SILK.md` (section refs), sample READMEs | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| Vision: MobileNetV2 | CPU paths per `docs/VISION.md`, `samples/NivaraInference` | `SilkMobileNetV2GpuRunner` (`.cs`/`.Bf16.cs`/`.Fp16.cs`/`.Narrow.cs`) | TBD (F32/BF16/FP16/narrow variants in repo) | TBD | TBD | TBD | `docs/VISION.md`, `docs/SILK.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| Vision: ResNet18 | CPU paths per `docs/VISION.md`, `samples/NivaraInference` | `SilkResNet18GpuRunner` (variant files) | TBD | TBD | TBD | TBD | `docs/VISION.md`, `docs/SILK.md` | TBD | Parity required | 1.5.x → 1.6 | #1563, #1567 |
| GPU text classifiers (inference/predict paths where claimed) | CPU classifier paths (Nivara core/Extensions as applicable) | `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier` | TBD (precision/narrow paths TBD) | TBD | TBD | TBD | Code + tests (TBD refs) | TBD | Parity required | 1.5.x → 1.6 | #1563, #1568 (if training-adjacent) |
| Causal LM LoRA adapter decode/inference (where supported) | CPU LoRA paths per `docs/LORA.md` | `SilkLoraAdapterLoader`, `SilkLoraDecodeOps`, runner/session integration per model | LoRA adapter formats/rules per `docs/LORA.md`; release-certified claims bounded by `docs/LORA.md` | TBD | TBD | TBD | `docs/LORA.md`, `docs/SILK.md` | TBD (treat as `Supported (best-effort / documented limits)` only where docs already state that) | Parity required | 1.5.x → 1.6 | #1566, #1567 |

## Training parity (seeded from current codebase surfaces)

| Surface | CPU path | Silk path (code) | Parity definition (to be specified) | Evidence / tests | Current status | 1.6 target | Phase/milestone | Gaps / follow-up |
|---|---|---|---|---|---|---|---|---|
| DistilBERT fine-tuning (sequence classification / trainer flows as implemented) | CPU training paths in samples/tests per repo history | `SilkDistilBertTrainer` (`.cs`/`.Bf16.cs`/`.Bf16True.cs`/`.Fp16.cs`) | TBD (loss/grad/checkpoint parity rules) | TBD (locate tests/gates) | TBD | Parity required | 1.5.x → 1.6 | #1568, #1569 |
| Laya head training | CPU paths per `docs/DECISION-MODELS.md` / samples | `SilkLayaHeadTrainer` (`.cs`/`.Bf16.cs`), `SilkLayaHeadWeights` | TBD | TBD | TBD | Parity required | 1.5.x → 1.6 | #1568, #1569 |
| ModernBERT head training | CPU paths as implemented | `SilkModernBertHeadTrainer`, `SilkModernBertHeadWeights` | TBD | TBD | TBD | Parity required | 1.5.x → 1.6 | #1568, #1569 |
| TinyShakespeare training | CPU paths per samples | `SilkTinyShakespeareTrainer` | TBD | TBD | TBD | Parity required | 1.5.x → 1.6 | #1568, #1569 |
| Causal LM LoRA (Llama-family workflows, e.g. Qwen/SmolLM) | CPU LoRA training/eval per `docs/LORA.md`, `samples/NivaraFineTuning` | `SilkLlamaLoRATrainer`, LoRA loader/ops integration | TBD (align with `docs/LORA.md` “release-certified parity” language) | TBD | TBD (current docs caution against over-claiming beyond recorded evidence) | Parity required | 1.5.x → 1.6 | #1566, #1568, #1569 |
| GPU text classifier training/prediction (if claimed) | CPU paths as applicable | `GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier`, seams `ITextClassifierGpuTrainer`/`ITextClassifierGpuPredictor` | TBD | TBD | TBD | Parity required | 1.5.x → 1.6 | #1568, #1569 |

## How to use this matrix

- When adding or changing Silk behavior, update the relevant row(s) and evidence links in the same PR when feasible.
- Do not add new “release claim” status without pointing to concrete tests/gates/docs.
- Follow `AGENTS.md` for doc changes (formatting, snippet gates if any fenced C# is added, `DocsCoveragePins` updates when file/reference counts move).

## References

- [`docs/plan/SILK-CPU-PARITY.md`](plan/SILK-CPU-PARITY.md) — coordination plan and issue table
- [`docs/SILK.md`](SILK.md), [`docs/ACCELERATION.md`](ACCELERATION.md)
- [`docs/LORA.md`](LORA.md), [`docs/QWEN.md`](QWEN.md), [`docs/DISTELBERT.md`](DISTELBERT.md), [`docs/HALF-F16.md`](HALF-F16.md), [`docs/DECISION-MODELS.md`](DECISION-MODELS.md), [`docs/VISION.md`](VISION.md), [`docs/MODERNBERT.md`](MODERNBERT.md), [`docs/SMOLLM.md`](SMOLLM.md)
- GitHub issues: #1556, #1563, #1566, #1567, #1568, #1569, #1570, #1571 (and #1548 history as noted in plan)
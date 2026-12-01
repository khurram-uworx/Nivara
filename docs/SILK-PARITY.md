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
| TinyShakespeare (causal LM) | CPU paths per `samples/NivaraInference` / docs as applicable | `SilkTinyShakespeareGpuRunner` (internal F32 runner), `SilkTinyShakespeareSession` (public runtime-owning session), `TinyShakespeareConfig` | F32 tensors; BF16 tensor ctor/Open converts to float. No quant/flash-decode/queue-decode profiling/LoRA adapter/argmax convenience surface (intentional exceptions, small F32 demo model) | Session `Open`/ctor + runtime ownership aligned with causal session pattern; feature surface intentionally minimal | Prefill/cached logits only; no argmax/quant/flash/LoRA/profiling APIs by design | Existing TinyShakespeare parity/trainer tests (see `tests/Nivara.Tests/Gpu/SilkTinyShakespeareParityTests.cs`, `SilkTinyShakespeareTrainerTests.cs`) | `docs/SILK.md` §13g, sample READMEs | Supported (best-effort / documented limits) | Parity required (within documented exceptions) | 1.5.x → 1.6 | #1567 (API story documented); #1569 (evidence enumeration) |
| Vision: MobileNetV2 | CPU paths per `docs/VISION.md`, `samples/NivaraInference` | `SilkMobileNetV2GpuRunner` (public, runtime-injected) + `SilkMobileNetV2Session` (public, runtime-owning wrapper); narrow partials `.Bf16.cs`/`.Fp16.cs`/`.Narrow.cs` | F32/BF16/Half tensor load paths on runner; session exposes float/BF16/Half ctors/Open and F32 `Forward(float[] inputNchw)`; narrow/ushort runner ctor remains lower-level | Canonical convenience entrypoint is session (`Open`/ctor owns `SilkRuntime`); runner remains advanced/runtime-injected API | Single-forward image classification; no KV cache/decode/LoRA/quant/flash-decode APIs by design | Code/docs evidence; GPU parity tests enumerated separately | `docs/VISION.md`, `docs/SILK.md` §13b | Supported (best-effort / documented limits) | Parity required (within documented exceptions) | 1.5.x → 1.6 | #1567 (API story documented); #1569 (evidence enumeration) |
| Vision: ResNet18 | CPU paths per `docs/VISION.md`, `samples/NivaraInference` | `SilkResNet18GpuRunner` (public, runtime-injected) + `SilkResNet18Session` (public, runtime-owning wrapper); narrow variant files | F32/BF16/Half tensor load paths on runner; session exposes float/BF16/Half ctors/Open and F32 `Forward(float[] inputNchw)`; narrow/ushort runner ctor remains lower-level | Canonical convenience entrypoint is session (`Open`/ctor owns `SilkRuntime`); runner remains advanced/runtime-injected API | Single-forward image classification; no KV cache/decode/LoRA/quant/flash-decode APIs by design | Code/docs evidence; GPU parity tests enumerated separately | `docs/VISION.md`, `docs/SILK.md` §13b | Supported (best-effort / documented limits) | Parity required (within documented exceptions) | 1.5.x → 1.6 | #1567 (API story documented); #1569 (evidence enumeration) |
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

## CLI/sample coverage inventory (#1563)

This section inventories shipped/maintained sample and CLI surfaces named in [#1563](https://github.com/khurram-uworx/Nivara/issues/1563). It complements the model/workflow tables above by tying CPU vs Silk claims to concrete sample/CLI entrypoints.

**Status vocabulary mapping (#1563 → SILK-PARITY contract):** #1563 requested `supported/documented`, `missing`, `experimental`. This inventory uses the #1556 matrix labels for consistency: `supported/documented` → **Supported (release claim)** or **Supported (best-effort / documented limits)** depending on evidence; `missing` → **TBD** (gap) or **Not supported (by design)** with rationale; `experimental` → **Supported (best-effort / documented limits)** with explicit limits.

**Evidence rule:** “evidence pointer” cites code/docs/tests observed in-repo. Where parity tests are not enumerated, status is not a release claim.

### NivaraInference (`samples/NivaraInference`)

Sources: `samples/NivaraInference/Program.cs` (`SupportedModes`, `SilkModes`, `ConsumesNarrow`, dispatch), `samples/NivaraInference/README.md`. `compare`/`compare_diag` are diagnostic modes handled by dispatch but are not listed in `SupportedModes`; they are inventoried separately where observed.

| Surface / mode | CPU path | Silk (`--silk`) path | Key flags / precisions | Parity tests / evidence | Status | Gap / follow-up |
|---|---|---|---|---|---|---|
| `minilm` default, `benchmark`, `similarity` | Yes (`SupportedModes`) | Yes (`SilkModes`) | `--silk`; `--precision f32/bf16/fp16/native` per README (fp16 native device path on Silk; vision rules differ); compare/compare_diag diagnostic paths exist in dispatch | `samples/NivaraInference/Program.cs`, `samples/NivaraInference/README.md`, `docs/SILK.md`, `docs/DISTELBERT.md` | Supported (best-effort / documented limits) | Enumerate parity/benchmark tests per mode; confirm compare/diag support matrix — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `distilbert` default, `benchmark` | Yes | Yes | `--silk`; precisions per README/dispatch | `Program.cs`, `README.md`, `docs/DISTELBERT.md` | Supported (best-effort / documented limits) | Enumerate mode-level parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `distilbert_sst` default, `benchmark`, `predict` | Yes | Yes | `--silk`; precisions per README/dispatch | `Program.cs`, `README.md`, `docs/DISTELBERT.md` | Supported (best-effort / documented limits) | Enumerate predict/parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `modernbert` default, `benchmark`, `train-head` | Yes | Yes | `--silk`; `--seq/--warmup/--iters`; precision rules; compare/compare_diag F32-only diagnostic paths in dispatch | `Program.cs`, `README.md`, `docs/MODERNBERT.md`, `docs/SILK.md` | Supported (best-effort / documented limits) | Enumerate train-head/compare parity evidence — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1568](https://github.com/khurram-uworx/Nivara/issues/1568), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `laya` default, `benchmark`, `train` | Yes | Yes | `--silk`; `--precision native` default (F16 storage/F32 compute on Silk path per README); compare diagnostic path exists | `Program.cs`, `README.md`, `docs/DECISION-MODELS.md` | Supported (best-effort / documented limits) | Enumerate train/benchmark parity evidence — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1568](https://github.com/khurram-uworx/Nivara/issues/1568), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `smollm` default, `benchmark`, `generate`, `profile` | Yes | Yes | `--silk`; precision/native rules; `NIVARA_SILK_INT8_DECODE` env; `--flash-decode on/off`, `--flash-decode-kv-chunk` | `Program.cs`, `README.md`, `docs/SMOLLM.md`, `docs/SILK.md` | Supported (best-effort / documented limits) | Enumerate mode-level parity tests — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `smollm ab` | Yes (`SupportedModes`) | **No** (not in `SilkModes`; CLI rejects unsupported Silk mode) | Narrow-dtype A/B diagnostic; native rejected by design | `Program.cs` (`SupportedModes`, Silk mode guard) | Not supported (by design) on Silk | Rationale: A/B compares scalar/SIMD widen kernels within one narrow dtype; Silk mode not exposed. Revisit only if a Silk-side A/B becomes a claimed surface — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |
| `qwen` default, `tools`, `benchmark`, `profile`, `distill` | Yes | Yes (`SilkModes` includes tools/benchmark/distill/profile; default/tools/plain/benchmark paths per README/dispatch) | `--silk`; `--plain`; `--flash-decode*`; INT8 env; `--precision native/f32/bf16` rules; `distill` requires widened F32 (no native/bf16 Silk distill) | `Program.cs`, `README.md`, `docs/QWEN.md` | Supported (best-effort / documented limits) | Confirm default/tools parity claim per mode; enumerate tests — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `mobilenet_v2` default, `benchmark` (+ image path dispatch) | Yes | Yes | `--silk`; vision image path supported; narrow consumed on Silk only per `ConsumesNarrow`; bf16/fp16 rejected on CPU vision paths per README | `Program.cs`, `README.md`, `docs/VISION.md` | Supported (best-effort / documented limits) | Enumerate image/benchmark parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `resnet18` default, `benchmark` (+ image path dispatch) | Yes | Yes | Same as mobilenet_v2 | `Program.cs`, `README.md`, `docs/VISION.md` | Supported (best-effort / documented limits) | Enumerate image/benchmark parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `typesafe` default, `benchmark`, `verify` | Yes | No (not in `SilkModes`; `typesafe nivara` uses in-process Laya path per README) | HTTP client / Nivara engine demo; not a weights-backed Silk runner model | `Program.cs`, `README.md` | Not supported (by design) for `--silk` model mode | Rationale: typesafe is a client/demo surface, not a Silk runner model; `typesafe nivara` is a separate in-process Laya path already covered by Laya rows. Keep out of Silk model parity claims — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |

### NivaraFineTuning (`samples/NivaraFineTuning`)

Sources: `samples/NivaraFineTuning/Program.cs` (CLI parse/dispatch, `Run*Silk` methods), `samples/NivaraFineTuning/README.md`, `docs/LORA.md`.

| Surface / mode | CPU path | Silk (`--silk`) path | Key flags / precisions | Parity tests / evidence | Status | Gap / follow-up |
|---|---|---|---|---|---|---|
| `--mode train` (DistilBERT/SST-2) | Yes | Yes (`RunTrainSilk`) | `--silk`; precision/device options per CLI | `Program.cs`, `README.md`, `BERT-TUNING.md` | Supported (best-effort / documented limits) | Enumerate train parity tests/gates — [#1568](https://github.com/khurram-uworx/Nivara/issues/1568), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--mode eval` | Yes | Yes (`RunEval` routes to `RunEvalSilk` when `--silk`) | `--silk` | `Program.cs` | Supported (best-effort / documented limits) | Document/evidence eval parity — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--mode predict` | Yes | Yes (`RunPredict` routes to `RunPredictSilk` when `--silk`) | `--silk` | `Program.cs` | Supported (best-effort / documented limits) | Document/evidence predict parity — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--mode ft-lora` (Llama-family LoRA SFT) | Yes | Yes (`RunFtLora` routes to `RunFtLoraSilk` when `--silk`) | `--silk`; template/model-dir/data/rank/alpha/targets/lr/epochs/max-len/seed; adapter bundle `nivara-lora-sft-adapters-v1`; CPU/Silk parity claims bounded by docs/tests | `Program.cs`, `README.md`, `LORA-TUNING.md`, `docs/LORA.md` | Supported (best-effort / documented limits) | Release-certified real-checkpoint parity beyond recorded evidence not claimed — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--mode ft-eval` (LoRA SFT eval) | Yes | Yes (`RunFtEval` routes to `RunFtEvalSilk` when `--silk`) | `--silk`; adapter load/merge/eval; base vs adapted report; test split | `Program.cs`, `docs/LORA.md` | Supported (best-effort / documented limits) | Clarify adapter load/merge semantics on Silk eval and evidence — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |

### NivaraChat (`samples/NivaraChat`)

Sources: `samples/NivaraChat/README.md`, `samples/NivaraChat` code symbols (Silk sessions/classifiers/trainers). This is a high-level inventory as requested by #1563.

| Surface / mode | CPU path | Silk (`--silk`) path | Key flags / precisions | Parity tests / evidence | Status | Gap / follow-up |
|---|---|---|---|---|---|---|
| `--rag` / `--rag-agent` | Yes | Yes, with `--silk` (MiniLM embeddings; README documents Silk scope) | `--silk`, `--ollama`, `--index/--rebuild/--no-cache`, `--store` | `README.md`, `MiniLMEmbedder` Silk path, `SilkTextClassifier`/helpers in code | Supported (best-effort / documented limits) | Enumerate end-to-end Silk RAG parity tests — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--rag-multiview` | Yes | Yes, with `--silk` | `--silk`, `--explore`, `--report` | `README.md` | Supported (best-effort / documented limits) | Evidence/gate enumeration — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--rag-learn` | Yes | Yes, with `--silk` (fusion training loop + Adam on device via `SilkRetrievalTrainer` for listwise/pairwise as documented) | `--silk`, `--loss`, `--report`, `--baseline` | `README.md`, `SilkRetrievalTrainer` | Supported (best-effort / documented limits) | Evidence/gate enumeration — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--smollm` | Yes | Yes, with `--silk` | `--silk`, generation options (`--temperature/--top-p/--seed/--kv-cache` etc.) | `README.md`, `SmolLM/SilkSmolLMChatClient.cs`, `SmollmMode.cs` | Supported (best-effort / documented limits) | Confirm option parity and tests — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `--qwen` (tools-nivara/tools-weather/chat/plain) | Yes | Yes, with `--silk` | `--silk`, sub-modes, `--model-dir`, `--max-new-tokens`, `--text`, `--temperature/--top-p/--seed`, `--kv-cache`; adapter load/merge CPU-only per README note | `README.md`, `Qwen/SilkQwenChatClient.cs`, `QwenMode.cs` | Supported (best-effort / documented limits) | Adapter consumption on Silk is not supported (explicit error per README) — [#1566](https://github.com/khurram-uworx/Nivara/issues/1566) |
| `--tinyshakespeare` | Yes | Yes, with `--silk` (`SilkTinyShakespeareSession`) | `--silk`, `--kv-cache`, `--top-p`, `--prompt`, transformer options | `README.md`, `Transformer/SilkBatchedChatClient.cs`, `TransformerMode.cs` | Supported (best-effort / documented limits) | Enumerate TinyShakespeare parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| Laya/Nivara engine options (RAG/adaptive decision head, high level) | Yes | Partial/option-dependent (`LayaDecisionEngine(..., useSilk)`, adaptive Silk update paths present in code) | `--silk` interacts with specific flows; Laya head weights/adaptive eval paths | `README.md`, `Helpers/LayaRetrievalDecisionHead.cs`, `Modes/RagAdaptiveEvalMode.cs` | Supported (best-effort / documented limits) | High-level only; enumerate exact Laya/Silk option matrix — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567), [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| Other NivaraChat modes not documented as Silk-supported | Yes (mode-dependent) | Not documented / not claimed | N/A | `README.md` | Not supported (by design) unless documented | Rationale: #1563 inventory only claims Silk where README/code explicitly advertises it; other modes are out of Silk parity claim until added to matrix — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |

### TinyShakespeare / GPT sample entrypoints

| Surface / mode | CPU path | Silk (`--silk`) path | Key flags / precisions | Parity tests / evidence | Status | Gap / follow-up |
|---|---|---|---|---|---|---|
| `samples/NivaraChat` `--tinyshakespeare` | Yes | Yes (`--silk`, `SilkTinyShakespeareSession`) | `--kv-cache`, `--top-p`, prompt/tokenizer/model options | `samples/NivaraChat/README.md`, `TransformerMode.cs` | Supported (best-effort / documented limits) | Enumerate parity tests — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |
| `samples/NivaraGpt` | Yes (GPT sample, CPU-only by source/README scan) | No Silk CLI/source path found | N/A | `samples/NivaraGpt/README.md`, source scan (no `--silk`/Silk runtime use) | Not supported (by design) | Rationale: sample does not advertise Silk; not a release parity claim. If Silk GPT sample parity is desired, file/track a separate product issue — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |
| `samples/MicroGpt` | Yes (CPU-only by source/README scan) | No Silk CLI/source path found | N/A | `samples/MicroGpt/README.md`, source scan | Not supported (by design) | Rationale: sample does not advertise Silk; not a release parity claim — [#1567](https://github.com/khurram-uworx/Nivara/issues/1567) |

### Other samples advertising Silk support

| Surface / mode | CPU path | Silk (`--silk`) path | Key flags / precisions | Parity tests / evidence | Status | Gap / follow-up |
|---|---|---|---|---|---|---|
| `samples/NivaraClassifier` | Yes | Yes (`--silk`, `--auto-silk`) | `--command train/predict/generate/benchmark/onnx-compare`; `--mode linear/conv`; `--silk/--auto-silk`; benchmark protocol documented | `samples/NivaraClassifier/README.md`, `Program.cs` | Supported (best-effort / documented limits) | Silk heuristics are hardware-sensitive; enumerate automated tests/gates — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `samples/NivaraIncident` | Yes | Partial (`--silk` for grouped aggregation/analyze/benchmark paths as documented) | `--silk`; F32; fails loudly if no OpenCL device | `samples/NivaraIncident/README.md`, `Program.cs` | Supported (best-effort / documented limits) | Silk scope is limited to documented grouped-aggregation path; enumerate tests/gates — [#1569](https://github.com/khurram-uworx/Nivara/issues/1569) |
| `samples/Nivara.Samples` Silk helpers (library/support) | N/A (library) | Helper APIs (`MiniLMEmbedder.Create(..., useSilk)`, incident Silk profitability helpers) | N/A | `samples/Nivara.Samples/MiniLMEmbedder.cs`, `Incident/SilkProfitability.cs` | Not supported (by design) as CLI/sample parity surface | Rationale: supporting library code, not a shipped CLI; not an independent parity claim. Track through owning CLI/sample rows. |

## How to use this matrix

- When adding or changing Silk behavior, update the relevant row(s) and evidence links in the same PR when feasible.
- Do not add new “release claim” status without pointing to concrete tests/gates/docs.
- Follow `AGENTS.md` for doc changes (formatting, snippet gates if any fenced C# is added, `DocsCoveragePins` updates when file/reference counts move).

## References

- [`docs/plan/SILK-CPU-PARITY.md`](plan/SILK-CPU-PARITY.md) — coordination plan and issue table
- [`docs/SILK.md`](SILK.md), [`docs/ACCELERATION.md`](ACCELERATION.md)
- [`docs/LORA.md`](LORA.md), [`docs/QWEN.md`](QWEN.md), [`docs/DISTELBERT.md`](DISTELBERT.md), [`docs/HALF-F16.md`](HALF-F16.md), [`docs/DECISION-MODELS.md`](DECISION-MODELS.md), [`docs/VISION.md`](VISION.md), [`docs/MODERNBERT.md`](MODERNBERT.md), [`docs/SMOLLM.md`](SMOLLM.md)
- GitHub issues: #1556, #1563, #1566, #1567, #1568, #1569, #1570, #1571 (and #1548 history as noted in plan)
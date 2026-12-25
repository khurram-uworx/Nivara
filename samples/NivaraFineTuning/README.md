# NivaraFineTuning — Fine-tuning showcase

A sample project demonstrating fine-tuning with Nivara's AutoDiff engine — entirely in
C#, no Python runtime required for inference.

- **Track A — DistilBERT on GLUE SST-2** (sequence classification, full-model fine-tune).
- **Track B — LoRA SFT for Llama-family SLMs** (Qwen2.5-0.5B headline, SmolLM generic
  verification; CPU reference + Silk/iGPU path). Silk paths require an OpenCL device and fail clearly when unavailable (no silent CPU fallback); see [docs/SILK-PARITY.md](../../docs/SILK-PARITY.md) and the [Silk public API guide](../../docs/SILK.md#public-api-guide).

**Target audience:** .NET developers exploring transfer learning and fine-tuning pipelines
with Nivara.

## Philosophy / Overview

NivaraFineTuning is a **fine-tuning showcase**. It demonstrates end-to-end adaptation workflows (full-model fine-tune and LoRA SFT) on Nivara's AutoDiff/tensor engine, with CLI flags acting as training/eval knobs.

- **Training-first.** The primary surface is dataset loading, LoRA/optimizer configuration, training, checkpoint/adapter export, and before/after evaluation. It complements `samples/NivaraInference/` (inference showcase); new training recipes belong here, not in NivaraInference.
- **Narrow, end-to-end showcases.** Track A (DistilBERT/SST-2) and Track B (Llama-family LoRA SFT on worklog tool-call data) are close, reproducible showcases — not a general training framework.
- **Precision is explicit.** `--precision` selects the weight-storage/compute path (`native` BF16 storage + F32 compute by default for ft-*; `f32` full float; `bf16` alias of native for qwen/smollm; `fp16` rejected for SmolLM/Qwen). Unsupported combinations fail loudly with clear messages (no silent widen/fallback).
- **`--silk` means the Silk device path.** When `--silk` is selected, ft-lora/ft-eval use the Silk/OpenCL path and require the native BF16-storage/F32-compute precision; there is no CPU fallback.
- **Eval is evidence, not a benchmark claim.** The LoRA worklog harness reports case-success before/after with provenance; run-of-record numbers require captured artifacts and are human-run.

## Guides

- **[BERT-TUNING.md](BERT-TUNING.md)** — DistilBERT/SST-2 track: ML concepts for .NET
  developers, architecture, dataset, setup, usage, expected results, performance
  benchmarks, scope of validation, Python reference, key APIs, core library improvements.
- **[LORA-TUNING.md](LORA-TUNING.md)** — LoRA SFT track: generic Llama-family LoRA
  trainer (CPU + Silk), CLI, SmolLM verification, report artifacts, adapter format, D2a
  parity status.

## What this sample does

1. Loads pre-trained DistilBERT weights (distilbert-base-uncased) from SafeTensors and
   fine-tunes a classification head on GLUE SST-2 (Track A).
2. Runs generic LoRA SFT on Llama-family causal LMs (Qwen2.5-0.5B / SmolLM) over
   deterministic synthetic worklog data, emitting a validated adapter bundle (Track B).
3. Evaluates base vs LoRA-adapted models and writes structured JSON + Markdown reports.
4. Supports CPU reference and Silk/OpenCL (iGPU) paths; adapter bundles round-trip
   between backends.

## How it helped Nivara the library

DistilBERT track (core improvements in `src/Nivara`):

- Block-diagonal attention mask utility for flattened batch encoding.
- SafeTensors-to-module weight mapping with HuggingFace snake_case key translation.
- Graceful loading of random-init heads when fine-tuning from scratch.
- Reflection-based DistilBertConfig JSON parser (snake_case -> PascalCase).
- Shared `DistilBertForSequenceClassification<T>` promoted to `Nivara.Samples`.
- No token-type embeddings for DistilBERT (`includeTokenTypeEmbedding: false`).

LoRA track (core additions in `src/Nivara` / `src/Nivara.Extensions`):

- `LoRALinear<T>` / `LoRALinear<TModel, TWeight>`: frozen base, Kaiming A / zero B,
  merge, adapter-only gradients.
- `Nivara.AI.LoraAdapterIO` + `Nivara.AI.LoraAdapterBundle` (`kind=lora_adapter`, version 1): canonical binary adapter artifact (Nivara envelope + manifest + raw tensor blocks, CRC32C-checked; no base64/JSON). Shared by CPU and Silk paths with rank/alpha/targets/slot/shape/count validation on load.
- `Nivara.AI.LoraCpuApplier`: CPU apply/merge for attached `LoRALinear<TModel,TWeight>` adapters.

## Key Nivara APIs exercised

| API | Where | Purpose |
|-----|-------|---------|
| `BertEncoder<T>.ForwardBatched` | Track A | Flattened batch processing with block-diagonal attention mask |
| `Linear<T>` | Both | Projections, FFN, classifier head, LoRA A/B |
| `CrossEntropyLoss<T>` | Both | Classification / prompt-masked causal-LM loss |
| `AdamW<T>` | Both | Optimizer (full-model and adapter-only) |
| `GradientUtils.Grad()` | Both | Opt-in reverse-mode training scope |
| `ModelSerializer.Save/Load` | Track A | Fine-tuned model persistence |
| `SafeTensorsLoader` | Track A | Zero-dependency SafeTensors parser (via `Nivara.Samples`) |
| `Module<T>.Train/Eval` | Both | Training/eval mode toggle |
| `Nivara.IO.NivaraParquetReader` | Track A | Parquet dataset loading (via `Nivara.Extensions`) |

## Setup

See [BERT-TUNING.md](BERT-TUNING.md) for DistilBERT/SST-2 prerequisites and downloads,
and [LORA-TUNING.md](LORA-TUNING.md) for LoRA SLM prerequisites (model dirs + worklog data).

> **Always run with `-c Release`.** Debug builds run the numeric kernels unoptimized.

## Quick start

DistilBERT (Track A):

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode train --epochs 1 --batch-size 2 --max-examples 25
```

LoRA SFT (Track B, CPU reference):

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --train-data samples/data/worklog/train.jsonl \
  --val-data samples/data/worklog/test.jsonl \
  --template qwen --epochs 1 --max-examples 4 --max-len 128 \
  --rank 4 --alpha 8 --lr 2e-4 --out-dir out/worklog-lora
```

LoRA SFT (Track B, Silk/iGPU, native precision):

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode ft-lora --silk \
  --model-dir samples/data/qwen2.5-0.5b-instruct \
  --train-data samples/data/worklog/train.jsonl \
  --val-data samples/data/worklog/test.jsonl \
  --template qwen --epochs 1 --max-examples 4 --max-len 128 \
  --rank 4 --alpha 8 --lr 2e-4 --precision native --out-dir out/worklog-lora-silk
```

Support matrix:

```bash
dotnet run -c Release --project samples/NivaraFineTuning -- --mode matrix
```

See the guides above for full options, benchmarks, and validation scope.

## Evaluation harness (LoRA worklog, Qwen headline)

The LoRA track includes a before/after evaluation harness for the deterministic worklog `LogTime` SFT domain. The headline metric is **tool-call/behavior case success** (exact expected behavior per case: tool-call cases require a structurally valid `LogTime` call set that exactly matches the expected `(ticket, hours, date)` multiset/count; clarification cases require a clarification with no tool call). Component metrics (structure/ticket/hours/date/multi-ticket/clarification/convention) are diagnostic.

Canonical commands (baseline `ft-eval`, `ft-lora`, base-vs-adapted `ft-eval`), report reading (JSON/MD summary + component/delta + provenance), and honest limits are documented in [LORA-TUNING.md](LORA-TUNING.md#evaluation-harness-qwen-worklog-lora).

Measured run-of-record (2026-12-09, Silk iGPU, Qwen2.5-0.5B, 99-case worklog eval, post-#1749/#1757): **0/99 (0.0%) -> 96/99 (97.0%)** case success (+97.0 pp; valid_structure 0/99 -> 99/99). Single-machine/device evidence, not a general tool-calling claim — see [LORA-TUNING.md](LORA-TUNING.md#measured-run-of-record-2026-12-09-silk-igpu) for config, loss curve, caveats, and provenance. The committed adapter from that run is `samples/NivaraFineTuning/run-of-records/lora/run/02-lora-train-eval/lora-adapter.nva` (use with `--mode ft-eval --adapter <path> --template qwen --model-dir samples/data/qwen2.5-0.5b-instruct`; see LORA-TUNING.md for exact commands).

Limits (summary): synthetic deterministic worklog split, greedy decode, domain-specific (not general tool-calling), base prompt-sensitivity is part of baseline, slow/human-run. Do not publish before/after numbers without a run-of-record artifact with provenance; do not mix CPU and Silk numbers in one claim without labeling backend (`--silk` has no CPU fallback).

## Precision (LoRA ft-* modes)

`--precision` controls model weight storage/compute for `ft-lora` / `ft-eval` (qwen/smollm):

- `native` (default for `ft-lora`/`ft-eval`): BF16 storage + F32 compute (native-weights path, recommended).
- `bf16`: alias of `native` for qwen/smollm ft-*.
- `f32`: full float32 weights + F32 compute.
- `fp16`: rejected for SmolLM/Qwen (no silent fallback).

DistilBERT modes (`train`/`eval`/`predict`) support `f32` (default) and `bf16`. `--silk` ft-* uses the native BF16-storage/F32-compute device path; `--precision f32` is rejected on Silk ft-* (no silent widen/fallback).

### Precision/mode/device support matrix (authoritative)

This matrix is the single source of truth for `NivaraFineTuning` CLI precision support. It is enforced by `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs` and the guards in `samples/NivaraFineTuning/Program.cs`; when behavior changes, update **this matrix and those tests together**.

**Conventions**
- `OK` = accepted by the CLI and dispatched to the corresponding precision path (where implemented).
- `reject (...)` = rejected before model load with a clear message (no silent widen/fallback).
- `native` = checkpoint dtype kept with F32 compute. For qwen/smollm ft-* this means BF16 storage + F32 compute (recommended; default for ft-lora/ft-eval).
- `bf16` is accepted as an alias of `native` for qwen/smollm ft-* (same BF16 storage + F32 compute shape).
- `f32` = full float32 weights + F32 compute.
- `ft-generate` does not load a model; precision is accepted but has no effect.

**Special cases (must read)**
- **SmolLM/Qwen fp16 unsupported.** `--precision fp16` is rejected for qwen/smollm ft-* modes (CPU and Silk).
- **Silk ft-* is native-only.** `--silk` ft-lora/ft-eval uses the native BF16-storage/F32-compute device path; `--precision f32` is rejected on Silk (no silent widen/fallback). Use `native` or `bf16`.
- **Silk ft-lora quantization (canonical knob, opt-in).** `--quantization <none|int8|int4>` is the canonical knob (default: `none`). `int8` quantizes frozen base projection weights to INT8 block-32 for the Silk LoRA trainer (`--silk ft-lora` only); `int4` is not supported for ft-lora (rejected loudly). Env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins). Aliases: `--quant-int8` / `--no-quant-int8` (conflict with `--quantization` is rejected). Non-none quantization outside `--silk ft-lora` is rejected (no silent fallback). Quantization is recorded in run reports/provenance.
- **DistilBERT modes** (`train/eval/predict`) support only `f32|bf16` (existing behavior); `native`/`fp16` are rejected.

#### qwen/smollm (LoRA ft)

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| ft-lora | CPU | OK | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |
| ft-lora | Silk (`--silk`) | reject (Silk uses native BF16-storage/F32-compute; no silent widen/fallback) | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |
| ft-eval | CPU | OK | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |
| ft-eval | Silk (`--silk`) | reject (Silk uses native BF16-storage/F32-compute; no silent widen/fallback) | OK | reject (SmolLM/Qwen fp16 unsupported) | OK |
| ft-generate | CPU | OK | OK | OK | OK |

#### distilbert (SST-2)

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| train | CPU | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |
| train | Silk (`--silk`) | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |
| eval | CPU | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |
| eval | Silk (`--silk`) | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |
| predict | CPU | OK | OK | reject (DistilBERT supports only f32/bf16) | reject (DistilBERT supports only f32/bf16) |

## Native training notes (Tier A)

This sample's LoRA SFT path is the canonical Tier A native-training seed: frozen/native base weights can remain in narrow storage while trainable LoRA/adapters use F32/TModel master + optimizer state, with native storage synced at defined boundaries (ADR-012). This is **not** Tier B narrow-compute BF16/Half training.

- **Canonical LoRA SFT command (CPU reference):** see the Quick start above (`--mode ft-lora ... --template qwen ...`), and [LORA-TUNING.md](LORA-TUNING.md) / [docs/LORA.md](../../docs/LORA.md) for full options.
- **Constraints:** use documented model/template support; keep claims scoped to implemented Tier A behavior; Silk paths require OpenCL and fail clearly when unavailable (no silent CPU fallback).
- **API/contract reference:** [docs/AUTODIFF.md](../../docs/AUTODIFF.md#native-training-tier-a-mixed-precision), [ADR-012](../../docs/adr/012-native-training-mixed-precision-contract.md).

## What works better where (gears)

- **CPU (default):** portable reference path for supported fine-tuning/eval/predict flows. Use for correctness baselines and environments without OpenCL.
- **Silk (`--silk`, opt-in):** explicit OpenCL path where implemented (`train/eval/predict/ft-lora/ft-eval`; `ft-generate` is N/A for Silk). Fails loudly when unavailable or when a mode/precision combo is unsupported (no silent CPU fallback).
- **Precision:** `--precision f32|bf16|fp16|native` is an explicit knob (default `f32`). `bf16`/`native` is the recommended BF16-storage/F32-compute path for Qwen/SmolLM ft-*; unsupported combos (e.g. fp16 on qwen/smollm ft-*, Silk ft-* f32) fail loudly.
- **Quantization (Silk ft-lora only):** `--quantization none|int8` (or `NIVARA_QUANT_INT8` fallback) is opt-in and mode-gated.
- **Rule of thumb:** start with the documented CPU/f32 baseline, then switch one gear at a time (`--silk`, precision, quantization) and validate loss/quality.

## Release Benchmark

Follow `RELEASING.md` Step 5 for benchmark capture and table refresh. For tables using the
6-column core-perf schema (`Scenario | Prev | Current | Δ% | B/op | gen0/op`), use
`python release/wrap-table.py --readme <README.md> --header "Scenario | Prev"` and
`python release/regen_perf_table.py --json release/vX.Y.Z/nivara-perf.json --readme <README.md>`.
Tables with different schemas need manual updates or a schema-specific regenerator. Stage
captures in `release/vCurrent/` and promote to `release/vX.Y.Z/` before release. See
`release/README.md`.

### Last reading (v1.5.8)

Release benchmark (last reading) — v1.5.8 evidence (`release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED; leg `finetuning` FRESH). Source artefact: `release/v1.5.8/nivarafinetuning.txt`. v1.5.9 did not rerun fine-tuning. The same artefact was copied to `release/v1.5.9/nivarafinetuning.txt`. No v1.5.9 ratio was computed.

- Workload: DistilBERT SST-2 fine-tuning benchmark, 100 examples, batch_size=2, epochs=1, 50 batches, seed=0, warmup=2 (per artefact).
- Machine/session (artefact): THINKPAD Intel64 Family 6 Model 197 Stepping 2, GenuineIntel; Windows-11-10.0.26300-SP0, Python 3.12.10, torch 2.13.0+cpu (16 threads). Artefact timestamp: Sat 12/12/2026 13:41:08.72.

<!--hidden-start:finetuning-perf-->
| Path | Result | Notes |
|---|---:|---|
| PyTorch (CPU) | 434.1 ms/batch (21.7s / 50 batches, avg loss 0.6644) | v1.5.8 fresh; params=66,955,010 |
| Nivara (CPU) | 1273.7 ms/batch steady-state (dev loss 0.5832, acc 70.18%) | v1.5.8 fresh |
| Nivara Silk/OpenCL | 247.0 ms/batch steady-state (dev loss 0.5541, acc 70.18%) | v1.5.8 fresh; device/driver not recorded in artefact (placeholder `trainer.DeviceDescription`) |
<!--hidden-end:finetuning-perf-->
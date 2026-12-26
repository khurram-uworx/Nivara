# Nivara HuggingFace Inference Sample

Load pre-trained HuggingFace models (MobileNetV2, ResNet-18, MiniLM, EmbeddingGemma2, DistilBERT, DistilBERT SST-2, SmolLM-135M-Instruct, Qwen2.5-0.5B-Instruct, ModernBERT-large, Laya) into Nivara's zero-dependency tensor engine and run forward inference in pure managed .NET — no Python runtime, no CUDA, no third-party ML framework.

The same architecture is also implemented in PyTorch (`samples/NivaraInference/Python/`) for direct CPU performance comparison.

## Philosophy / Overview

NivaraInference is an **inference showcase**. It demonstrates loading pre-trained HuggingFace checkpoints into Nivara's tensor engine and running forward inference across CPU and Silk/OpenCL, with CLI flags acting as inference knobs.

- **Inference-first.** The primary surface is model loading, precision selection, device selection, benchmarking, and comparison. Knobs such as `--precision`, `--silk`, `--threads`, `--openblas`, `--no-kv-cache`, and flash-decode apply to inference paths.
- **Training demos are narrow showcases.** `modernbert train-head`, `laya train`, and `qwen distill` are close, end-to-end showcases (head adaptation / teacher-student distillation), not a general training framework. New training workflows belong in `samples/NivaraFineTuning/`.
- **Trained artifacts stay F32; inference honors the switch.** Trained heads and distilled student/baseline networks always run as F32. Model inference used by these demos honors `--precision` and `--silk`, so users can compare different inference precisions/devices while keeping training artifacts F32. `qwen distill` supports teacher inference at `f32|bf16|native` on CPU and Silk; `fp16` is rejected for Qwen. `modernbert train-head` uses the selected precision/device for frozen encoder inference; `laya train` is a synthetic head-smoke demo with no encoder inference path.
- **`--silk` means inference uses Silk.** When `--silk` is selected, model inference/forward passes in the selected mode use the Silk/OpenCL path. Training demos may keep CPU-side training steps where no Silk training path is needed, but they must not silently fall back to CPU for inference.
- **No kitchen-sink growth.** Keep NivaraInference focused on inference behavior, parity, and performance; keep training recipes/policy in NivaraFineTuning.

## Quick start

```bash
# Download model weights via HuggingFace CLI
hf download google/mobilenet_v2_1.0_224 --local-dir samples/data/mobilenet_v2
hf download microsoft/resnet-18 model.safetensors config.json --local-dir samples/data/resnet18
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir samples/data/minilm
# EmbeddingGemma-2-270m — 768-dim text embedding (CPU/Silk; F32-only)
hf download google/embeddinggemma-2 --local-dir samples/data/embeddinggemma2
# (distilbert-base-uncased already present under samples/data/distilbert)
hf download distilbert/distilbert-base-uncased-finetuned-sst-2-english config.json model.safetensors vocab.txt tokenizer_config.json --local-dir samples/data/distilbert_sst
# SmolLM-135M-Instruct — BF16-native Llama-family causal LM (GQA, SiLU, RoPE)
hf download HuggingFaceTB/SmolLM-135M-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json special_tokens_map.json --local-dir samples/data/smollm-135m
# Qwen2.5-0.5B-Instruct — function calling + teacher distillation (BF16 on disk)
hf download Qwen/Qwen2.5-0.5B-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json special_tokens_map.json --local-dir samples/data/qwen2.5-0.5b-instruct
# ModernBERT-large — 28-layer hybrid (10 full + 18 sliding-window) encoder, 1.5 GB
hf download answerdotai/ModernBERT-large --local-dir samples/data/modernbert
# Laya — ModernBERT-large encoder plus a typed decision head, 843 MB F16
hf download convaiinnovations/laya model.safetensors encoder/config.json rl_agent_config.json tokenizer/tokenizer.json tokenizer/tokenizer_config.json rl_common.py README.md --local-dir samples/data/laya

# Run inference
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2
dotnet run --project samples/NivaraInference -c Release -- resnet18
dotnet run --project samples/NivaraInference -c Release -- minilm
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2
dotnet run --project samples/NivaraInference -c Release -- distilbert
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst
dotnet run --project samples/NivaraInference -c Release -- smollm                 # BF16 weights as shipped + F32 compute (native, 256.6 MB)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision f32   # widened to F32 weights (513.1 MB)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision bf16  # BF16 weights + BF16 compute
dotnet run --project samples/NivaraInference -c Release -- qwen tools            # function calling (KV cache on)
dotnet run --project samples/NivaraInference -c Release -- qwen distill --teacher-examples 12              # teacher distillation (default/native teacher inference)
dotnet run --project samples/NivaraInference -c Release -- qwen distill --precision bf16 --teacher-examples 12  # teacher inference in BF16
dotnet run --project samples/NivaraInference -c Release -- qwen --silk distill --teacher-examples 12    # same, teacher inference on the OpenCL GPU
dotnet run --project samples/NivaraInference -c Release -- qwen benchmark        # KV-cached vs full re-forward
dotnet run --project samples/NivaraInference -c Release -- modernbert            # ModernBERT-large forward (28-layer hybrid)
dotnet run --project samples/NivaraInference -c Release -- laya                 # decision head over the fixture questions (CPU reference)

# MEAI decision-model demo — nivara in-process (Laya); ollaya/ollama via SystemOne HTTP
dotnet run --project samples/NivaraInference -c Release -- decision nivara       # in-process Laya (MEAI IDecisionClient)
dotnet run --project samples/NivaraInference -c Release -- decision ollama      # Ollama (tev1:0.8b) via SystemOne HTTP

# Benchmark (10 passes each)
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 benchmark
dotnet run --project samples/NivaraInference -c Release -- resnet18 benchmark
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst benchmark
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark  # seq 128 + 256; 1 warmup + 3 timed; --seq 256 times one length
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark    # seq 128 + 512 + 2048 + 4096
dotnet run --project samples/NivaraInference -c Release -- modernbert train-head          # head-only fine-tune on CPU (F32), frozen encoder
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk train-head    # same on OpenCL

# MiniLM on the OpenCL iGPU (Silk only -- hand-authored OpenCL kernels; F32-only)
dotnet run --project samples/NivaraInference -c Release -- minilm --silk

# BERT-family encoders on the OpenCL iGPU.
# NOTE: the former GPU sample half was removed in #814. The live GPU flag is now
# `--silk` (hand-authored OpenCL); older GPU snippets below are historical
# baselines retained for the performance tables.
# Historical first-backend command lines (removed in 1.5.0; use --silk now):
#   (no live command for the old backend; the equivalents are the --silk commands below)
#   dotnet run --project samples/NivaraInference -c Release -- modernbert --silk
#   dotnet run --project samples/NivaraInference -c Release -- laya --silk            # encoder + decision head

# BERT-family encoders on the second OpenCL backend: hand-authored OpenCL C via Silk.NET
# BERT-family encoders on the second OpenCL backend: hand-authored OpenCL C via Silk.NET
# (MiniLM / DistilBERT / DistilBERT SST-2: --silk supports --precision bf16/fp16 for inference/similarity/predict and benchmark natively (no silent widen; #1649).
#  compare is exposed in the CLI where implemented (minilm/distilbert/distilbert_sst/modernbert/laya/vision; modernbert+vision also expose compare_diag). Unsupported compare/precision/device combos reject loudly (no silent widen).
#  ModernBERT/Laya Silk support native narrow precision where a narrow path exists (e.g. inference/train-head/benchmark).
#  ModernBERT/Laya Silk compare supports narrow bf16/fp16 as same-dtype GPU-vs-CPU compare (no silent widen; #1651).
#  Laya CPU compare supports narrow bf16/fp16/native natively (no silent widen; #1652); ModernBERT CPU narrow compare remains F32-only and rejects loudly.
#  F32 compare keeps the HF fixture reference path; compare_diag remains F32-only and rejects loudly.
#  SmolLM/Qwen use true BF16 kernels.
#  fp16 is rejected for Qwen (Half range/precision insufficient for Qwen2.5-0.5B; use f32 or bf16).
#  --silk is the live GPU flag. see docs/SILK.md Part 2 and docs/ACCELERATION.md for the cross-backend view)
dotnet run --project samples/NivaraInference -c Release -- distilbert --silk
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk

# Narrow-precision inference (half weight memory; see model docs for details)
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst bf16
dotnet run --project samples/NivaraInference -c Release -- distilbert bf16
dotnet run --project samples/NivaraInference -c Release -- minilm bf16
```

## Supported models

| Model | Type | Weight size | Tensors | Parameters | Output |
|-------|------|-------------|---------|------------|--------|
| MobileNetV2 | Vision (classification) | 13.5 MB | 262 | 3.4M | 1001 classes |
| ResNet-18 | Vision (classification) | 44.6 MB | 102 | 11.7M | 1000 classes |
| MiniLM (L6-v2) | Text (embedding) | 91 MB | 104 | 22.7M | 384-dim embedding |
| EmbeddingGemma-2-270m | Text (embedding) | 1.4 GB (full checkpoint) | 1376 | 744M total (text-only path used) | 768-dim embedding |
| DistilBERT (base-uncased) | Text (encoder) | 255.5 MB | 105 | 67.0M | `[seqLen, 768]` hidden states |
| DistilBERT SST-2 (fine-tuned) | Text (classification) | 255.4 MB | 104 | 66.9M | 2-class sentiment (`NEGATIVE`/`POSITIVE`) |
| SmolLM-135M-Instruct | Text (causal LM) | 269 MB | 272 | 134.5M | token ids (generation) |
| Qwen2.5-0.5B-Instruct | Text (causal LM + function calling) | 989 MB | 290 | ~494M | token ids (tool-assisted generation) |
| ModernBERT-large | Text (hybrid encoder) | 1510 MB | 170 of 173 | 394.8M | `[seqLen, 1024]` hidden states |
| Laya | Text (decision head on ModernBERT-large) | 843 MB (native F16; ~1.69 GB under --precision f32) | 206 | 421.3M | typed answer per question |

## Model details

For architecture, verification, performance, and GPU-path details per model:

| Model | Doc |
|-------|-----|
| MobileNetV2, ResNet-18 | [docs/VISION.md](../../docs/VISION.md) |
| DistilBERT, MiniLM, SST-2 | [docs/DISTELBERT.md](../../docs/DISTELBERT.md) |
| EmbeddingGemma-2 | [docs/EMBEDDINGS.md](../../docs/EMBEDDINGS.md) (API) / this README §EmbeddingGemma-2 |
| ModernBERT-large | [docs/MODERNBERT.md](../../docs/MODERNBERT.md) |
| SmolLM-135M-Instruct | [docs/SMOLLM.md](../../docs/SMOLLM.md) |
| Qwen2.5-0.5B-Instruct | [docs/QWEN.md](../../docs/QWEN.md) |
| Laya | [docs/LAYA.md](../../docs/LAYA.md) |
| GPU acceleration (all models) | [docs/ACCELERATION.md](../../docs/ACCELERATION.md) |



## Silk quantized decode (canonical knob, issue #1469)

Silk decode can optionally store decode weights as INT8 block-32 (`SilkInt8Block32 v1`) with in-kernel dequant, keeping F32 activations/accumulators. Canonical knob (smollm/qwen only):

```powershell
dotnet run --project samples/NivaraInference -c Release -- qwen --silk --quantization int8 benchmark
dotnet run --project samples/NivaraInference -c Release -- smollm --silk --quantization int8 benchmark
```

- `--quantization <none|int8|int4>` (default `none`). `int8` is supported on CPU and Silk for smollm/qwen. `int4` is experimental and requires `--silk` (CPU int4 is rejected, no silent fallback).
- Env fallback: `NIVARA_QUANT_INT8=1|true` promotes unspecified quantization to `int8`. An explicit `--quantization` value wins over the env (including `--quantization none`).
- The run prints `Precision: INT8 block-32` when INT8 is active. Default remains BF16 storage / F32 compute. Synthetic-weight result on Intel Xe: ~9.43 tok/s (INT8) vs ~5.64 tok/s (BF16). See docs/SILK.md and docs/QWEN.md.

## Silk flash-decode decode attention (issue #1497)

Flash-decode is an explicit manual knob for Silk smollm/qwen decode attention. It splits kvLen into
kv chunks across work-groups per head and reduces per-chunk online-softmax partials. Default is `off`
(existing split decode).

```powershell
dotnet run --project samples/NivaraInference -c Release -- smollm --silk --flash-decode on --flash-decode-kv-chunk 256 benchmark --synthetic-weights
dotnet run --project samples/NivaraInference -c Release -- qwen --silk --flash-decode on --flash-decode-kv-chunk 256 benchmark --synthetic-weights
```

Bad gears knock: impossible/unsound configs fail loudly and specifically (no silent coercion, no
invisible fallback, no helpful dtype swap). `--flash-decode-kv-chunk` requires explicit
`--flash-decode on|off`; setting a chunk while off is rejected as silent ignore.

## MEAI decision-model demo (`decision`)

`decision` is a MEAI `IDecisionClient` demo. The `nivara` engine runs Laya in-process via
`NivaraLayaDecisionClient` (MEAI001). The `ollaya`/`ollama` engines call a remote SystemOne
(`POST /v1/systemone`) endpoint through a small HTTP `IDecisionClient` adapter.

| Engine | Default URL | Default model | How to select |
|--------|-------------|---------------|---------------|
| Ollaya | `http://localhost:11435` | `laya:en` | `ollaya` |
| Ollama | `http://localhost:11434` | `tev1:0.8b` | `ollama` |
| Nivara (in-process) | n/a | `convaiinnovations/laya` | `nivara` |

```bash
dotnet run --project samples/NivaraInference -c Release -- decision nivara                     # in-process Laya (MEAI)
dotnet run --project samples/NivaraInference -c Release -- decision ollama                     # Ollama, tev1:0.8b (SystemOne HTTP)
dotnet run --project samples/NivaraInference -c Release -- decision ollama --model tev1:0.8b   # model made explicit
dotnet run --project samples/NivaraInference -c Release -- decision nivara benchmark           # time in-process
dotnet run --project samples/NivaraInference -c Release -- decision ollama benchmark
dotnet run --project samples/NivaraInference -c Release -- decision benchmark --warmup 2 --iters 10  # more samples (#676)
```

It sends six AI/ML news headlines through one typed MEAI question set — a category choice, binary
(yes/no) questions and score questions — and prints the answer and confidence for each, exiting
non-zero when every assessment failed.
`--url` and `--model` apply to remote engines; `--precision` applies to `nivara`.

`--warmup N` and `--iters N` on `decision benchmark` raise the sample count above the default
1 warmup + 3 timed passes (the defaults are unchanged); `--seq` remains `modernbert benchmark`-only,
since it names a sequence shape, not a sample count.

The engines, what a decision model is, `decision benchmark`'s protocol and its measured numbers
are in **[docs/DECISION-MODELS.md](../../docs/DECISION-MODELS.md)**.

## Usage

### C# (Nivara)

**Vision models:**
```bash
dotnet run --project samples/NivaraInference -- mobilenet_v2
dotnet run --project samples/NivaraInference -- resnet18
dotnet run --project samples/NivaraInference -- mobilenet_v2 benchmark
dotnet run --project samples/NivaraInference -- mobilenet_v2 path/to/image.jpg
```

**Vision numeric parity** (requires local checkpoints and `samples/data/compare_input.bin`; exits non-zero on FAIL):

```bash
# CPU↔Torch (no GPU required) — compares against committed PyTorch logits fixture
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 compare

# CPU↔Silk (+ Torch fixture report) — requires OpenCL
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 --silk compare
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk --precision bf16 compare
dotnet run --project samples/NivaraInference -c Release -- resnet18 --silk --precision fp16 compare

# override the per-precision bound (positive finite number, any vision compare mode):
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 compare --tolerance 1e-3
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk compare --tolerance 1e-3
```

`compare` runs the shared CPU reference (`samples/Nivara.Samples`) on the same input, prints
`maxAbs`/`maxRel`/`argmaxMismatches` plus `GATE: PASS|FAIL`, and exits non-zero on FAIL.
With `--silk` it also runs the Silk backend (and reports Torch-fixture parity when present);
without `--silk` it gates CPU logits against the committed Torch fixture. Defaults: F32 `2e-4`,
BF16 `0.5`, FP16 `0.05` (measured bounds; narrow paths are F32→narrow weight-rounding dominated).
`--tolerance` is accepted only with vision compare modes; other model/mode combinations reject loudly.
CPU logits are exported to `samples/data/<model>/compare_logits_cs.bin`. See `docs/VISION.md` and
`docs/SILK-PARITY-EVIDENCE.md`.

**Text models:**
```bash
dotnet run --project samples/NivaraInference -- minilm
dotnet run --project samples/NivaraInference -- minilm benchmark
dotnet run --project samples/NivaraInference -- minilm similarity
dotnet run --project samples/NivaraInference -- distilbert
dotnet run --project samples/NivaraInference -- distilbert benchmark
dotnet run --project samples/NivaraInference -- distilbert_sst
dotnet run --project samples/NivaraInference -- smollm
dotnet run --project samples/NivaraInference -- smollm --precision f32
dotnet run --project samples/NivaraInference -- smollm --precision bf16
dotnet run --project samples/NivaraInference -- smollm --adapter path/to/adapter.nva
dotnet run --project samples/NivaraInference -- qwen tools
dotnet run --project samples/NivaraInference -- qwen distill --teacher-examples 12
dotnet run --project samples/NivaraInference -- qwen benchmark
dotnet run --project samples/NivaraInference -- qwen --silk --merge-adapter path/to/peft-adapter-dir
dotnet run --project samples/NivaraInference -- modernbert
dotnet run --project samples/NivaraInference -- modernbert benchmark
dotnet run --project samples/NivaraInference -- laya
```

### Argument validation

Every option is validated before the first weight file is touched: an unrecognised model or mode, a
flag whose consuming path is not selected, or a narrow `--precision` that the selected run does not
read exits `1` with a message naming the requirement instead of silently running something else. In
particular:

- Each model accepts a fixed mode set — `minilm` `benchmark`/`similarity`, `qwen` `tools`/`distill`/`benchmark`, and so on; a vision model also accepts the path of an existing image. Anything else (e.g. `minilm garbag`, `qwen garbag`) is rejected rather than falling through to the model's default runner.
- `--precision f32|bf16|fp16|native` is an inference knob. `f32` is always accepted. For inference modes, narrow/native precision is accepted where the dispatch has a corresponding runner (text/vision model support varies by model, device, and mode). `qwen` supports `f32|bf16|native` for inference paths including `distill` teacher inference; `fp16` is rejected for Qwen (Half range/precision). Training showcases keep trained artifacts F32: `qwen distill` trains an F32 student/baseline, `modernbert train-head` trains an F32 head while honoring the selected precision/device for frozen encoder inference, and `laya train` is an F32 head-smoke demo with no encoder inference path. On Silk, `--precision fp16` is supported only where a native fp16 device path exists (minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2, resnet18). `native` is SmolLM/Qwen/Laya.
- `--precision native` is the default for SmolLM, Qwen and Laya: storage stays the checkpoint's own narrow dtype (BF16 for SmolLM/Qwen, F16 for Laya) and compute is F32, so the widened weight array never exists at rest. It is rejected for every other model. `qwen distill` supports `f32|bf16|native` for teacher inference (the distilled student/baseline remain F32); `fp16` is rejected for Qwen. `smollm ab` rejects it because the A/B compares the scalar and widen kernels *within* one narrow dtype; use `--precision bf16` for that. `qwen --silk` with native runs the BF16 device path (BF16 storage / F32 compute, issue #1222); `laya --silk` with native runs the F16 device path (F16 storage / F32 compute, issue #1225); use `--precision f32` for the F32 device path.
- `--adapter <path>` / `--merge-adapter <path>` are LoRA adapter inference knobs for `smollm` and `qwen` only (Llama-family; canonical `.nva`, PEFT adapter directory, or `.gguf` via `LoraAdapterIO.LoadAuto`; unsupported configs fail loudly). Supported modes: `smollm` default/`benchmark`/`generate`/`profile`; `qwen` default/`tools`/`benchmark`/`profile`/`--plain`. Rejected: other models, `smollm ab`, `--synthetic-weights`, and `qwen distill`. CPU apply/merge requires float compute (`--precision f32` or `native`); narrow bf16/fp16 compute on CPU is rejected. `--merge-adapter --silk` merges the adapter into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge and fail loudly. No silent CPU fallback during inference. If both flags are set, `--merge-adapter` wins (warning).

```bash
dotnet run --project samples/NivaraInference -c Release -- minilm --precision bf16          # accepted (narrow runner)
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk --precision bf16  # supported on Silk/OpenCL (native device path)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision native        # accepted (SmolLM's default)
dotnet run --project samples/NivaraInference -c Release -- qwen --precision native          # accepted (Qwen's default; BF16 storage / F32 compute)
dotnet run --project samples/NivaraInference -c Release -- minilm --precision native        # rejected: smollm/qwen only
```

### Precision/mode/device support matrix (authoritative)

This matrix is the single source of truth for `NivaraInference` CLI knob support. It is enforced by `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` and the guards in `samples/NivaraInference/Program.cs`; when behavior changes, update **this matrix and those tests together** (see issue #1653).

**Conventions**
- `OK` = accepted by the CLI and dispatched to the corresponding precision path (where implemented).
- `reject (...)` = rejected before model load with a clear message (no silent widen/fallback).
- `native` = checkpoint/storage dtype retained, compute in F32 where defined: SmolLM keeps BF16 weights with F32 compute (default); Qwen keeps BF16 weights with F32 compute (default); Laya keeps F16 weights with F32 compute (default). `native` is only for those three models (or `decision nivara` in-process, same Laya contract).
- "(default) mode" means no mode token (for vision, a non-mode token may be an image path for the default inference path).
- `compare`/`compare_diag` are compare modes where listed. `compare_diag` is F32-only across exposed cases.

**Special cases (must read)**
- **Qwen fp16 unsupported.** `--precision fp16` is rejected for all Qwen modes.
- **SmolLM fp16 generation unsupported (CPU).** `--precision fp16` is rejected for `(default)`, `benchmark`, `generate`, `profile`; `smollm ab --precision fp16` is allowed for kernel A/B only. On Silk, SmolLM does not accept `fp16`.
- **ModernBERT/Laya compare contracts.** ModernBERT CPU narrow `compare` is rejected (F32-only). ModernBERT Silk `compare` allows narrow `bf16`/`fp16`. Laya `compare` allows narrow `bf16`/`fp16`/`native` on CPU and on Silk (per supported narrow paths). `compare_diag` is F32-only where exposed.
- **Compare mode exposure.** Exposed: `minilm/distilbert/distilbert_sst/modernbert/laya/mobilenet_v2/resnet18` (`compare`; `modernbert`/vision also `compare_diag` where noted). Not exposed: `smollm compare`, `qwen compare`.
- **Quantization (canonical knob, smollm/qwen only).** `--quantization <none|int8|int4>` (default: `none`). `int8` is supported on CPU and Silk for smollm/qwen (INT8 block-32, F32 activations/accumulators). `int4` is experimental and requires `--silk` (CPU int4 rejected, no silent fallback). Env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins). Quantization is not a precision axis and is not modeled as a matrix column; unsupported combinations are rejected loudly.
- **Synthetic-weights / decision exceptions.** `--synthetic-weights` is a separate flag scope (qwen/smollm/laya) and changes qwen narrow consumption for synthetic benchmark/profile; the matrix rows above are non-synthetic mode/device/precision decisions. `decision` is a demo client (not in this matrix): HTTP engines reject `--precision`; in-process `decision nivara` follows the Laya precision/native contract.

#### mobilenet_v2

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare_diag | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| compare_diag | Silk (`--silk`) | OK | reject (compare_diag is F32-only) | reject (compare_diag is F32-only) | reject (native only for smollm/qwen/laya) |

#### resnet18

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare_diag | CPU | OK | reject (no CPU narrow path for vision) | reject (no CPU narrow path for vision) | reject (native only for smollm/qwen/laya) |
| compare_diag | Silk (`--silk`) | OK | reject (compare_diag is F32-only) | reject (compare_diag is F32-only) | reject (native only for smollm/qwen/laya) |

#### minilm

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| similarity | CPU | OK | reject (no CPU narrow path for this mode) | reject (no CPU narrow path for this mode) | reject (native only for smollm/qwen/laya) |
| similarity | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (no CPU narrow path for this mode) | reject (no CPU narrow path for this mode) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |

#### distilbert

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (no CPU narrow path for this mode) | reject (no CPU narrow path for this mode) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |

#### distilbert_sst

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| predict | CPU | OK | reject (no CPU narrow path for this mode) | reject (no CPU narrow path for this mode) | reject (native only for smollm/qwen/laya) |
| predict | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (no CPU narrow path for this mode) | reject (no CPU narrow path for this mode) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |

#### modernbert

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| train-head | CPU | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| train-head | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare | CPU | OK | reject (ModernBERT CPU narrow compare is F32-only) | reject (ModernBERT CPU narrow compare is F32-only) | reject (native only for smollm/qwen/laya) |
| compare | Silk (`--silk`) | OK | OK | OK | reject (native only for smollm/qwen/laya) |
| compare_diag | CPU | OK | reject (compare_diag is F32-only) | reject (compare_diag is F32-only) | reject (native only for smollm/qwen/laya) |
| compare_diag | Silk (`--silk`) | OK | reject (compare_diag is F32-only) | reject (compare_diag is F32-only) | reject (native only for smollm/qwen/laya) |

#### laya

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | OK | OK |
| (default) | Silk (`--silk`) | OK | OK | OK | OK |
| benchmark | CPU | OK | OK | OK | OK |
| benchmark | Silk (`--silk`) | OK | OK | OK | OK |
| train | CPU | OK | reject (train is F32-only) | reject (train is F32-only) | reject (train is F32-only; use f32) |
| train | Silk (`--silk`) | OK | reject (train is F32-only) | reject (train is F32-only) | reject (train is F32-only; use f32) |
| compare | CPU | OK | OK | OK | OK |
| compare | Silk (`--silk`) | OK | OK | OK | OK |

#### smollm

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | OK | reject (SmolLM fp16 generation unsupported on CPU; ab only) | OK |
| (default) | Silk (`--silk`) | OK | OK | reject (Silk fp16 not supported for smollm) | OK |
| benchmark | CPU | OK | OK | reject (SmolLM fp16 generation unsupported on CPU; ab only) | OK |
| benchmark | Silk (`--silk`) | OK | OK | reject (Silk fp16 not supported for smollm) | OK |
| ab | CPU | OK | OK | OK | reject (smollm ab has no native A/B path) |
| generate | CPU | OK | OK | reject (SmolLM fp16 generation unsupported on CPU; ab only) | OK |
| generate | Silk (`--silk`) | OK | OK | reject (Silk fp16 not supported for smollm) | OK |
| profile | CPU | OK | OK | reject (SmolLM fp16 generation unsupported on CPU; ab only) | OK |
| profile | Silk (`--silk`) | OK | OK | reject (Silk fp16 not supported for smollm) | OK |

#### qwen

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | reject (Qwen bf16 only for benchmark/distill/profile on CPU) | reject (Qwen fp16 unsupported) | OK |
| (default) | Silk (`--silk`) | OK | OK | reject (Qwen fp16 unsupported) | OK |
| tools | CPU | OK | reject (Qwen bf16 only for benchmark/distill/profile on CPU) | reject (Qwen fp16 unsupported) | OK |
| tools | Silk (`--silk`) | OK | OK | reject (Qwen fp16 unsupported) | OK |
| distill | CPU | OK | OK | reject (Qwen fp16 unsupported) | OK |
| distill | Silk (`--silk`) | OK | OK | reject (Qwen fp16 unsupported) | OK |
| benchmark | CPU | OK | OK | reject (Qwen fp16 unsupported) | OK |
| benchmark | Silk (`--silk`) | OK | OK | reject (Qwen fp16 unsupported) | OK |
| profile | CPU | OK | reject (Qwen bf16 only for benchmark/distill/profile on CPU) | reject (Qwen fp16 unsupported) | OK |
| profile | Silk (`--silk`) | OK | OK | reject (Qwen fp16 unsupported) | OK |

#### embeddinggemma2

| Mode | Device | f32 | bf16 | fp16 | native |
|---|---|---|---|---|---|
| (default) | CPU | OK | reject (no narrow path for this model/mode/device) | reject (no narrow path for this model/mode/device) | reject (native only for smollm/qwen/laya) |
| (default) | Silk (`--silk`) | OK | reject (no narrow path for this model/mode/device) | reject (Silk fp16 not supported for this model) | reject (native only for smollm/qwen/laya) |
| benchmark | CPU | OK | reject (no narrow path for this model/mode/device) | reject (no narrow path for this model/mode/device) | reject (native only for smollm/qwen/laya) |
| benchmark | Silk (`--silk`) | OK | reject (no narrow path for this model/mode/device) | reject (Silk fp16 not supported for this model) | reject (native only for smollm/qwen/laya) |

#### decision (HTTP / in-process demo)

`decision` is a decision-model client (`ollama`/`ollaya` over HTTP, or `nivara` in-process). The in-process `nivara` engine honours `--precision f32|bf16|fp16|native` (default: native F16 storage / F32 compute, same Laya contract); HTTP engines reject `--precision`. It does not use the `--silk`/`--openblas` weight-backed matrix; see CLI help and `docs/DECISION-MODELS.md`.

#### LoRA adapter knobs (smollm / qwen)

`--adapter <path>` and `--merge-adapter <path>` are inference knobs for Llama-family `smollm` and `qwen` only (canonical `.nva`, PEFT adapter directory, or `.gguf`; unsupported configs fail loudly).

| Model | Modes (CPU/Silk where supported) | `--adapter` | `--merge-adapter` | Notes |
|---|---|---|---|---|
| smollm | default, benchmark, generate, profile | OK | OK | Reject on `ab` and `--synthetic-weights`. CPU requires float compute (`f32`/`native`); bf16/fp16 compute rejected. |
| smollm | ab, synthetic | reject | reject | Microbenchmark/synthetic path, no checkpoint-backed adapter application. |
| qwen | default/tools, benchmark, profile, `--plain` | OK | OK | Reject on `distill` and `--synthetic-weights`. CPU requires float compute (`f32`/`native`). |
| qwen | distill, synthetic | reject | reject | Distill teacher adaptation is out of scope; synthetic has no checkpoint base. |
| other models | all | reject | reject | Llama-family only. |

`--merge-adapter --silk` merges the adapter into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge and fail loudly. If both flags are set, `--merge-adapter` wins (warning).

#### SmolLM/Qwen mode/config parity contract

Derived from `Program.SupportedModes`/`Program.SilkModes` and `SupportMatrix.ValidatePrecisionSelection`. `OK` means the CLI accepts the combination; `reject` means it fails loudly before model load (no silent fallback/ignore). Every row accepts `f32` on CPU and Silk where exposed; precision cells list all accepted precisions (synthetic rows are separate and follow the same precision rules except `smollm profile` is synthetic-only).

- **Unsupported boundaries:** `smollm ab --silk` rejected (`ab` not in `SilkModes`); real-weights `smollm profile` rejected on CPU and Silk (synthetic-only); `smollm ab --precision native` rejected; Qwen `fp16` rejected on CPU and Silk for every mode; `--silk fp16` rejected for SmolLM; CPU `bf16` rejected for Qwen default/tools/profile (benchmark/distill only).
- **Quantization (`smollm`/`qwen` only):** `--quantization <none|int8|int4>`; `int8` is INT8 block-32 with F32 activations/accumulators on CPU and Silk; `int4` requires `--silk` (CPU rejected); `--gguf` rejects quantization (including env); `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8` (explicit `--quantization` wins).
- **Flash-decode:** `--flash-decode <on|off>` and `--flash-decode-kv-chunk <positive int>` require `--silk` and are supported only for `smollm`/`qwen`; `kv-chunk` requires explicit `--flash-decode on` (`off` rejects; no silent ignore).
- **KV cache:** enabled by default on generation paths; `--no-kv-cache` is the `qwen tools` path only (bare `qwen` included; `--plain` rejects it; `smollm` and `qwen benchmark/profile/distill` reject it).
- **Adapters:** `--adapter`/`--merge-adapter` apply to `smollm` default/benchmark/generate/profile and `qwen` default/tools/benchmark/profile; rejected for `smollm ab`, `qwen distill`, and `--synthetic-weights`; CPU adapter apply/merge requires float compute (`f32`/`native`); `--merge-adapter --silk` merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge.

| Model | Mode | CPU | Silk (`--silk`) | Precision (CPU) | Precision (Silk) | Synthetic | Adapter/merge | Quantization | Flash-decode | KV-cache | Parity scope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| smollm | (default) | OK | OK | f32, bf16, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real+synthetic: greedy token parity CPU<->Silk (f32/bf16/native, INT8, flash off/on+kv-chunk) |
| smollm | benchmark | OK | OK | f32, bf16, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real+synthetic: finite/exit signal + config acceptance; no throughput parity |
| smollm | ab | OK | reject | f32, bf16, fp16 | reject (not in SilkModes) | reject | reject | int8 CPU; int4 reject (requires --silk) | reject (requires --silk) | on; --no-kv-cache reject | CPU-only narrow-kernel microbenchmark; no Silk parity claim |
| smollm | generate | OK | OK | f32, bf16, native | f32, bf16, native | reject | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real: greedy token parity CPU<->Silk (f32/bf16/native, INT8, flash off/on+kv-chunk) |
| smollm | profile | OK | OK | f32, bf16, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | synthetic only: profile signal; real-weights profile rejected |
| qwen | (default) | OK | OK | f32, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache OK | real+synthetic: tools/plain prompt CPU<->Silk parity (KV on; flash off/on+kv-chunk) |
| qwen | tools | OK | OK | f32, native | f32, bf16, native | reject | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache OK | real: tool-loop CPU<->Silk parity (KV on/off; flash off/on+kv-chunk) |
| qwen | distill | OK | OK | f32, bf16, native | f32, bf16, native | reject | reject | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real: teacher/token/distill completion CPU<->Silk parity (f32/bf16/native) |
| qwen | benchmark | OK | OK | f32, bf16, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real+synthetic: finite/exit signal + config acceptance; no throughput parity |
| qwen | profile | OK | OK | f32, native | f32, bf16, native | OK (default/benchmark/profile) | OK (CPU requires f32/native) | int8 CPU/Silk; int4 Silk-only | on/off (+ kv-chunk with on) | on; --no-kv-cache reject | real+synthetic: phase-summary/exit signal; no numeric parity |

### Python (PyTorch reference)

```bash
cd samples/NivaraInference/Python
pip install -r requirements.txt

python mobilenet.py
python resnet18.py
python minilm_benchmark.py
python embeddinggemma2_benchmark.py --model-dir ../../data/embeddinggemma2
python distilbert_benchmark.py
python modernbert_compare.py
python modernbert_benchmark.py   # --seq N[,N...] singles out one length (default 128,256)
python laya_compare.py
python laya_benchmark.py
python generate_input.py
```

## SafeTensors loader

The sample includes a custom zero-dependency `SafeTensorsLoader` that parses the HuggingFace SafeTensors binary format directly:

- **Memory-mapped file loading** (`MemoryMappedFile` + `CreateViewAccessor` + `AcquirePointer`): the string-path loads memory-map the safetensors file and read each tensor's bytes directly from the mapped view — no full-file `byte[]` is materialized, so peak managed memory is just the widened tensors (~1.88 GB for Qwen, ~0.94 GB below the old copy-into-`byte[]` load). Parses the JSON header from the first 8 bytes + offset table via `System.Text.Json`.
- **Dtype support** — loads **F32** (native `float`), **F16** (`System.Numerics.Half`), and **BF16** (`System.Numerics.BFloat16`) tensors. `Read<BFloat16>()` on a BF16 checkpoint is **zero-hop**: the payload bytes are reinterpreted as `BFloat16` with no F32 intermediate. Reading a narrow checkpoint as `float[]` widens losslessly at load, and narrowing a wider on-disk dtype to `BFloat16` truncates to a genuine 7-bit mantissa. A run that keeps the snapshot dtype instead (SmolLM's default) widens **inside the dot kernels**, so the widened array never exists at rest. `SafeTensorsLoader.ReadDtypes(path)` reports the header's declared dtype per tensor without materialising any data. Any other dtype raises `NotSupportedException` with guidance.

See [docs/SAFETENSORS.md](../../docs/SAFETENSORS.md) for additional format details.

## What works better where (gears)

- **CPU (default):** portable reference path. Best starting point for correctness, CI, and when no OpenCL device is available.
- **Silk (`--silk`, opt-in):** explicit OpenCL path for supported model/mode pairs (see support matrix / `SilkModes`). Fails loudly when unavailable or unsupported (no silent CPU fallback).
- **OpenBLAS (`--openblas`, opt-in):** native CPU GEMM/GEMV for the managed CPU path; default off. Use when profiling shows GEMM-bound CPU work; keep thread counts explicit to avoid oversubscription.
- **Precision/quant/flash-decode/kv-cache:** mode-specific explicit knobs (`--precision`, `NIVARA_QUANT_INT8`/quantization where supported, `--flash-decode`, `--no-kv-cache`). Pick based on model, device, memory, and quality/latency target; unsupported combos fail loudly.
- **Rule of thumb:** CPU baseline first, then enable one gear at a time and measure (latency, memory, quality).

## OpenBLAS acceleration (opt-in)

OpenBLAS is an opt-in GEMM provider in `Nivara.Extensions.Blas` (see [docs/BLAS.md](../../docs/BLAS.md)). Default off; the managed path remains the fallback. Requires `lib/libopenblas.dll` at the repo root.

`--threads N` is the Nivara row-block count. `--openblas-threads N` is `openblas_set_num_threads`. Both are optional and default to 1, so `--openblas` alone is one row-block and one OpenBLAS thread. The same switch covers single-row GEMV (`aRows == 1`); that call has no row-blocks, so `--openblas-threads` is its only pool. `--openblas-threads` was not swept on the sentence benchmarks; the default stays 1. Both above 1 is two pools and is printed, not rejected.

```bash
# managed (default)
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark
# OpenBLAS (row-blocks; pool stays 1 unless --openblas-threads is set)
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark --openblas --threads 2
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark --openblas --threads 4
# OpenBLAS pool, one Nivara block
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark --openblas --threads 1 --openblas-threads 4
```

Captured settings use `(Nt Nbt)`: `t` is `--threads` (Nivara row-blocks), `bt` is `--openblas-threads` (OpenBLAS pool). Both default to 1. The v1.5.8 carried BLAS artefact (`release/v1.5.8/nivarainference-blas.txt`, carried from v1.5.7 baseline per manifest) records 2 row-blocks / 1 OpenBLAS thread for MiniLM and DistilBERT.

Release benchmark (last reading) — v1.5.8 evidence (`release/v1.5.8/benchmark-manifest.json`, PASS_COMPOSED). `inference-blas` is CARRIED in v1.5.8 from baseline `release/v1.5.7` (waiver: laya rc=1 + partial-capture loss; see `release/v1.5.8/RELEASE-REVIEW.md`). The carried artefact contains MiniLM and DistilBERT only (distilbert_sst skipped; no modernbert/laya). Managed CPU values shown for those rows come from fresh v1.5.8 `nivarainference-cpu.txt` (same composed release evidence set) but are not the same command/session as the carried BLAS file, so no speedup ratio is computed. v1.5.9 did not rerun BLAS. The same artefact was copied to `release/v1.5.9/nivarainference-blas.txt`. No v1.5.9 ratio was computed.

<!--hidden-start:inference-perf-blas-->
| Model | Managed CPU (fresh v1.5.8) | BLAS (carried v1.5.7, v1.5.8 manifest) | Speedup |
|-------|---:|---:|---:|
| MiniLM (128 tok) | 90.0 ms avg | 155.7 ms avg (2t 1bt) | not computed (different sessions) |
| DistilBERT (128 tok) | 218.4 ms avg | 224.6 ms avg (2t 1bt) | not computed (different sessions) |
| DistilBERT SST-2 (128 tok) | (not rerun v1.5.8; carried v1.5.5 = 278.9 ms) | (not rerun v1.5.8; carried v1.5.5 = 175.1 ms, 2t 1bt) | carried v1.5.5: 1.59x (same-session v1.5.5 only; do not recompute) |
| ModernBERT (seq=128) | (not rerun v1.5.8; carried v1.5.5 = 2300.0 ms) | (not rerun v1.5.8; carried v1.5.5 = 1145.6 ms, 4t 1bt) | carried v1.5.5: 2.01x (same-session v1.5.5 only) |
| ModernBERT (seq=256) | (not rerun v1.5.8; carried v1.5.5 = 2243.0 ms) | (not rerun v1.5.8; carried v1.5.5 = 1931.4 ms, 4t 1bt) | carried v1.5.5: 1.16x (same-session v1.5.5 only) |
| Laya (max_len=512) | not captured | (not rerun v1.5.8; carried v1.5.4/v1.5.5 context) | - |
<!--hidden-end:inference-perf-blas-->

BLAS numbers above come from `release/v1.5.8/nivarainference-blas.txt` (carried from `release/v1.5.7` per manifest) unless explicitly marked carried from v1.5.5. No cross-session speedup is computed for mixed-provenance rows. See per-model docs for detail.

## Performance benchmarks

Cross-model summary (last reading) — v1.5.8 evidence (`release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED). This table is a summary; **per-model details** (machine/session, workload, device/driver, carry-forward reasons) live in the corresponding model docs.

**Fresh in v1.5.8:** `inference-cpu` (MobileNetV2, ResNet-18, MiniLM, DistilBERT), `pytorch-refs` (minilm, distilbert, modernbert, smollm-f32, smollm-bf16), `embeddinggemma2`, `finetuning`. **Carried in v1.5.8 manifest:** `inference-silk`, `inference-blas` from baseline `release/v1.5.7` (waiver: laya rc=1 + partial-capture loss; see `release/v1.5.8/RELEASE-REVIEW.md`). No cross-session/cross-machine ratios.

<!--hidden-start:inference-perf-main-->
| Model | Input | PyTorch | Nivara CPU | Slowdown (CPU) | Nivara BLAS | Slowdown (BLAS) | Nivara GPU | Slowdown (GPU) |
|-------|-------|---------|------------|----------------|-------------|-----------------|------------|----------------|
| **MobileNetV2** | 1x3x224x224 | (not rerun v1.5.8; carried v1.5.4) | 539.2 ms (v1.5.8 fresh) | (no same-session ratio) | - (conv) | - | - | - |
| **ResNet-18** | 1x3x224x224 | (not rerun v1.5.8; carried v1.5.4) | 209.4 ms (v1.5.8 fresh) | (no same-session ratio) | - (conv) | - | - | - |
| **MiniLM-L6** | 128 tokens | 10.9 ms (v1.5.8 fresh) | 90.0 ms (v1.5.8 fresh) | 8.26x (same v1.5.8 evidence set) | 155.7 ms (2t 1bt, v1.5.7 baseline, not rerun) | (no cross-session ratio) | 19.0 ms (v1.5.7 baseline, Silk F32, not rerun) | (no cross-session ratio) |
| **DistilBERT** | 128 tokens | 35.3 ms (v1.5.8 fresh) | 218.4 ms (v1.5.8 fresh) | 6.19x (same v1.5.8 evidence set) | 224.6 ms (2t 1bt, v1.5.7 baseline, not rerun) | (no cross-session ratio) | 38.2 ms (v1.5.7 baseline, Silk F32, not rerun) | (no cross-session ratio) |
| **DistilBERT SST-2** | 128 tokens | (not rerun v1.5.8; carried v1.5.4) | (not rerun v1.5.8; carried v1.5.5) | (no cross-session ratio) | (not rerun v1.5.8; carried v1.5.5, 175.1 ms 2t 1bt) | (no cross-session ratio) | (not rerun v1.5.8; carried v1.5.5, 34.3 ms) | (no cross-session ratio) |
| **SmolLM-135M** (F32 weights, greedy gen) | 5 prompt + 32 new tokens | 990 ms (v1.5.8 fresh, 32.32 tok/s) | (not rerun v1.5.8; carried v1.5.5 = 804 ms) | (no cross-session ratio) | - | - | - | - |
| **SmolLM-135M** (native BF16 storage / F32 compute, greedy gen) | 5 prompt + 32 new tokens | 800 ms (v1.5.8 fresh, bf16 ref, 39.99 tok/s) | (not rerun v1.5.8; carried v1.5.5 = 1373 ms) | (no cross-session ratio) | - | - | (not rerun v1.5.8; carried v1.5.5 = 1371 ms) | (no cross-session ratio) |
| **SmolLM-135M** (BF16 weights + BF16 compute, greedy gen) | 5 prompt + 32 new tokens | 800 ms (v1.5.8 fresh, bf16 ref, 39.99 tok/s) | (not rerun v1.5.8; carried v1.5.5 = 1714 ms) | (no cross-session ratio) | - | - | - | - |
| **ModernBERT-large** | 128 tokens | 212.4 ms median (v1.5.8 fresh) | (not rerun v1.5.8; carried v1.5.5 = 2300.0 ms) | (no cross-session ratio) | (not rerun v1.5.8; carried v1.5.5 = 1145.6 ms 4t 1bt) | (no cross-session ratio) | (not rerun v1.5.8; carried v1.5.5 = 224.4 ms) | (no cross-session ratio) |
| **ModernBERT-large** | 256 tokens | 366.4 ms median (v1.5.8 fresh) | (not rerun v1.5.8; carried v1.5.5 = 2243.0 ms) | (no cross-session ratio) | (not rerun v1.5.8; carried v1.5.5 = 1931.4 ms 4t 1bt) | (no cross-session ratio) | - | - |
| **ModernBERT-large** | 512 tokens | - | - | - | - | - | (not rerun v1.5.8; carried v1.5.5 = 948.7 ms) | - |
| **ModernBERT-large** | 2048 tokens | - | - | - | - | - | (not rerun v1.5.8; carried v1.5.5 = 8689.3 ms) | - |
| **ModernBERT-large** | 4096 tokens | - | - | - | - | - | (not rerun v1.5.8; carried v1.5.5 = 27871.8 ms) | - |
| **Laya** (decision head) | max_len=512 | - | no CPU leg in this capture (not rerun v1.5.8) | - | (not rerun v1.5.8; carried v1.5.4/v1.5.5) | - | (not rerun v1.5.8; carried v1.5.5 = 1035-1103 ms) | - |
<!--hidden-end:inference-perf-main-->

*v1.5.8 evidence (manifest `release/v1.5.8/benchmark-manifest.json`, PASS_COMPOSED):* fresh=`core,incident,incident-1m-nivara,incident-1m-polars,inference-cpu,pytorch-refs,finetuning,embeddinggemma2`; carried=`inference-silk,inference-blas` from `release/v1.5.7` baseline (waiver: laya rc=1 + partial-capture loss; no rerun; no fabricated numbers; no cross-session ratios). MiniLM and DistilBERT BLAS/GPU cells above are that v1.5.7 baseline; the word is kept out of those rows so the same-session CPU slowdown is not read as a cross-session ratio. Per-model detail/provenance: [DISTELBERT.md](../../docs/DISTELBERT.md), [MODERNBERT.md](../../docs/MODERNBERT.md), [LAYA.md](../../docs/LAYA.md), [VISION.md](../../docs/VISION.md), [SMOLLM.md](../../docs/SMOLLM.md), [QWEN.md](../../docs/QWEN.md), [EMBEDDINGS.md](../../docs/EMBEDDINGS.md). See `release/v1.5.8/RELEASE-REVIEW.md` for the full waiver record.

v1.5.9 did not rerun inference. The same artefacts were copied to `release/v1.5.9/` (`pytorch-refs` is a hand copy; see `release/v1.5.9/pytorch-refs-hand-copy.txt`). No v1.5.9 ratio was computed.

`--seq N[,N...]` times a chosen subset of the benchmark's lengths (`--warmup N` and `--iters N` set the pass counts) on both C# paths, and the PyTorch script takes the same `--seq N[,N...]` (default `128,256`), so one row can be re-measured on both sides of the CPU comparison; the defaults reproduce the tables above unchanged. The CPU path no longer builds a dense `[L, L]` mask (#476), so `--seq` is not capped at 2048 on the CPU side.

```bash
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark --seq 512
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark --seq 2048,4096 --iters 10 --warmup 3
python modernbert_benchmark.py --seq 256
```

GPU/OpenCL (`--silk`) rows in v1.5.8 evidence: `inference-silk` is CARRIED from `release/v1.5.7` baseline (manifest PASS_COMPOSED). The carried `release/v1.5.8/nivarainference-silk.txt` (v1.5.7 content) records `Intel(R) Graphics | OpenCL driver 32.0.101.8991` and contains MiniLM/DistilBERT only (distilbert_sst skipped). Silk rows not present in the v1.5.8 carried artefact remain carried from v1.5.5 provenance (see per-model docs). No cross-session ratios.

MiniLM / DistilBERT / SST-2 CPU, BLAS and Silk rows run 3 warmup + 10 timed passes and report an **average**; ModernBERT, Laya and SmolLM report **medians**, so their rows are not directly comparable to them (the runs print this too, and `--warmup 3 --iters 10` adopts their protocol). ModernBERT's own GPU rows are in [docs/ACCELERATION.md](../../docs/ACCELERATION.md) §1.

The 1.5.0-era battery comparison between the removed backend and Silk is historical and is no longer represented in this table; the figures and caveat are in [docs/ACCELERATION.md](../../docs/ACCELERATION.md) §1.

See [docs/ACCELERATION.md](../../docs/ACCELERATION.md) for full GPU details.

## Sample data

| File | Purpose |
|------|---------|
| `samples/data/mobilenet_v2/model.safetensors` | MobileNetV2 weights (~13.5 MB) |
| `samples/data/resnet18/model.safetensors` | ResNet-18 weights (~44.6 MB) |
| `samples/data/minilm/model.safetensors` | MiniLM weights (~87 MB) |
| `samples/data/distilbert/model.safetensors` | DistilBERT weights (~255.5 MB, 105 tensors) |
| `samples/data/distilbert_sst/model.safetensors` | Fine-tuned DistilBERT SST-2 weights (~255.4 MB, 104 tensors) |
| `samples/data/smollm-135m/model.safetensors` | SmolLM-135M-Instruct weights (~269 MB, 272 tensors, all BF16) |
| `samples/data/qwen2.5-0.5b-instruct/model.safetensors` | Qwen2.5-0.5B-Instruct weights (~989 MB, 290 tensors, BF16 on disk) |
| `samples/data/modernbert/model.safetensors` | ModernBERT-large weights (~1510 MB F32, 170 encoder tensors) |
| `samples/data/laya/model.safetensors` | Laya weights (842.6 MB F16, 206 tensors; encoder under `encoder.*`) |

Reference fixtures (generated by `Python/*_compare.py`, not checked in) are listed in each model's doc.

## Nivara capabilities exercised

See the per-model docs for full capability tables:

- [docs/VISION.md](../../docs/VISION.md) — MobileNetV2, ResNet-18
- [docs/DISTELBERT.md](../../docs/DISTELBERT.md) — DistilBERT, MiniLM, SST-2
- [docs/MODERNBERT.md](../../docs/MODERNBERT.md) — ModernBERT-large
- [docs/SMOLLM.md](../../docs/SMOLLM.md) — SmolLM-135M-Instruct
- [docs/QWEN.md](../../docs/QWEN.md) — Qwen2.5-0.5B-Instruct
- [docs/LAYA.md](../../docs/LAYA.md) — Laya
- EmbeddingGemma-2 — text embedding (default + benchmark, CPU/Silk, f32-only; see matrix above)

## Release Benchmark

Run this during release prep (step 5 of `RELEASING.md`). Requires Python, PyTorch, and HuggingFace model weights (see Quick start for `hf download` commands).

The full command set is available as the canonical runner `release/run-benchmarks.cmd <version>`
(see `release/README.md`); run it in the background with no timeout rather than typing the
commands below by hand.

Run both sides in the same session for fair comparison:

```powershell
# Nivara (C#) — one pass per model (CPU)
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 benchmark
dotnet run --project samples/NivaraInference -c Release -- resnet18 benchmark
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst benchmark
dotnet run --project samples/NivaraInference -c Release -- smollm benchmark                     # native: BF16 weights + F32 compute (default)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision f32 benchmark     # F32 weights (widened at load)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision bf16 benchmark    # BF16 weights + BF16 compute
dotnet run --project samples/NivaraInference -c Release -- qwen benchmark                      # KV-cached vs full re-forward (tool-call, diagnostic)
dotnet run --project samples/NivaraInference -c Release -- qwen --plain benchmark               # KV-cached vs full re-forward (plain prompt; comparable with Silk)
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark                 # seq 128 + 256
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 benchmark            # text embedding (f32-only)

# Silk (OpenCL) — required in the same session as the CPU run, on AC power
dotnet run --project samples/NivaraInference -c Release -- minilm --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- laya --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark             # seq 128 + 512 + 2048 + 4096; --seq selects a subset
dotnet run --project samples/NivaraInference -c Release -- qwen --silk benchmark                  # KV-cached vs full re-forward (BF16 storage / F32 compute; --precision f32 for F32)
dotnet run --project samples/NivaraInference -c Release -- qwen --silk --plain benchmark          # plain-prompt decode path
dotnet run --project samples/NivaraInference -c Release -- smollm --silk benchmark                # BF16 weights on device (native default); --precision f32 for the F32 device path
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk benchmark      # text embedding (f32-only)

# PyTorch (Python) — run immediately after on the same machine
cd samples/NivaraInference/Python
python minilm_benchmark.py
python distilbert_benchmark.py
python modernbert_benchmark.py                 # --seq N[,N...] selects a subset of 128,256
python smollm_generate_reference.py --dtype float32
python smollm_generate_reference.py --dtype bfloat16
python embeddinggemma2_benchmark.py --model-dir ..\..\data\embeddinggemma2
```

Keep both sides same-dtype on CPU: `--precision f32` is the leg to compare against `smollm_generate_reference.py --dtype float32`, and both the native default and `--precision bf16` compare against `--dtype bfloat16` (the native default keeps BF16 weights and computes in F32, so it is diffed against the BF16 fixture).

**Update the tables:**
1. CPU tables: shift existing **Current** values to **Prev**, place fresh measurements in
   **Current**, compute **Ratio** and **Δ%**.
2. Silk tables: use the same Prev/Current/Ratio/Δ% treatment for the Silk column, in the
   same units as the CPU column, from the same machine and revision.
3. Keep `—` only where no captured `--silk benchmark` output exists, with the reason in
   the table footer.
4. Update the machine/recording line to include AC power and the OpenCL device/vendor and
   driver version for every Silk row.

**Table regeneration helper (6-col core-perf schema):** for tables using
`Scenario | Prev | Current | Δ% | B/op | gen0/op`, use
`python release/wrap-table.py --readme <README.md> --header "Scenario | Prev"` then
`python release/regen_perf_table.py --json release/vX.Y.Z/nivara-perf.json --readme <README.md>`.
Review the `.bak`, update recording/machine lines, then remove markers. Stage captures in
`release/vCurrent/` during active work and promote to `release/vX.Y.Z/` before release.
See `RELEASING.md` and `release/README.md`.


## MEAI decision (in-process, Laya)

`decision nivara` answers the same news question set as the remote engines, but runs the Laya head
in-process via `NivaraLayaDecisionClient : IDecisionClient` (MEAI001).

```powershell
dotnet run --project samples/NivaraInference -c Release -- decision nivara                     # native F16 storage / F32 compute (default)
dotnet run --project samples/NivaraInference -c Release -- decision nivara --precision f32      # F32
dotnet run --project samples/NivaraInference -c Release -- decision nivara benchmark
```

## EmbeddingGemma-2 (reference, #1696, #1858)

Correctness-first EmbeddingGemma-2-270m text embedder (CPU runner + Silk-session API). The default Silk path is **full device-side**: GEMM, RMSNorm, RoPE, bidirectional GQA, GELU-tanh, per-head RMSNorm, PLE slice/norm, multiply/scale, masked mean-pool, embedding lookup + embed scale, and final L2 normalization run on device kernels. RoPE cos/sin tables are CPU-built once at init for `maxSeqLen` and uploaded/cached as device buffers (no CPU trig in the forward path). CPU remains the parity oracle.

**Memory note (default `DeviceResident`):** the token embedding table is uploaded to the OpenCL device at init (~vocab × hidden × 4 bytes; ~768 MB f32 for the 270M 262k-vocab model). On shared-memory iGPU targets this is real RAM pressure. If you need the lower-memory path, opt in explicitly at library level: `SilkEmbeddingGemma2Session.Open(..., embeddingResidency: EmbeddingGemma2EmbeddingTableResidency.HostResident)` (or the same option on `EmbeddingGemma2Embedder.CreateSilk/CreateGenerator`). `HostResident` keeps the embedding table on host and runs embedding lookup + embed scale and final L2 normalization on CPU (explicit memory-saving hybrid); the rest of the forward stays on device.

Local Torch cosine-matrix smoke exists (`samples/NivaraInference/Python/embeddinggemma2_benchmark.py`, AutoModel mean-pool + L2 post-process, 4 SearchDocument sentences); it is not an HF raw-`EmbeddingGemma2Model.forward` parity gate.

```powershell
# CPU runner (default)
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2

# Silk/OpenCL hybrid session path
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk

# Benchmark (human-run; record machine/device/commit metadata)
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 benchmark
dotnet run --project samples/NivaraInference -c Release -- embeddinggemma2 --silk benchmark
```

Also wired in `samples/NivaraVdm` (`--embedder embeddinggemma2 --model-dir samples/data/embeddinggemma2`) and `samples/NivaraChat` (`--embed --embedder embeddinggemma2`).

Real-checkpoint CPU↔Silk parity/perf is recorded in `release/vCurrent/silk-parity-evidences/embeddinggemma2-inference.md` (#1703, device-specific staging; Intel Iris Xe, padded 512, 4 sentences / 3 iters): Nivara CPU 3947.9 ms/sentence, Nivara Silk 1095.2 ms/sentence, Torch float32 CPU 1559.2 ms/sentence, cosine 1.000000 CPU↔Silk. The artifact is staged in `vCurrent` and is promoted to a versioned `release/vX.Y.Z/` folder when the relevant release is cut (keep metadata/commands/raw outputs). A 2026-06-12 short-sequence local note (unpadded 13-17 tokens) reported different absolute numbers; do not compare it with the padded-512 artifact.

Gate story: automated synthetic CPU↔Silk parity (`SilkEmbeddingGemma2ParityTests`, GPU-gated), real-checkpoint CPU↔Silk parity (`SilkEmbeddingGemma2RealCheckpointParityTests`, GPU+local-checkpoint gated, ignores cleanly), and CLI dispatch surface (`InferenceCliArgumentTests.EmbeddingGemma2_AcceptedModes_ReachDispatch`). No automated CLI end-to-end parity smoke (manual-only; requires local 1.4 GB checkpoint + OpenCL device) — use the commands above for manual verification.

Python reference: `python samples/NivaraInference/python/embeddinggemma2_compare.py --model-dir samples/data/embeddinggemma2`


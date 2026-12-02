# Nivara HuggingFace Inference Sample

Load pre-trained HuggingFace models (MobileNetV2, ResNet-18, MiniLM, DistilBERT, DistilBERT SST-2, SmolLM-135M-Instruct, Qwen2.5-0.5B-Instruct, ModernBERT-large, Laya) into Nivara's zero-dependency tensor engine and run forward inference in pure managed .NET — no Python runtime, no CUDA, no third-party ML framework.

The same architecture is also implemented in PyTorch (`samples/NivaraInference/Python/`) for direct CPU performance comparison.

## Quick start

```bash
# Download model weights via HuggingFace CLI
hf download google/mobilenet_v2_1.0_224 --local-dir samples/data/mobilenet_v2
hf download microsoft/resnet-18 model.safetensors config.json --local-dir samples/data/resnet18
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir samples/data/minilm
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
dotnet run --project samples/NivaraInference -c Release -- distilbert
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst
dotnet run --project samples/NivaraInference -c Release -- smollm                 # BF16 weights as shipped + F32 compute (native, 256.6 MB)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision f32   # widened to F32 weights (513.1 MB)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision bf16  # BF16 weights + BF16 compute
dotnet run --project samples/NivaraInference -c Release -- qwen tools            # function calling (KV cache on)
dotnet run --project samples/NivaraInference -c Release -- qwen distill --precision f32 --teacher-examples 12  # teacher distillation (F32-only; gradients)
dotnet run --project samples/NivaraInference -c Release -- qwen --silk distill --teacher-examples 12  # same, teacher on the OpenCL GPU
dotnet run --project samples/NivaraInference -c Release -- qwen benchmark        # KV-cached vs full re-forward
dotnet run --project samples/NivaraInference -c Release -- modernbert            # ModernBERT-large forward (28-layer hybrid)
dotnet run --project samples/NivaraInference -c Release -- laya                 # decision head over the fixture questions (CPU reference)

# TypeSafe decision-model demo — no weights; calls a decision-model engine over HTTP
dotnet run --project samples/NivaraInference -c Release -- typesafe             # Ollaya (laya:en)
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama      # Ollama (tev1:0.8b)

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
# (MiniLM / DistilBERT / DistilBERT SST-2; --silk now accepts --precision bf16 (widened to F32 on device
#  for the encoder; SmolLM/Qwen use true BF16 kernels). fp16 is rejected for Qwen (Half range/precision insufficient for Qwen2.5-0.5B; use f32 or bf16). Mutually exclusive with the
#  (the first GPU flag was removed in 1.5.0); --silk is the live GPU flag.
#  see docs/SILK.md Part 2 for the backend and docs/ACCELERATION.md §1 for the cross-backend view)
dotnet run --project samples/NivaraInference -c Release -- minilm --silk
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
| ModernBERT-large | [docs/MODERNBERT.md](../../docs/MODERNBERT.md) |
| SmolLM-135M-Instruct | [docs/SMOLLM.md](../../docs/SMOLLM.md) |
| Qwen2.5-0.5B-Instruct | [docs/QWEN.md](../../docs/QWEN.md) |
| Laya | [docs/LAYA.md](../../docs/LAYA.md) |
| GPU acceleration (all models) | [docs/ACCELERATION.md](../../docs/ACCELERATION.md) |



## Silk INT8 quantized decode (issue #1469)

Silk decode can optionally store decode weights as INT8 (`SilkInt8Block32 v1`) with in-kernel dequant, keeping F32 activations/accumulators. Opt-in via environment variable (no CLI flag):

```powershell
$env:NIVARA_QUANT_INT8 = "1"
dotnet run --project samples/NivaraInference -c Release -- qwen --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- smollm --silk benchmark
```

The run prints `Precision: INT8 block-32`. Default (unset) remains BF16 storage / F32 compute. Synthetic-weight result on Intel Xe: ~9.43 tok/s (INT8) vs ~5.64 tok/s (BF16). See docs/SILK.md and docs/QWEN.md.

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

## TypeSafe decision-model demo (`typesafe`)

`typesafe` loads no weights. It is an HTTP client for the **TypeSafe "System One"** decision-model
API, which both **Ollaya** and **Ollama 0.35+** expose at the same `POST /v1/systemone` route. The
command line is `typesafe [engine] [mode] [--url <url>] [--model <name>]`:

| Engine | Default URL | Default model | How to select |
|--------|-------------|---------------|---------------|
| Ollaya | `http://localhost:11435` | `laya:en` | default, or `ollaya` |
| Ollama | `http://localhost:11434` | `tev1:0.8b` | `ollama` |

```bash
dotnet run --project samples/NivaraInference -c Release -- typesafe                            # Ollaya, laya:en
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama                     # Ollama, tev1:0.8b
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama --model tev1:0.8b   # model made explicit
dotnet run --project samples/NivaraInference -c Release -- typesafe benchmark                  # time the round trip
dotnet run --project samples/NivaraInference -c Release -- typesafe ollama benchmark
dotnet run --project samples/NivaraInference -c Release -- typesafe benchmark --warmup 2 --iters 10  # more samples (#676)
```

It sends six AI/ML news headlines through one typed question set — a category choice, three yes/no
questions and two score questions — and prints the answer and confidence for each, exiting
non-zero when every assessment failed (the visible symptom of an engine that is not running).
`--url` and `--model` are `typesafe`-only options; any other model rejects them, and not every
model an engine holds is a decision model — the engine itself answers `400 … is not a decision
model` for the rest.

`--warmup N` and `--iters N` on `typesafe benchmark` raise the sample count above the default
1 warmup + 3 timed passes (the defaults are unchanged); `--seq` remains `modernbert benchmark`-only,
since it names a sequence shape, not a sample count.

The engines, what a decision model is, `typesafe benchmark`'s protocol and its measured numbers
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
dotnet run --project samples/NivaraInference -- qwen tools
dotnet run --project samples/NivaraInference -- qwen distill --teacher-examples 12
dotnet run --project samples/NivaraInference -- qwen benchmark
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
- `--precision f32|bf16|fp16|native` is accepted where the dispatch selects a BFloat16/Half runner (`minilm`, `distilbert`, `distilbert_sst`, `smollm`, `modernbert`, `laya`; `qwen` for `benchmark` and `native` for the default/tools/plain/benchmark paths). `f32` is always accepted. Vision models reject bf16/fp16 on CPU paths (no CPU narrow path), but on Silk/OpenCL they support native BF16/FP16 device paths. On Silk, `--precision fp16` runs the native fp16 device path for minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18; it remains rejected for smollm and qwen (Half range). `native` is SmolLM/Qwen/Laya.
- `--precision native` is the default for SmolLM, Qwen and Laya: storage stays the checkpoint's own narrow dtype (BF16 for SmolLM/Qwen, F16 for Laya) and compute is F32, so the widened weight array never exists at rest. It is rejected for every other model. `qwen distill` rejects it (gradients need widened F32; use `--precision f32`). `smollm ab` rejects it because the A/B compares the scalar and widen kernels *within* one narrow dtype; use `--precision bf16` for that. `qwen --silk` with native runs the BF16 device path (BF16 storage / F32 compute, issue #1222); `laya --silk` with native runs the F16 device path (F16 storage / F32 compute, issue #1225); use `--precision f32` for the F32 device path.

```bash
dotnet run --project samples/NivaraInference -c Release -- minilm --precision bf16          # accepted (narrow runner)
dotnet run --project samples/NivaraInference -c Release -- mobilenet_v2 --silk --precision bf16  # supported on Silk/OpenCL (native device path)
dotnet run --project samples/NivaraInference -c Release -- smollm --precision native        # accepted (SmolLM's default)
dotnet run --project samples/NivaraInference -c Release -- qwen --precision native          # accepted (Qwen's default; BF16 storage / F32 compute)
dotnet run --project samples/NivaraInference -c Release -- minilm --precision native        # rejected: smollm/qwen only
```

### Python (PyTorch reference)

```bash
cd samples/NivaraInference/Python
pip install -r requirements.txt

python mobilenet.py
python resnet18.py
python minilm_benchmark.py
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

## OpenBLAS acceleration (opt-in)

OpenBLAS is an opt-in GEMM provider in `Nivara.Extensions.Blas` (see `docs/BLAS-MKL.md`). Default off; the managed path remains the fallback. Requires `lib/libopenblas.dll` at the repo root.

`--threads N` is the Nivara row-block count. `--blas-threads N` is `openblas_set_num_threads`. Both are optional and default to 1, so `--blas` alone is one row-block and one OpenBLAS thread. The same switch covers single-row GEMV (`aRows == 1`); that call has no row-blocks, so `--blas-threads` is its only pool. `--blas-threads` was not swept on the sentence benchmarks; the default stays 1. Both above 1 is two pools and is printed, not rejected.

```bash
# managed (default)
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark
# BLAS (row-blocks; OpenBLAS pool stays 1 unless --blas-threads is set)
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark --blas --threads 2
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark --blas --threads 4
# OpenBLAS pool, one Nivara block
dotnet run --project samples/NivaraInference -c Release -- minilm benchmark --blas --threads 1 --blas-threads 4
```

Captured settings use `(Nt Nbt)`: `t` is `--threads` (Nivara row-blocks), `bt` is `--blas-threads` (OpenBLAS pool). Both default to 1. The v1.5.4 runner used 2 row-blocks for MiniLM / DistilBERT / SST-2 / Laya and 4 for ModernBERT.

| Model | Setting | This session |
|-------|---------|--------------|
| MiniLM (128 tok) | (2t 1bt) | 0.88x vs managed (BLAS slower) |
| DistilBERT / SST-2 | (2t 1bt) | 1.24x / 1.85x vs managed |
| ModernBERT (seq=128/256) | (4t 1bt) | 2.64x / 1.07x vs managed |
| Laya | (2t 1bt) | no managed CPU leg in this capture |

End-to-end, same session, AC, 2026-11-25. MiniLM / DistilBERT / SST-2 are the printed average of 3 warmup + 10 timed. ModernBERT and Laya are the printed median of 1 warmup + 3 timed.

| Model | managed | BLAS | Speedup |
|-------|---------|------|---------|
| MiniLM (128 tok) | 80.5 | 92.0 (2t 1bt) | 0.88x |
| DistilBERT (128 tok) | 212.6 | 172.1 (2t 1bt) | 1.24x |
| DistilBERT SST-2 (128 tok) | 283.1 | 153.4 (2t 1bt) | 1.85x |
| ModernBERT (seq=128) | 2255.4 | 854.1 (4t 1bt) | 2.64x |
| ModernBERT (seq=256) | 2231.5 | 2076.3 (4t 1bt) | 1.07x |
| Laya (max_len=512) | not captured | 191,154 ms (2t 1bt) | — |

Speedup is managed / BLAS. Above 1 means BLAS is faster. MiniLM is slower with BLAS on this capture (0.88x), within run-to-run variance for that small shape; the ~6x GEMM-only win (docs/BLAS-MKL.md §5.1) is the kernel probe, not this end-to-end capture.

## Performance benchmarks

Nivara CPU / BLAS / Silk and the PyTorch MiniLM / DistilBERT / ModernBERT / SmolLM references are from one AC session on 2026-11-25 (Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0, Windows 11, `Intel(R) Graphics` OpenCL device). The runner did not record the OpenCL driver version, so none is quoted. `(Nt Nbt)` is `--threads` then `--blas-threads`. Values marked `(carried)` are from earlier captures and are not divided into 2026-11-25 numbers. MiniLM / DistilBERT / SST-2 print an average of 3 warmup + 10 timed passes on CPU/BLAS/Silk; ModernBERT, Laya and SmolLM print medians (ModernBERT / Laya: 1 warmup + 3 timed; SmolLM: 3 timed).

| Model | Input | PyTorch | Nivara CPU | Slowdown (CPU) | Nivara BLAS | Slowdown (BLAS) | Nivara GPU | Slowdown (GPU) |
|-------|-------|---------|------------|----------------|-------------|-----------------|------------|----------------|
| **MobileNetV2** | 1x3x224x224 | 23.6 ms | 544.1 ms | **~23.1x** | — (conv) | — | — | — |
| **ResNet-18** | 1x3x224x224 | 14.7 ms | 157.8 ms | **~10.7x** | — (conv) | — | — | — |
| **MiniLM-L6** | 128 tokens | 11.6 ms | 80.5 ms | **~6.9x** | 92.0 ms (2t 1bt) | **~7.9x** | 13.5 ms | **~1.2x** |
| **DistilBERT** | 128 tokens | 34.2 ms | 212.6 ms | **~6.2x** | 172.1 ms (2t 1bt) | **~5.0x** | 35.4 ms | **~1.0x** |
| **DistilBERT SST-2** | 128 tokens | 40.0 ms | 217.2 ms | **~5.4x** | 161.0 ms (2t 1bt) | **~4.0x** | 39.5 ms | **~0.99x** |
| **SmolLM-135M** (F32 weights, greedy gen) | 5 prompt + 32 new tokens | 1035 ms | 970 ms | **~0.94x** | — | — | — | — |
| **SmolLM-135M** (native BF16 storage / F32 compute, greedy gen) | 5 prompt + 32 new tokens | 911 ms | 1411 ms | **~1.5x** | — | — | 690 ms | **~0.76x (1.3x faster)** |
| **SmolLM-135M** (BF16 weights + BF16 compute, greedy gen) | 5 prompt + 32 new tokens | 911 ms | 1387 ms | **~1.5x** | — | — | — | — |
| **ModernBERT-large** | 128 tokens | 286.2 ms | 2255.4 ms | **~7.9x** | 854.1 ms (4t 1bt) | **~3.0x** | 233.7 ms | **~0.82x (1.2x faster)** |
| **ModernBERT-large** | 256 tokens | 491.2 ms | 2231.5 ms | **~4.5x** | 2076.3 ms (4t 1bt) | **~4.2x** | — | — |
| **ModernBERT-large** | 512 tokens | — | — | — | — | — | 953.2 ms | — |
| **ModernBERT-large** | 2048 tokens | — | — | — | — | — | 9103.1 ms | — |
| **ModernBERT-large** | 4096 tokens | — | — | — | — | — | 29628.5 ms | — |
| **Laya** (decision head) | max_len=512 | — | no CPU leg in this capture | — | 191,154 ms (2t 1bt) | — | 1,048–1,093 ms | — |

*2026-11-25 AC capture:* `release/v1.5.4/nivarainference-cpu-v1.5.4.txt`, `nivarainference-blas-v1.5.4.txt`, `nivarainference-silk-v1.5.4.txt`, and the five `pytorch-*-v1.5.4.txt` files under the same folder (Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0, Windows 11, `Intel(R) Graphics`). The runner did not record the OpenCL driver version for that session. *2026-11-29 AC same-machine addendum (#1506 carried gaps):* MobileNetV2, ResNet-18, DistilBERT SST-2 PyTorch refs and SmolLM F32 Nivara/PyTorch pair were rerun same-session (Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.100, Python 3 + PyTorch 2.13.0+cpu, `Intel(R) Graphics` 32.0.101.8826, AC assumed). Sources: `release/v1.5.4/pytorch-mobilenet_v2.txt`, `pytorch-resnet18.txt`, `pytorch-distilbert_sst.txt`, `nivarainference-cpu-smollm-f32.txt`, `pytorch-smollm-f32-rerun.txt`, `nivarainference-cpu-mobilenet_v2-rerun.txt`, `nivarainference-cpu-resnet18-rerun.txt`, `nivarainference-cpu-distilbert_sst-rerun.txt`, `nivarainference-blas-distilbert_sst-rerun.txt`, `nivarainference-silk-distilbert_sst-rerun.txt`. These rows' within-row ratios are same-session; do not compare them against 2026-11-25 rows as cross-session deltas. SmolLM rows report 32 generated tokens; the native default keeps BF16 weights with F32 compute (256.6 MB), while `--precision bf16` uses BF16 compute. Its footprint and CPU figures are in [docs/SMOLLM.md](../../docs/SMOLLM.md). Qwen CPU and Silk captures are also in the release folder. The comparable CPU/Silk pair is the plain-prompt benchmark (`qwen --plain benchmark` on CPU, `qwen --silk benchmark` on Silk) with prompt tokens/decode cap/protocol recorded in capture output; the CPU tool-call benchmark (`qwen benchmark`) is diagnostic and non-comparable to the Silk plain-prompt benchmark, so no cross-profile ratio is reported.

`--seq N[,N...]` times a chosen subset of the benchmark's lengths (`--warmup N` and `--iters N` set the pass counts) on both C# paths, and the PyTorch script takes the same `--seq N[,N...]` (default `128,256`), so one row can be re-measured on both sides of the CPU comparison; the defaults reproduce the tables above unchanged. The CPU path no longer builds a dense `[L, L]` mask (#476), so `--seq` is not capped at 2048 on the CPU side.

```bash
dotnet run --project samples/NivaraInference -c Release -- modernbert benchmark --seq 512
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark --seq 2048,4096 --iters 10 --warmup 3
python modernbert_benchmark.py --seq 256
```

GPU/OpenCL (`--silk`) rows come from the 2026-11-25 AC capture on `Intel(R) Graphics`. The runner did not record the OpenCL driver version, so no driver string is quoted. Silk rows that were not captured (vision, SmolLM BF16 compute, ModernBERT seq=256) are left as `—`. See `docs/ACCELERATION.md` and `docs/SILK.md` for published iGPU baselines; record the driver version in future captures.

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

# Silk (OpenCL) — required in the same session as the CPU run, on AC power
dotnet run --project samples/NivaraInference -c Release -- minilm --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- distilbert_sst --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- laya --silk benchmark
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk benchmark             # seq 128 + 512 + 2048 + 4096; --seq selects a subset
dotnet run --project samples/NivaraInference -c Release -- qwen --silk benchmark                  # KV-cached vs full re-forward (BF16 storage / F32 compute; --precision f32 for F32)
dotnet run --project samples/NivaraInference -c Release -- qwen --silk --plain benchmark          # plain-prompt decode path
dotnet run --project samples/NivaraInference -c Release -- smollm --silk benchmark                # BF16 weights on device (native default); --precision f32 for the F32 device path

# PyTorch (Python) — run immediately after on the same machine
cd samples/NivaraInference/Python
python minilm_benchmark.py
python distilbert_benchmark.py
python modernbert_benchmark.py                 # --seq N[,N...] selects a subset of 128,256
python smollm_generate_reference.py --dtype float32
python smollm_generate_reference.py --dtype bfloat16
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


## TypeSafe (in-process)

`typesafe nivara` answers the same news question set as the HTTP engines, but runs the Laya head on the Silk backend in-process.

```powershell
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara benchmark
dotnet run --project samples/NivaraInference -c Release -- typesafe nivara verify
```

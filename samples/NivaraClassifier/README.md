# NivaraClassifier — Word-Level Text Classifier

A sample project demonstrating Nivara's autograd engine for text classification. Trains a word-level text classifier using learned embeddings and an MLP head — the natural next step after MicroGpt on the NLP path.

**Target audience:** ML engineers, NLP practitioners, .NET developers exploring .NET-native ML.

## What it does

NivaraClassifier trains a model to predict sentiment (positive/negative) from text. It showcases:

- **Reverse-mode autograd** with structured training (`TrainingLoop<T>`, `DataLoader<T>`)
- **Learned embeddings** (`Embedding<T>`) as a first-class layer for word-level features
- **Batched embedding lookup** via the `Embedding<T>.Forward(ReverseGradTensor<T>)` overload
- **MeanPool** — new core autograd operation for `[B, L, D]` → `[B, D]` sequence reduction
- **CrossEntropyLoss<T>** with integer labels for multi-class classification
- **Model serialization** (`ModelSerializer.Save`/`Load`) for persistence
- **Synthetic data generation** — self-contained, no external datasets required
- **Reusable tokenizer** (`TextTokenizer`) — a word-level tokenizer with vocab building, encoding, and special tokens (a public core type, shared with other samples)

Training and prediction are currently **binary** (2 classes, label 1 = POSITIVE). `--num-classes` is honoured by `parity` only.

## Quick start

```bash
# Interactive wizard (no args) — pick action and options
dotnet run --project samples/NivaraClassifier

# Generate synthetic training data
dotnet run --project samples/NivaraClassifier -- --command generate --num-samples 1000

# Train on generated data (default path: samples/data/sentiment_data.csv)
dotnet run --project samples/NivaraClassifier -- --command train --epochs 20 --save samples/data/classifier.model.json --export-onnx samples/data/classifier.model.onnx

# Interactive prediction with saved model (Nivara)
dotnet run --project samples/NivaraClassifier -- --command predict --load samples/data/classifier.model.json

# Train on Silk (linear mode)
dotnet run --project samples/NivaraClassifier -- --command train --silk --epochs 20 --save samples/data/classifier.model.json

# Interactive prediction with saved model on Silk (linear/conv; load Nivara model, not ONNX)
dotnet run --project samples/NivaraClassifier -- --command predict --silk --load samples/data/classifier.model.json --mode linear

# Interactive prediction with exported ONNX model (ONNX Runtime)
dotnet run --project samples/NivaraClassifier -- --command predict --load-onnx samples/data/classifier.model.onnx

# Compare Nivara vs ONNX Runtime on a few samples
dotnet run --project samples/NivaraClassifier -- --command onnx-compare --load samples/data/classifier.model.json

# CPU↔Silk numeric parity oracle (requires OpenCL device; deterministic, exits non-zero on mismatch)
dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all --json

# Parity on a saved Nivara checkpoint (records model-id + SHA-256; requires an explicit mode)
dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --checkpoint samples/data/classifier.model.json --mode linear --json
```

## CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--command`, `-c <cmd>` | `train` | Command: `train`, `predict`, `generate`, `benchmark`, `parity`, `onnx-compare` |
| `--data-path <path>` | `samples/data/sentiment_data.csv` | CSV data file (columns: text, label) |
| `--save <path>` | - | Save trained model + tokenizer |
| `--load <path>` | - | Load trained model + tokenizer |
| `--export-onnx <path>` | - | Export trained model to ONNX |
| `--load-onnx <path>` | - | Load an exported ONNX model for prediction via ONNX Runtime |
| `--checkpoint <path>` | - | Nivara JSON model used by `parity` instead of seeded weights; records `modelId`/SHA-256 (requires explicit `--mode`) |
| `--embedding-dim <int>` | 32 | Embedding dimension |
| `--hidden-dim <int>` | 64 | Hidden layer dimension |
| `--max-seq-len <int>` | 20 | Fixed sequence length (pad/truncate) |
| `--max-vocab <int>` | 5000 | Max vocabulary size |
| `--batch-size <int>` | 32 | Batch size |
| `--epochs <int>` | 10 | Training epochs |
| `--num-samples <int>` | 1000 | Samples to generate |
| `--num-classes <int>` | 2 | Number of classes (`parity` only; rejected elsewhere). `train`/`predict` are binary. |
| `--lr <float>` | 0.001 | Learning rate (`benchmark` only; rejected elsewhere). `train` currently fixes it at 0.001. |
| `--tolerance <float>` | 0.0002 | Parity max-abs logits tolerance (`parity` only; rejected elsewhere) |
| `--seed <int>` | 42 | RNG seed |
| `--precision <mode>` | `f32` | Precision: `f32`, `bf16`, `fp16` (`parity` only; rejected elsewhere). Unsupported runtime combos fail loudly. |
| `--quantization <mode>` | `none` | Quantization: `none`, `int8-block32` (`parity` only; rejected elsewhere). INT8 is weight-only block32 runtime (dequant-on-kernel; F32 activations/gradients/Adam moments; F32 master + re-quantize after optimizer step) and `.ntcw` bundle storage. Unsupported combos fail loudly. |
| `--json` | - | Machine-readable JSON output (`parity` only; rejected elsewhere) |
| `--mode <linear\|conv\|token\|all>` | `linear` (`all` for parity) | Model: `linear` = Embedding → MeanPool → MLP, `conv` = TextCNN (kernels 3,5,7), `token` = per-token classifier (`parity` only; `train`/`predict` currently fall back to `linear` for this value). `all` runs linear+conv+token (parity command). |
| `--silk` | - | Silk/OpenCL path: linear/conv training (device backward + fused Adam), prediction, and `parity` numeric oracle. CPU is the default; Explicit `--silk` fails loudly if no OpenCL device is available (no silent CPU fallback). |
| `--help`, `-h` | — | Show CLI help |

## Modes of use

### Generate (`--command generate`)
Produces a CSV with `text` and `label` columns using template-based synthetic data. Saves to `samples/data/sentiment_data.csv` by default. Lets anyone run the example without external data.

### Training (`--command train`)
Trains the model on the CSV at `--data-path`. Prints epoch loss, batch timing, and test accuracy. Saves model with `--save`.

### Prediction (`--command predict`)
Interactive REPL: type sentences, get predicted sentiment. Requires a trained model via `--load`.

### Parity (`--command parity`)

Deterministic CPU↔Silk numeric parity oracle (not a demo smoke). Requires `--silk` and an OpenCL device. By default it generates seeded weights/inputs; with `--checkpoint <model.json>` it loads a saved Nivara model and uses that artifact's weights and shapes on both the CPU AutoDiff reference and the Silk classifier. It compares logits (max absolute diff) and argmax predictions. Exits non-zero on mismatch, invalid checkpoint or when Silk/OpenCL is unavailable (no CPU fallback).

```bash
dotnet run -c Release --project samples/NivaraClassifier -- --command parity --silk --mode all --json
```

#### Parity contract

| Dimension | Contract |
|---|---|
| Commands | `--command parity` only; requires `--silk` (no CPU-only mode, no fallback). `--json` adds machine-readable results. |
| Modes | `--mode linear\|conv\|token\|all` (default `all`). With `--checkpoint`, an explicit single mode is required (the artifact contains one model's weights). |
| Knobs | `--precision f32\|bf16\|fp16` (default `f32`); `--quantization none\|int8-block32` (default `none`); `--tolerance` (default `2e-4`); `--num-classes` (default `2`); `--seed` for synthetic weights. All five are rejected outside `parity`; `--lr` belongs to `benchmark`. These are sample-specific names; see `docs/SILK-PARITY.md` for the cross-sample contract. |
| Dtypes | GPU compute/storage: F32, BF16, FP16 (GPU-gated narrow parity tests exist). `int8-block32` is weight-only INT8 block-32 runtime (dequant-on-kernel; F32 activations/gradients/Adam moments; F32 master weights retained and re-quantized after optimizer step) and `.ntcw` bundle storage. Unsupported runtime combos fail loudly (`NotSupportedException`, no silent fallback). There is no `--precision native` alias: native is the `.ntcw` bundle format, not a precision. |
| Artifacts | Synthetic: `source:"synthetic"`, `seed`. Checkpoint: `source:"checkpoint"`, `modelId = nivara-classifier-<first 16 hex of SHA-256>`, full `checkpointSha256`. The id identifies the Nivara JSON model artifact; the tokenizer/vocab is a separate sidecar. |
| Result | JSON: `ok`, `source`, `modelId`/`checkpointSha256`, `precision`, `quantization`, `config`, `results[]` (`mode`, `maxAbsLogitDiff`, `argmaxMismatches`, `pass`). Pass requires `maxAbsLogitDiff <= --tolerance` and zero argmax mismatches for every mode. |
| Gates | CI-safe: `ClassifierCliArgumentTests` (guards) + `SilkParityContractGateTests` (source contract). Device-gated: `Gpu/GpuClassifierCliParityTests` executes the oracle and asserts JSON/exit code (ignored without OpenCL) alongside the `Gpu/GpuText*ClassifierTests` component gates. |

Invalid combinations fail loudly: `parity` without `--silk`, `parity` with `--load-onnx`, unsupported `--precision`/`--quantization` values, INT8 runtime combos, a missing checkpoint, or `--checkpoint` with `--mode all` all exit non-zero with a specific message — no silent fallback.

Supported surface (explicit, #1859/#1973): GPU text classifiers (`GpuTextLinearClassifier`, `GpuTextConvClassifier`, `GpuTokenClassifier`) support **F32/BF16/FP16** precision modes and a versioned native `.ntcw` weight bundle (save/load + narrow ingest). Linear/token have BF16/F16 narrow runtime every-op dispatch (forward/backward/Adam narrow kernels; F32 activations/grads/moments). Conv has BF16/F16 narrow runtime wired (narrow conv/fc/embedding weights, `Conv2dBf16/F16` forward, `Conv2dBackwardInputBf16/F16`, narrow GEMM/Adam). **INT8 block32** is weight-only runtime compute (dequant-on-kernel, block32; F32 activations/gradients/Adam moments; F32 master weights retained and re-quantized after optimizer step) and `.ntcw` bundle storage. Unsupported runtime combos fail loudly (no silent fallback). CPU reference models remain generic `IFloatingPointIeee754<T>` (run as `float` for the parity contract).

### Benchmark (`--command benchmark`)

Measures the sample's CPU and Silk paths on one machine and prints a comparison table. Requires a Release build (Debug builds refuse to measure, because `Nivara.dll` is unoptimised there while `System.Numerics.Tensors` stays ReadyToRun-optimised).

```bash
# CPU only
dotnet run -c Release --project samples/NivaraClassifier -- --benchmark

# CPU vs Silk (needs an OpenCL-capable GPU)
dotnet run -c Release --project samples/NivaraClassifier -- --benchmark --silk

# Conv model, single batch size
dotnet run -c Release --project samples/NivaraClassifier -- --benchmark --silk --mode conv --batch-size 32
```

Protocol (mirrors `tests/Nivara.PerformanceTests/LayaForwardProbe`): 5 calibration iterations, 1 warmup, then 3 timed rounds of ~20 ms each (round length = `ceil(20 ms / per-iteration cost)`, capped at 2000), with the CPU/Silk side that runs first alternating per round so load drift cannot systematically penalise one side. Reports median (primary), min, max, iterations and ops/s. `--batch-size` pins a single value; otherwise the default sweep `{1, 8, 32, 128}` runs.

Legs: `cpu/silk forward`, `cpu/silk predict`, `cpu/silk epoch` (one epoch, `epochs: 1`), `silk construct` (per-instance OpenCL `BuildProgram`) and `silk transfer` (upload `B x E` + download `B x 2` floats, nothing else). One weight set feeds both sides.

#### Measured (linear, defaults: vocab=5000, embed=32, hidden=64, seq=20, 1000 rows, seed 42, Intel Iris Xe iGPU)

| batch | cpu forward | silk forward | cpu predict | silk predict | cpu epoch | silk epoch | transfer/forward |
|------:|------------:|-------------:|------------:|-------------:|----------:|-----------:|-----------------:|
| 1 | 20.4 us | 97.5 us | 19.5 us | 96.0 us | 1586 ms | 1737 ms | 1.7 % |
| 8 | 40.3 us | 141.4 us | 37.5 us | 141.9 us | 224 ms | 178 ms | 1.9 % |
| 32 | 73.4 us | 171.5 us | 86.5 us | 158.2 us | 37.5 ms | 54.2 ms | 1.2 % |
| 128 | 428.8 us | 255.0 us | 523.1 us | 399.4 us | 23.6 ms | 27.0 ms | 0.9 % |

Silk/cput ratio (median): forward 4.78x / 3.51x / 2.34x / 0.59x; predict 4.92x / 3.78x / 1.83x / 0.76x; epoch 1.10x / 0.79x / 1.44x / 1.15x (batch 1 / 8 / 32 / 128). `silk construct`: runtime 0.20 s, classifier 0.02 s. `silk transfer` stays under 2 % of the Silk forward cost at every batch, so host/device traffic is not the bottleneck -- the fixed per-call OpenCL dispatch overhead is.

The run also prints an `=== End-to-end (full train + predict all) ===` block: total training time for `--epochs` epochs and total predict-all time, for CPU and (if `--silk`) Silk. This is the closest thing to an actual-use-case number; the per-batch table above is the micro-benchmark.

#### When Silk makes sense (measured, device-specific)

- **Do not enable Silk for `linear` at batch < 128.** At batch 1-32 every measured forward/predict is 2-5x slower than CPU, and epoch times are within noise or worse. The per-call dispatch cost (~100 us) dwarfs the work.
- **Silk becomes worth it for `linear` at batch >= 128**, where forward/predict finally beat CPU (0.59x / 0.76x) because the two device GEMMs amortise the dispatch. Epoch is still ~1.15x, so for training the win is marginal -- prefer CPU unless inference throughput at large batch is the goal.
- **`conv` is a different story**: Silk beats CPU on every measured leg from batch 8 upward (forward 0.46x at batch 8, 0.23x at batch 32, 0.24x at batch 128; epoch 0.26x / 0.14x / 0.11x), because the device-side conv + fused Adam work dominates the dispatch cost. Enable Silk for `conv` whenever an OpenCL device is present.
- **Short-lived processes**: `silk construct` costs ~0.2 s (dominated by the runtime's `BuildProgram`). A process that does a handful of inferences never recovers that; only enable Silk for long-running services or batch jobs.
- **No OpenCL device**: the runtime constructor throws `InvalidOperationException`. Explicit `--silk` (train/predict/benchmark/parity) reports the error and exits 1 (no silent CPU fallback); run without `--silk` for the CPU path.
- **Choosing Silk**: CPU is the default — opt in with `--silk`. The figures above are Intel Iris Xe iGPU measurements (device-specific); re-run `--benchmark [--silk]` on your hardware. As a rule of thumb, use the table: `conv` benefits from Silk at batch >= 8, `linear` inference starts to win around batch >= 128 (training is marginal), and short-lived processes do not recover the ~0.2 s `BuildProgram` cost.

## Architecture

```
NivaraClassifier/
├── Program.cs              # CLI entry, all commands, parity oracle, wizard, persistence
├── Benchmark.cs            # CPU↔Silk benchmark harness (--command benchmark)
├── DataGenerator.cs        # Synthetic sentiment CSV generator
├── NivaraClassifier.csproj # References Nivara core, Nivara.Extensions, Nivara.Samples
└── README.md
```

> **Note:** `TextClassifierModel<T>` and `TextTokenizer` are public core types in `src/Nivara/AutoDiff/Nn/`. `ConvTextClassifierModel<T>` and `TokenClassifierModel<T>` live in `samples/Nivara.Samples/`, as do `FrameBuilder` and `BenchStats`.

### Model architecture

**`--mode linear` (default):**

```
Input: [batch, seqLen] token IDs (integer)
    │
    ▼
Embedding(vocabSize, embedDim)          → [batch, seqLen, embedDim]
    │
    ▼
MeanPool over seqLen dimension          → [batch, embedDim]
    │
    ▼
Linear(embedDim → hiddenDim) → ReLU    → [batch, hiddenDim]
    │
    ▼
Linear(hiddenDim → numClasses)          → [batch, numClasses] logits
```

**`--mode conv`:**

Multi-branch TextCNN (Kim 2014 pattern) using three parallel Conv1d filters with different kernel sizes (3, 5, 7) for n-gram feature extraction:

```
Input: [batch, seqLen] token IDs
    │
    ▼
Embedding(vocabSize, embedDim)          → [batch, seqLen, embedDim]
    │ (reshape to [batch, embedDim, seqLen])
    ├─→ Conv1d(embedDim, 64, k=3) → ReLU → [batch, 64, seqLen]
    ├─→ Conv1d(embedDim, 64, k=5) → ReLU → [batch, 64, seqLen]
    └─→ Conv1d(embedDim, 64, k=7) → ReLU → [batch, 64, seqLen]
    │ (flatten each, concat)
    ▼
Concat → [batch, 64 × 3 × seqLen]
    │
    ▼
Linear → ReLU → Dropout → Linear       → [batch, numClasses] logits
```

This architecture demonstrates `Conv1d<T>`, `TransposeAxes`, and `Concat` for text classification.

### TextTokenizer

A reusable word-level tokenizer with:
- Vocabulary building from training documents (min-freq filtering, max-vocab truncation)
- Special tokens: BOS, EOS, UNK, PAD
- `Encode(string) → int[]` with optional fixed-length padding/truncation
- `Decode(int[]) → string` for round-trip verification
- Save/load vocab mapping for deployment
- Lifecycle: created from training data, frozen for inference

### Data pipeline

1. Generate or load a CSV with `text` and `label` columns
2. Build vocab via `TextTokenizer.FromDocuments(docs)`
3. Tokenize all texts to fixed-length integer sequences
4. Create `NivaraFrame` with token position columns (`tok_0`, `tok_1`, ...) + `label` column
5. `TensorDataset<float>` wraps the frame for batched training
6. `DataLoader<float>` handles shuffling and batching

### Synthetic data generation

Templates with positive/negative patterns, fill nouns and activities from pools, optional adverb modifiers. Pool is large enough to prevent template memorization — the model must learn word associations.

## Nivara APIs demonstrated

| API | Where | Purpose |
|-----|-------|---------|
| `Module<T>` | `TextClassifierModel<T>` (core), `ConvTextClassifierModel<T>` (`Nivara.Samples`) | Model base class with parameter registration |
| `Embedding<T>` | `TextClassifierModel<T>` (core), `ConvTextClassifierModel<T>` (`Nivara.Samples`) | Learned word embeddings (first-class layer) |
| `Conv1d<T>` | `ConvTextClassifierModel<T>` (`Nivara.Samples`) (`--mode conv`) | 1D convolution for n-gram feature extraction |
| `Linear<T>` | `TextClassifierModel<T>` (core), `ConvTextClassifierModel<T>` (`Nivara.Samples`) | Fully connected layers |
| `Dropout<T>` | `ConvTextClassifierModel<T>` (`Nivara.Samples`) (`--mode conv`) | Regularization between FC layers |
| `ReverseGradOperations.Relu` | `TextClassifierModel<T>` (core), `ConvTextClassifierModel<T>` (`Nivara.Samples`) | Non-linearity |
| `ReverseGradOperations.MeanPool` | `TextClassifierModel<T>` (core) (`--mode linear`) | Sequence pooling `[B,L,D]` → `[B,D]` |
| `ReverseGradOperations.TransposeAxes` | `ConvTextClassifierModel<T>` (`Nivara.Samples`) (`--mode conv`) | Reshape embedding `[B,L,D]` → `[B,D,L]` for Conv1d |
| `ReverseGradOperations.Concat` | `ConvTextClassifierModel<T>` (`Nivara.Samples`) (`--mode conv`) | Concatenate multi-branch conv outputs |
| `CrossEntropyLoss<T>` | `Program.cs` | Classification loss with integer labels |
| `Adam<T>` | `Program.cs` | Optimizer |
| `TrainingLoop<T>` | `Program.cs` | Training orchestration |
| `DataLoader<T>` | `Program.cs` | Batched data loading |
| `TensorDataset<T>` | `Program.cs` | Frame-backed dataset |
| `ModelSerializer.Save/Load` | `Program.cs` | JSON model persistence |
| `OnnxExporter.Export<T>` | `Program.cs` (`train`, `onnx-compare`) | Export Nivara modules to `.onnx` |
| `NivaraColumn<T>.Create` | `Program.cs` (accuracy via `NivaraMetrics.ConfusionMatrixFrame`) | Null-free tensor creation at metrics boundary |

## Requirements

- .NET 11 SDK
- Nivara core library (`src/Nivara/Nivara.csproj`)
- For `--silk`: an OpenCL-capable GPU (Intel/AMD iGPU preferred) with an in-box OpenCL driver (see `docs/SILK.md`)
- Nivara.Extensions (`src/Nivara.Extensions/Nivara.Extensions.csproj`, for ONNX export)
- `Microsoft.ML.OnnxRuntime` 1.31.0 (for `--load-onnx` / `onnx-compare`)

## Library gaps this example exposed and resolved

NivaraClassifier drove several core library additions and fixes. The original spec identified these gaps; most were resolved during earlier example development.

| Gap | Problem | Resolution |
|-----|---------|------------|
| **Embedding\<T\> not a Module\<T\>** | Embedding wasn't a Module — no StateDict, no Train/Eval, no Dispose lifecycle. | `Embedding<T>` now extends `Module<T>` (resolved during NivaraGpt development). |
| **No batched Embedding Forward** | Single-token `Forward(int)` only. Classifier needs batch `[B, L]` → `[B, L, D]`. | `Embedding<T>.Forward(ReverseGradTensor<T>)` handles batched input via one-hot + MatMul (resolved during NivaraGpt development). |
| **No integer-label CrossEntropyLoss** | `CrossEntropyLoss<T>` required one-hot targets. | `Forward(logits, int[])` overload added — builds one-hot internally (resolved during NivaraGpt development). |
| **No word-level tokenizer** | Only char-level tokenizer existed (MicroGpt). | `TextTokenizer` added to the core library (`src/Nivara/AutoDiff/Nn/`). |
| **No document classifier module** | Simplest classifier requires composing Embedding → MeanPool → Linear manually. | `TextClassifierModel<T>` added to the core library (`src/Nivara/AutoDiff/Nn/`). Reusable for any document classification task. |
| **No MeanPool operation** | No built-in mean-over-dimension reduction for `[B, L, D]` → `[B, D]`. | `ReverseGradOperations.MeanPool<T>` added to core with full autograd backward support. |
| **ONNX export missing graph ops** | `IOnnxExportContext<T>` had no emitters for sequence reductions or reshaping, so the classifier could not be exported. | Added `TransposeAxes`, `Reshape`, `Concat`, and `ReduceMean` emitters to `src/Nivara.Extensions/Onnx/OnnxExporter.cs`. |
| **ORT lacks double Conv on CPU** | `Conv` nodes exported as `double` failed to load in ONNX Runtime on CPU (`Conv(11)` not implemented). | Classifier sample switched its model/compute dtype to `float`, where ORT Conv is supported; export parity stays within 1e-4. |

### Library additions from this example

| New API | Location | Purpose |
|---------|----------|---------|
| `ReverseGradOperations.MeanPool<T>` | `src/Nivara/AutoDiff/Operations/ReverseGradOperations.cs` | Core autograd mean-pooling with backward gradient distribution |
| `TextClassifierModel<T>.ExportToOnnx` | `src/Nivara/AutoDiff/Nn/TextClassifierModel.cs` | Exports linear classifier through ONNX `Gather/ReduceMean/Gemm` |
| `ConvTextClassifierModel<T>.ExportToOnnx` | `samples/Nivara.Samples/ConvTextClassifierModel.cs` | Exports conv TextCNN through ONNX `Gather/Transpose/Conv/Reshape/Concat/Gemm` |
| `TextTokenizer` | `src/Nivara/AutoDiff/Nn/TextTokenizer.cs` | Word-level tokenizer with vocab, encode/decode, special tokens. Shared with other samples. |

### Core library performance considerations

- **Embedding forward** uses `Parallel.For` + `TensorPrimitives.Dot` for MatMul (SIMD-accelerated)
- **MeanPool** uses scalar sum + divide over sequence dimension — could benefit from `TensorPrimitives.Sum` for SIMD acceleration on large embeddings
- **TensorDataset.BuildTensor** rents from `ArrayPool<T>` to minimize allocation overhead
- **AccumulateGradient fast path** (from NivaraChess optimizations) benefits all autograd operations in this example

## What works better where (CPU vs Silk)

- **CPU (default):** portable reference path for all classifier commands. Start here; it works everywhere.
- **Silk (`--silk`, opt-in):** explicit OpenCL device path for supported linear/conv train/predict/benchmark/onnx-compare flows. Fails loudly if OpenCL is unavailable (no silent CPU fallback, no auto-selection).
- **How to choose:** use CPU for portability/CI/baseline correctness. Use `--silk` when you want to exercise the GPU backend on a machine with a working OpenCL driver and compare with the same command shape. The user decides the gear; the sample does not auto-switch.

## Performance

| Operation | Expected time | Notes |
|-----------|--------------|-------|
| Data generation | <1s | 1000 samples, template-based |
| Tokenizer build | <1s | Vocabulary from 1000 documents |
| Training (10 epochs) | ~1-2s | Batch size 32, 1000 samples. Embedding + MLP is lightweight. |
| Training (20 epochs) | ~1.5s | Reaches 100% test accuracy on synthetic data |
| Inference | <1ms | Single text classification |

## Limitations

- **Fixed sequence length** — all texts are padded/truncated to `seqLen`. Short texts are padded with PAD tokens; long texts are truncated. Variable-length handling would require a custom `Dataset<T>`.
- **Word-level tokenization** — no subword (BPE/WordPiece) support. Out-of-vocabulary words map to UNK. Sufficient for synthetic data; real-world use would benefit from subword tokenization.
- **Simple MLP head** — no attention, no transformer blocks. This is intentional: the example focuses on the Embedding + DataLoader + TrainingLoop pipeline, not architectural complexity.
- **No pre-trained embeddings** — embeddings are learned from scratch. Loading GloVe/Word2Vec would require file parsing and weight injection logic.
- **Single-threaded data generation** — the synthetic data generator runs sequentially. Not a bottleneck at typical sample counts.
- **Binary output only** — `train` and `predict` hard-code 2 classes (label 1 = POSITIVE). `--num-classes` is consumed by `parity` only.
- **Checkpoint stores tensors, not model metadata** — the model class (`--mode`) and `--max-seq-len` are not saved. `--checkpoint` parity infers vocab/embedding/hidden/class counts from tensor shapes and needs an explicit `--mode` plus a matching `--max-seq-len`; `--command predict` still needs flags matching training, alongside the `.vocab.json` sidecar.
- **Flags are command-scoped and rejected elsewhere** — `--num-classes`, `--precision`, `--quantization`, `--tolerance` and `--json` belong to `parity`; `--lr` belongs to `benchmark`; `--checkpoint` belongs to `parity`. Supplying one outside its owner exits 2 with a named guard rather than being silently ignored.
- **`--mode token` is `parity`-only** — `train` and `predict` currently fall back to `linear` for that value.

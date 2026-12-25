# ModernBERT-large (answerdotai/ModernBERT-large)

## Model overview

The **first encoder that is not BERT-shaped**: 28 layers, 1024 hidden, 16 heads (head_dim 64), 2624 intermediate, 8192 max positions, 394.8M parameters (1510 MB F32). Ten layers attend globally and eighteen use a **bidirectional sliding window** — 10 full + 18 sliding for `global_attn_every_n_layers = 3` (layer `i` is global when `i % 3 == 0`).

> The checkpoint file holds **173** tensors but the encoder binds only **170**. The other three — `head.dense.weight` (1,048,576), `head.norm.weight` (1,024) and `decoder.bias` (50,368) — are an MLM head that `ModernBertModel` never instantiates. Summing the whole file gives 395,881,664, which is 1,099,968 more than the encoder; the encoder's own 394,781,696 is the number that matches `sum(p.numel() for p in model.parameters())` exactly. (Likewise `decoder.weight` is tied to the token embedding and counted once.)

## Architecture

- **Pre-norm, not Post-LN**: every sub-layer is `x = x + f(LayerNorm(x))`. Layer 0's `attn_norm` is an `Identity` in HF and has **no checkpoint entry**, so the loader leaves it null.
- **No QK-norm and no layer scale.** The checkpoint has 6 tensors per layer (5 at layer 0) and 170 encoder tensors total — no per-head learnable scale, unlike Gemma-style models. `decoder.weight` is tied to the token embedding.
- **Bias-free LayerNorm and MLP/attention projections** (`norm_bias`, `mlp_bias`, `attention_bias` all false). The norms are constructed with `LayerNorm<T>(..., bias: false)`, so no beta is registered and an optimizer cannot drift one off zero. The projections use `Linear<T>(..., bias: false)`.
- **Fused QKV**: `Wqkv` is one `[3072, 1024]` matrix split into three **contiguous** row blocks (q, k, v) by `StateDictLoader.LoadLinearSlice`.
- **GeGLU with the halves the *other way round* from the names.** `modeling_modernbert.py:89-91` is `input, gate = Wi(x).chunk(2, dim=-1)` then `act(input) * gate`. The **first** row block gets the GELU (`mlp.inputProj`) and the second stays linear (`mlp.gateProj`) — the opposite of what HF's variable naming suggests. Building it the other way is the single hardest bug in this port: it produces a plausible forward pass at **cosine 0.82** at layer 0.
- **Per-layer-type RoPE**: `global_rope_theta = 160000` on full layers, `local_rope_theta = 10000` on sliding ones, applied as HF's `rotate_half` (interleaved-half split, not the GPT-NeoX permute-and-halve variant). Newer checkpoints that ship `rope_parameters` per layer type are also read.
- **Bidirectional band mask fused with right padding.** The reference helper `ModernBertMasks.Build` materialises this as a dense `[L, L]` additive tensor of 0 / `-inf`: `abs(q - kv) <= local_attention / 2` (the `+1` in `ModernBertAttention.__init__` is flash-attention window semantics and must *not* be applied) **and** `kv < validLength`, capped at `ModernBertMasks.MaxDenseLength` (2048) for that helper alone. The CPU attention path no longer builds this tensor (#476): it carries `band` and `validLength` as metadata bounds inside the kernel, so it is not limited by that cap and can run up to the model's position limit. **Two** such masks *were* built per forward before #476 — one global, one sliding (`ModernBertModel.cs::ForwardFused`), outside the layer loop — at 67M elements *each* (268 MB in F32 apiece, **537 MB for the pair**) at the model's 8192-token context. The GPU path has carried the band inside the kernel since #447 and materialises no `[L, L]` mask at all. "Score masking only" would *not* have lifted the cap, since the cost is the allocation; only an option that never builds `[L, L]` does. The CPU-side work is a feasibility fix, not a speed one: attention is 2.1%/4.1% of CPU attn+GEMM MACs at L=128/256, a 0.9% ceiling at L=128, so the measured timings should be read as "no regression", not as a speedup.
- **Tokenizer**: the checkpoint ships **only** `tokenizer.json` (inline `model.vocab` + `model.merges`), loaded through `Gpt2BpeTokenizer.LoadFromTokenizerJson`, which derives NFC from the file's `normalizer` block.
- **Footprint**: 1510.2 MB of F32 weights → ~1.5 GB resident after load, 2.5–3 GB peak managed heap. The safetensors parse is ~2.7 s and binding the weights into modules another ~10.7 s, so a cold `benchmark` run is dominated by load — more than twice a seq-128 forward (2.59 s). This is the largest model in the sample by a wide margin and the only one where load time is a meaningful share of the wall clock.

Nivara modules used: `ModernBertEncoder<T>` / `ModernBertLayer<T>` / `ModernBertAttention<T>` / `ModernBertMlp<T>` (all new, in `Nivara.Samples`), `Embedding<T>`, `LayerNorm<T>`, `Linear<T>`, `ReverseGradOperations.Gelu`, `ReverseGradOperations.Softmax`, `ReverseGradOperations.MatMul`.

## How this model improved the library

Two pre-existing core bugs were found and fixed, both now regression-tested:

1. **`Gpt2BpeTokenizer` ran the GPT-2 pre-tokenizer pattern over the byte-mapped string instead of the raw text.** Byte level maps a space to `Ġ` (U+0120), which `\p{L}` classifies as a letter, so the space joined the following word: `" 2026"` came out as `Ġ` + `2026` instead of HF's `Ġ20` + `26`. The four pre-existing tokenizer tests all used letter-only text, which cannot distinguish the two orders.

2. **`GradKernels` returned `NaN` for a fully-masked softmax row.** ModernBERT's sliding window leaves rows at or past `validLength + window` with no visible key, so the row max is `-inf` and `x - max` is `NaN` — and because the mask is applied as an **add**, `NaN + (-inf) = NaN` meant the poisoned row escaped suppression in the next layer and took every other query row with it. The kernels now clamp a row whose max is exactly `-inf` to zeros, which is the one case PyTorch's `_safe_softmax` (what `scaled_dot_product_attention` uses) clamps too. The test is deliberately `max == -inf` and not `!max.IsFinite`: a `NaN` or `+inf` row max means the model already diverged, PyTorch propagates both to `NaN`, and zeroing them would delete the most useful diagnostic a diverging run produces. The residual gap — a `NaN` already present in q/k/v was still not suppressed, because `NaN + (-inf) = NaN` — was filed as #448 and is now **closed**: `AttentionKernels<T>.ApplyMask` *assigns* `-inf` to a suppressed cell rather than summing into it, which discards the bad value instead of combining with it, so neither a `NaN` nor a `+inf` score can escape the mask. Only the `-inf` cell is a suppression signal — a `NaN` or `+inf` mask cell stays additive (PyTorch parity for a non-finite *mask* is unchanged) and a finite `finfo.min` fill keeps its magnitude (so a fully-masked row still collapses to one constant).

## Fine-tuning (head-only, frozen encoder)

ModernBERT is inference-only as an encoder, but a small classification head can be
trained on top of its frozen `[CLS]` representation without retraining the
~395M-parameter backbone:

- `ModernBertClassificationHead<TModel, TWeight>` (`Nivara.Samples`) — `Linear(hidden, hidden) + ReLU + Linear(hidden, numClasses)` on the `[CLS]` row.
- `ModernBertHeadTraining.Train<TModel,TWeight>` (CPU) — runs frozen encoder inference (honoring encoder dtype/`--precision` when used through NivaraInference), precomputes `[CLS]` features as F32, then trains only the F32 head with Adam + cross-entropy, exporting + reloading the head weights.
- `SilkModernBertHeadTrainer` (Silk/OpenCL, F32) — device-side counterpart.

CLI entry points (see the [NivaraInference README](../samples/NivaraInference/README.md)):

```bash
dotnet run --project samples/NivaraInference -c Release -- modernbert train-head          # CPU
dotnet run --project samples/NivaraInference -c Release -- modernbert --silk train-head    # OpenCL
```

Encoder weights stay frozen by construction (only head params are in the optimizer);
the showcase asserts the encoder is byte-identical before/after. The trained head
remains F32; encoder inference can honor the selected NivaraInference precision/device
switch. Partial encoder unfreezing is out of scope for now.

**Training parity decision (#1568, updated by #1581/#1583):** this workflow is recorded as
`Supported (best-effort / documented limits)` in [`docs/SILK-PARITY.md`](SILK-PARITY.md).
Dedicated GPU-gated tests exist in `tests/Nivara.Tests/Gpu/SilkModernBertHeadTrainerTests.cs`
(forward logits parity vs CPU `ModernBertClassificationHead`, backward+Adam+export reload smoke,
and one-step training parity vs a CPU GeluExact reference with stated tolerance). The Silk trainer
now uses `SilkLauncher.GeluBackward` for exact GELU backward (#1583). Do not treat this as blanket
release certification; follow #1569 for remaining evidence/boundary work.

## Library features used

| Capability | Where exercised |
|---|---|
| `ModernBertEncoder<T>` / `ModernBertLayer<T>` | 28 pre-norm layers, embed → blocks → final norm |
| `ModernBertMasks.Build` (banded bidirectional + padding, reference helper only) | 10 full layers (`band = -1`) and 18 sliding layers (`band = 64`); the CPU path carries these as metadata bounds since #476 |
| `ModernBertConfig.LayerTypes` derivation | `global_attn_every_n_layers = 3` → 10 full + 18 sliding; also reads explicit `layer_types` + `rope_parameters` |
| Per-layer-type RoPE (`RopeThetaFull` 160000 / `RopeThetaSliding` 10000) | Q/K rotary, `rotate_half` split |
| `StateDictLoader.LoadLinearSlice` | Fused `Wqkv` → q/k/v row thirds; fused `Wi` → `inputProj`/`gateProj` halves (activated half is the *first*) |
| `ModernBertEncoder<T>.LoadWeights` prefix parameter | `model.` (stock HF) and `encoder.` (Laya's nested copy) off one loader |
| `Gpt2BpeTokenizer.LoadFromTokenizerJson` (NFC derived from file) | Checkpoint ships only `tokenizer.json`; 128/128 token ids match the HF fixture |
| `GradKernels` safe-softmax clamp | Fully-masked sliding-window rows return zeros instead of `NaN` (regression-tested) |
| `Embedding<T>` | Token embeddings |
| `LayerNorm<T>` | Pre-norm layers |
| `Linear<T>` | QKV, attention output, MLP projections |
| `ReverseGradOperations.Gelu` | GeGLU activation |
| `ReverseGradOperations.Softmax` | Attention |
| `ReverseGradOperations.MatMul` | All projections |

## Verification

`--inference-compare modernbert` PASSED against HuggingFace 5.14.1 (`attn_implementation: "sdpa"`), 128 padded positions / 26 valid: **128/128 token ids identical**, `maxAbs 1.62e-5`, `meanAbs 9.22e-7`, `maxRel 6.09e-4`, **cosine 1.0000000000**, 0 non-finite values on either side in both the valid and padding regions (gate bound `|diff| <= 1e-3·(1 + |ref|)`).

Re-run after the encoder norms switched from an unloaded zero Beta to `LayerNorm<T>(..., bias: false)`. The gate reproduced that baseline at the reported precision: printed max abs diff `0.00001621`, mean abs diff `0.0000009215`, max rel diff `0.00060944`, cosine `1.0000000000`. The zero-Beta emulation and the real bias-free norm agree.

`--inference-compare-diag modernbert` matches at every stage from embeddings through layer 26 (cosine 1.000000, max|diff| ≤ 5.9e-3); the raw layer-27 output is absmax 25730.7 vs HF 25741.3 (0.04%), and the final norm is back to `max|diff| 1.6e-5`.

## Performance

Release benchmark (last reading) — v1.5.8 evidence (`release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED). PyTorch reference is FRESH in v1.5.8 (`pytorch-modernbert.txt`: seq 128 median 212.4 ms, min 205.1 ms; seq 256 median 366.4 ms, min 357.0 ms; 26 valid tokens, 28 layers). Nivara CPU/BLAS/Silk ModernBERT rows were **not rerun** in v1.5.8 (no modernbert capture in `nivarainference-cpu.txt`; inference-silk/blas carried from v1.5.7 baseline contain no modernbert rows) — Nivara rows below remain carried from v1.5.5 with explicit provenance. No cross-session/cross-machine ratios. v1.5.9 did not rerun this measurement. The same artefacts were copied to `release/v1.5.9/`. No v1.5.9 ratio was computed.

- Machine/session (v1.5.8 PyTorch fresh artefact): Windows-11-10.0.26300-SP0, Python/torch per artefact environment; host=Thinkpad (manifest). See `release/v1.5.8/pytorch-modernbert.txt`.
- Carried Nivara rows (v1.5.5): Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0, Windows 11; Silk on `Intel(R) Graphics` OpenCL (driver version not recorded in that capture).

<!--hidden-start:modernbert-perf-->
| Model | Input | PyTorch CPU (fresh v1.5.8) | Nivara CPU | Nivara BLAS | Nivara GPU (Silk) | Notes |
|---|---|---:|---:|---:|---:|---|
| ModernBERT-large | 128 tokens | 212.4 ms median (min 205.1) | 2300.0 ms (carried v1.5.5) | 1145.6 ms (4t 1bt, carried v1.5.5) | 224.4 ms (carried v1.5.5) | PyTorch fresh v1.5.8; Nivara rows carried (not rerun v1.5.8). No cross-session ratio. |
| ModernBERT-large | 256 tokens | 366.4 ms median (min 357.0) | 2243.0 ms (carried v1.5.5) | 1931.4 ms (4t 1bt, carried v1.5.5) | - | PyTorch fresh v1.5.8; Nivara CPU/BLAS carried v1.5.5; no Silk seq=256 capture. |
| ModernBERT-large | 512 tokens | - | - | - | 948.7 ms (carried v1.5.5) | Not rerun in v1.5.8. |
| ModernBERT-large | 2048 tokens | - | - | - | 8689.3 ms (carried v1.5.5) | Not rerun in v1.5.8. |
| ModernBERT-large | 4096 tokens | - | - | - | 27871.8 ms (carried v1.5.5) | Not rerun in v1.5.8. |
<!--hidden-end:modernbert-perf-->

For the full cross-model table (including carried PyTorch/slowdown provenance) see the [NivaraInference README](../samples/NivaraInference/README.md#performance-benchmarks).

### Earlier local comparison (historical, not v1.5.5 release capture)

| Input | PyTorch | Nivara | Slowdown |
|-------|---------|--------|----------|
| 128 tokens | 287.3 ms | 1249.8 ms | ~4.3× |
| 256 tokens | 504.0 ms | 1922.4 ms | ~3.8× |

Cold load (safetensors parse 1.85 s + weight load 4.85 s = 6.7 s) dominates short runs — ~5.4× a seq-128 forward. Nivara: 20.8 tok/s at seq 128, 13.5 tok/s at seq 256, ~44.6 and ~68.7 ms/layer. Each row is 1 warmup + 3 timed passes, median reported. `--seq N[,N...]` picks the lengths (and `--warmup N` / `--iters N` the pass counts) on both C# benchmark paths, and `Python/modernbert_benchmark.py` takes the same `--seq`; the defaults are the tables above. The PyTorch side of the comparison uses 3 warmup passes, not 1 — `--warmup 3` matches it.

#476/#642 removed the dense `[L, L]` mask allocation from the CPU path; the attention kernel now carries `band` and `validLength` as metadata bounds. The expected gain is bounded by a 0.9% ceiling at L=128 (attention is 2.1%/4.1% of attn+GEMM MACs at L=128/256), so the rows above should be read as "no regression", not as a speedup. The CPU path now has no dense-mask cap and runs up to the model's position limit.

## Native loading (Laya)

`ModernBertLayer.ForwardFused` is now `TWeight`-generic: weights are read through `ParamSpan`/`ModelSpan` (no widening) and the seven projections use `GradKernels.MixedMatMulTransposedB<TModel, TWeight>`, so F32 compute over F16/BF16 storage widens in-register. `ModernBertEncoder.Forward` gathers embedding rows in the storage dtype via `Embedding.GatherRows`. See issue #1218.

## GPU path

`ModernBertGpuRunner` was originally the GPU runner (issue #449; backend removed in 1.5.0). `modernbert --silk` is the same contract on the hand-authored OpenCL backend: F32 only, modes `default` / `benchmark`, the band inside the kernel, and the same 4096 benchmark lengths. Detail is [SILK.md §13a](SILK.md). The first GPU runner that shares no structure with DistilBERT or MiniLM: rotary instead of learned positions, gated FFN, pre-norm, and per-layer attention geometry. The Silk-vs-CPU compare (`InferenceCompare.ModernBertCompareGpu`, an entry point rather than a CLI mode — see [SILK.md](SILK.md)) passes (AC, 2026-10-13) at maxAbs 2.861E-005 / maxRel 5.577E-004 / cosine 1.0000001 — the same figures as the ILGPU gate.

The gate is GPU-vs-CPU in-process (no PyTorch fixture needed). Fixture seqLen 128, 26 valid positions:

| region | maxAbs | maxRel | cosine | violations |
|---|---|---|---|---|
| valid | **2.861E-005** | 5.577E-004 | 1.0000001 | 0 |
| padding | 6.866E-004 | 4.867E-003 | — | 0 |

Benchmark rows scale with sequence length: the #449-session ILGPU rows read 128 → 400 ms, 512 → 2.30 s, 2048 → 19.6 s, 4096 → 63.0 s. The same-session **Silk-vs-ILGPU A/B** (AC, 2026-10-13, both backends, 1 warmup + 3 timed median) reads 128 → 341.6 vs 343.8 ms, 512 → 1533.8 vs 1402.0 ms, 2048 → 13.40 vs 10.84 s, 4096 → 43.55 vs 32.71 s — Silk at parity at 128 and ~25% ahead at 4096; the ratio is the comparable quantity, not a cross-session absolute. The historical GPU benchmark defaulted to exactly those four lengths (backend removed in 1.5.0; the live command is `modernbert --silk benchmark`) — the 4096 row that the CPU path cannot reach is now one flag away rather than a source edit.

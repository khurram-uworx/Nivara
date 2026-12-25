# Laya (convaiinnovations/laya) — decision head on ModernBERT-large

Status: **Implemented and gated on both CPU and GPU.** The decision head runs on both backends, and each is gated against something stronger than itself: the CPU compare gate (`--inference-compare laya`) pins the CPU path to the `laya==0.3.20` wheel, and the ILGPU backend (the first GPU path, removed in 1.5.0 and replaced by `--silk`) pinned the GPU path to that already-pinned CPU head. Landed as two issues — #460 (CPU, 2026-09-27, `khurram/laya`) and #462 (GPU, 2026-09-29, `khurram/462`) — but read this as one implementation and one reflection, not as stages. See [GPU path](#gpu-path) for the accelerator half.

This is a reflection of what we built and what we learned while porting Laya's typed decision head onto the ModernBERT encoder that #449 already runs. It is *not* a usage guide (that lives in [`samples/NivaraInference/README.md`](../samples/NivaraInference/README.md)) and *not* a roadmap.

Related: the encoder's GPU reflection in [MODERNBERT.md](MODERNBERT.md) and the acceleration overview in [ACCELERATION.md](ACCELERATION.md); the backend probe is in the inference sample's README.

## Where Laya fits: the MEAI decision-model ecosystem

Laya is not served by a text-completion API. It is a **decision model**: the caller declares its
questions up front — a choice, a yes/no, a score — and the server returns a typed answer with a
confidence for each, rather than free-form text. In .NET this maps to Microsoft.Extensions.AI
`IDecisionClient` (MEAI001): a provider-neutral decision contract, the same role `IChatClient`
plays for text models. (The same problem space is also served by the TypeSafe "System One" wire
protocol and Azure OpenAI Decisions.)

The engines, the `decision` demo's command line, and how to time one engine against another are in
[docs/DECISION-MODELS.md](DECISION-MODELS.md).

The sample exposes Laya in-process through the `decision nivara` engine (see
[docs/DECISION-MODELS.md](DECISION-MODELS.md)): `NivaraLayaDecisionClient` implements
`IDecisionClient` and reuses `LayaPromptBuilder`, `SilkLayaSession`/`ILayaGpuSession`, and
`LayaCalibration` instead of an HTTP hop.

## Model overview

A ModernBERT-large encoder — the same architecture as [docs/MODERNBERT.md](MODERNBERT.md), nested under the `encoder.` prefix — plus a typed decision head. The checkpoint is **842.6 MB of F16** (206 tensors, 421,293,830 parameters). A bare `laya` run now keeps those F16 weights resident and computes in F32 (native default, ~843 MB instead of ~1.69 GB); `--precision f32` still widens everything to F32 at load.

- **Encoder**: ModernBERT-large (28 layers, d=1024, fused input|gate `Wi`=5248, ffn=2624), loaded under the `encoder.` prefix via `ModernBertEncoder<T>.LoadWeights`
- **Head**: 2 pre-norm layers (`nn.TransformerEncoderLayer` defaults: biased LayerNorm eps 1e-5, biased fused QKV, **ReLU** feed-forward at `4 * d`, no final norm, no positional encoding). The scorer and the act head use exact-erf GELU. The two defaults disagree, and the shapes do not say which is which.
- **Attention**: the reused `BertSelfAttention<T>`. No second attention module. The checkpoint's `in_proj_weight` / `in_proj_bias` (underscore, not dot) are sliced at load by `StateDictLoader.LoadFusedLinearSlice`.
- **Type embedding** added to every position, then the head, then a gather at the `[MASK]` marker of each option. `nhead = max(1, d / 64)` — 16 heads of 64 at the shipped width.
- **Temperature is not in the head.** The checkpoint's `temperature [3]` buffer is loaded and not applied. `LayaCalibration` looks up the bucket table, falls back to the per-type value, and clamps to `[0.5, 5.0]`. `choice:11+` ships at 0.1006 and clamps to 0.5; the sample prints the raw value. On the native (F16 storage) path the F32 `temperature [3]` buffer is narrowed to `Half` (and re-widened to F32 in `LayaDecisionHead`), so the printed raw value differs from the checkpoint by ~1e-4 relative (e.g. 0.1006); the clamped result is unchanged.
- **`act_head` is reproduced and is not a signal on the shipped checkpoint.** It reads ~1.0 regardless of input there (upstream NandhaKishorM/laya#185). The sample prints that caveat next to the number. Gate on `answer_confidence`, not on it, and not on the uncalibrated entropy `confidence`. A trained adaptive act head (issue #1205) is a separate artifact: by default its `ForwardActLogits` path detaches the pooled row and trains only `actInput`/`actOut` on frozen features. An opt-in joint representation (`detachSharedRepresentation: false`, issue #1260) keeps the pooled row attached so action gradients also flow into `typeEmb` and head layers; act features remain host-computed/detached and the scorer is not reached through the act path. `AdaptiveTraining.UpdateJoint`/`TrainJointAndCompare` apply loss-weighted choice+action updates over the union of choice and act parameters. Only a trained/calibrated artifact may be gated on for routing.
- **The reported choice is the option key**, not the rendered `"key: description"`.
- **Verification**: `--inference-compare laya` against the wheel, not a transcription. Prompt ids and markers byte-exact on the four fixture questions; marker logits max |diff| 1.3e-5 (`choice2`) and 2e-6 on the other three; typed decision and temperature bucket match, including the clamp. Bound `|diff| <= 1e-3·(1 + |ref|)`. Prompt parity fails the gate on its own, before any forward.
- **Tokenizer**: `tokenizer/tokenizer.json`, not the model root. Same loader as ModernBERT (`LoadFromTokenizerJson`, NFC derived from the file's `normalizer` block). Laya writes BPE merges as JSON arrays; the reader accepts both that form and the string form ModernBERT and SmolLM use.

### The load path

```
samples/data/laya/
  model.safetensors          206 tensors, F16 except temperature [3] which is F32
  encoder/config.json        ModernBERT-large, layer_types + rope_parameters
  tokenizer/tokenizer.json   not at the model root — loading the root fails
  rl_agent_config.json       max_len, head_max_len, head_layers, temperature tables
    → SafeTensorsLoader.Read<Half>           native default (F16 storage, F32 compute); Read<float> under --precision f32
    → ModernBertEncoder<T>.LoadWeights(..., prefix: "encoder")
    → LayaDecisionHead<T>.LoadWeights        head.*, scorer.*, act_head.*, type_emb
    → Gpt2BpeTokenizer.LoadFromTokenizerJson (NFC on)
    → LayaCalibration                        bucket table, then per-type fallback, then clamp
```

The encoder config is **not** at the model root. Laya nests a copy of ModernBERT-large under `encoder/`, and `ModernBertConfig.FromJson` already reads the newer `layer_types` + `rope_parameters` layout. Stock ModernBERT uses the `model.` prefix; Laya uses `encoder.`. One loader, the prefix selects.

206 tensors: `encoder.*` 170, `head.*` 24, `scorer.*` 6, `act_head.*` 4, `type_emb.weight` `[3, 1024]`, `temperature` `[3]`. No biases under `encoder.*`. The head's norms and projections are biased. That split is the whole of why the two halves load differently.

### The forward, in the wheel's order

```
h = encoder(ids)                              # ModernBertEncoder, prefix "encoder"
h = h + type_emb[qtype]                       # one row, broadcast over positions
h = head.layers[i](h, src_key_padding_mask)   # 2 layers, no final norm
logits = scorer(h[marker_pos]).squeeze(-1)    # [k], untempered
p = softmax(logits)                           # feeds the features, not the answer
feats = [top1, top1 − top2, ent, max(2, k) / 255]
act = act_head(cat([h[0], feats]))            # reproduced, not gated on
answer = softmax(logits / temperature)        # LayaCalibration, after the head
```

### Head tensors

| Key | Shape | What it is |
|---|---|---|
| `head.layers.{0,1}.self_attn.in_proj_weight` / `in_proj_bias` | `[3072, 1024]` / `[3072]` | fused Q‖K‖V, **with bias**, underscore not dot |
| `head.layers.{0,1}.self_attn.out_proj.weight` / `.bias` | `[1024, 1024]` / `[1024]` | |
| `head.layers.{0,1}.linear1` / `linear2` | `[4096, 1024]` / `[1024, 4096]` | plain FFN, ReLU, not gated |
| `head.layers.{0,1}.norm1` / `norm2` | `[1024]` weight and bias | biased LayerNorm, eps 1e-5 |
| `scorer.0` / `scorer.1` / `scorer.3` | LayerNorm, Linear, Linear | index 2 is GELU and has no parameters |
| `act_head.0` / `act_head.2` | `[256, 1028]` / `[2, 256]` | index 1 is GELU. Input is `d + 4` |
| `type_emb.weight` | `[3, 1024]` | choice / score / noul |
| `temperature` | `[3]` F32 | buffer. Not read by `forward` |

There is no `head.norm` and no positional encoding on the head stack. The last thing to touch the hidden state is the second layer's FFN residual. `pooled` is that state at position 0, the `[CLS]` row **after** the head, not the encoder's.

### Calibration, as shipped

Per-type fallback: choice 1.6369, score 1.2514, noul 1.9834. Bucket table: `choice:2` 1.9064, `choice:3-5` 1.7602, `choice:6-10` 1.0000, `choice:11+` **0.1006 → clamped to 0.5**, `score:3-5` 1.2514, `noul:2` 1.9834. Range is `[0.5, 5.0]`. A non-number falls back to 1.0. The features the act head reads are the **untempered** softmax. Temperature is applied only in the decode step, to the first `k` logits.

`answer_confidence` is `max(p)`, rounded to 4 decimal places, half-to-even (Python's `round`). `confidence` is normalized entropy for choice and score, and `max(p, 1−p)` for noul. Only the first is calibrated. The sample prints both, and says which is which.

## How this model improved the library

The head, prompt builder, calibration and state-dict slice now ship from `Nivara.Extensions`
(`src/Nivara` is untouched):

| Piece | Location | Notes |
|---|---|---|
| `LayaPromptBuilder`, `LayaQuestion`, `LayaSequence` | `src/Nivara.Extensions/AI/LayaPromptBuilder.cs` | port of `build_sequence` / `render_options` / `render_criterion` |
| `LayaCalibration`, `LayaDecision`, `LayaTemperature` | `src/Nivara.Extensions/AI/LayaCalibration.cs` | bucket, clamp, decode. Temperature is applied here, not in the head |
| `LayaHeadLayer<T>`, `LayaDecisionHead<T>` | `src/Nivara.Extensions/AI/LayaHeadModel.cs` | the head. Attention is the reused `BertSelfAttention<T>`, not a new module |
| `StateDictLoader.LoadFusedLinearSlice` | `src/Nivara.Extensions/AI/StateDictLoader.cs` | additive. Reads `in_proj_weight` / `in_proj_bias` by key, not by prefix |
| `Laya` mode | `samples/NivaraInference/Laya.cs` | default, `benchmark`. The ILGPU GPU path is gone (only `--silk` is live) |
| `Python/laya_compare.py` | `samples/NivaraInference/Python/` | wheel download + `importlib` load of `common.py`. Nothing is installed |

`Gpt2BpeTokenizer.ReadInlineMerges` was fixed in the same branch, before the head existed. Laya writes `model.merges` as arrays (`["Ġ", "Ġ"]`); ModernBERT and SmolLM write strings (`"Ġ Ġ"`). The reader skipped every non-string entry, so all 50,009 Laya merges were discarded and the tokenizer silently degraded to character splitting (`noul` came out as four ids instead of two). Both forms are accepted now. The symptom is a prompt that still "runs".

## Library features used

| Capability | Where exercised |
|---|---|
| `ModernBertEncoder<T>.LoadWeights` prefix `encoder` | Laya's nested copy of ModernBERT-large, same loader as the stock backbone |
| `LayaPromptBuilder.BuildSequence` | `[CLS] <type> question: <ins> [SEP] [MASK] opt … [SEP] state [SEP]`; string states only |
| `LayaDecisionHead<T>` / `LayaHeadLayer<T>` | type embedding, 2 pre-norm ReLU layers, marker gather, scorer, act head |
| `BertSelfAttention<T>.ForwardWithMask` | reused; no second attention module. Key-padding mask is one entry per position |
| `StateDictLoader.LoadFusedLinearSlice` | `in_proj_weight` / `in_proj_bias` sliced into q, k, v |
| `LayaCalibration` | bucket table, per-type fallback, clamp to `[0.5, 5.0]`; `choice:11+` 0.1006 → 0.5 |
| `--inference-compare laya` | wheel-loaded reference; prompt ids byte-exact, then logits, then the typed decision |

## Verification

`--inference-compare laya` against the **`laya==0.3.20` wheel itself**, not a transcription of it. The generator downloads the wheel, loads `laya/common.py` by path, and runs that file's `DecisionModel`. Four fixture questions, one per question type plus the high-cardinality choice case, on the 822 MB F16 checkpoint widened to F32 at load. Bound `|csharp − wheel| ≤ 1e-3·(1 + |wheel|)`, the same bar the ModernBERT gate uses:

| check | result |
|---|---|
| Prompt ids and marker positions | **byte-exact** on all four (40 / 119 / 48 / 39 tokens) |
| Marker-scorer logits | **max \|diff\| 1.3e-5** (`choice2`), **2e-6** on the other three |
| Typed decision | match, including the option **key** (not the rendered description) |
| Temperature bucket | match, including `choice:11+` **0.1006 → 0.5** |
| `act_head` class-0 probability | 1.0 on both sides |

Prompt parity runs **first** and returns before any forward if an id or a marker disagrees. A different prompt still produces logits, and a numeric diff would blame the wrong thing.

### Environment-gated tests (issue #1229)

Two NUnit fixtures in `tests/Nivara.Tests` read the real Laya inputs and are therefore
environment-gated rather than fixture-gated:

- `LayaGoldenPromptTests` (`tests/Nivara.Tests/AutoDiff/LayaGoldenPromptTests.cs`) — requires
  `samples/data/laya/tokenizer/tokenizer.json`.
- `LayaNativeCheckpointTests` (`tests/Nivara.Tests/Inference/LayaNativeCheckpointTests.cs`) — requires
  `samples/data/laya/model.safetensors` and `samples/data/laya/encoder/config.json`.

Decision: both are **local / provisioned-machine only**. They are not expected to run in CI, and their
skip there is not a coverage gap. The Laya inputs are large and gitignored, and no reduced checkpoint
subset and no shipped `.bin` parity fixture is provided for them (none is needed). Each skips with an
explicit reason when its inputs are absent.

The authoritative parity check for Laya remains the wheel gate
`dotnet run -c Release --project tests/Nivara.PerformanceTests -- --inference-compare laya` (see
References), which runs wherever the `laya==0.3.20` wheel and tokenizer are provisioned. The
underlying prompt-building and head-loading behaviour these fixtures exercise is still covered in
every CI run by the always-on suites (`LayaPromptBuilderTests` and the synthetic-weight Laya path).

The Laya inputs are obtainable by the documented, automatable step in
`samples/NivaraInference/README.md`:

`hf download convaiinnovations/laya model.safetensors encoder/config.json rl_agent_config.json tokenizer/tokenizer.json tokenizer/tokenizer_config.json rl_common.py README.md --local-dir samples/data/laya`

## Performance

Release benchmark (last reading) — v1.5.8 evidence checked (`release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED). No Laya benchmark was captured in v1.5.8 (inference-silk/blas legs were CARRIED from v1.5.7 but the carried artefacts contain only MiniLM/DistilBERT; inference-cpu has no laya row). Rows below remain carried from prior captures with explicit provenance; no new numbers and no cross-session ratios. v1.5.9 did not rerun Laya. No v1.5.9 ratio was computed.

- v1.5.8 waiver context: `release/v1.5.8/RELEASE-REVIEW.md` records `laya --silk benchmark` and `laya benchmark --blas` rc=1 during the v1.5.8 full run; silk/blas legs carried from v1.5.7 baseline with no rerun.
- Carried source (v1.5.5): `release/v1.5.5/nivarainference-*.txt` (manually terminated run, `status.txt` missing; inference-blas leg incomplete). Machine/session: Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0, Windows 11; Silk on `Intel(R) Graphics` OpenCL (driver version not recorded).

<!--hidden-start:laya-perf-->
| Model | Input | Nivara CPU | Nivara BLAS | Nivara GPU (Silk) | Notes |
|---|---|---:|---:|---:|---|
| Laya (decision head) | max_len=512 | no CPU leg in this capture (carried v1.5.5) | (carried v1.5.4; v1.5.5 blas leg incomplete; not rerun v1.5.8) | 1035-1103 ms (carried v1.5.5) | Not rerun in v1.5.8; v1.5.8 silk/blas laya rc=1 (waived/carried). No cross-session ratio. |
<!--hidden-end:laya-perf-->

For the full cross-model table see the [NivaraInference README](../samples/NivaraInference/README.md#performance-benchmarks).

### Local CPU benchmark (historical/session-specific, not v1.5.5 release capture)

`laya benchmark`, AC power, Release, F32, .NET 11. Padded to `max_len` 512 so the four questions are the same forward; the valid-token counts are how long the prompt actually is, not how long the forward was. Protocol is the mode's own: one untimed encoder pass, then three timed encoder-plus-head passes, median reported. The head's first call falls inside the timed loop, which is the likely source of the high sample on `noul`.

| question | valid | markers | median | min | max |
|---|---|---|---|---|---|
| choice2 | 40 | 2 | **4187 ms** | 4001 | 4715 |
| choice13 | 119 | 13 | **4207 ms** | 3770 | 4772 |
| score4 | 48 | 4 | **3910 ms** | 3870 | 4492 |
| noul | 39 | 2 | **4243 ms** | 3770 | 5697 |

Weight bind was 6.6 s on top of a 1.1 s safetensors parse, so a cold run is load plus about four seconds of forward. This is a reference timing, not a deployment claim. The 2026-09-27 probe projected the CPU GEMM alone at **2414 ms**. The measured forward is about **4.1 s**. A same-day re-run of this benchmark (2026-10-15, AC, this machine) still reads 4001–4312 ms, so the 4.1 s was not a different machine.

The gap between 2414 ms and 4.1 s is a projection against a forward, and it is not closed by calling the difference attention. `--laya-forward` (three Release runs, AC, real checkpoint, 2026-10-15; see `tests/Nivara.PerformanceTests/README.md`) times the encoder and a kernel roll-up of the attention legs, under the production masks, in one process. The roll-up is not a trace of the forward's own attention. It is **745–769 ms** at valid 40 and **781–868 ms** at valid 512, against an encoder of 3935–4843 ms and 4151–4712 ms — 15–21% of that encoder, under it in every run. The diagnostics trace of the forward's own attention was 836–970 ms, the same order, and the two are not averaged. A retracted leg profile had put attention alone at 9.1–13.4 s; that figure does not reproduce. The residual (forward minus attention, 3.2–4.1 s) was not split into GEMM by this probe, so the 2414 ms projection is neither confirmed nor replaced. Arithmetic share is still not time share. #440 targeted the arithmetic and was measured: it does not pay off (see [tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) §10.1). It would not have turned 4.1 s into 0.9 s.

The `act_head` row is a weak signal and the gate says so. The shipped head saturates near 1.0 regardless of input (upstream [NandhaKishorM/laya#185](https://github.com/NandhaKishorM/laya/issues/185), documented on the model card: AUROC 0.30 on 396 labelled decisions, against 0.77 for answer confidence). It is reproduced because `forward` computes it unconditionally. It is not a Nivara defect, and no Nivara issue should be filed for it.

## Native loading

A bare `laya` run keeps the checkpoint's F16 weights resident and computes in F32 (native default, ~843 MB instead of ~1.69 GB); `--precision f32` widens everything to F32 at load.

- **Storage dtype = snapshot dtype.** `SafeTensorsLoader.Read<Half>` reads the F16 payload as `Half` with no F32 intermediate, so the 205 F16 tensors stay `Half` at rest (~843 MB). The single F32 `temperature [3]` buffer is narrowed to `Half` on this path (see below).
- **Compute = F32.** `ModernBertEncoder<float, Half>` and `LayaDecisionHead<float, Half>` run in F32; projections use `GradKernels.MixedMatMulTransposedB<float, Half>` so weights widen in-register. `ModernBertLayer.ForwardFused` is `TWeight`-generic and reads weights through `ParamSpan`/`ModelSpan` (no widening at load); `ModernBertEncoder.Forward` gathers embedding rows in the storage dtype via `Embedding.GatherRows`. Norms and activations run in F32.
- **In-register widening.** `NarrowFloatKernels`/`WidenPrimitives` convert `Half` lanes to `float`, run the SIMD `TensorPrimitives<float>` path, and narrow back; element-wise ops and matmul row-dots use it above the length gate. Correctness is unchanged, but `Half` has no `Vector<Half>` on .NET 11, so throughput stays in the scalar-fallback order.
- **Temperature rounding.** The checkpoint's `temperature [3]` is F32; on the native path it is read as F32 and narrowed to `Half` (then re-widened to F32 in `LayaDecisionHead`), so the printed raw value differs from the checkpoint by ~1e-4 relative (e.g. `choice:11+` 0.1006). Recorded here so the next reader does not re-derive it; the precision impact on the clamped result is nil (0.1006 still clamps to 0.5).
- **Silk asymmetry.** CPU native keeps `Half` storage / F32 compute. `laya --silk` with the default/native precision runs the F16 device path (F16 storage / F32 compute, issue #1225); an explicit `--precision bf16` keeps the BF16 Silk path (widened), and `--precision f32` runs the F32 device path. `--silk --precision fp16` now runs the native fp16 device path on Silk (Half storage/compute); pure Half/Half compute remains CPU-only. The checkpoint is F16, not BF16, so there is no BF16-native storage for Laya.

## GPU path

Laya is a ModernBERT-large encoder (28 layers, d=1024, fused input|gate `Wi`=5248, ffn=2624) plus a 2-layer decision head, run at S=512. That is **175.7 G MACs** for the encoder, ~32× DistilBERT, so it is the first model in this repo where the backend choice is not a foregone conclusion. Three measurements settled it. All are reproducible:

```
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --gpu-alloc
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --cpu-gemm
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --gemm
```

**1. Memory: the binary gate passes.** Laya's checkpoint is 421,293,830 F16 parameters; the ILGPU backend was F32-only, so F32 needs 1.685 GB (1.569 GiB) of device buffers. Every GPU row in this document is 66-110M parameters (0.26-0.44 GB), so this was a 4-6× jump. The probe allocates in 64 MiB chunks (an embedding table plus ~200 per-layer tensors is the realistic shape), fills every chunk from the host and reads a sample back:

| target | buffers | alloc ms | fill GB/s | result |
|---|---|---|---|---|
| 1.569 GiB (Laya F32) | 26 | 109.1 | 8.31 | ok |
| 3.000 GB | 48 | 788.5 | 7.58 | ok |

The full working set allocates and verifies on a 7.559 GiB Arc iGPU. F16 device buffers are therefore a later optimisation, not a prerequisite. Note allocation cost is superlinear (109 ms at 1.569 GiB, 789 ms at 3 GB) — driver paging, not Nivara.

Treat the milliseconds as indicative only. Four consecutive runs gave Laya's row 109.1 / 147.7 / 133.1 / 100.6 ms at 8.31 / 7.32 / 7.18 / 7.77 GB/s, every one of them returning the same verdict and exit 0. The gate is binary; the fill rate is a rough estimate.

**2. Throughput: GPU wins on the dominant term.** Both backends were measured at identical shapes, in the same session, each cell gated against the same host double-precision truth (`maxAbs <= 1e-3`), so this is a like-for-like comparison rather than a cross-harness one.

| shape | GPU GMAC/s (best kernel) | CPU GMAC/s (best leg) |
|---|---|---|
| laya qkv [512x1024x3072] | 202 (Row4Qkv) | 83.2 (Blocked) |
| laya attn out [512x1024x1024] | 202 (Row4) | 111.3 (AutoDiff) |
| laya fc1 (Wi) [512x1024x5248] | 205 (Row4) | 69.7 (AutoDiff) |
| laya fc2 (Wo) [512x2624x1024] | 197 (Row4Bias) | 87.0 (Blocked) |
| laya head ff1 [512x1024x4096] | 204 (Row4Bias) | 78.5 (Blocked) |
| laya head ff2 [512x4096x1024] | 155 (Row4Relu) | 70.5 (Blocked) |
| laya act 1 [512x1028x256] | 188 (Row4Bias) | 100.0 (Blocked) |
| laya scorer 1 [8x1024x1024] | 59 (Row4Bias) | 30.3 (Blocked) |
| laya qkv@128 [128x1024x3072] | 193 (Row4Qkv) | 63.5 (Blocked) |

Rolled up into a projected Laya forward, GEMM only (28 layers of qkv + attn out + Wi + Wo, plus the 2-layer head and the act/scorer tail:

| leg | total ms | GMAC/s |
|---|---|---|
| GPU, Row4 as committed | **~920** | ~200 |
| CPU, best in-tree leg (`MatMulTransposedB`) | 2414 | 76 |
| CPU, per-call B transpose (`MatMul`) | 2791 | 66 |
| CPU, register-blocked reference (probe-local) | 2529 | 73 |

**GPU is 2.6× faster on GEMM**, and the GPU figure is the conservative one: this harness reads the iGPU at roughly half the idle-machine rate (see the `--gemm` note in `tests/Nivara.PerformanceTests/README.md`), so the real margin is likely wider. *This paragraph originally claimed #440's tile-32/2×2 was "a 2-3× speedup still unclaimed". That is now measured and false — every geometry in the family lost to Row4 on every shape, including these Laya shapes (0.58–1.01×, and the 1.01× is on `head ff2`, the one already-weak shape, a wash inside run-to-run noise). See [tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) §10.1. The 2.6× stands on what was measured; it just cannot be widened by GEMM tiling any more.*

Two findings worth keeping, both negative:

- **A register-blocked CPU GEMM does not help.** The probe wrote one (`Parallel.For` over disjoint output rows, four output columns in `Vector<float>` registers across the whole K loop, A and B read in place with no `RentCopy`) on the hypothesis that `MultiplyRowFloat`'s one-`Dot`-per-output-element structure was the bottleneck. It came in at 2529 ms against the in-tree kernel's 2414 ms. BCL's `TensorPrimitives.Dot` is already well tuned, so **a blocked rewrite of the GEMM is not the lever** — which is the specific thing #456-era thinking pointed at.
- **Therefore the CPU's known ~6.1-6.5× deficit is not a GEMM problem** — at Laya's shapes. The CPU GEMM does 66-80 GMAC/s against a 26 GMAC/s end-to-end reading, so ~3× of the deficit is in non-GEMM work. That is the open lead, tracked as **#458**.

**3. Attention was left out of the GEMM measurement, and the reason given was a MAC share.** At S=512 it is 8.4 M MACs per layer against 6.3 G for the four GEMMs, about **0.13%** of the arithmetic. MAC share is not time share. `--laya-forward` measured the time: 745–868 ms of a 3.9–4.8 s encoder, 15–21%, not 0.13% and not the 9–13 s a retracted probe reported. That does not close the 2.6× GEMM gap this decision rests on (920 ms GPU against 2414 ms CPU), so attention still does not flip it. It is no longer a reason to have excluded attention from a time reading. Its one real hazard — `AttentionKernels` computes `Exp(s - max)` with `s = max = -inf` on a fully-masked row and has no finite-check, unlike the CPU `GradKernels.SoftmaxSingle` — was filed on **#448** on the static reading instead, and **#448 has since closed it structurally**: the mask now suppresses by assigning `-inf` to a suppressed cell rather than by `score + (-inf)`, so neither a `NaN` nor a `+inf` score can escape the mask. (The per-path `max == -inf → zeros` clamp remains as the second, independent line of defence.)

**Decision: GPU**, and it is the safe direction of the two. The comparison is unusually favourable because the CPU side was given its best available showing — a purpose-built register-blocked kernel — and still lost, while the GPU side was measured exactly as committed. The CPU `laya` mode is a reference for the parity gate, not a deployment path. *(This originally leaned on a "known 2-3× improvement (#440) still in hand". That improvement was measured and does not exist; the decision rests entirely on the 2.6× that was actually timed.)*

Wiring the head onto the GPU runner needs no new kernel: pre-norm, *biased* LayerNorm, ReLU, fused *biased* QKV, all present. That was the plan and #462 then executed it, gating the pair GPU-vs-CPU against this CPU head the same way the encoder's GPU gate had been checked. The runners it used were ILGPU, and that whole backend was removed in 1.5.0; `--ilgpu` went with it, so an old invocation now falls through to the mode allow-list and is rejected with the supported modes named. `--silk` is the live path.

### The head on the GPU (#462, 2026-09-29)

Wired, and gated. The ILGPU backend (removed in 1.5.0) ran the encoder *and* the decision head on the accelerator, and its compare gate checked the pair against this CPU head. `laya --silk` is the same contract on the hand-authored backend: the encoder (prefix `"encoder"`) plus the head, F32 only, modes `default` / `benchmark`, gated the same way against this CPU head. **The Silk compare passes (AC, 2026-10-13)** at 1.110E-005 = 1.1% of the 1e-3 bound — the same figure as the earlier GPU gate — and the Silk-vs-historical benchmark A/B is below (see [Measured](#silk-vs-ilgpu-benchmark-2026-10-13)). Biased norms and eps `1e-5` are the traps on both backends. Detail is [SILK.md §13a](SILK.md). The zero-new-kernel claim held: every op in the head had a kernel already, and the mapping is one-to-one. Silk reused those same shapes; it did not add a head-only kernel.

The kernel names below are the ILGPU ones, deleted with the backend in 1.5.0; the Silk port of each op is described in [SILK.md §13a](SILK.md).

| head op | kernel |
|---|---|
| `h + type_emb[qtype]`, broadcast over rows | `ElementwiseKernels.AddBias` |
| pre-norm **biased** LayerNorm | `ElementwiseKernels.LayerNorm1D` (real beta) |
| fused **biased** QKV `[3d, d]` | `GemmKernels.TiledGemmKernelRow4Qkv` |
| attention, no RoPE, no band | `AttentionKernels.BatchedAttention` + `GlobalAttentionBand` |
| `out_proj` / `linear2` / `scorer.3` + bias | `TiledGemmKernelRow4Bias` |
| residual add | `ElementwiseKernels.Add` |
| `linear1` + bias + **ReLU** | `TiledGemmKernelRow4Relu` |
| scorer / act hidden + exact GELU | `TiledGemmKernelRow4Gelu` |
| marker and pooled row gather | `ElementwiseKernels.Gather` |

Three things in that table are traps rather than mappings:

- **The head's norms are biased; the encoder's are not.** `nn.TransformerEncoderLayer` keeps a beta, and ModernBERT's `norm_bias: false` does not. The CPU encoder constructs `LayerNorm<T>` with `bias: false` and has no beta parameter. The ILGPU encoder runner passed a shared zero buffer, because an ILGPU view cannot be null — reusing that buffer for the head would be a silent wrong answer, not a crash. `LayaHeadGpuRunner` (removed with the backend) therefore uploaded a real beta per norm.
- **The residual lives in the head layer, not inside the attention.** `out_proj`'s output is added by the caller. Adding it inside the attention double-counts and the result is still finite, so nothing downstream would flag it.
- **The head's eps is `1e-5`, from `LayaDecisionHead`'s constructor default — not `config.NormEps`.** Inheriting the encoder's eps is a plausible-looking value that is not the checkpoint's.

**Where the zero-new-kernel claim had to bend.** The act head's four features — top-1, the top-1/top-2 gap, normalized entropy, and `max(2,k)/255` — are a softmax over the marker logits. On device that is a softmax, a top-k and an entropy kernel: three new ones. They are instead computed on the host by `LayaHeadScoring`, which is the shared implementation the **CPU head also calls**, and the assembled `[hidden + 4]` row is uploaded. The GEMMs stay on device; only two scalars' worth of round trip separates the features from the projection they feed. Sharing the helper is what makes the four features identical *by construction* on both sides, so the gate measures device math rather than re-deriving host arithmetic twice.

That is also why the seam between the two halves is additive and on-device. `ModernBertGpuRunner` (the ILGPU runner) grew `ForwardOnDevice` plus `HiddenOnDevice`/`HiddenRows`; the head consumes the trunk's own buffer as its residual stream, in place, and only the `k` marker logits and the `n_act` act logits ever cross to the host. The three existing `modernbert` call sites still call `Forward` and get the same array back, and its own gate still measures what it measured before.

**What the gate is, and why not the wheel.** The GPU compare gate checked against the **in-process CPU head**, not the PyTorch fixture. The CPU compare gate (`--inference-compare laya`) already pinned this CPU path to `laya==0.3.20`, so pinning the GPU runner to it pins the GPU runner transitively — no second wheel run, no prompt-parity re-check, and the reference is a plain function call in the same process. The cost is that the host-side features are shared, so the gate cannot catch a feature bug; it never could have, since the features are host arithmetic in the reference too. What it does catch is every GEMM, norm, attention and gather on the device.

**The bound is 1e-3, and it passed at 1.1% of it.** Measured over the four fixture questions, the worst marker-logit residual was `|gpu − cpu| / (1 + |cpu|) = 1.110E-005` — **1.1% of the budget**, with `max |diff|` 1.657e-5 and the act probability matching to 0.0.

That is a surprise worth explaining, because the plan predicted the opposite. Going in, the reasoning was that [MODERNBERT.md](MODERNBERT.md) records the ModernBERT *encoder* gate at maxRel 5.577e-4 — already 56% of this budget — so stacking two more layers plus the scorer and act head on top would make this the tightest gate in the repo. It is instead the loosest by a wide margin, and the reason is what the head's output *is*:

- The encoder gate compares the **raw hidden state**, `[L, 1024]` F32 values at O(1) each, where 28 layers of reduction-order drift land directly on the measured quantity. Nothing averages it away.
- The head gate compares **one scalar per marker**, produced by a `1024 → 1` projection applied *after* `scorerNorm` has re-normalized every row to zero mean and unit variance. Per-position errors of ~5e-4 that are independent across those 1024 positions average down by `sqrt(1024) = 32`, to ~1.6e-5 — and the observed 1.657e-5 is that number. The LayerNorm also removes any systematic scale offset, so what survives is variance, not bias.

So the compounding worry was correct about the hidden state and simply does not transfer to an averaged, re-normalized scalar output. The lesson generalises: **a parity gate's tightness is a property of the quantity being compared, not of the depth behind it.** Comparing a hidden state and comparing a projected logit are not the same measurement, and quoting the first as a budget for the second is a category error. Every row still prints its measured figures and the percentage of bound consumed, so this stays checkable rather than asserted.

There is a second reading of the same numbers that is worth more than the pass itself. `choice2` dominates both gates, and it is the one question with a single large-magnitude logit. The GPU-vs-CPU residual there is 1.657e-5, against the `1.3e-5` that [line 20](#model-overview) records for CPU-vs-wheel on the same question — the same order, and the same dominant row. So the accelerator's distance from the CPU path is comparable to the CPU path's own distance from PyTorch: **running on the iGPU costs about as much accuracy as the existing CPU-vs-PyTorch drift already accepted**, and the two are not additive in any way the decision path can see, because the head is decoded from the top probability, not from the logit's last bits. That is the claim worth having — not merely "the gate passed", but "the device path is about as trustworthy as the reference it is gated against".

The bound stays a hard gate. It is now 90× under, so nothing about it is in tension — but widening it later to absorb drift would hide a defect rather than absorb a rounding difference, and the fact that it is loose *for a measured reason* is exactly why that temptation should be resisted.

Each question is padded to the config's `max_len` so the non-finite mask-clamp check has fully-masked rows to bite on. That check is the load-bearing half of the gate, not a formality: a missing `max == -inf → zeros` clamp surfaces as `NaN`, not as a wrong number, and one fully-masked row poisons the residual stream below it. Unpadded prompts would leave the check vacuous. The head inherited #448's hazard through its dense `[L, L]` mask, which is why the check is mirrored here rather than assumed; #448 has since closed that hazard at the source, and the mirrored check is retained because it gates the *GPU* leg, which was already an assign and so was never affected.

Reproduce with:

```
# Historical ILGPU run (removed in 1.5.0); the live path is `laya --silk`:
dotnet run --project samples/NivaraInference -c Release -- laya --silk benchmark
```

The ILGPU backend was F32-only; precision flags were rejected.

### Measured: iGPU vs Nivara CPU vs PyTorch CPU (#462, 2026-09-29)

Historical ILGPU `laya benchmark` against the CPU `laya benchmark`, same session, AC power, F32 all three, whole model
(encoder **and** head) per pass, at `max_len` 512. 1 warmup + 3 timed, median of the three. The
PyTorch column is `python samples/NivaraInference/Python/laya_benchmark.py` — the same wheel, the
same four questions, the same 512-token padding and the same pass structure, run separately.

| question | valid | markers | Nivara CPU (min–max) | Nivara GPU (min–max) | PyTorch CPU | GPU vs CPU | Torch vs CPU | GPU vs Torch |
|---|---|---|---|---|---|---|---|---|
| choice2 | 40 | 2 | 8896 ms (8869–8974) | 3016 ms (2990–3016) | 2973 ms (2846–3059) | 2.95× | 2.99× | 1.01× |
| choice13 | 119 | 13 | 8732 ms (8269–8879) | 2973 ms (2970–2977) | 2990 ms (2961–3073) | 2.94× | 2.92× | 0.99× |
| score4 | 48 | 4 | 8281 ms (7978–8698) | 2932 ms (2920–3043) | 2969 ms (2877–3005) | 2.82× | 2.79× | 0.99× |
| noul | 39 | 2 | 8018 ms (7887–8221) | 3063 ms (3010–3083) | 2950 ms (2903–2968) | 2.62× | 2.72× | 1.04× |
| | | | **≈8.48 s** | **≈3.00 s** | **≈2.97 s** | **≈2.83×** | **≈2.86×** | **≈1.01×** |

Weight setup, same machine: Nivara CPU `Load weights` **11231 ms**, Nivara GPU `GPU model build`
**5013 ms**, PyTorch **30017 ms** (`build_model` + `load_state_dict` of the 206 tensors).

Six things this table says that a bare ratio does not.

1. **The iGPU and PyTorch's CPU path finish together — 1.01×, and the sign flips row to row.** The
   iGPU is ahead on `choice2` and `score4` and behind on `choice13` and `noul`, by 1–4%, which is
   inside the spread of three timed passes. The honest reading is a tie, not a win. This is the
   headline because it contradicts the earlier 128-token BERT-family snapshot (see [DISTELBERT.md](DISTELBERT.md#performance)), where the
   same iGPU was **1.8–2.4× behind** PyTorch. The crossover happened somewhere between DistilBERT
   (128 tokens, 66 M) and Laya (512 tokens, 1.4 B), and the most likely reason is arithmetic
   intensity: at batch 1 and 128 tokens the GEMMs are skinny and a 128-EU iGPU is latency- and
   bandwidth-bound while 16 CPU threads have work to fill. Doubling the sequence quadruples the
   `M` in every GEMM, so the device finally has enough parallel work per weight load to stop being
   the bottleneck. **One shape is one data point.** This does not revise §1's per-row figures or
   license a claim that the iGPU beats PyTorch — it says the deficit is shape-dependent, which is
   a reason to measure rather than to assume either way.
2. **The Nivara-CPU deficit narrows as shapes grow — 2.86× here against ~5.6× at 128 tokens.** #458
   tracks that gap, and the trend is the useful part: the single-threaded managed path loses less,
   not more, as `M` grows. GEMM is where it loses, and larger GEMMs amortise per-call overhead and
   reach a higher fraction of peak. So the 5.6× figure should be read as a *small-model* number
   rather than a property of the CPU path in general. That narrows what #458 is worth chasing, and
   it is an argument for measuring at the shape you actually ship.
3. **~2.83× GPU-vs-our-own-CPU is in line with the rest of the family, not an outlier for being
   1.4 B parameters.** §1 records ~2.6–3.0× iGPU-vs-Nivara-CPU for DistilBERT, DistilBERT-SST and
   MiniLM; Laya is 512 tokens and lands in the same band. Expected, not a surprise: the head is a
   few percent of the arithmetic, so it cannot erode the trunk's advantage. The head came for free
   performance-wise as well as in kernel count.
4. **Thread count is a confound in the PyTorch column and is deliberately not removed.** PyTorch ran
   on all 16 cores; the Nivara CPU path is single-threaded per op. So `Torch vs CPU` 2.86× is
   *mostly* a statement about cores, not about GEMM quality, and it should not be quoted as the
   latter. We did not pin `OMP_NUM_THREADS=1` to get a like-for-like scalar comparison, because that
   would disable PyTorch's matmul parallelism and hand us a several-fold "win" that measures
   nothing. The all-cores figure is the one a user actually gets, and `laya_benchmark.py` prints its
   thread count and warns if it is ever run pinned.
5. **Cold start is where Nivara wins outright, and it is the largest ratio in the table.** 5013 ms
   to build on the iGPU, 11231 ms to bind on the Nivara CPU path, 30017 ms for PyTorch — so the
   device is 6.0× cheaper to start than PyTorch and 2.24× cheaper than our own host path. For a
   single-shot run on the removed ILGPU backend this is the dominant term, and it is why the uncached
   figures in the log below (247–631 ms) are so far under the 3 s steady state. The CPU-side number
   is dominated by weight *binding*, not by transfer, which is memcpy-class here
   ([ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) §17 lesson 10, on the iGPU sharing DRAM). The three build paths are not identical work — PyTorch's figure includes
   constructing the `nn.Module` tree — so treat the spread as "cold start on each stack", not as a
   kernel-count comparison.
6. **The `compare`-mode timings are not usable as a speedup, and the benchmark run proves it.**
   `compare` reported `choice2` at 13864 ms on the CPU; the clean benchmark says 8896 ms. The ~5 s
   difference is JIT, because `compare` runs the CPU first and pays AutoDiff kernel compilation on
   question 1 — the same inflation appears on the GPU side. Quoting the `compare` numbers would have
   overstated the speedup as ~3.4× and hidden that the gap is warmup, not work.

**Scope, stated so the numbers are not over-read.** All three columns are whole-model figures, and
the encoder is ~99.9% of the arithmetic, so ~2.83× is effectively the *encoder's* speedup — the
head's own contribution is not separately measurable at this scale and is not claimed. There is no
KV cache: cost scales with the padded sequence length, not with tokens generated, so none of these
figures is a decode-latency claim. The PyTorch column is a separate run from the two Nivara columns,
unlike §1's same-session pairing, so the GPU-vs-Torch ratio is the one number here with cross-run
risk; the per-row spread (±1–4%) and the sign flips are the reason to call it a tie rather than
narrow it further. *This originally read the tie as a ceiling with `#440` still open, "the next GEMM
improvement is ours to take". `#440` has since been measured and it is not: the whole register-block
family loses to Row4, because on this iGPU shared-memory capacity per group dominates
shared-memory traffic per MAC. The honest summary now is that the iGPU has caught PyTorch CPU at
this shape and **the tie is close to a ceiling, not a floor** — the next GPU leg to move is
attention, at 57% of Laya's wall-clock, tracked as **#447**.*

### Silk vs ILGPU benchmark (2026-10-13)

`laya --silk benchmark` against the earlier backend's benchmark, back-to-back in the same session, AC
power, F32, whole model (encoder **and** head) per pass, `max_len` 512, 1 warmup + 3 timed median —
the same protocol as the #462 table above. The ratio is the comparable quantity; the absolute
milliseconds are one session and are not comparable to the #462 table's.

| question | valid | markers | ILGPU | Silk | Silk / ILGPU |
|---|---|---|---|---|---|
| choice2 | 40 | 2 | 1949 ms | 1759 ms | 0.90× |
| choice13 | 119 | 13 | 2282 ms | 1843 ms | 0.81× |
| score4 | 48 | 4 | 1806 ms | 1683 ms | 0.93× |
| noul | 39 | 2 | 1770 ms | 1640 ms | 0.93× |

Silk leads all four questions by 7–19% — the same direction as the ModernBERT GPU rows in
[MODERNBERT.md](MODERNBERT.md) (Silk parity-to-ahead). Benchmark timing only; the
Silk-vs-CPU `LayaCompareGpu` correctness verdict ran separately and passes at 1.1% of the 1e-3 bound
(see [The head on the GPU](#the-head-on-the-gpu-462-2026-09-29)).

## What we learned

1. **A plausible reading of the reference is not a verified one.** The first pass over this document produced nine candidate corrections against the wheel. Six were real. Three were wrong, and two of those would have shipped a false claim into this document while looking rigorous. Both were falsified by a two-line probe:
   - `truncation=True, max_length=48` is **byte-identical** to `[:48]`. The wheel's own comment says so. The earlier claim that a token straddling the boundary would differ was simply wrong. The difference is that the wheel avoids tokenizing a long tail, which is throughput, not ids.
   - HuggingFace does **not** truncate at `model_max_length` 8192. A 20,001-token state comes back whole, with a warning. Capping the state at 8192 would have been the divergence it was meant to prevent. The state is bounded only by `room`, i.e. by `max_len`.
2. **The six that stood, and that the port now does.** State truncation defaults to the **first** `room` tokens, not the last. `truncate_left` is the exception, and the wheel sets it only for list states, which this port rejects. `room = max(0, max_len − len(ids) − 1)` — the `− 1` pays for the closing `[SEP]`, and `state[-room:]` is wrong when `room` is 0 because Python's `−0` is `0`. Markers at or past `max_len` are dropped, so `len(markers) != len(options)` is reachable and the head rejects an empty marker list rather than scoring zero options. Temperature is applied in decode, not in the head. A `noul` question with no criterion renders the fallback strings `"no, the statement does not hold"` / `"yes, the statement holds"`, and the labels are stripped and must be two distinct non-empty strings. Only `null` and `""` mean "no description"; `"0"` and `"false"` are real criteria. The stale HF copy got that one wrong.
3. **The fused-QKV name is not a prefix.** ModernBERT writes `attn.Wqkv.weight`, which a prefix-plus-`.weight` helper covers, and it has no bias. `nn.MultiheadAttention` writes `self_attn.in_proj_weight` and `in_proj_bias` — an underscore before the role, not a dot, and both exist. A prefix helper looks up `in_proj.weight`, finds nothing, and throws a message naming a key the checkpoint does not contain. `LoadFusedLinearSlice` takes the two keys.
4. **The key-padding mask is one entry per position, not per valid token.** A shorter mask is not a weaker mask. The consumer iterates positions, so a short mask leaves the tail unconstrained and the padding is attended to normally. The test that caught it pads the same real tokens and requires the marker logits to be unchanged.
5. **A constant input cannot test the FFN activation.** LayerNorm subtracts the mean, so a constant row is zero and both ReLU and GELU produce nothing. The probe that pins ReLU uses a non-constant row and a non-uniform weight, and element 0 is cross-checked against `torch.nn.LayerNorm` plus `relu` (196.504028). GELU on the same weights gives 171.740021.
6. **Compare ids, never token strings.** Laya's `tokenizer.json` is structurally the same shape as ModernBERT's and a different file. `AutoTokenizer.vocab_size` reports 50280; the real vocab is 50368. `[CLS]` 50281, `[SEP]` 50282, `[PAD]` 50283, `[MASK]` 50284, `[UNK]` 50280. Load `tokenizer/`, not the model root.
7. **The reported answer and the prompt text are different strings.** Getting this backwards still passes every bare-key test. The test that pins it uses a described option.

## What's next

1. ~~**#440 — tile-32 / 2×2 GEMM.**~~ **Measured, null (2026-09-29).** No longer the leading item — it was measured and it does not work on this device. The `2–3×` on the term that is ~99.9% of the *arithmetic* never materialised: all four geometries lost on every shape (0.58–1.01×, best cell 1.01× on the one already-weak shape and inside noise). The arithmetic share was never the time share; a 2026-09-29 leg profile measures **`BatchedAttention` at 57.0% of Laya wall-clock** (1266.87 of 2221.12 ms) against 39.2% for all GEMM together. **Attention, not GEMM, is the next GPU leg — #447** — and since that kernel currently ignores its band and sweeps the full `seqLen` three times, 57% is an upper bound on its banded cost. Full numbers in [tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) §10.1.
2. **#462 — wire the head onto `ModernBertGpuRunner`.** **Done** (2026-09-29): zero new kernels held, gated GPU-vs-CPU against this CPU head at 1e-3, passing at **1.1% of the bound**. See [The head on the GPU](#the-head-on-the-gpu-462-2026-09-29). Worth reading for the reason it came in 90× under a budget the encoder alone spends 56% of: a gate's tightness is a property of the quantity compared, not of the depth behind it.
3. ~~**#448 — mask-as-select.**~~ **Done** (2026-09-30, `khurram/448`). The fully-masked-row `NaN` hazard is closed at the source: the CPU mask now suppresses by assigning `-inf` to a suppressed cell rather than computing `score + (-inf)`, which is what let a `NaN` score escape. The head's CPU path is fixed by the same change as the encoder's, since both go through `AttentionKernels<T>.ApplyMask`. The GPU encoder's `max == -inf → zeros` clamp (prerequisite, landed in #449) was already an assign and so was never exposed to this class of failure; it is retained as the second line of defence.
4. **#447 — banded attention on the CPU.** The CPU path no longer builds a dense `[L, L]` mask (#476): the band and `validLength` are carried as metadata bounds, so there is no 2048 cap on the CPU path (the cap now constrains only the `ModernBertMasks.Build` reference helper). The GPU encoder carries the band inside the kernel, which is why the encoder benchmark runs at 4096.
5. **Structured states, multilingual, `typed-decisions`.** Out of scope, on purpose. A structured state throws `NotSupportedException` naming the decision. The English root checkpoint is near chance on `typed-decisions` zero-shot; that subfolder is a different model.

## References

- Wheel: `pip download laya==0.3.20 --no-deps`. `laya/common.py` is the maintained reference. The HF repo's `rl_common.py` is stale.
- Checkpoint: `hf download convaiinnovations/laya` into `samples/data/laya/` (gitignored). Encoder config in `encoder/`, tokenizer in `tokenizer/`.
- Gate: `python samples/NivaraInference/Python/laya_compare.py` (writes the wheel fixtures) then `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --inference-compare laya`.
- Upstream limitation, not ours: [NandhaKishorM/laya#185](https://github.com/NandhaKishorM/laya/issues/185).
- Encoder GPU path and the GEMM argument: [ACCELERATION.md](ACCELERATION.md), [MODERNBERT.md](MODERNBERT.md), and [tests/Nivara.GpuProbe/ILGPU.md](../tests/Nivara.GpuProbe/ILGPU.md) §10–§11, issues #449, #440, #448, #447.

## Synthetic weights (checkpoint-free)

`laya --synthetic-weights` (and `laya benchmark --synthetic-weights`) fabricates a tiny
ModernBERT encoder + decision head in the storage dtype and runs end-to-end without a
checkpoint, on CPU (native F16 storage / F32 compute) and Silk (F32/bf16 widened, or the
native fp16 device path).

- Honors `--precision` (f32 / bf16 / fp16 / native) and `--silk`.
- The single F32 `temperature` scalar is narrowed to Half on the native (F16 storage) path;
  precision impact is negligible and is documented here rather than special-cased.
- Silk supports the native fp16 device path for Laya's F16 checkpoint (`--precision fp16` /
  `native`); otherwise a Silk synthetic run stays F32/bf16 widened.

## Head training (Silk)

The decision head can be trained on the Silk (OpenCL) backend via `SilkLayaHeadTrainer`
(`src/Nivara.Extensions/Silk/SilkLayaHeadTrainer.cs`), which ships F32 and true BF16
(`CreateTrueBf16`) variants. The encoder stays frozen; only the head parameters train.

Reachable from the sample:

```
dotnet run --project samples/NivaraInference -c Release -- laya --synthetic-weights --silk train
```

This runs one forward / backward / Adam step on a seeded fixture, exports the checkpoint, and
reloads it through `LayaDecisionHead.LoadWeights(tensors, headLayerCount, actClassCount)`.

Parity gates: `SilkLayaHeadTrainerTests` (F32 vs CPU AutoDiff head) and
`SilkLayaHeadTrainerBf16ParityTests` (BF16 vs F32).

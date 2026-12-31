# Qwen2.5-0.5B-Instruct (Qwen/Qwen2.5-0.5B-Instruct)

Native function calling with **Qwen2.5-0.5B-Instruct** served as a plain `Microsoft.Extensions.AI.IChatClient` over Nivara's in-process `LlamaForCausalLM` engine — no LLM server, no Python runtime. `--qwen tools-weather` runs the real `<tool_call>` → `GetWeather` → `<tool_response>` → final-answer loop, capped at 3 iterations, and closes with a clean natural-language answer. `--qwen tools-nivara` does the same with real Nivara-backed tools (`analyzeSentiment`, `extractEntities`, `validateResponse` from `Nivara.Samples.NivaraAIFunctions`), subset-selectable via `--nivara-tools`.

Promoted Qwen sample code lives in `samples/Nivara.Samples/Chat/Qwen/` (`QwenChatClient<T>`, `QwenSampleTools`, `QwenToolCallParser`) and `samples/Nivara.Samples/Inference/` (`QwenChatTemplate`/`QwenToolParser` in `QwenTooling.cs`, `QwenHelpers`, `QwenToolLoop`); the NivaraChat Qwen entrypoints remain in `samples/NivaraChat/Qwen/` (`QwenMode`, `SilkQwenChatClient`). Tests: `tests/Nivara.Tests/Qwen/`.

The chat host (`NivaraChat --qwen`) loads native weights only (BF16 storage / F32 compute) and exposes no `--precision` flag: `SafeTensorsLoader.Read<BFloat16>` then `LlamaLoader.Load<float, BFloat16>`. `--silk` now runs the BF16 device path (BF16 storage / F32 compute) on the same native tensors; there is no separate F32-coercion note anymore (issue #1222).

Related Qwen work, tracked separately: #384 (qkvBias loader gap), #386 (Qwen distillation), #387 (BF16-in-memory SIMD-dot), #388 (fused BF16→F32 read), #390 (GGUF backend), #391 (revisit BF16 workarounds), #399 (backlog: `DecodeAttention` per-dot loop at large `kvLen`), #402 (P2: float single-pass sampling + REPL tokenize-prefix cache), #411 (backlog: RMSNorm gamma via `TensorPrimitives.Multiply`), #413/#414 (P2: fuse final RMSNorm + tied LM head), #416 (stretch: INT8 block-quantized weights — blocked on integer support in AutoDiff, see `docs/INTEGERS.md`).

## Model overview

The **second causal LM / generative model** and the function-calling + teacher-distillation showcase. It is a Llama-family causal LM with **biased Q/K/V projections** — the one additive `src/Nivara` gap.

- **Config**: `hidden_size=896`, `intermediate_size=4864`, 24 layers, `num_attention_heads=14`, **`num_key_value_heads=2` (GQA 14↔2)**, SiLU gated FFN, RMSNorm (`eps=1e-6`), RoPE with **`theta=1_000_000`** (10× SmolLM), `max_position_embeddings=32768`, `vocab_size=151936`, tied embeddings, **Q/K/V projections with bias**
- **Tokenizer**: GPT-2 byte-level BPE with an added **`Split` regex pretokenizer** and **added tokens** `<|im_start|>`/`<|im_end|>`/`<|tool_call|>`/`<|tool_response|>`/`<|tool_call_end|>`
- **KV cache**: `LlamaKVCache<T>` + `ForwardCached` — each generated token runs only its own position through the 24 layers instead of re-feeding the whole growing sequence
- **Function calling**: headed-`<tool_call>` JSON with `getWeather`, parsed by `QwenToolParser` and fed back as `<tool_response>`; both rendered prompts are **byte-verified against the HF `apply_chat_template` fixture** (206 + 258 ids, MATCH)
- **Distillation**: `distill` loads the teacher Qwen, classifies the 10 train sentences (FNV-1a word+bigram bag-of-words → 4096-dim features), caches the labels, then trains `SentimentMLP` (`Linear(4096→64)` + ReLU + `Linear(64→2)`) with `Adam<float>(1e-3)` + `CrossEntropyLoss` (~200 full-batch epochs inside `GradientUtils.Grad()`)

### Tool format

`tokenizer_config.json`'s `chat_template` shows Qwen2.5 uses `<tool_call>…</tool_call>` (added-token ids **151657 / 151658**) — *not* the `<|tool_call_start|>` markers of Qwen2, and *not* the SmolLM2 `HermesToolMessage` names. Tool results are rendered as a `user` turn wrapped in `<tool_response>…</tool_response>`.

### Special-token ids

| Token | Id | Role |
|---|---|---|
| `EndOfText` | 151643 | also the bos id; second eos |
| `<|im_start|>` | 151644 | ChatML turn opener |
| `<|im_end|>` | 151645 | primary eos (`eos_token_id[0]`) |
| `<tool_call>` | 151657 | added token, tool-call opener |
| `</tool_call>` | 151658 | added token, tool-call closer |

`generation_config.json` sets `eos_token_id: [151645, 151643]` — generation must stop on **either**. `bos_token_id` is 151643. `QwenChatClient` hard-codes `QwenIds.StopIds = [151645, 151643]`.

### Vocab-size subtlety

- `config.vocab_size` = **151,936** → the embed/head table is `[151936, 896]`.
- The base BPE vocab (`vocab.json`) holds **151,643** entries; generation/argmax must be able to name any of the 151,936 embed rows, so it runs over the config vocab.
- `tokenizer.json` adds 22 more → **151,665** known ids total (the "293-row tail" is the added-token gap between base vocab and embed table).
- Conclusion, applied: embed/head from config (151,936), argmax over `config.VocabSize`, BOS/EOS by id, the added tokens merged into the tokenizer.

### Tokenizer preamble divergence (Split + ByteLevel, not legacy GPT-2)

Qwen's `tokenizer.json` declares `pre_tokenizer: Sequence(Split(Isolated, regex), ByteLevel(use_regex:false))`. The legacy GPT-2 path applied the byte-level regex to the byte-mapped text *first*, which is what SmolLM's `Digits + ByteLevel(use_regex)` pipeline needs. Qwen is different: the **Split regex applies to the raw normalized text, then each chunk is byte-mapped** (`Isolated` semantics, no byte-level regex).

Fix: `Gpt2BpeTokenizer` now reads the declared `Split` regex from a `tokenizer.json` (when present) and routes encoding through `PretokenizeSplit` → per-chunk byte map. SmolLM's construction (no `tokenizer.json` / no Split) still takes the legacy GPT-2 path untouched. This was the fix (`48c789a`) that made Qwen tokenization match the HuggingFace reference.

### The load path (checkpoint → tensors)

```
config.json + model.safetensors + vocab.json + merges.txt + tokenizer.json
  → SafeTensorsLoader.Read<BFloat16> (BF16-on-disk, native storage; or Read<float> with --precision f32)
  → LlamaLoader.Load<float, BFloat16> + LlamaConfig.FromJson → LlamaForCausalLM<float, BFloat16>
  → Gpt2BpeTokenizer  (Qwen Split-regex pretokenizer + added tokens)
```

> **Native default (issue #1217).** Qwen now defaults to **native** loading: BF16 weights stay BF16 at rest (~942 MB) and compute runs in F32, widening in-register via the mixed-dtype kernels (`LlamaForCausalLM<float,BFloat16>`, `Linear<float,BFloat16>`, `MixedMatMul*`). No second full-checkpoint copy is held. `--precision f32` is the explicit widened-on-load path (the previous default, ~1.88 GB resident). `--precision bf16` keeps uniform BF16 storage/compute for benchmark/plain runs; `fp16` stays rejected (Half's range/precision is insufficient for Qwen2.5-0.5B). `qwen distill` requires gradients and therefore stays on the widened F32 path — passing `--precision native` there is rejected with a named guard ("requires widened F32 weights"). `qwen --silk` now runs the BF16 device path on native/default (BF16 storage / F32 compute, issue #1222); an explicit `--precision f32` keeps the F32 device path. On the Silk device path native and explicit `--precision bf16` are the same run (BF16 weights on device, F32 activations). On Silk, `--precision fp16` is rejected for qwen too (Half range/precision) — there is no fp16 storage/device path for the Qwen runner, and NivaraInference will not silently coerce to bf16/f32. See [docs/SILK.md](SILK.md).>
> **Why native is the default now** — `Vector<BFloat16>` is still **unsupported** on .NET 11 (`IsSupported == false` at every width), so BF16 *compute* would fall back to a scalar BCL path; but storage stays BF16 and the dot kernels widen each lane in-register (F32 FMA math on bf16 storage at rest, results rounded back to bf16 for the next layer) — the same mechanism as `--precision bf16` (#407), now the default for storage. The widen is **lossless** (BF16 *is* the top 16 bits of float32). Full rationale, A/B numbers, and `WidenBf16ToF32` mechanics live in **[`docs/BFLOAT16.md`](BFLOAT16.md)**; *Making Qwen fast* below retains the benchmark tradeoff.

### The renderer: `QwenChatTemplate` (byte-exact vs Torch)

`Render(IEnumerable<ChatMessage>, bool addGenerationPrompt)` mirrors HuggingFace's `apply_chat_template` for this checkpoint exactly:

- A leading `system` message is used verbatim; otherwise the default `"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."` turn is emitted (the template's `else` branch).
- `user` / `system` turns: `<|im_start|>role\n{text}<|im_end|>\n`.
- `assistant` with tool calls: `<|im_start|>assistant` + per-call `\n<tool_call>\n{"name": "...", "arguments": {...}}\n</tool_call>` + `<|im_end|>\n`.
- `role == tool` messages become a `user` turn: `<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n` (no newline before `<|im_end|>` — the fixtures pin this).
- `addGenerationPrompt` appends `<|im_start|>assistant\n`.

`BuildToolsSystemMessage(tools)` bakes the tool-mode system turn (`# Tools` instructions + `<tools>` schemas + the `<tool_call>` exemplar), byte-identical to the checkpoint template's `{%- if tools %}` branch.

JSON layout is handwritten to reproduce Jinja `tojson`: spaces after `:`/`,`, and `UnsafeRelaxedJsonEscaping` (literal `'`, `°`, no HTML/Unicode escaping) — `QwenJson.ToSpaced`. `JsonObject`/`JsonArray` preserve insertion order, so the schema matches the reference property order.

The byte-exact pins are the ground-truth fixtures `qwen_tool_prompt.txt` / `qwen_tool_final_prompt.txt` in the gitignored model dir, compared byte-for-byte by `QwenChatTemplateTests`. The round-trip test parses the fixture's tool-call turn and re-renders it — the exact parse→render cycle the live loop performs — and asserts the result is the fixture.

### The parser: `QwenToolCallParser`

`Parse(text, knownToolNames)`:

1. Strict `JsonDocument` parse of each `<tool_call>(.*?)</tool_call>` block (spacing-agnostic). Requires `name` (string) + `arguments` (object); `arguments` properties become the `FunctionCallContent.Arguments` dict (values are cloned `JsonElement`s — the "correct dict" fix).
2. On `JsonException` (or wrong shape), a tolerant regex fallback extracts `name` and stores the unparseable remainder under `__raw` so the failure is observable, never silently dropped.
3. `knownToolNames` canonicalizes the emitted name by case-insensitive match (so `GetWeather` still resolves to the registered `getWeather` AIFunction); unknown names pass through as emitted.

### The client: `QwenChatClient<T>`

`IChatClient` over `LlamaForCausalLM<T>` + `Gpt2BpeTokenizer` + `LlamaKVCache<T>`:

- **Inference-default (ADR-001/002):** `model.Eval()`; the client never enters a `GradientUtils.Grad()` scope, so every operation short-circuits to the non-grad span path and no graph nodes are ever built (the ADR-002 inference-default guard).
- **Generation:** render → `tokenizer.Encode` → KV-cached prefill (one batched `ForwardPrefill` over the whole prompt, capturing K/V into the cache) → per-token `ForwardCached` → decode → parse. Greedy (`ArgMax`) is the default; `temperature > 0` switches to a temperature softmax with optional top-p nucleus filtering, drawn from a seeded shared RNG. Stops on `QwenIds.StopIds` (151645 or 151643).
- **`GetResponseAsync`:** returns exactly one assistant message — `FunctionCallContent`s when `<tool_call>` blocks parsed, else a single `TextContent` — and invokes the optional `turnCallback` with the raw decoded text for live printing.
- **`GetStreamingResponseAsync`:** yields one `ChatResponseUpdate` per generated id, decoded per-token.
- No KV-cache path available (`useKvCache: false`): full `model.Forward(ids)` per step (numeric-identical, slower).

### The loop: `--qwen tools-weather`

`QwenMode` wires the client through MEAI 10.9.0's `FunctionInvokingChatClient` as `new FunctionInvokingChatClient(inner) { MaximumIterationsPerRequest = 3 }`, passing `ChatOptions.Tools = [weather]` per request. `QwenSampleTools.GetWeather` is a deterministic `AIFunction` (`getWeather`, description `"Gets the current weather for a city. Returns a short description like 'Sunny, 22°C'."`, param `city`). The system turn is the baked `BuildToolsSystemMessage([weather])` so the first render is byte-identical to the Torch tools prompt.

Observed transcript (real run, F32, greedy):

```
You: What's the weather in Paris?
[assistant → getWeather(city: Paris)]
[tool] Partly cloudy, 18°C. Light breeze from the northwest.
Qwen: The weather in Paris is partly cloudy with a temperature of 18°C. The light breeze from the northwest is expected.
[3 turn(s) in 342567 ms]
```

Two model generations (tool-call turn + final turn), loop closes within the cap (the 343 s figure includes the ~1-min in-process F32 load of the 988 MB BF16 checkpoint). **This transcript is the pre-Qwen-fast baseline (PR #385 era, 2026-09-05):** on the current code the same run is dramatically faster — every prompt token no longer walks the whole model (P0-1 batched prefill), and each decoded token runs the fused block path (`#404`; see *Making Qwen fast* below — current benchmark protocol measures ~116.5 ms/token decode, 13.4× cache-vs-full, on the 16-logical-processor machine). `--smollm chat|plain` is untouched; `--qwen chat|plain` are plain streaming modes with the same generation core.

## How this model improved the library

### Additive `src/Nivara` change — biased Q/K/V projections (#384)

Qwen's attention projections **have bias** (`q_proj.bias` etc.), unlike SmolLM's. `LlamaCausalAttention<T>` gained a `qkvBias` ctor flag (default `false` — SmolLM semantics unchanged); `QProj/KProj/VProj` are built `bias: qkvBias`, `OProj` stays unbiased. Issue #384 tracks the gap.

```csharp
var attn = new LlamaCausalAttention<T>(hiddenSize, numHeads, numKeyValueHeads,
    maxPositionEmbeddings: 32768, ropeTheta: 1_000_000f, qkvBias: true);
var block = new LlamaDecoderBlock<T>(hiddenSize, numHeads, numKeyValueHeads,
    intermediateSize, rmsNormEps: 1e-6f, maxPositionEmbeddings: 32768,
    ropeTheta: 1_000_000f, qkvBias: true);
```

Semantics:
- `qkvBias` defaults to **`false`** — canonical Llama/SmolLM, byte identical to prior releases.
- When `true`, only **Q/K/V** projections carry a `bias` parameter; `OProj` and the FFN projections stay bias-free, matching Qwen2 architecture.
- `LlamaLoader.Load` **auto-detects** biased checkpoints from safetensors (presence of `model.layers.0.self_attn.q_proj.bias`) and passes `qkvBias: true` through — Qwen2.5 loads with zero caller changes.
- Backward is verified end-to-end: `qkvBias=true` forward output, input gradient, and Q/K/V bias gradients match PyTorch bit-for-bit within tolerance.

### What was added where (core vs sample-scoped)

| Piece | Location | Notes |
|---|---|---|
| `qkvBias` flag on `LlamaCausalAttention<T>` / `LlamaDecoderBlock<T>` | **core** `src/Nivara/AutoDiff/Nn/` | the one additive core change (#384); default `false`, SmolLM unchanged |
| `SafeTensorsLoader.Read<float>` fused BF16→F32 (SIMD `WidenBf16ToF32`) | **sample** `samples/Nivara.Samples/` | #388; BF16 widen fused into the read, no interim `ushort[]`, ~1 GB less peak memory |
| `LlamaForCausalLM<T>` | **core** `src/Nivara/AutoDiff/Nn/` | reference Llama-family causal-LM model |
| `LlamaConfig`, `LlamaLoader`, `StateDictLoader` | **sample** `samples/Nivara.Samples/` | Qwen loads via the same route SmolLM uses |
| `Gpt2BpeTokenizer` Qwen preamble | **sample** `samples/Nivara.Samples/` | `Split`-regex pretokenize + added-token merge |
| `LlamaKVCache<T>` + `ForwardCached` | **sample** | per-token KV-cached decode |
| `QwenChatClient<T>`, `QwenChatTemplate`, `QwenToolCallParser`, `QwenSampleTools` | **sample** `samples/Nivara.Samples/Chat/Qwen/` + `samples/Nivara.Samples/Inference/` | the `IChatClient` + tool loop |
| `TensorsHelper.MultiplyCore` single-row GEMV fast path (`bTransposed && aRows == 1`) | **core** `src/Nivara/Tensors/TensorsHelper.cs` | P0-2 (#398); every decode matmul dots the weight row directly — no rent, no identity `CopyTo`, no clear-on-return |
| `AttentionKernels<T>.DecodeAttention` | **core** `src/Nivara/AutoDiff/Operations/AttentionKernels.cs` | P0-3 (#400); fused single-query GQA decode attention — zero-copy cache reads, virtual GQA mapping, no `BlockCopy` / `GqaRepeatKV` |
| `LlamaCausalAttention<T>.ForwardCore` + `AttentionKernels<T>.BatchedAttention` | **core** `src/Nivara/AutoDiff/Nn/LlamaCausalAttention.cs` + `Operations/AttentionKernels.cs` | #403; shared core with per-KV-head K/V capture; fused GQA-aware batched prefill attention (no repeat expansion, no mask alloc) |
| `LlamaForCausalLM<T>.ForwardPrefill(int[] ids, LlamaKVCache<T> cache)` | **core** `src/Nivara/AutoDiff/Nn/` | P0-1; batched `[L, hidden]` prompt prefill with K/V capture — one weight read for the whole prompt instead of L full-model walks |
| `ForwardCachedFused` / `ForwardPrefillFused` + `LlamaFusedKernels.DecoderBlockFused` | **core** `src/Nivara/AutoDiff/Nn/` | #404; whole per-token block over span/scratch buffers, zero steady-state allocs; public opt-out toggle, default `true` |
| bf16 benchmark/synthetic (`--precision bf16`, `SafeTensorsLoader.Read<BFloat16>`, widen on by default via `NivaraPrimitives.DisableWidenSimd`) | **sample** `samples/Nivara.Samples/` + `samples/NivaraChat/` | #407; weights stay `BFloat16` and widen in-register per dot (F32 FMA math); benchmark/synthetic modes only — tools/distill stay float |

### What was not reusable from Phase B (and why)

1. **Tool format.** Phase B rendered SmolLM2-Hermes `HermesToolMessage` style and used `v3` JSON names; Qwen emits plain `<tool_call>` JSON. The parser and renderer are Qwen-specific.
2. **`FunctionInvokingChatClient` binding.** In MEAI 10.9.0 the tool binder consumes `FunctionCallContent.Arguments` as an `IDictionary<string, object?>`. Phase B's `BuildToolCallContents` JSON path was fragile and could produce a mangled dict (the silent-failure root cause). The Qwen client **builds the dict from the parsed JSON** (`QwenToolCallParser`), so the binder always sees a correct, serializable argument map.
3. **Assistant-turn contents.** `ChatMessage.Text` is *read-only* (derived from `Contents`). A tool-call assistant turn carries **only** `FunctionCallContent` — adding `TextContent` alongside double-renders the turn in the next request.
4. **Tool JSON schema source.** `AIFunction.JsonSchema` is unusable byte-for-byte: it emits `description` before `type` and escapes `'` as `\u0027`. The renderer builds the schema **manually** from `AIFunction.UnderlyingMethod` + `[Description]` attributes with type-first property order and literal characters (`QwenChatTemplate.ToolJson`), matching Jinja `tojson`.

## Library features used

| Capability | Where exercised |
|---|---|
| `LlamaCausalAttention<T>` `qkvBias` (biased Q/K/V) | 24 biased-attention layers (14 Q / 2 KV heads, GQA) |
| `LlamaKVCache<float>` + `ForwardCached` | Per-token cached decode (each new token runs only its position) |
| `LlamaForCausalLM<T>` greedy decode (inference-default) | Tool-call turn (19 tok) + answer turn, no `GradientUtils.Grad()` scope |
| Function-calling loop (`QwenToolParser` + `<tool_call>`/`<tool_response>`) | `getWeather` → tool result fed back → final answer |
| `Gpt2BpeTokenizer` `Split`-regex pretokenizer + added tokens | Qwen tokenizer path (byte-verified against the HF fixture, 206/258 ids) |
| `SafeTensorsLoader.Read<float>` fused BF16→F32 (`WidenBf16ToF32`) | Default load (BF16-on-disk → F32, memory-mapped, ~1.3 s median warm Release, ~1.88 GB peak managed) |
| `TensorsHelper.MultiplyCore` single-row GEMV fast path (`bTransposed && aRows == 1`) | #398; every decode matmul (Q/K/V/O proj, FFN, LM head) — 5 → 36 ops/s on the LM head row |
| `AttentionKernels<T>.DecodeAttention` | #400; fused single-query GQA decode attention (zero-copy cache reads, virtual GQA mapping, ~26 KB B/op flat vs kvLen) |
| `LlamaForCausalLM<T>.ForwardPrefill` + `AttentionKernels<T>.BatchedAttention` | #401/#403; batched `[L, hidden]` prefill with K/V capture; fused GQA-aware prefill attention (alloc −6.4% at [256 tok]) |
| `LlamaDecoderBlock<T>.ForwardCachedFused`/`ForwardPrefillFused` + `LlamaFusedKernels.DecoderBlockFused` | #404; fused per-token block, zero-alloc decode (decode block 131,985 → 1 B/op) |
| bf16 benchmark/synthetic (`--precision bf16`; BFloat16 weights widen in-register per dot) | #407; benchmark/synthetic modes only — tools/distill run F32 |
| Teacher distillation inside `GradientUtils.Grad()` | `SentimentMLP` 200-epoch training + linear baseline vs DistilBERT SST-2 eval table |
| FNV-1a word+bigram feature hashing (4096-dim BOW) | Student/linear input features from raw sentences |
| Resumable label cache + `--force` | `qwen_distill_labels.json` merge/recompute |

## Verification

### Regenerating Qwen parity fixtures (issue #1223)

The parity tests below depend on PyTorch-generated fixtures in the (gitignored) checkpoint
directory. They are now committed for `qwen2.5-0.5b-instruct` (see `.gitignore` exceptions),
so a clean checkout that also has the checkpoint runs the gates instead of skipping. To
regenerate them (or to refresh after a tokenizer/model change), run both reference
generators from the repo root against a Python 3.12 + PyTorch 2.13 + transformers 5.14
environment with the checkpoint already at `samples/data/qwen2.5-0.5b-instruct/`:

```bash
python samples/NivaraInference/Python/qwen_tool_reference.py
python samples/NivaraInference/Python/qwen_plain_reference.py
```

Both scripts write their outputs in place. Expected files and byte sizes:

| File | Bytes | Notes |
|---|---:|---|
| `qwen_tool_prompt.txt` | 870 | rendered tools prompt (LF) |
| `qwen_tool_prompt_ids.bin` | 824 | 206 int32 |
| `qwen_tool_final_prompt.txt` | 1097 | rendered final prompt with tool result |
| `qwen_tool_final_prompt_ids.bin` | 1032 | 258 int32 |
| `qwen_tool_ids_py.bin` | 168 | 42 int32 (19 tool + 23 final) |
| `qwen_tool_logits_py.bin` | 607744 | 151936 float32 (final position) |
| `qwen_plain_prompt.txt` | 178 | rendered plain prompt (LF) |
| `qwen_plain_prompt_ids.bin` | 144 | 36 int32 |
| `qwen_plain_ids_py.bin` | 28 | 7 int32 |
| `qwen_plain_logits_py.bin` | 607744 | 151936 float32 (final position) |

The gates (`QwenInstructParityTests`, and the new native checks in
`QwenNativeCheckpointTests`) skip with an explicit reason when any of these (or the
checkpoint) are absent.

### Torch parity (`QwenInstructParityTests`, 13 tests)

- The model/tokenizer load through `LlamaLoader` / `Gpt2BpeTokenizer` with zero *caller* changes (10 tensor names, `tie_word_embeddings`, q/k/v bias variant).
- **Tool turn: 19/19 ids byte-exact** vs the Torch greedy reference — the structural function-call contract (`<tool_call>` … `</tool_call>`, id-exact).
- **Final turn: semantic parity, with the tie-flip provably a near-tie.** At generated index 9 the F32 model assigned **0.0234 logits** separating `' high'` (19.38) vs `' temperature'` (19.40); PyTorch (computing in BF16, `torch_dtype="auto"`) resolves that hairline differently, so exact token ids diverge. The oracle is decode-then-compare: the final answer is asserted for the weather conclusion (`partly cloudy` / `northwest`), not exact ids.
- Last-row logits over the fixed Torch trajectory: worst observed absolute diff **0.399** on a low-probability tail entry (~2.3% of max-logit magnitude), argmax = 151645 (`<|im_end|>`) intact. Honest tolerance envelope: 3% relative + 0.5 absolute floor.
- Qwen pretokenization parity: the Split-regex finding from above is pinned by tokenizer tests (ids equal the HF `AutoTokenizer` reference).

### BF16 loader gap + benchmark (`SafeTensorsLoaderBf16Tests`, #388)

- **Single fused load**: `SafeTensorsLoader.Read<float>(path)` reads a BF16 checkpoint and widens directly into each tensor's `float[]` via `WidenBf16ToF32(ReadOnlySpan<ushort>, Span<float>)` — a `Vector<ushort>` SIMD chain (`Vector.Widen` → `<<16` → reinterpret) with a scalar tail for partial vectors, run **during the read** with **no interim `ushort[]`** (one pass). All 65,536 BF16 patterns property-match the scalar reference (`WidenBf16ToF32_AllBitPatterns_MatchesScalarReference`).
- **Qwen checkpoint load** (988 MB BF16, on this machine, Release): the fused `Read<float>` finishes in roughly **1.1–1.4 s** (median ~1.3 s warm [#392]) — it does **not regress** the earlier two-step path (2.07–2.16 s [#388]) and its peak **managed** memory drops ~1 GB in two steps: no interim `ushort[]` (#388) and no full-file `byte[]` — the string-path read memory-maps the file and touches each tensor's pages on demand (#392). Peak managed heap: **2.83 GB → 1.88 GB** (measured A/B). The mmap read is ~1.6× slower than a warm `ReadAllBytes` copy (per-page soft-fault overhead for random per-tensor access), so the managed-heap saving trades ~0.5 s on the one-time model load; physical working set is similar either way (the OS page cache holds the file either way). Earlier docs claimed the two-step was "~2.5× faster / half the RAM", but that compared a half-size `ushort[]` output (no widen) against a full-size `float[]` output (with widen) — a meaningless apples-to-oranges metric, since both paths end at F32. With the widen fused in at equal F32 output, the two-step offered no timing or memory win and was removed (#388).

### Qwen tool-calling (this work, 12 new tests)

- `QwenChatTemplateTests` (4): the tool prompt and the assistant-tool-call + tool-response final prompt render **byte-identical to the Torch fixtures**, including the parse→render round trip; plain-chat renders the default system turn; the tools system message contains the instructions + schema.
- `QwenToolCallParserTests` (7): canonical, compact, multi-call, case-insensitive name canonicalization, unknown-name passthrough, no-tool → empty, malformed → tolerant `__raw` fallback.
- `QwenToolsWeatherLoopTests` (1, model-gated, ~5m35s): the real `FunctionInvokingChatClient` loop emits `<tool_call>`, executes `GetWeather`, feeds back the result, and closes with a non-blank final answer containing `partly cloudy` — within the cap.
- CLI acceptance: `--qwen tools-weather --text "What's the weather in Paris?"` → transcript above, clean answer, loop terminates.
- Regression: 17 earlier parity-loader tests re-run green.

### Qwen-fast verification (perf-era suites)

- **P0-2 (GEMV fast path):** full suite **3449 passed / 0 failed**; parity tests lock single-row == row 0 of a two-row run, Dot-vs-Dot bit-exact for float/double, Half/BFloat16 widen-path parity, cold-pool alloc guard.
- **P0-3 (fused decode attention):** `LlamaCausalAttentionTests` 12/12 — fused output equals the `GqaRepeatKV` + `MultiHeadAttention` slow path within 1e-5 across GQA 14/2 · 8/4 · 12/4 · 8/8, virtual-mapping pin, cache-vs-full parity, steady-state zero-alloc guard, no graph node outside `Grad()`.
- **P0-1 (batched prefill):** `LlamaForCausalLMPrefillTests` + KV-cache/attention fixtures 21/21 + full suite **3458 passed / 1 failed** (the failure is the unrelated `Transpose_PerformanceProbe_TiledKernelBeatsBclViewMaterialization` #136 timing probe); real-checkpoint `QwenInstructParityTests` green.
- **#403 (fused batched attention):** targeted 18/18 (GQA parity 4/2 · 8/2 · 14/2 at 1e-5, kernel-level `BatchedAttention` vs the MHA reference, graph guards, KV capture, 36-token plain seat) + `QwenInstructParityTests` plain 36/36 + greedy 7/7; **#408** generated fixtures activated.
- **P1 BF16 (#407):** `LlamaCausalLMBf16ParityTests` 2/2 (greedy argmax matches through full forward, prefill, and 8-step KV-cached decode; logits within prefill/decode ~1e-4); guardrail neighborhood 16 pass / 2 skip (the skips are the pre-existing #406 model-test fixture issue, unrelated).
- **#404 (fused decoder block):** targeted 42/42 — block-level fused-vs-per-op parity **bit-identical** (qkvBias on/off), model-level toggle A/B, prefill parity, bf16 parity (both f32 and bf16 models route fused by default); harness gate `--compare qwen-decode-block-baseline.json --only Qwen --runs 3` → **16/16 PASS**. The parity suite also caught and fixed a real defect during development (in-place PostNorm clobbered the residual — `77b3df8`).
- Full-suite runs after #403/#404/P1-BF16 were deferred by human decision (targeted fixtures + same-state gates accepted; the P0-1 full suite was the last whole-suite run on the perf branch).

## Performance

Release benchmark (last reading) — v1.5.8 evidence checked (`release/v1.5.8/benchmark-manifest.json`, `status.txt` PASS_COMPOSED). No Qwen inference artefact was captured in v1.5.8 (no `nivarainference-*-qwen*` files; qwen not present in `nivarainference-cpu.txt`/`nivarainference-silk.txt`). Qwen rows below remain carried from v1.5.5 with explicit provenance; no new numbers and no cross-session ratios. v1.5.9 did not rerun the plain-prompt benchmark. Supplementary GGUF Silk captures from staging were copied to `release/v1.5.9/qwen-bench/`; they are not the plain-prompt pair and no ratio was computed from them.

- Carried source (v1.5.5): `release/v1.5.5/nivarainference-cpu.txt`, `release/v1.5.5/nivarainference-silk.txt` (manually terminated run, `status.txt` missing). Machine/session: Intel Core Ultra 7 255H, 16 logical processors, .NET 11.0.0, Windows 11; Silk on `Intel(R) Graphics` OpenCL (driver version not recorded).
- Comparability rule (unchanged): CPU tool-call benchmark is diagnostic/non-comparable to Silk plain-prompt; comparable pair is `qwen --plain benchmark` (CPU) vs `qwen --silk benchmark` (Silk) with same prompt/cap/protocol.

<!--hidden-start:qwen-perf-->
| Model | Capture | Result | Notes |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | CPU plain prompt (`qwen --plain benchmark`) | (carried v1.5.5) captured in `release/v1.5.5/nivarainference-cpu.txt` | Not rerun in v1.5.8; comparable protocol with Silk plain prompt when rerun |
| Qwen2.5-0.5B-Instruct | Silk plain prompt (`qwen --silk benchmark`) | (carried v1.5.5) two plain-prompt blocks: medians 936 ms and 878 ms | Not rerun in v1.5.8; same prompt/cap/protocol as recorded; no cross-profile ratio reported |
| Qwen2.5-0.5B-Instruct | CPU tool-call benchmark | (carried v1.5.5) captured (diagnostic) | Not rerun in v1.5.8; not comparable to Silk plain prompt; no ratio |
<!--hidden-end:qwen-perf-->

For cross-model context see the [NivaraInference README](../samples/NivaraInference/README.md#performance-benchmarks).

### Making Qwen fast (Qwen-fast)

The Qwen inference path started from the pre-Qwen-fast baseline above (two generations ≈ 343 s for the weather turn) and went through a measured performance program (issues/PRs #398–#415, branch `khurram/qwen-perf`). Every entry below is executed work with evidence — nothing is speculative. The authoritative row history lives in **`tests/Nivara.PerformanceTests`** (its README documents the measurement protocol: child-process medians via `--runs n`, `--only <substring>` gates, gate defaults minOps 90% (fixed 25% for bandwidth-bound Qwen rows — issue #420) / alloc ≤ baseline × 1.01 / gen0 ≤ baseline + 0.05) with committed same-machine artifacts `qwen-{fast,gqa,prefill,decode-block}-{baseline,postfix}.json`. Caveat that still stands: the 2026-09-08 `qwen-prefill-baseline.json` predates the `--only` filter and is cross-machine — re-baseline fresh per item on the machine you measure on.

#### What the review found (pre-execution, 2026-09-05)

- **Prefill was O(L) full-model walks.** `SeedCache` ran `ForwardCached` once per prompt token; each walk re-read every weight (~2 GB F32), i.e. ≥120 GB of DRAM traffic for a 60-token tool prompt before the first generated token.
- **Every decode matmul copied the weights first.** `MultiplyCore` rented a transposed copy of B (`b.CopyTo(bT)`, clear-on-return) for every `aRows == 1` matmul; the LM head alone identity-copied ~545 MB per token on top of the ~545 MB dot read. Premise correction (measured, sourced from the runtime): `ArrayPool<T>.Shared` *does* pool the 136M-element bucket — the cost was memory traffic + clears, not fresh alloc/GC churn (~2.7 GB/token on the LM head op alone).
- **Decode re-materialized attention every step.** Full KV-prefix `Buffer.BlockCopy`, `GqaRepeatKV` ×7 blowup over the whole prefix, head repack, and a fresh all-zeros mask — `O(newLen·numHeads·headDim)` copies per layer per token.
- **Per-op tensor boxing.** ~150–200 `T[]` + `NivaraColumn<T>` + `ReverseGradTensor` allocations per decoded token.
- F32 decode ceiling at ~30 GB/s effective bandwidth: ~15–20 tok/s (theory).

#### Executed improvements and measured deltas

| Item | What changed | Key measured delta |
|---|---|---|
| **P0-2** single-row GEMV fast path (#398) | `TensorsHelper.MultiplyCore` dots the weight row directly for `bTransposed && aRows == 1` — no rent, no identity copy, no clear | LM head matmul 5 → 36 ops/s (**+620%**); FFN 61 → 529 ops/s (+767%); Q/K/V/O proj +940%; bit-identical numerics |
| **P0-3** fused decode attention (#400) | `AttentionKernels<T>.DecodeAttention`: zero-copy cache reads, virtual GQA mapping, no `BlockCopy`/`GqaRepeatKV`/repack/mask | decode-attn +62–177% across kvLen 64/128/256; B/op **21×/41×/81×↓** to a flat ~26 KB (kvLen-independent) |
| **P0-1** batched prefill (#401) | `LlamaForCausalLM<T>.ForwardPrefill`: one `[L, hidden]` forward captures K/V at absolute positions | prefill 5,566 → **747 ms** (~7.4×); KV-cache total 7,635 → 2,808 ms · 3.1 → 8.5 tok/s (~2.7×) |
| **#403** fused batched attention | `AttentionKernels<T>.BatchedAttention` + `LlamaCausalAttention.ForwardCore` refactor; per-KV-head packs only, no repeat, no mask | same-state A/B seed[256]: +0.1% time, **alloc −6.4%**; all seed rows −5.6…−6.4% |
| **#404** fused decoder block | `ForwardCachedFused`/`ForwardPrefillFused` + public `LlamaFusedKernels.DecoderBlockFused` (default on, opt-out); zero-alloc decode, one rented workspace per layer for prefill | decode block 131,985 → **1 B/op**; decode fwd 3,620,919 → **619,631 B/op** (logits floor); seed rows −96…−99%; gen0 → 0; E2E **116.5 ms/token (6.2 tok/s), 13.4× cache-vs-full** |
| **P1 BF16** on-the-fly (#407) | `--precision bf16`: weights stay `BFloat16` (~942 MB), widened in-register per dot (`NarrowFloatKernels.DotBf16Core`, F32 FMA); benchmark/synthetic only | measured **uniformly slower** on the i5-1135G7 (prefill 1.9–2.2×, decode 1.6–1.8×); halves memory/traffic — win expected on AVX-512/HBM |
| **#408** plain-prompt coverage | `qwen benchmark --plain` / `qwen --plain` + Torch fixtures (`qwen_plain_*`) + parity | 36/36 tokenizer ids, greedy 7/7 ids "The capital of France is Paris."; real-checkpoint plain 36-tok: prefill 1,758 ms, decode 243 ms/tok, **6.1×** |

**Post-perf E2E anchors** (synthetic 64-token prompt + 24-token decode, median of 3, this 16-logical-processor machine): KV-cache decode **116.5 ms/token (6.2 tok/s)**, prefill **941 ms**, cache total **3,737 ms / 24 tok**, full re-forward 2,074 ms/token → **13.4×** cache-vs-full — an ≈4.5–4.9× decode speedup over the pre-#404 ~524–571 ms/token on the same protocol. Real-checkpoint plain seat: prefill 1,758 ms, decode ~243 ms/token, 6.1×. (The P0-1-era 86.2 ms/token decode was a different, faster machine — cross-machine numbers are not comparable.) The dedicated-machine full E2E refresh (distill cycle + benchmark + tools rows in Release) is tracked in **#386**.

#### Decode throughput

| Scenario | Load parse | KV-cached per-token | Full re-forward per-token | Speedup |
|---|---|---|---|---|
| f32 fused, synthetic 64+24-tok prompt/decode (median-of-3, #404) | — (synthetic) | **116.5 ms/token · 6.2 tok/s** | 2,074 ms/tok | **13.4×** |
| f32 fused, real checkpoint, plain 36-tok prompt (warm single-shot, #403/#408) | ~1.3 s median warm (1.1–1.4 s) | **243 ms/tok** | — | 6.1× |
| f32 fused, real checkpoint — **historical pre-Qwen-fast** (2026-09-06) | ~1.3 s median warm (1.1–1.4 s) | 9,153 ms/tok (Release) | 10,757 ms/tok (Debug) | — |

#### Distill eval (`qwen distill --teacher-examples 3`, 2026-09-06, Release build)

| Model | Accuracy |
|---|---|
| Teacher (Qwen2.5-0.5B-Instruct, `classify_sentiment` tool) | 4/8 (50%) |
| Student (`SentimentMLP`, 3 teacher-labeled train rows) | 4/8 (50%) |
| Linear baseline (BOW 4096→2) | 4/8 (50%) |
| DistilBERT SST-2 (dedicated fine-tuned classifier) | 8/8 (100%) |

#### Remaining / not done

| Item | Issue | Notes |
|---|---|---|
| P2 — float single-pass sampling + REPL tokenize-prefix cache | **#402** | `temperature > 0` only; default greedy path unaffected |
| P2 — fuse final RMSNorm + tied LM head into fused decode | **#413** | decode fwd already at the ≈608 KB logits floor; fuses the last chain |
| P2 — fuse final Norm + LM head into prefill | **#414** | seed rows B/op: [8] 934,124 → 877,464; [16] 1,029,580 → 914,795; [64] 1,480,031 → 1,021,444; [256] 4,301,627 → 2,459,899 (h0/h1 rented from ArrayPool; postfix `qwen-decode-block-postfix.json`); gen0 steady-state 0 except 256-tok 0.33 noise || Backlog — `DecodeAttention` per-dot loop at large `kvLen` | **#399** | small at Qwen chat context; grows toward 32k positions |
| Backlog — RMSNorm gamma as `TensorPrimitives.Multiply` | **#411** | kernel cleanup; no E2E win expected |
| Backlog — keep BF16 in memory as `ushort` + SIMD-dot (skip load-time widen) | **#387** / **#391** | revisit when `Vector<BFloat16>` SIMD lands |
| Stretch — GGUF backend | **#390** | load-format only; reuses renderer/parser/loop wiring |
| Stretch — INT8 block-quantized weights (llama.cpp-style Q8, ~4× traffic cut, ~65+ tok/s ceiling) | **#416** | **blocked**: AutoDiff requires `IFloatingPointIeee754<T>` — integer-tensor support first (`docs/INTEGERS.md`) |

**Not worth investing now** (recorded so the reasoning survives): precomputing a transposed weight-view cache — weights already live in the transposed-B layout the P0-2 fast path dots directly; parallelizing decode — `aRows == 1` keeps the `ShouldParallelize` gate off by design, parallelism belongs in batched prefill; speculative decoding / top-k tricks — greedy argmax is already a single scan and the win is in memory traffic, not the scan.

### GGUF backend (#390, #1814, #1817)

CPU GGUF load/inference is available for Qwen2.5 (qwen2 GGUF, Q4_K_M artifact path). The `--gguf <path>` option loads weights from a GGUF file and reuses the HF tokenizer/config directory (`samples/data/qwen2.5-0.5b-instruct`) for tokenizer/config files (D2; no silent fallback).

Example (CPU, plain prompt):

`dotnet run -c Release --project samples/NivaraInference -- qwen --gguf %USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515 --plain --text "What is the capital of France?"`

Example (Silk/OpenCL, plain prompt):

`dotnet run -c Release --project samples/NivaraInference -- qwen --gguf "%USERPROFILE%\.ollama\models\blobs\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515" --silk --plain --text "What is the capital of France?"`

Notes:
- `--gguf --silk` is supported for the locked Qwen2.5 Q4_K_M GGUF path and for other decoder-supported Llama-family GGUFs. Q4_K/Q5_0/Q6_K/Q8_0 use native quantized GEMV/GEMM. Q4_0 uses native `gemm_q4_0` on the raw GGUF bytes. F16 and BF16 projections and LM heads use the existing narrow GEMMs on transposed 16-bit buffers (#2140). Embedding gather for those types still uses a dequantized F32 table. Unsupported tensor types still fail loudly.
- `profile` is a `--silk`-only GGUF mode (`qwen --gguf <path> --silk profile`): it enables per-phase decode profiling and prints the `SilkDecodeProfile` buckets. The CPU GGUF path has no phase timing, so `qwen --gguf <path> profile` is rejected instead of silently running the benchmark.
- Unsupported/missing GGUF files fail loudly (tensor/type/name/context).
- Real local non-Q4K GGUF Silk smoke witnesses (GPU-categorized, ignored when artifact/runtime unavailable) live in `tests/Nivara.Tests/AutoDiff/SilkQwenGgufRealSmokeTests.cs` (#2138). Witness source: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` (same model family as the locked Q4_K_M smoke); representatives: F16, Q8_0, Q4_0, Q5_0, Q6_K. Header-only classification of the F16 and Q4_0 files (F16 projections native narrow; Q4_0 projections native Q4_0; that file's `output.weight` stays native Q8_0) is in `tests/Nivara.Tests/AutoDiff/GgufRawWeightPolicyTests.cs` (#2140). That HF repo has no BF16 file; BF16 execution is proven on a synthetic matrix and a tiny model. Path convention: `NIVARA_TEST_QWEN25_GGUF_DIR/<file>`, then `D:\models\Qwen2.5-0.5B-Instruct-GGUF\<file>`, then HF cache snapshots under `%USERPROFILE%\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct-GGUF\snapshots\*\<file>`.
- Real-checkpoint/benchmark evidence is human-run; compare only same-prompt/cap/protocol rows.

## Native training (Tier A)

Qwen’s native/default inference path uses **native-weight inference** (BF16 storage, F32 compute) — this is not the same as training. Tier A native training (ADR-012) means trainable native weights use authoritative F32/TModel masters and F32 optimizer state, with native `TWeight` storage synced at defined boundaries; it is a memory/storage contract, not Tier B narrow-compute training.

For canonical LoRA SFT/native-training workflow and constraints, see [docs/LORA.md](LORA.md), [samples/NivaraFineTuning/README.md](../samples/NivaraFineTuning/README.md), and [AUTODIFF.md](AUTODIFF.md#native-training-tier-a-mixed-precision). Qwen-specific inference constraints above still apply (`qwen distill` requires widened F32 weights; Silk fp16 is rejected for Qwen).

### LoRA adapter consumption (#1419)

`NivaraChat --qwen` accepts an optional `--adapter <path>` flag that loads a canonical LoRA adapter artifact (`lora_adapter` v1, produced by `NivaraFineTuning --mode ft-lora`) into the in-process model before prompting. Rank, alpha, and targets are read from the artifact manifest. Silk Qwen inference (`--silk`) supports `--adapter` bundle consumption for runtime (unmerged) LoRA; `--merge-adapter --silk` merges the adapter into Silk runtime weight buffers natively (`LoadAdapterBundle` + `MergeLoadedAdapter`; no whole-model CPU materialization). INT8/INT4 quantized base weights are not supported for merge (fail loudly).

```bash
dotnet run --project samples/NivaraChat -- --qwen plain --text "..." --adapter /path/to/lora-adapter.nva
# Silk adapter consumption (OpenCL required; no CPU fallback):
dotnet run --project samples/NivaraChat -- --qwen plain --silk --text "..." --adapter /path/to/lora-adapter.nva
```

`--merge-adapter <path>` (CPU path) loads the adapter, calls `MergeAllAdapters()` to bake the LoRA weights into the base projections, and then runs inference on the merged model — useful for deployment. On Silk, `--merge-adapter` is not supported and throws a clear `NotSupportedException` (no silent CPU fallback).

See `docs/LORA.md` “Release certification / claim boundary” for the supported scope, required evidence, and what remains best-effort vs release-certified.

## GPU path

Qwen now has a Silk runner (`--qwen ... --silk`: tools, plain, benchmark, distill). Native/default keeps BF16 weights on the device and widens in-register (BF16 storage / F32 compute, issue #1222); an explicit `--precision f32` runs the F32 device path. `distill` stays on the F32 device path (gradients). The first GPU backend is no longer available (removed in 1.5.0). The teacher pass in `distill` runs on either backend through one shared prompt-and-parse seam, so the two paths can only differ in the generation call. The GPU investigation for the Llama-family causal LM is in [docs/SMOLLM.md](SMOLLM.md); the CPU path remains the reference for large-kvLen and BF16 coverage.

## Benchmark protocol (Qwen)

Commands:
- Python CPU reference: `python samples/NivaraInference/Python/qwen_benchmark.py`
- Nivara CPU: `qwen benchmark` / `qwen benchmark --plain`
- Nivara GPU (Silk): `qwen --silk benchmark` / `qwen --silk benchmark --plain` (BF16 storage / F32 compute by default; add `--precision f32` for the F32 device path) (real checkpoint required)
- Synthetic decode profile (#1453, no real checkpoint required): `qwen --synthetic-weights profile` / `qwen --synthetic-weights --silk profile` (reports per-phase cached-decode dispatch/timing on Silk; CPU reports timing only)

Status: measured on 2026-10-17 (see *Measured Qwen results* below).

### Benchmark commands for agents (human-run, too slow for agents)

Qwen benchmarks are long-running (minutes to tens of minutes) and **must not be run by the agent directly** — the agent would burn the whole session waiting. Instead, the agent quotes the block below verbatim to the human, asks them to run it, and waits for confirmation. After the human confirms completion, the agent reads the deterministic output files (paths below) and consumes the figures — no polling, no re-running.

Deterministic output directory:

```
data\qwen-bench\
```

All commands are **PowerShell** and are run from the repo root. The cleanup step deletes all `qwen-bench*` outputs from the previous run first, so the files the agent reads afterwards are guaranteed to be from this run only.

```
# 1. Clean deterministic benchmark outputs from any previous run
Remove-Item -Recurse -Force "data\qwen-bench" -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Path "data\qwen-bench" | Out-Null

# 2. Release build (benchmarks always run in Release; Debug compares unoptimized code)
dotnet build -c Release Nivara.slnx

# 3. Real-checkpoint CPU runs (requires samples/data/qwen2.5-0.5b-instruct)
dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen benchmark --plain > data\qwen-bench\cpu_plain.txt 2>&1
dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen benchmark > data\qwen-bench\cpu_tools.txt 2>&1

# 4. Real-checkpoint Silk/OpenCL GPU run (requires samples/data/qwen2.5-0.5b-instruct and an OpenCL GPU)
dotnet samples/NivaraInference/bin/Release/net11.0/NivaraInference.dll qwen --silk benchmark > data\qwen-bench\silk_plain.txt 2>&1
# (native/BF16 device path; append --precision f32 for the F32 device path)
```

Synthetic-weight runs (`qwen --synthetic-weights ...`) are only useful when `samples/data/qwen2.5-0.5b-instruct` is unavailable; when the real checkpoint is present they should be skipped.

Outputs consumed by the agent after confirmation (read, don't re-run):

- `cpu_plain.txt` — plain-prompt CPU prefill/decode ms/token and tok/s
- `cpu_tools.txt` — tools-prompt CPU prefill/decode ms/token and tok/s
- `silk_plain.txt` — Silk/OpenCL decode ms/token and tok/s

The Python reference step (`python samples/NivaraInference/Python/qwen_benchmark.py`) is not part of this automated block; run it separately if the PyTorch baseline is needed, since it depends on a separate Python/PyTorch environment.

## Measured Qwen results (2026-10-17)

All runs were executed in **Release** (`dotnet run -c Release`) with one warm-up pass followed by three timed passes; the median of the three is reported. The checkpoint is `samples/data/qwen2.5-0.5b-instruct` (494,032,768 parameters); precision is `F32` (BF16-on-disk, SIMD-widened to F32 at load, ~1.9 GB resident).

### Environment

| Item | Value |
|---|---|
| Machine | Intel(R) Core(TM) Ultra 7 255H (16 logical processors), Windows 11 |
| .NET runtime | 11.0.0 |
| Python / PyTorch | Python 3.12.9, PyTorch 2.13.0 (CPU), transformers 5.14.1 |
| GPU / OpenCL device | Intel(R) Graphics |
| Token counting | PyTorch counts the terminating EOS id; Nivara stops *before* appending a stop id, so its counts can be one less for the same output |

### Results (median of 3 timed passes)

| Surface | Prompt tokens | Generated tokens | Median total ms | Avg ms/token | Tok/s | Prefill ms | Decode ms/token | Speedup (cache vs full) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Python (PyTorch / HF) `generate`, plain prompt | 36 | 8 (incl. EOS) | 1137 | 142.1 | 7.04 | (inside `generate`) | (inside `generate`) | n/a |
| Nivara CPU, tools prompt (`qwen benchmark`) | 206 | 19 | 8828 | 449.6 | 2.2 | 3895 | 259.6 | 11.6x |
| Nivara CPU, plain prompt (`qwen benchmark --plain`) | 36 | 7 | 1585 | 227.7 | 4.4 | 782 | 114.7 | 7.2x |
| Nivara Silk (OpenCL GPU), plain prompt (`qwen --silk benchmark`, F32 device path, `--precision f32`) | 36 | 7 | 915 | ~130 (median run) | ~7.7 (per generated token) | (not reported) | (not reported) | n/a (KV-cache path only) |

Notes:
- PyTorch and the Nivara plain run share the same 36 rendered prompt tokens.
- Nivara CPU plain decode (cached path) cost 227.7 ms/token averaged over the whole run and 114.7 ms/token on the decode phase alone; the full re-forward path cost 1,393.5 ms/token on the decode phase.
- Silk measures only the KV-cached decode loop and has no full-forward comparison. Per-run: run 1 7 tokens in 0.94 s (134 ms/token), run 2 0.91 s (130 ms/token), run 3 0.92 s (130 ms/token); median 915 ms total. Model build took 5,178 ms. Dated 2026-10-17, F32 device path. A same-session 2026-11-16 capture on the same box gave ~517 ms/token (F32, `--precision f32`) and ~567 ms/token (native/BF16 default) over 3 timed passes; the machine/driver state differs from 2026-10-17, so the 2026-10-17 figure is retained as the historical F32 number. A human-run `data\qwen-bench` capture is needed before quoting new published numbers.

### Synthetic-weight validation (no checkpoint required)

`qwen benchmark --synthetic-weights` (random Qwen-shaped weights; timing is shape-driven only):

| Surface | Prompt tokens | Generated tokens | Median | KV cache | Full forward | Speedup |
|---|---:|---:|---:|---|---|---:|
| Nivara CPU, synthetic | 64 | 24 | 3696 ms | 155.6 ms/token (prefill 986 ms, decode 112.9 ms/token) | 2518.5 ms/token (prefill 1971 ms, decode 2226.3 ms/token) | 16.2x |

### Interpretation

- On the real checkpoint the plain-prompt run is the closest surface to PyTorch. Nivara's decode phase measured 114.7 ms/token against PyTorch's roughly 142 ms/token end-to-end on the 7-token answer produced here.
- The tools prompt is much larger (206 prompt tokens) and its prefill dominates (3,895 ms); decode is 259.6 ms/token.
- The GPU (Silk/OpenCL, Intel Graphics) run reached about 130 ms/token, faster than the CPU plain run to the same 7-token answer, with a one-time 5,178 ms model build.
- Speedup figures measure **cache vs. full re-forward inside Nivara**, not vs. PyTorch. PyTorch numbers are the distance-to-library reference only.
- **CPU viability fallback.** Real-checkpoint Qwen CPU runs can be too slow for interactive smoke use on typical dev machines. When CPU is impractical, use synthetic-weight CPU/Silk parity as the deterministic confidence gate: fixed seed/shape, argmax equality, and bounded logits tolerance (`maxAbs <= 1e-3 * (1 + max|cpu|)`) on prefill and cached decode. SmolLM-135M is the smaller diagnostic path; `samples/NivaraInference` reports prefill/decode split and decode throughput (`tok/s`) for SmolLM CPU and Silk runs to localize bottlenecks before attempting a real checkpoint.


## INT8 block-quantized decode (issue #1469)

Silk decode can optionally store decode weights as INT8 (`SilkInt8Block32 v1`, symmetric per-block-32, F32 scale) with in-kernel dequant, keeping F32 activations/accumulators. This is opt-in and defaults to BF16 storage / F32 compute.

Canonical knob (NivaraChat / NivaraInference / NivaraFineTuning): `--quantization <none|int8|int4>` (`none` default; `int4` experimental; non-none requires a supported Silk path, no silent fallback). Env fallback: `NIVARA_QUANT_INT8=1|true` promotes unspecified quantization to `int8` (an explicit `--quantization` wins). FineTuning also accepts `--quant-int8` / `--no-quant-int8` as aliases (conflict with `--quantization` is rejected).

```powershell
dotnet run --project samples/NivaraInference -c Release -- qwen --silk --quantization int8 benchmark
dotnet run --project samples/NivaraChat -- --qwen plain --silk --quantization int8 --text "The capital of France is"
```

The display line will report `Precision: INT8 block-32`. Measured synthetic-weight decode on Intel Xe: ~9.43 tok/s (INT8) vs ~5.64 tok/s (BF16), ~1.54x. Real-checkpoint numbers pending human run.

See `docs/SILK.md` "INT8 block-quantized decode weights" for the full format. INT4 block-32 is available as an experimental opt-in (`--quantization int4` / `SilkWeightQuantization.Int4Block32`); validate quality before relying on it.

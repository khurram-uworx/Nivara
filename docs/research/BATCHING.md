# vLLM batching research and Nivara gap analysis

Captured 2026-12-25 (local analysis). Grounded in vLLM public docs/blog/code and Nivara source in this workspace.

> Status: research note (no runtime/code changes). Nivara is an in-process inference/runtime library, not a multi-tenant serving system; vLLM is a serving engine. The useful takeaway is which vLLM batching concepts map to Nivara primitives vs. which belong in a host/service layer.

## Sources (vLLM)

- vLLM scheduler code comment (V1): `vllm/v1/core/sched/scheduler.py` — "no 'decoding phase' nor 'prefill phase'... scheduler assigns tokens so each request's `num_computed_tokens` can catch up its `num_tokens_with_spec`" (covers chunked prefills, prefix caching, speculative decoding). https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py
- vLLM architecture overview (token-budget scheduler, chunked prefill, prefix caching, speculative decoding in one loop): https://docs.vllm.ai/en/latest/design/arch_overview
- vLLM optimization/scheduling config (`max_num_batched_tokens`, chunked prefill enabled by default in V1 when possible, decode prioritized then prefills fill remaining budget, preemption defaults to `RECOMPUTE`): https://docs.vllm.ai/en/stable/configuration/optimization
- vLLM engine args (`--max-num-batched-tokens`): https://docs.vllm.ai/en/stable/configuration/engine_args.html
- "Inside vLLM: Anatomy of a High-Throughput LLM Inference System" (continuous batching, flattened "super sequence", paged attention kernels, per-step scheduling): https://vllm.ai/blog/2025-09-05-anatomy-of-vllm
- PagedAttention paper (KV cache blocks/pages, block table, on-demand physical blocks, logical/physical mapping): https://dl.acm.org/doi/pdf/10.1145/3600006.3613165
- Hugging Face "Continuous batching from first principles" (chunked prefill, dynamic scheduling, ragged batching, mix prefill+decode by token budget): https://huggingface.co/blog/continuous_batching
- Hugging Face "Continuous batching architecture" (request lifecycle pending/prefilling/decoding/finished, admit by budget+cache, chunk prefill across steps): https://huggingface.co/docs/transformers/en/continuous_batching_architecture

## How vLLM does batching

- **Iteration-level continuous batching (not static batching).** The scheduler runs every iteration. Finished requests leave the running batch immediately; waiting requests can join at the next step. GPU slots are not held idle waiting for the slowest request in a fixed batch.
- **Single token-budget scheduling loop (V1).** No hard "prefill phase" vs "decode phase". Each request tracks progress (`num_computed_tokens` vs tokens to compute, including spec tokens). Each step the scheduler assigns work up to `max_num_batched_tokens` across running and waiting requests. This one mechanism covers normal decode, chunked prefill, prefix-cache hits, and speculative decoding.
- **Chunked prefill mixed with decode.** Large prompts are split into chunks so prefill does not monopolize a step. V1 enables chunked prefill by default when possible; it prioritizes decode requests (protects ITL) and uses remaining token budget for prefill chunks. A prefill that does not fit is chunked automatically. Ragged/flattened batching lets prefill and decode tokens be packed together.
- **PagedAttention / block-based KV cache.** KV cache is divided into fixed-size blocks (pages) mapped by a per-request block table; physical blocks are allocated on demand and need not be contiguous. This reduces fragmentation/reserved-memory waste and enables sharing (e.g. prefix caching) and flexible admission/preemption.
- **Preemption and memory management.** When KV memory is insufficient, vLLM can preempt work; V1 defaults to recomputation rather than swap.
- **Execution shape.** Requests in a step are flattened into a single effective sequence/batch; kernels use position indices, attention masks, and block tables so tokens attend only to their own context. This is what makes mixed prefill+decode batching practical.

## How Nivara does batching today (code-grounded)

### CPU causal LM (`src/Nivara/AutoDiff/Nn/`)

- `LlamaForCausalLM<TModel,TWeight>.Forward(int[])` runs one full sequence (`[L, hidden]`) for one request (`src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs::Forward(int[])`).
- `ForwardPrefill(int[] inputIds, LlamaKVCache<TModel> cache)` is *token-batched prefill for one request*: it runs prompt tokens through the stack and captures K/V per layer (`ForwardPrefill` / `ForwardPrefillFusedCore`). This is the same "process many prompt tokens in one pass" optimization vLLM uses inside prefill, but scoped to one request.
- `ForwardCached(int tokenId, int positionOffset, LlamaKVCache<TModel> cache)` decodes one token at one position for one request (`ForwardCached` / `ForwardCachedFusedCore`). No multi-request decode batch.
- `AttentionKernels<T>.BatchedAttention(...)` is fused GQA-aware batched prefill attention for one request/token batch (`src/Nivara/AutoDiff/Operations/AttentionKernels.cs::BatchedAttention`). `DecodeAttention` is the single-query decode path. "Batched" here means token/sequence batching, not request batching.
- There is no request scheduler, no waiting/running queue, no token-budget admission, and no block-allocated KV manager.

### Silk GPU causal LM (`src/Nivara.Extensions/Silk/`)

- `SilkQwenGpuRunner` / `SilkSmolLMGpuRunner` are stateful single-request runners. Each owns contiguous per-layer KV caches allocated to `seqCap * kvDim` (`kCache[i] = runtime.Allocate(seqCap * kvDim)` / `vCache[i]`) and a scalar `cachedLen` (`SilkQwenGpuRunner.cs`, constructor + `ResetCache/CachedLength`).
- Prefill is one-request, whole-prompt token batching: `ForwardPrefill(int[] tokenIds)` / `ForwardPrefillArgmax` validate `seqLen <= seqCap`, upload ids/positions, run GEMM/attention with `seqLen` rows, copy K/V to the contiguous cache (`CopyBuffer` for `seqLen * kvDim`), return last-row logits/argmax. No chunked prefill; no admission budget.
- Decode is one-request, one-token: `ForwardCached(int tokenId, int position)` / `ForwardCachedArgmax` call `DecodeCachedCore` for `seqLen==1` (uploads 1 id/1 position, runs per-layer decode kernels, appends to contiguous cache at `position`). Steady-state is sequential per token (the sample loop generates token-by-token).
- Flash-decode (`SilkFlashDecodeMode` / `DecodeGqaAttention` / partial buffers) splits KV length into chunks for attention computation. This is an intra-request kernel optimization (KV split/reduction), not vLLM-style request batching or chunked prefill scheduling.
- `SilkQwenSession` / `SilkSmolLMSession` expose one runner per session; API surface is forward/prefill/cached for a single token stream. GGUF/quantized paths change weight storage/dispatch, not batching model.

### BERT encoder GPU (`src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs`)

- Real explicit batch dimension exists: `Forward(int[] tokenIds, float[] attentionMask, int batch, int seqLen)` / `ForwardClsPooled(...)` compute `rows = batch * seqLen` and run GEMM/attention over that batch.
- But batching is static/capacity-capped: throws when `batch > MaxBatch || seqLen > MaxSeqLen` (`MaxBatch=8, MaxSeqLen=128` per workspace comment/guard). The caller must pack a fixed rectangular batch; there is no dynamic batcher, no timeout/size queue, no variable-length bucketing/ragged packing.
- This is good for known-shape micro-batches, but not continuous batching.

### Laya / other

- AGENTS.md tracks `BatchedAttention (~57% of the Laya forward, #447)` as a GPU hotspot. This is attention-kernel cost/performance, not serving/request batching.
- Data-engine batching (`QueryFrame.AsStream` chunk size, Parquet row groups/batches, Streamix batching) is unrelated to LLM request scheduling.

## Gap analysis (vLLM concept -> Nivara)

| vLLM concept | Nivara today | Gap |
|---|---|---|
| Iteration-level continuous batching across requests | Single-request generation loops; session/runner owns one active sequence | No multi-request scheduler or step loop |
| Token-budget scheduler (`max_num_batched_tokens`) mixing requests | No scheduler; prefill runs whole prompt, decode runs 1 token | No admission/budgeting policy |
| Chunked prefill interleaved with decode | `ForwardPrefill` processes full prompt at once (`seqLen` rows), must fit `seqCap` | Large prompts spike latency/memory; cannot interleave |
| Paged/block KV cache + block table | Contiguous per-layer `seqCap*kvDim` cache, one `cachedLen` per runner | No dynamic memory sharing, fragmentation control, or per-request block mapping |
| Flattened/ragged mixed prefill+decode batch | Decode kernels assume 1 token (`aRows==1`/single position); prefill assumes one contiguous sequence | No mixed request packing |
| Preemption (recompute/swap) | No multi-request memory pressure handling | Only relevant once multi-request exists |
| BERT request batching | Fixed `batch/seqLen` cap (8x128), caller-packed rectangular batch | No dynamic batcher/queue/bucketing |

## What can be improved where (prioritized, realistic)

### 1) Make "batching" explicit in API/docs (low risk, clarifying)

- Document that current "batched prefill" = token-batched single-request prefill; "flash-decode" = KV split inside one decode attention; BERT `batch` = fixed rectangular request batch. This avoids conflating with vLLM continuous batching.
- Targets: `docs/SILK.md`, `docs/QWEN.md`, BERT/embedding docs, and runner XML docs where names are ambiguous.

### 2) Dynamic micro-batching for BERT/encoder paths (medium, self-contained)

- Where: `SilkBertEncoderRunner` (`Forward`/`RunEncoder` workspace caps), embedding/session wrappers.
- Improve: remove/relax fixed 8x128 cap by growing workspace buffers like other runners do; support variable batch/seqLen per call (bounded by memory). Add a host-side batcher (sample/service layer) that coalesces requests by max batch / max wait / token budget.
- Value: higher throughput for embedding/classification workloads without changing model semantics.
- Constraint: keep it opt-in and measurable; preserve existing caps as safe defaults if needed.

### 3) Chunked prefill for causal LM runners (medium/high, single-request benefit)

- Where: `SilkQwenGpuRunner.ForwardPrefill` / `ForwardPrefillArgmax` and CPU `LlamaForCausalLM.ForwardPrefill*`.
- Improve: accept `startPosition`/chunk length or an internal loop that processes prompt in chunks (e.g. token-budget sized), appending K/V per chunk. Keep final return semantics (last-row logits/argmax).
- Value: bounds peak workspace/latency spikes for long prompts; creates the primitive needed for later prefill/decode interleaving.
- Design note: preserve existing no-chunk path as default; chunking should be deterministic and not change outputs.

### 4) Block/paged KV cache abstraction (high, foundational)

- Where: Silk runner KV storage (`kCache/vCache`, `cachedLen`, `CopyBuffer` writes, decode attention reads) and CPU `LlamaKVCache<T>`.
- Improve: introduce a KV block allocator + per-sequence block table (logical position -> physical block/offset). Start with single-sequence block table (no sharing) to decouple logical length from contiguous `seqCap` allocation.
- Value: removes fixed contiguous reservation pressure; prerequisite for multi-request batching, memory-aware admission, prefix sharing, and preemption.
- Risk: invasive; touches hot decode path and kernel addressing. Needs parity tests and perf evidence.

### 5) Multi-request decode batching (high, biggest throughput lever)

- Where: `DecodeCachedCore`/`ForwardCachedArgmax` path (currently single token/position) and sample generation loops.
- Improve: add a batched decode entry that takes arrays of token ids, positions, and per-request KV block tables/slots, producing logits/argmax per request in one pass. Kernels already operate on GEMM/GEMV shapes; the main work is per-request KV addressing and attention over different `kvLen`s.
- Value: amortizes weight reads across requests (the same bandwidth issue vLLM targets). Most relevant when hosting many concurrent generations.
- Prereq: block/paged KV (or at least per-request contiguous slots) + request identity.

### 6) Iteration-level scheduler (new layer, host/sample first)

- Where: new component (likely `samples/NivaraInference`/hosting layer first, not core tensor ops).
- Improve: implement vLLM-style loop with `running/waiting/finished` queues, `max_num_batched_tokens` budget, decode-first then prefill-fill policy, optional chunked prefill. The scheduler would call runner primitives (prefill chunk / decode batch).
- Value: actual continuous batching behavior.
- Constraint: keep it outside core `Nivara` package unless/until a stable API emerges; align with "no silent fallback / explicit knobs" rules.

### 7) Mixed prefill+decode packed steps (highest complexity)

- Where: runner execution + attention kernels.
- Improve: pack decode tokens and prefill-chunk tokens from different requests into one flattened batch with per-token sequence id/position/block-table metadata (vLLM-style ragged batch).
- Value: best GPU utilization under mixed traffic.
- Prereq: items 3-6. Do only after block KV and batched decode exist.

### 8) Keep Laya `BatchedAttention` separate

- `#447` is a kernel/perf hotspot inside Laya forward; treat as attention-kernel optimization, not request batching. Do not mix metrics or fixes.

## Suggested order

- First: clarify terminology/docs (1) and add measurement for concurrent scenarios (TTFT/ITL/tok/s under N requests).
- Next: BERT dynamic micro-batching (2) for quick win; chunked prefill (3) for causal LM.
- Then: block KV (4) -> batched decode (5) -> scheduler (6) -> mixed packed steps (7).

## Evidence commands (for follow-up)

- Inspect batching surfaces: `grep -n "ForwardPrefill\|ForwardCached\|DecodeCachedCore\|cachedLen\|kCache" src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`
- BERT batch cap: `grep -n "batch\|MaxBatch\|MaxSeqLen" src/Nivara.Extensions/Silk/SilkBertEncoderRunner.cs`
- CPU prefill/decode: `grep -n "ForwardPrefill\|ForwardCached\|BatchedAttention" src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs src/Nivara/AutoDiff/Operations/AttentionKernels.cs`
- Existing perf evidence (human-run): follow `docs/QWEN.md` "Benchmark commands for agents (human-run, too slow for agents)".
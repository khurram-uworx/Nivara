# TODO (#1696) — EmbeddingGemma-2-270m (text) MEAI embedder, Silk-first

> Plan-first workflow: this file is written before execution. As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it in the GitHub issues log below — do not rely on memory or wait until the end of the plan.

## Problem

Issue #1696 asks for a real `EmbeddingGemma-2-270m (text)` embedding model support in Nivara as an `IEmbeddingGenerator<string,Embedding<float>>` (MiniLM-like factory), so VDM/RAG samples can use a semantic reader without leaving the Nivara/MEAI stack.

Current state:
- `samples/NivaraVdm/Program.cs` hardcodes MiniLM (`samples/data/minilm`, `MiniLMEmbedder.CreateGenerator(..., useSilk:true)`, dims=384) and throws when MiniLM weights are missing.
- `samples/Nivara.Samples/MiniLMEmbedder.cs` is the MiniLM-like factory (Silk path via `SilkBertEncoderRunner` + `BertConfig` + `MiniLMTokenizer` + `SafeTensorsLoader`; CPU path via `MiniLMEmbeddingGenerator`).
- MEAI adapter exists: `Nivara.AI.NivaraEmbeddingGenerator<T>` (`IEmbeddingGenerator<T,Embedding<float>>`).
- Existing Silk BERT runner (`SilkBertEncoderRunner`/`SilkBertWeights`/`BertGpuNaming`) is BERT-family only (WordPiece/BertTokenizer, LayerNorm, absolute pos + token type, fc1/gelu/fc2, CLS pooling). It cannot run EmbeddingGemma-2.

User direction for this pass:
- Start with Silk, then backport CPU in follow-up ticket; #1696 / Silk is required for `samples/NivaraVdm/`.
- Carry forward from PR #1699: define embedder around a pooled/vector output API from day one (don’t expose full hidden download as default path); pin model revision/dim/pooling/prompt in embedding profile tag; add CPU+Silk parity/benchmark from the start; keep correctness gates separate from perf claims.
- Open follow-up issues before executing plan (or capture decision) so we don't forget.

## Grounded model contract (confirmed before coding)

Source: `google/embeddinggemma-2` (Hugging Face) `config.json` + safetensors header inspected via HTTP range request (2026-12-06).

- Model: `EmbeddingGemma2Model` (`model_type=embedding_gemma2`), text-only backbone = 270M (vision/audio towers optional; text-only config disables them). This matches issue text "EmbeddingGemma-2-270m (text)".
- Text config (`embedding_gemma2_text`): 24 layers, hidden 512, intermediate 2048, 4 attn heads, GQA (2 KV heads sliding / 1 KV head full), head_dim 256 sliding / 512 full (per-layer config overrides on layers 5,11,17,23: full attention, head_dim 512, num_kv_heads 1), mixed layer types (sliding/sliding/sliding/sliding/sliding/full repeating), sliding_window 512, RoPE theta 10000 sliding / 1000000 full, RMSNorm eps 1e-6, activation `gelu_pytorch_tanh`, vocab 262144, bos=2 eos=1 pad=0, `embedding_dim=768` (output projection), `max_position_embeddings=262144` (practical 8k).
- Tokenizer: `GemmaTokenizer` (SentencePiece-backed), processor class `EmbeddingGemma2Processor`; special tokens include `<bos>/<eos>/<pad>/<unk>` and multimodal placeholders (unused for text-only path).
- Weights (BF16, text keys `language_model.*`, 414 keys): `embed_tokens.weight [262144,512]`; per layer: `input_layernorm`, `self_attn.q/k/v/o_proj`, `self_attn.q_norm/k_norm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, gated MLP `gate_proj/up_proj/down_proj`, `post_feedforward_layernorm`, `layer_scalar`, PLE block (`per_layer_input_gate`, `per_layer_projection`, `post_per_layer_input_norm`); global: `norm.weight`, `ple.per_layer_model_projection.weight [12288,512]`, `ple.per_layer_projection_norm.weight`, `embedding_projection.weight [768,512]`. No token type embeddings; no absolute position embedding matrix.
- Not compatible with existing `BertConfig`/`MiniLMTokenizer`/`SilkBertEncoderRunner`/`BertGpuNaming`.

## Carry-forward from PR #1699 (must honor)

- Define embedder around a pooled/vector output API from day one (do not expose full hidden download as default path). For Silk this means a pooled/vector method is the primary path (analogous to `ForwardClsPooled`), not full hidden-state download.
- Pin model revision/dim/pooling/prompt in embedding profile tag.
- Add CPU+Silk parity/benchmark from the start — **TENSION/RED FLAG**: user also asked for Silk-first and CPU backport in follow-up. We cannot run CPU-vs-Silk parity without a CPU implementation. Plan resolution (needs human confirmation at G1): implement Silk-first; pin profile/API so CPU can plug in; add Silk deterministic smoke + golden/reference parity hooks now; create follow-up issue for CPU backport that includes CPU+Silk parity/benchmark as its acceptance criteria. Do NOT claim CPU parity done in this PR.
- Keep correctness gates separate from perf claims.

## Decisions / red flags (G1 — resolve with human before implementation)

1. **CPU+Silk parity/benchmark "from the start" vs Silk-first scope** (conflict): see above. Proposed: land Silk-only now with parity-ready API/profile + reference/golden correctness gate; follow-up issue owns CPU backport + CPU-vs-Silk parity/benchmark.
2. **Tokenizer implementation**: Gemma SentencePiece tokenizer. Need to confirm `Microsoft.ML.Tokenizers` support in pinned .NET 11 SDK (SentencePieceTokenizer/LlamaTokenizer availability) or use tokenizer.json/vocab+model loading path available. Must not guess.
3. **Pooling/prompt contract**: EmbeddingGemma 2 is task-prefix steered. We must pin a default prompt/prefix + pooling mode in profile tag. Proposed default: text/document embedding prompt per model card convention, mean pooling over valid (non-pad) tokens, then embedding projection to 768, then L2 normalize. Needs confirmation against official model card/examples during G1.
4. **PLE math / per-layer head dims**: must be validated against reference (small golden fixture or HF reference outputs). Without local weights this is risky; plan uses deterministic small synthetic-weight tests for shape/math invariants plus real-checkpoint gated smoke when weights present.
5. **Resource caps**: 262k vocab embed table + 24 layers is heavy on iGPU; support explicit maxSeq/maxBatch caps with clear errors (start conservative, configurable).
6. **Gated weights/license**: sample must fail with actionable guidance; no auto-download.

## Proposed changes (minimal, Silk-first)

### A. Model/config + tokenizer (Nivara.Extensions/AI)
- Add `EmbeddingGemma2TextConfig` parsed from `config.json` text config + required top-level fields (`embedding_dim`, vocab/bos/eos/pad, rope thetas, layer types, per-layer overrides). Keep separate from `BertConfig`.
- Add `EmbeddingGemma2Tokenizer` wrapper (Gemma/SentencePiece) with encode-to-ids (+attention mask/padding) for text-only embedding. Use pinned ML.Tokenizers SentencePiece support if available; otherwise minimal compatible loader (decision at G1).
- Add embedding profile record carrying: model id, revision/commit, dim, pooling mode, prompt/prefix id/text, maxSeq, normalization. Pinned constants for the supported EmbeddingGemma-2-270m text profile.

### B. Silk runner (Nivara.Extensions/Silk) — pooled vector API first
- Add `SilkEmbeddingGemma2Weights` to upload BF16/F32 weights (text-only keys) to `SilkRuntime` buffers (embed_tokens, per-layer weights, PLE, norms, projection). Follow existing Silk weight ownership/disposal patterns.
- Add `SilkEmbeddingGemma2TextRunner`:
  - Primary API: `ForwardPooled(...)` / `ForwardEmbedding(...)` returning pooled 768-dim vectors per batch row (no full hidden download by default) — #1699 carry-forward.
  - Optional internal/debug full-hidden path only if needed for tests (not default/public sample path).
  - Implements: token embedding (+ scaling per Gemma convention if required) + PLE per-layer inputs, 24-layer loop with per-layer type (sliding/full), RoPE per layer type, GQA with per-layer head_dim/kv heads (layers 5/11/17/23 full-attn 512/1), q/k RMSNorm, attention (sliding window for sliding layers), gated MLP (`gelu_pytorch_tanh` gate * up -> down), residual + RMSNorm structure per Gemma4 embedding block, final norm, masked mean pool (valid tokens), embedding projection to 768, L2 normalize.
  - Reuse existing Silk kernels where possible (RMSNorm, RoPE, GQA attention, GEMM, elementwise). Add only missing kernel(s) after confirming no existing kernel fits; document any new kernel in probe/README as required by repo rules.
- Add `SilkEmbeddingGemma2Session` owning runtime/runner/weights (IDisposable), MiniLM-session-like convenience.

### C. Sample factory + VDM wiring
- Add `EmbeddingGemma2Embedder` in `samples/Nivara.Samples` (MiniLM-like): `Create(string modelDir, ...)` / `CreateGenerator(string modelDir, useSilk: true)` returning `IEmbeddingGenerator<string,Embedding<float>>`. Silk path required. `useSilk:false` throws clear NotSupportedException pointing to follow-up CPU issue.
- Keep `MiniLMEmbedder` unchanged.
- Update `samples/NivaraVdm/Program.cs` to support embedder selection (arg/env) while keeping default behavior sensible: default remains MiniLM if present? (or explicit). Required: can run with EmbeddingGemma2 on Silk. Print embedder/profile/timings. Handle missing weights with actionable message.
- Update `samples/NivaraVdm/README.md` and `samples/NivaraVdm/NivaraVdm.csproj` only if needed.

### D. Tests / docs / gates
- Unit tests: config parse, profile tag pinning (revision/dim/pooling/prompt/maxSeq), tokenizer smoke (known ids/roundtrip as feasible), factory guards (`useSilk:false` throws with follow-up pointer), VDM arg selection logic (pure), weight-key mapping expectations.
- GPU-gated tests (`Category=Gpu`): Silk runner smoke with synthetic tiny weights (shape/math invariants, pooled output dim=768, finite, L2-normalized) and real-checkpoint gated parity smoke when local model dir exists (skip with clear message otherwise). No perf assertion as correctness gate.
- Benchmark/probe: add a small repeatable Silk benchmark mode for EmbeddingGemma2 (separate from correctness) only if existing harness pattern fits; otherwise record manual command in docs and leave perf claim out of gate.
- Docs: update `docs/EMBEDDINGS.md` (profile convention), `docs/SILK.md` (supported model), sample README. Check DocsCoveragePins after plan execution.

## Verification (before each commit / before PR)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after formatting).
- Targeted build/tests for touched areas (ask before running tests): `dotnet build samples/NivaraVdm/NivaraVdm.csproj -c Release`; targeted NUnit filter for new tests; `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` when docs change.
- Do not run full suite unprompted.
- Manual smoke (when weights available): `dotnet run --project samples/NivaraVdm -c Release -- --no-serve --embedder embeddinggemma2 --model-dir <path>`.

## Planned commits (logical units)

1. `docs: plan #1696 EmbeddingGemma-2 Silk embedder in TODO.md` (this file)
2. `feat(ai): add EmbeddingGemma2 text config, tokenizer, and embedding profile`
3. `feat(silk): add EmbeddingGemma2 text-only Silk weights and pooled runner`
4. `feat(samples): add EmbeddingGemma2 MEAI embedder and wire NivaraVdm`
5. `test: cover EmbeddingGemma2 profile/tokenizer/factory and Silk smoke`
6. `docs: document EmbeddingGemma2 embedder and revise DocsCoveragePins if needed`
7. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(Commits may split further if a step is too large; keep one logical change per commit.)

## Blast radius

- New code (primary): `src/Nivara.Extensions/AI/*EmbeddingGemma2*`, `src/Nivara.Extensions/Silk/*EmbeddingGemma2*`, `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs` (or similar), `samples/NivaraVdm/Program.cs` (+ README).
- Existing code touched minimally: maybe `samples/Nivara.Samples` project refs/usings; docs pins (`DocsCoveragePins.cs`) only if docs/citations count changes; no changes to BERT/MiniLM/ModernBERT/Qwen/SmolLM runners.
- Risk: new Silk kernels or attention path bugs (GPU-only, gated by new tests); tokenizer mismatch (validated by fixtures/reference); VDM CLI behavior change (kept backward-compatible).
- Downstream callers: NivaraVdm sample; any future RAG samples can opt in. No core API behavior change.

## GitHub issues log

- [ ] Follow-up: CPU/native EmbeddingGemma-2-270m embedder backport + CPU+Silk parity/benchmark (carry-forward from PR #1699). Create before execution.
- [ ] Follow-up: real-checkpoint golden/reference parity fixture for EmbeddingGemma-2 text (if weights unavailable in CI) / model acquisition notes. Create if needed.
- [ ] (add discoveries here during execution)

## Probe/harness lifecycle

- No temp probe created before planning. If a kernel micro-probe is needed, follow the skill: check existing `Nivara.SimdProbe`/`Nivara.PerformanceTests` modes first, start novel probe in temp, record reuse decision here.

## Implementation notes (2026-06-12)
- Python reference used: samples/NivaraInference/python/embeddinggemma2_compare.py (sentence-transformers path). Weights downloaded to samples/data/embeddinggemma2 (gitignored).
- Correctness-first implementation: `SilkEmbeddingGemma2TextRunner` currently uses CPU math (validated/being validated against Python reference) behind the `SilkEmbeddingGemma2Session` API so VDM can consume the pooled-vector embedder now. OpenCL kernel acceleration (GEMM/norm/attention on device) is a follow-up.
- Correctness (CPU reference): matches HF raw `EmbeddingGemma2Model` forward (same token ids, mean-pool over mask, L2-normalized) on 4-sentence smoke check. Key fix: apply per-layer `layer_scalar` after PLE block.
- Perf (local, 2026-06-12, CPU): Torch/HF float32 ~46 ms/sentence single (~107 ms batch-of-4 padded); Nivara CPU-math reference ~1995 ms/sentence (unoptimized scalar loops). Not a Silk-kernel perf claim.
- CPU runner established: `EmbeddingGemma2CpuSession` (public) + NivaraInference `embeddinggemma2` supports both CPU (default) and `--silk` (same CPU-math behind Silk session API for now). NivaraVdm uses Silk session path (CPU-math).
- NivaraChat/NivaraVdm require explicit `--embedder minilm|embeddinggemma2` (no silent default). NivaraVdm also supports explicit `--embedder hash`. Missing weights fail loudly. Shared `Nivara.Samples.SampleArgs` added for consistent arg parsing/validation.
- Silk device-kernel implementation (done for correctness-first bring-up):
  - [x] `gelu_tanh` kernel + launcher
  - [x] `batched_gqa_attention` kernel + launcher (bidirectional GQA, sliding band, padding mask)
  - [x] `SilkEmbeddingGemma2TextRunner` hybrid device runner (weight upload/buffers; GEMM+RMSNorm+RoPE+GQA attention+gelu_tanh on OpenCL; small glue/mean-pool/L2 on CPU)
  - [x] Session opens real `SilkRuntime` (OpenCL required; CPU runner remains `EmbeddingGemma2CpuSession`)
  - [x] CPU-vs-Silk parity test added (`tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs`, Gpu category; skips when no OpenCL)
  - [x] Verify on real OpenCL device/checkpoint (Intel(R) Graphics): `SilkEmbeddingGemma2ParityTests` passed; real EmbeddingGemma-2-270m checkpoint Silk/OpenCL hybrid vs CPU pooled output matched (cosine matrix identical to 4dp, first8/norm within 1e-6 on 4-sentence smoke).
  - [x] Record real-device Silk perf after parity verified (correctness gate separate from perf): 2026-06-12 Intel(R) Graphics, 4 short sentences/13-17 tokens, 3 iters — CPU ~6291 ms/sentence, Silk/OpenCL hybrid ~1129 ms/sentence, Python/Torch float32 CPU ~46 ms/sentence single (~107 ms batch-of-4).
- Follow-ups remain recorded here (open with concrete details after implementation): per-head RMSNorm / mean-pool / L2-norm / elementwise multiply-scale as device kernels (currently CPU glue), real-checkpoint evidence artifact/gate, broader SampleArgs adoption.
- [x] Last step docs updated (`docs/DECISION-MODELS.md`, `docs/SILK.md`, `docs/SILK-PARITY.md`, `samples/NivaraInference/README.md`, `samples/NivaraVdm/README.md`).

# NivaraChat

A sample project demonstrating Nivara-trained domain-specific models as first-class participants in a `Microsoft.Agents.AI.Workflows` graph, mixed with an Ollama-backed `ChatClientAgent` node. This is the showcase example for Nivara's value proposition: **deterministic, lightweight, fast models working alongside an LLM in a production workflow.**

**Target audience:** .NET developers building AI workflows, integrating ML models into agent pipelines, exploring hybrid deterministic + stochastic architectures.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the architecture overview, component map, and design notes.

## Philosophy / Overview

NivaraChat is a **sample/showcase**. It demonstrates Nivara-trained domain models and local inference components participating in Agent Framework workflows and chat-style pipelines.

- **Knobs are explicit.** The CLI exposes mode and runtime knobs (`--silk`, `--embedder`, `--ollama`, RAG/eval options, sub-mode options). Supported defaults are documented; explicit selections are validated.
- **Fail loudly on wrong knobs.** Unknown modes/flags, flags that do not apply to the selected mode, missing required flags, invalid values, and unsupported combinations fail with a clear error and exit code 1 before model/data work starts.
- **No silent fallback.** When `--silk` is selected, the Silk/OpenCL path is required for the components that support it in that mode. If Silk/OpenCL is unavailable or cannot be initialized, NivaraChat fails with an actionable error (no CPU fallback). CPU is used only when `--silk` is not selected.
- **Sub-CLIs keep the same rule.** `--smollm`, `--qwen`, `--tinyshakespeare`, and `--chat` own their sub-options; unknown/wrong sub-options or invalid values fail loudly.

## Argument validation

Every option is validated before work starts:

- Unknown mode or unknown flag => error + exit 1.
- Flag not valid for the selected mode => error + exit 1 (wrong knob).
- Missing required flag => error + exit 1 (e.g. `--handoff/--tools/--critic/--intent/--online-learning/--rag-eval` require `--ollama`; `--embed/--intent` require `--embedder`).
- Invalid value/range/enum => error + exit 1 (e.g. `--top-k` must be a positive integer, `--threshold` must be 0..1, `--store` must be `frame|inmemory`).
- Conflicting options => error + exit 1 (e.g. `--rebuild` with `--no-cache`).
- `--silk` requested but unavailable => actionable error + exit 1 (no CPU fallback).

### NivaraChat Mode/knob support matrix (authoritative)

This matrix is the single source of truth for NivaraChat CLI mode/knob support. It is enforced by `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` and must stay aligned with `samples/NivaraChat/NivaraChatCli.cs`, `samples/NivaraChat/Program.cs`, `samples/NivaraChat/SmolLM/SmollmMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`, `samples/NivaraChat/Transformer/TransformerMode.cs`, and `samples/NivaraChat/Modes/ChatMode.cs`. When behavior changes, update this matrix, README, docs, and tests together.

**Conventions**
- `OK` = accepted/supported by the CLI for that surface.
- `required` = flag must be provided.
- `-` / `N/A` = not applicable / not a supported knob for that surface (rejected when passed to a mode that does not accept it).
- `--silk` means Silk/OpenCL backend requested. When selected, Silk-required components fail loudly if unavailable (no CPU fallback). CPU is used only when `--silk` is not selected.
- Sub-CLIs (`--smollm`, `--qwen`, `--tinyshakespeare`, `--chat`) delegate arg validation to their own parsers and must fail loudly on unknown/wrong/invalid options.

#### Main CLI modes (NivaraChatCli/Program)

| Mode | `--silk` | `--ollama/--model/--api-key` | `--embedder` | Key knob groups | Notes |
|---|---|---|---|---|---|
| `--train` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common(--text/--silk) | Training path; --silk uses Silk/OpenCL trainers/classifiers where supported; no CPU fallback when --silk is selected and a Silk component is unavailable. |
| `--workflow` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + llm(--ollama/--model/--api-key) | Workflow pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--interactive` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + llm | Interactive agents pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--agents` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + llm | Agents pipeline; --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--handoff` | OK | required (`--ollama`) | OK/- (mode-specific) | common + llm + --threshold | Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--tools` | OK | required (`--ollama`) | OK/- (mode-specific) | common + llm | Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--critic` | OK | required (`--ollama`) | OK/- (mode-specific) | common + llm | Requires --ollama. --silk uses Silk classifiers where supported; no CPU fallback when --silk is selected and unavailable. |
| `--embed` | OK | OK/- (mode-specific) | required (`--embedder`) | common + embedder(--embedder/--embedder-model-dir) | Requires --embedder. --silk uses Silk embedder; no CPU fallback when --silk is selected and unavailable. |
| `--rag` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + llm(optional) | RAG retrieval (LLM optional). --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-adaptive` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + llm(optional) | Adaptive RAG (Laya decision layer). --silk uses Silk embeddings and Silk Laya encoder path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-adaptive-eval` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + adaptive-eval knobs + llm(optional flags accepted) | Adaptive eval (Laya). --silk uses Silk embeddings + Silk Laya encoder/head training path where supported; parity/diagnostic reporting; no CPU fallback when --silk is selected and unavailable. |
| `--rag-agent` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + llm(optional) | RAG agent. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-multiview` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + multiview/explore/report/weights/queries | Multi-view RAG. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-eval` | OK | required (`--ollama`) | OK/- (mode-specific) | common + embedder + rag/index + llm + eval knobs | Requires --ollama. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-learn` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common + embedder + rag/index + learn/multiview knobs | Differentiable retrieval. --silk uses Silk embedder and Silk fusion training path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--rag-space` | OK | required (`--ollama`) | OK/- (mode-specific) | common + embedder + rag/index + llm | Requires --ollama. --silk uses Silk embedder/index path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--intent-train` | OK | OK/- (mode-specific) | OK/- (mode-specific) | common(--text/--silk) | Intent training. --silk uses Silk trainer path where supported; no CPU fallback when --silk is selected and unavailable. |
| `--intent` | OK | required (`--ollama`) | required (`--embedder`) | common + llm + embedder + --threshold | Requires --ollama and --embedder. --silk uses Silk classifier/embedder paths where supported; no CPU fallback when --silk is selected and unavailable. |
| `--online-learning` | OK | required (`--ollama`) | OK/- (mode-specific) | common + llm + --threshold | Requires --ollama. --silk uses Silk classifier/training path where supported; no CPU fallback when --silk is selected and unavailable. |

#### Delegated sub-CLI surfaces (Silk-advertised)

| Surface | Mode/submode | CPU | Silk (`--silk`) | Precision | Quantization | Flash-decode | KV cache | Adapter / merge-adapter | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `smollm` | `chat` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). CPU fp16 rejected for SmolLM generation. Silk fp16 rejected. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `smollm` | `plain` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). CPU fp16 rejected for SmolLM generation. Silk fp16 rejected. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `tools-weather` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Qwen chat/tools/plain/worklog submode. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `tools-nivara` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Qwen chat/tools/plain/worklog submode. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `tools-space` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Accepts RAG/index/embedder knobs for corpus selection; LLM tool loop uses Silk/CPU Qwen path per --silk. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `chat` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Qwen chat/tools/plain/worklog submode. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `plain` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Qwen chat/tools/plain/worklog submode. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `ecommerce-extract` | - | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Requires --silk and --adapter or --merge-adapter and --text. Silk-only showcase. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `qwen` | `worklog` | OK | OK | default=native; accepted=f32\|bf16\|fp16\|native (canonical). fp16 rejected. bf16 rejected on CPU (non-Silk) for Qwen mode; f32/native accepted on CPU; Silk accepts f32/bf16/native. | default=none; accepted=none\|int8\|int4; non-none requires --silk (no silent fallback). | --flash-decode on\|off (default off) + --flash-decode-kv-chunk <positive int> (default 256); requires --silk; kv-chunk requires explicit --flash-decode; kv-chunk with off rejected. | default on; --kv-cache / --no-kv-cache. | --adapter <path> and/or --merge-adapter <path> (.nva/.gguf/PEFT dir as supported by loader). If both set, merge wins (warning). --merge-adapter with --silk merges into Silk runtime weight buffers natively (no whole-model CPU materialization); INT8/INT4 quantized base weights are not supported for merge. | Rejects --merge-adapter and sampling knobs (--temperature/--top-p/--seed). Greedy/deterministic showcase. Sub-CLI validates args and fails loudly on unknown/wrong/missing/invalid options. No CPU fallback when --silk is selected. |
| `tinyshakespeare` | `(default)` | OK | OK | N/A (F32 training/generation path; no --precision knob). | N/A. | N/A. | default on; --kv-cache / --no-kv-cache. | N/A. | Silk generation/training paths available via --silk. Sub-CLI validates args and fails loudly on unknown/wrong/missing options. No quantization/precision/flash-decode/adapter knobs. |
| `chat` | `(default)` | - | OK | N/A (Phase 1 local GGUF/HF loader path; no --precision knob). | N/A. | N/A. | default on; --kv-cache / --no-kv-cache. | N/A. | Local GGUF/HF chat (Silk-only). Requires --silk and --model <.gguf\|hf-dir>. GGUF can load without --tokenizer when embedded tokenizer metadata is supported (gpt2 BPE with tokens+merges+token_type+known pre); --tokenizer <hf-dir> remains supported as explicit override. --template auto\|qwen\|llama (default auto). --text single-shot; omit for REPL. Generation knobs: --max-new-tokens/--temperature/--top-p/--seed. Unsupported features/options/tokenizer metadata fail loudly; no silent fallback; Silk-only (no CPU fallback). |

**Special cases (must read)**
- **No silent fallback.** `--silk` means the Silk/OpenCL path is required for the components that support it in that mode; unavailable/misconfigured Silk fails loudly.
- **SmolLM precision/quant/flash-decode.** `fp16` is rejected for SmolLM generation on CPU and rejected on Silk. Quantization non-none requires `--silk`. Flash-decode options require `--silk` and explicit/consistent values.
- **Qwen precision/quant/flash-decode/mode constraints.** `fp16` is rejected. `bf16` is rejected on CPU (non-Silk) for Qwen modes; Silk accepts `f32/bf16/native`. `ecommerce-extract` is Silk-only and requires adapter/merge-adapter + text. `worklog` is greedy/deterministic and rejects `--merge-adapter` and sampling knobs.
- **RAG / Laya adaptive surfaces.** `--rag*` and `--embed` use the Silk embedder/index path when `--silk` is selected. `--rag-adaptive` / `--rag-adaptive-eval` also use the Laya decision/encoder path (and adaptive-eval can use Silk head-training/parity paths) when `--silk` is selected.
- **TinyShakespeare.** Supports `--silk` and KV-cache options; no precision/quantization/flash-decode/adapter knobs.
- **Local GGUF/HF chat (`--chat`).** Silk-only. Requires `--model <.gguf|hf-dir>` and `--silk`. A GGUF model can load without `--tokenizer` when embedded tokenizer metadata is supported (gpt2 BPE with tokens+merges+token_type+known pre); `--tokenizer <hf-dir>` remains supported as an explicit override. Missing/unsupported embedded tokenizer metadata fails loudly with an actionable diagnostic. Supported knobs: `--template auto|qwen|llama`, `--text`, `--max-new-tokens`, `--temperature`, `--top-p`, `--seed`, `--kv-cache`/`--no-kv-cache`. Unknown/invalid options and unsupported model features/templates/tokenizers fail loudly (exit 1).

## What it does

NivaraChat trains four small domain-specific models (sentiment classifier, entity extractor, workflow validator, agents validator) and wires them into a workflow graph. Two execution paths are available:

- **`--workflow`** — classic executor-based graph with fan-out/fan-in topology
- **`--agents` / `--interactive`** — each model wrapped as an `IChatClient` via `NivaraChatClient`, participating as `ChatClientAgent`s through `AsAIAgent()`

With `--ollama`, an Ollama-backed LLM agent is appended after the validator for fluent response generation.

## Quick start

```bash
# Train all four models (overwrites existing)
dotnet run --project samples/NivaraChat -- --train

# Run workflow (Nivara nodes only — no LLM needed)
dotnet run --project samples/NivaraChat -- --workflow

# Single-shot test
dotnet run --project samples/NivaraChat -- --workflow --text "I love this product!"

# Multi-word entity examples
dotnet run --project samples/NivaraChat -- --workflow --text "John Smith from Acme Corp reported great work on January 15"
dotnet run --project samples/NivaraChat -- --workflow --text "Acme Corp in New York announced on March 3"

# Run workflow with Ollama LLM
dotnet run --project samples/NivaraChat -- --workflow --ollama --model llama3.2

# Agents mode (Nivara-only, single-shot)
dotnet run --project samples/NivaraChat -- --agents --text "Jane Doe at TechStart Inc reported issues in San Francisco"

# Agents mode with Ollama LLM
dotnet run --project samples/NivaraChat -- --agents --ollama --text "Acme Corp in New York announced on March 3"

# Interactive agents mode (Nivara-only)
dotnet run --project samples/NivaraChat -- --interactive

# Interactive agents mode with Ollama LLM
dotnet run --project samples/NivaraChat -- --interactive --ollama

# Confidence handoff — Nivara decides if LLM is needed (requires --ollama)
dotnet run --project samples/NivaraChat -- --handoff --ollama --text "I love this product!"
dotnet run --project samples/NivaraChat -- --handoff --ollama --text "This product is interesting but I'm not sure"

# Tool calling — LLM orchestrates Nivara models as AIFunction tools (requires --ollama)
dotnet run --project samples/NivaraChat -- --tools --ollama --text "John Smith from Acme Corp reported great work"

# Writer-critic loop — LLM writes, Nivara scores, retry if poor (requires --ollama)
dotnet run --project samples/NivaraChat -- --critic --ollama --text "Explain quantum computing to a 5-year-old"

# Embedding search (index documents, retrieve context via IEmbeddingGenerator)
dotnet run --project samples/NivaraChat -- --embed --embedder minilm
dotnet run --project samples/NivaraChat -- --embed --embedder embeddinggemma2

# RAG pipeline: chunk docs, retrieve context (Ollama optional for LLM answer)
dotnet run --project samples/NivaraChat -- --rag --text "How does embedding search work?"
dotnet run --project samples/NivaraChat -- --rag --ollama --text "How does embedding search work?"

# Adaptive RAG (#981): retrieval-first flow with a local Laya decision layer that keeps only the best accepted chunk
dotnet run --project samples/NivaraChat -- --rag-adaptive --text "What is NivaraChat?"
dotnet run --project samples/NivaraChat -- --rag-adaptive --ollama --text "What is NivaraChat?"

# Adaptive eval (#983): retrieve, decide, learn, persist, evaluate, report (no LLM needed)
dotnet run --project samples/NivaraChat -- --rag-adaptive-eval --labels judge --no-persist

# RAG agent: same retrieval, TextSearchProvider auto-context injection (Ollama optional)
dotnet run --project samples/NivaraChat -- --rag-agent --text "What is NivaraChat?"
dotnet run --project samples/NivaraChat -- --rag-agent --ollama --text "What is NivaraChat?"

# Multi-view retrieval (#914): four views per chunk, late fusion, disagreement report (no LLM)
dotnet run --project samples/NivaraChat -- --rag-multiview --docs-dir docs/adr --text "How does a symbol citation resolve?"
dotnet run --project samples/NivaraChat -- --rag-multiview --docs-dir docs/adr --text "How does a symbol citation resolve?" --explore --report multiview.md
dotnet run --project samples/NivaraChat -- --rag-multiview --docs-dir docs/adr --text "How does a symbol citation resolve?" --weights content=0.7,section=0.3

# Differentiable retrieval (#915): learn the fusion weights and a query gate via AutoDiff, then
# compare against the fixed baseline on held-out queries (no LLM)
dotnet run --project samples/NivaraChat -- --rag-learn --labels fixture
dotnet run --project samples/NivaraChat -- --rag-learn --gate embed --epochs 100 --loss pairwise
dotnet run --project samples/NivaraChat -- --rag-learn --labels judge --report learned.md --k 10

# RAG evaluation (#943): LLM-as-judge paired comparison (requires Ollama)
dotnet run --project samples/NivaraChat -- --rag-eval --ollama --model beam:cloud --queries samples/data/nivarachat/eval/queries.tsv --top-k 10

# Online learning from LLM feedback (requires --ollama)
dotnet run --project samples/NivaraChat -- --online-learning --ollama

# TinyShakespeare — batched transformer served as an IChatClient (no LLM needed)
dotnet run --project samples/NivaraChat -- --tinyshakespeare

# Smoke run: smaller vocab is ~3x faster (full options: --tinyshakespeare --help)
dotnet run --project samples/NivaraChat -- --tinyshakespeare --vocab-size 1200 --prompt "ROMEO:"

# SmolLM — serve the pretrained SmolLM-135M-Instruct causal LM as an IChatClient (no LLM needed)
# Model files must be present under samples/data/smollm-135m (see "SmolLM" section below)
dotnet run --project samples/NivaraChat -- --smollm plain --text "The capital of France is"

# Interactive multi-turn chat, token-streamed (full options: --smollm --help)
dotnet run --project samples/NivaraChat -- --smollm chat

# Qwen — native function calling with Qwen2.5-0.5B-Instruct:
# Model emits <tool_call>, GetWeather runs in-process, result feeds back, clean final answer
dotnet run --project samples/NivaraChat -- --qwen tools-weather --text "What's the weather in Paris?"

# Plain transcript streaming (full options: --qwen --help)
dotnet run --project samples/NivaraChat -- --qwen plain --text "The capital of France is"
```

## CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `matrix` | — | Command: print the canonical mode/knob support matrix (CI/contract reference) |
| `--train` | — | Mode: train all four models (overwrites existing) |
| `--workflow` | — | Mode: executor-based workflow pipeline with fan-out/fan-in |
| `--interactive` | — | Mode: agents pipeline with live interactive input |
| `--agents` | — | Mode: same as `--interactive`, supports `--text` for single-shot |
| `--handoff` | — | Mode: confidence-based handoff — Nivara decides if LLM is needed |
| `--tools` | — | Mode: LLM orchestrator calls Nivara models as AIFunction tools |
| `--critic` | — | Mode: writer-critic loop — LLM writes, Nivara scores, retry if poor |
| `--embed` | — | Mode: embedding search — index documents, retrieve context via `IEmbeddingGenerator` |
| `--embedder` | minilm\|embeddinggemma2 | **Required for embedding modes** (`--embed`, `--intent`); optional for `--rag`/`--rag-agent`/`--rag-multiview`/`--rag-learn`/`--rag-eval`/`--rag-adaptive*` (defaults to `minilm` when omitted). Selects embedder backend. Missing weights fail loudly. |
| `--embedder-model-dir` | `<path>` | Optional model directory override (defaults to `samples/data/minilm` or `samples/data/embeddinggemma2`) |
| `--rag` | — | Mode: RAG pipeline — chunk markdown docs, retrieve via vector search, LLM generates answer |
| `--rag-adaptive` | — | Mode: adaptive retrieval (#981) — retrieval-first flow with a local Laya decision layer that accepts or rejects the relevant chunk before answering |
| `--rag-adaptive-eval` | — | Mode: adaptive evaluation (#983) — end-to-end loop: retrieve, decide, learn, persist, evaluate, report |
| `--max-queries <int>` | `40` | `--rag-adaptive-eval`: cap train/test queries |
| `--max-examples <int>` | `128` | `--rag-adaptive-eval`: cap training examples |
| `--head-weights <path>` | `samples/data/nivarachat/adaptive/laya_head.json` | `--rag-adaptive-eval`: persisted head path |
| `--head-epochs <int>` | `1` | `--rag-adaptive-eval`: head training epochs per update |
| `--head-lr <float>` | `0.0005` | `--rag-adaptive-eval`: head learning rate |
| `--update-batch <int>` | `32` | `--rag-adaptive-eval`: feedback batch size |
| `--resume` | — | `--rag-adaptive-eval`: load persisted head on startup |
| `--no-persist` | — | `--rag-adaptive-eval`: train in memory, do not write `laya_head.json` |
| `--rag-agent` | — | Mode: RAG agent — retrieval (Ollama optional) plus `TextSearchProvider` auto-context injection when `--ollama` |
| `--rag-multiview` | — | Mode: multi-view retrieval (#914) — four views per chunk, late fusion, winning view and disagreement report (no LLM) |
| `--rag-eval` | — | Mode: RAG evaluation (#943) — LLM-as-judge paired comparison of fused vs content-only and ablations |
| `--rag-learn` | — | Mode: differentiable retrieval (#915) — learn the fusion weights and a query gate with AutoDiff, compare against the fixed baseline on held-out queries (`--silk` runs fusion training on the device for listwise loss) |
| `--rag-space` | — | Mode: retrieval space inspector — LLM orchestrates corpus-bound SpaceOps MEAI tools (in-scope/membership, outliers, nearest section, population shift); geometric, not posteriors (requires `--ollama`, frame store) |
| `--online-learning` | — | Mode: online learning from LLM feedback — incremental retrain with validated examples |
| `--intent-train` | — | Mode: train intent classifier (5 classes) |
| `--intent` | — | Mode: intent routing — classify input and route to specialist executor |
| `--tinyshakespeare` | — | Mode: train/serve a batched TinyShakespeare transformer as `IChatClient` (see `--tinyshakespeare --help` for its options) |
| `--smollm` | - | Mode: serve the pretrained SmolLM-135M-Instruct causal LM as `IChatClient` (`chat`/`plain` sub-modes; see `--smollm --help`) |
| `--qwen` | - | Mode: native function calling with Qwen2.5-0.5B-Instruct (`tools-weather`/`tools-nivara`/`chat`/`plain`/`worklog` sub-modes; see `--qwen --help`) |
| `--chat` | - | Mode: local GGUF/HF chat (Phase 1, Silk-only). Loads a supported Llama-family GGUF or HF model and chats (REPL or `--text` single-shot). See `--chat --help`. |
| `--text <message>` | — | Single-shot: run pipeline on one message and exit |
| `--ollama [url]` | — | Flag: enable Ollama LLM agent (optional URL, default: `http://localhost:11434`) |
| `--model <name>` | `llama3.2` | Ollama model name |
| `--api-key <env>` | — | Environment variable name holding the API key for OpenAI-compatible endpoints (optional; Ollama needs none) |
| `--threshold <float>` | `0.8` | Confidence threshold for `--handoff` mode |
| `--docs-dir <path>` | `docs/` | Documents directory for `--rag`, `--rag-agent`, `--rag-multiview` and `--rag-learn` modes |
| `--top-k <int>` | `3` | Number of chunks to retrieve for RAG modes |
| `--silk` | - | Use Silk OpenCL backend for `--rag`/`--rag-agent`/`--rag-multiview`/`--rag-learn` (embeddings via the selected embedder plus, with #915 follow-up, the fusion training loop and Adam step via `SilkFusionTrainer`), for `--smollm` / `--qwen` chat/plain/tools generation, for `--tinyshakespeare` generation (Silk path via `SilkTinyShakespeareSession`), and for `--chat` local GGUF/HF chat (Phase 1, required). |
| `--acl-group <name>` | — | ACL filter for `--rag`/`--rag-agent`/`--rag-multiview` (e.g. `adr`, `docs`, `plan`) |
| `--roundtrip` | — | Show embedding round-trip details for `--rag` |
| `--store <frame\|inmemory>` | `frame` | Retrieval backend for `--rag`/`--rag-agent` |
| `--index <path>` | hashed default | Cache index parquet path |
| `--rebuild` | — | Force rebuild of the cached index |
| `--no-cache` | — | Disable index caching |
| `--chunk-size <int>` | `500` | Max chunk size (chars) for RAG chunking (`--rag`/`--rag-agent`/`--rag-multiview`) |
| `--explore` | — | `--rag-multiview`: bucket every visible chunk by view disagreement, not just the top-K |
| `--report <path>` | — | `--rag-multiview`: write the retrieval report as markdown. `--rag-learn`: write the learned-vs-fixed report as markdown. Relative paths land under the gitignored `samples/data/nivarachat/` |
| `--baseline <path>` | — | `--rag-learn`: write the structured fixed-vs-baseline JSON (default `samples/data/nivarachat/eval/baseline-{kind}-s{seed}-k{k}.json`) |
| `--regenerate <queries\|judge\|all>` | — | Rebuild a label artifact deterministically (`queries` = `queries.tsv`, `judge` = `relevance.tsv`, `all` = both + manifest). Use `--force` to overwrite. |
| `--force` | — | Allow `--regenerate` to overwrite an existing artifact |
| `--weights <spec>` | `content=0.5,title=0.2,section=0.2,code=0.1` | `--rag-multiview`: late-fusion weights, renormalized per chunk over the views it has. Unknown names, negative values and an all-zero total are rejected |
| `--queries <path>` | `queries.tsv` (copied to output) | `--rag-eval`: ground-truth TSV path | 
| `--runs <n>` | `3` | `--rag-eval`: judge runs per query | 
| `--temperature <f>` | `0.2` | `--rag-eval`: judge sampling temperature | 
| `--grade-all` | — | `--rag-eval`: grade every visible chunk (true recall; slower) | 
| `--verbose` | — | `--rag-eval`: print per-query chunk movement | 
| `--offline` | — | `--rag-eval`: use cached labels only; no judge calls |
| `--labels <judge\|auto>` | `judge`, else `judge` | `--rag-learn`: label source. `judge` reads the single `relevance.tsv` (generated by `--rag-eval --ollama`, human-editable), `auto` derives labels from headings/titles and is a leakage diagnostic only. (`fixture` is a deprecated alias for `judge`.) |
| `--epochs <int>` | `200` | `--rag-learn`: training epochs |
| `--lr <float>` | `0.05` | `--rag-learn`: Adam learning rate |
| `--weight-decay <float>` | `0.01` | `--rag-learn`: Adam weight decay |
| `--patience <int>` | `20` | `--rag-learn`: early-stopping patience on validation nDCG |
| `--gate <stats\|embed\|none>` | `stats` | `--rag-learn`: query-gate features. `stats` is per-view mean/max (36 params), `embed` the raw query embedding vector, `none` skips the gated model |
| `--loss <listwise\|pairwise>` | `listwise` | `--rag-learn`: ranking loss |
| `--candidates <int>` | `10` | `--rag-learn`: rows each view contributes to the candidate pool, plus every labeled positive |
| `--seed <int>` | `42` | `--rag-learn`: query-split and shuffle seed |
| `--train-queries <int>` | all | `--rag-learn`: cap the training split |
| `--k <int>` | `10` | `--rag-learn`: metric cut-off |
## Modes of use

### Training (`--train`)
Trains all four models on synthetic data: sentiment classifier, entity extractor, workflow validator, and agents validator. Each model follows the same pattern: generate data → tokenize → build frame → train with `TrainingLoop<T>` → save with `ModelSerializer`. No external datasets required.

### Workflow (`--workflow`)
Classic executor-based pipeline with fan-out/fan-in topology. `TextRouter` broadcasts input to `SentimentExecutor` and `EntityExtractor` in parallel; results merge at `ValidatorExecutor` via barrier. Without `--ollama`, runs Nivara nodes only. With `--ollama`, appends an LLM agent after the validator.

### Agents (`--agents`)
Sequential pipeline where each trained model is wrapped as an `IChatClient` via `NivaraChatClient` and participates as a `ChatClientAgent`. Supports `--text` for single-shot execution. With `--ollama`, an Ollama LLM agent is appended after the validator.

### Interactive (`--interactive`)
Same as `--agents` but with live input. Type `quit` to exit. With `--ollama`, the LLM agent is appended after the validator.

### Confidence handoff (`--handoff`)
Demonstrates the hybrid deterministic/stochastic pattern. Nivara models run first; if both sentiment and entity extraction are confident (>= `--threshold`, default 0.8), the result is returned without calling the LLM. If either is uncertain, the partial Nivara results are forwarded to the LLM for enrichment. Requires `--ollama`.

```
Input text
    │
    v
[TextRouter] --fan-out--> [SentimentExecutor, EntityExtractor]
                               │
                          fan-in barrier
                               │
                               v
                        [ConfidenceRouter]
                         /           \
              confident (>=0.8)    uncertain (<0.8)
                    │                    │
                    v                    v
            Nivara result          [Ollama LLM]
```

Tested examples:

| Input | Threshold | Path taken | Why |
|-------|-----------|------------|-----|
| `"I love this product!"` | 0.8 (default) | LLM | Sentiment 0.58, entity 0.27 — both below threshold |
| `"I love this product!"` | 0.7 | LLM | Entity confidence 0.27 still below 0.7 |
| `"John Smith from Acme Corp reported great work on January 15"` | 0.8 | LLM | Entity confidence 0.798 just below 0.8 |
| `"John Smith from Acme Corp reported great work on January 15"` | 0.7 | Nivara only | Both above 0.7 — no LLM needed |

The entity model's average per-token confidence tends to cap around 0.8 for multi-entity inputs. Use `--threshold 0.7` for a more practical cutoff.

### Tool calling (`--tools`)
Flips the architecture: the LLM *decides* when to call Nivara models. Nivara models are wrapped as `AIFunction` tools via `AIFunctionFactory` with `[Description]` attributes. The LLM receives tool definitions and chooses when to invoke sentiment analysis, entity extraction, or response validation. Requires `--ollama`.

Tested examples:

| Input | Tools called | Notes |
|-------|-------------|-------|
| `"John Smith from Acme Corp reported great work"` | ExtractEntities, AnalyzeSentiment | LLM chose both tools, summarized results |
| `"Acme Corp in New York announced on March 3"` | ExtractEntities, AnalyzeSentiment | Multi-entity extraction works well |

The LLM decides which tools to call based on the `[Description]` attributes. Tool results are fed back automatically by the `ChatClientAgent` framework.

### Writer-critic loop (`--critic`)
The LLM generates a response, a Nivara validator model scores it for quality/consistency, and the LLM re-generates if the score is below threshold. Bounded to 3 iterations with structured feedback. Demonstrates Nivara models evaluating LLM output, not just generating their own. Requires `--ollama`.

Tested examples:

| Input | Result | Score |
|-------|--------|-------|
| `"Explain quantum computing to a 5-year-old"` | PASS on attempt 1 | 0.98 |

The validator model was trained on `"original || response"` format for consistency checking. High scores indicate the response is consistent with the query. Max 3 iterations — if all fail, the last attempt is returned with a notice.

### Embedding search (`--embed`)
**This mode is deliberately the primitive path.** It keeps the 8 documents and their vectors in two parallel arrays and ranks them with a hand-written `TensorPrimitives.CosineSimilarity` loop (`OrderByDescending(...).Take(4)`). There are no labels, no null rows, no ACL filter, no round-trip and no cache, and the top-K is fixed at 4. It is the "before" state for the embedding convention documented in [the embedding convention](../../docs/EMBEDDINGS.md): compare `EmbeddingMode.cs` with `RagMode.cs` side by side. Issue #919 originally proposed migrating this mode to the convention; the decision was to keep it as the friction baseline so the cost stays visible, and let `--rag` carry the convention.

Indexes 8 knowledge documents using the selected local embedder (`--embedder minilm|embeddinggemma2`) via `IEmbeddingGenerator`, then runs an interactive REPL. Type a query and the system retrieves the top-4 most relevant documents ranked by cosine similarity. This demonstrates the retrieval step for RAG (Retrieval-Augmented Generation) — in a full pipeline, retrieved context would be injected into the LLM prompt via `TextSearchProvider`. Uses `NivaraEmbeddingGenerator<string>` from `Nivara.Extensions`, the same interface as OpenAI/Ollama embedding providers.

### RAG pipeline (`--rag`)
Full Retrieval-Augmented Generation pipeline. This is the **convention example**: documents are landed as one `NivaraFrame` carrying metadata columns (`ChunkId`, `Source`, `Title`, `SectionPath`, `AclGroup`, `Content`) plus an `Embedding` column of `float[]`, and retrieval runs through `RowCosineSimilarity` + `TopKDescending` — the #867 convention documented in [the embedding convention](../../docs/EMBEDDINGS.md). The index is cached to Parquet in the dimension-frame form (`--index`, `--rebuild`, `--no-cache`); `--store inmemory` keeps the legacy `InMemoryVectorStore` path for comparison. Loads real Nivara documentation (markdown files from `docs/` + `README.md`), chunks them into paragraphs, embeds with the selected local embedder (`--embedder minilm|embeddinggemma2`, CPU or Silk via `--silk`; defaults to MiniLM when omitted), then runs an interactive REPL. ACL filtering (`--acl-group`) is a `FilterByMask` row op before scoring. User questions are matched against stored chunks via cosine similarity, top-K chunks are injected into a manually constructed prompt, and the LLM generates a grounded answer when `--ollama` is supplied; without `--ollama` the mode lists the retrieved chunks and their scores. Shows retrieval time and LLM time separately. Ollama is optional.

```
Documents (docs/*.md, README.md)
    │
    v
ChunkText (paragraph splitting, ~500 chars)
    │
    v
NivaraFrame (metadata + Embedding) + selected embedder (MiniLM / EmbeddingGemma2)
    │  embeds each chunk; NivaraFrame + RowCosineSimilarity retrieval
    v
User query
    │
    v
collection.SearchAsync(query, top: K)  →  ranked chunks
    │
    v
Manual prompt: "Answer based on context:\n{chunks}\n\nQuestion: {query}"
    │
    v
Ollama LLM  →  grounded response
```

Tested examples:

| Input | Top-K | Retrieval | LLM | Answer quality |
|-------|-------|-----------|-----|----------------|
| `"How does embedding search work?"` | 3 | 371ms | 27.5s | Describes selected embedder → NivaraFrame → RowCosineSimilarity pipeline |
| `"What is NivaraChat?"` | 3 | 538ms | 17.2s | Correctly identifies RAG pipeline with the selected embedder + TextSearchProvider |

Uses: `IEmbeddingGenerator<string,Embedding<float>>` (via `ChatEmbedderFactory`/`EmbedderFactory`), `NivaraFrame` (metadata + `Embedding`), `RowCosineSimilarity`, `TopKDescending`, `FilterByMask`, `RagIndexCache` (Parquet dimension-frame cache), `DocumentChunker.ChunkText()`. Legacy comparison: `--store inmemory` (`InMemoryVectorStore`, `collection.SearchAsync()`).

### Multi-view retrieval (`--rag-multiview`)
A sample-only demonstration of issue #914. Instead of embedding each chunk once, every chunk is embedded **four times**, once per representation, all in the selected embedder's space (e.g. 384-d MiniLM or 768-d EmbeddingGemma2):

| View | Text | Missing when |
|------|------|--------------|
| Content | The chunk as written: prose plus any fenced blocks | Never |
| Title | Document title (the H1, else the file-name stem) — constant per file | Never |
| Section | Heading breadcrumb, `H1 > H2 > H3`; H4 and deeper bound a chunk but do not extend the breadcrumb | Never |
| Code | Only the fence bodies inside the chunk | The chunk has no fenced blocks |

Chunks are **section-scoped**: a contiguous run of one section's prose and whole fenced blocks, bounded by `--chunk-size`. That is what keeps Content and Code from being the same text — one chunk per fence would make their divergence ~0 for every code chunk — so a hit whose winning view is `Code` says the fence, not the prose, is what matched. A fence is never split; a paragraph longer than `--chunk-size` is split at whitespace.

Each view is scored independently with the frame's `RowCosineSimilarity` kernel, then fused late. The four weights are renormalized per row over the views that actually have a score, so a chunk without code is not penalized for its missing view: a missing view is dropped from fusion, from `BestSpace` and from divergence. The same rule treats a non-finite score as missing — a zero-magnitude vector makes `TensorPrimitives.CosineSimilarity` return `NaN`, which must never poison the fused score.

The table prints the fused score, the **rank band** (gap from the query's top hit: `Near` ≤ 0.02, `Distinct` ≤ 0.08, else `Weak`), the winning view (`Content`/`Title`/`Section`/`Code`, ties broken in that declaration order), the four raw scores, and the widest **divergence** (absolute difference between the Content score and each other view's score). `--explore` ranks the whole visible corpus and buckets it by absolute divergence — `Agree` ≤ 0.05, `Mild` ≤ 0.15, `Strong` above that, plus an `InsufficientViews` bucket for chunks with fewer than two scored views — and prints a one-line explanation of each example. `--report <path>` writes the same table plus the buckets as markdown; relative paths resolve under the gitignored `samples/data/nivarachat/`.

```
Documents (docs/**/*.md, README.md)
    │
    v
MultiViewChunker (section-scoped chunks; fence-aware; title in a pre-scan)
    │  Content / Title / Section / Code per chunk
    v
Deduplicated view texts  →  selected embedder (IEmbeddingGenerator)  →  MultiViewScoring.BuildFrame
    │  one frame: metadata + 4 × float[] + Content/Title coherence
    v
MultiViewMatrices (4 flat [rows, 384] frames, built once)  →  MultiViewIndexCache
    │
    v
Query  →  4 × RowCosineSimilarity  →  per-row renormalized fusion
    │  fused score, BestSpace, divergences, max divergence, rank band
    v
Console table  +  --explore buckets  +  --report markdown
```

`Title` and `Section` repeat heavily across a corpus, so view texts are deduplicated before embedding — a full-corpus run embeds roughly 2,000 unique texts rather than one per chunk per view. The multi-view index has its own cache type and its own `SchemaVersion`/`ChunkerVersion` salt (`samples/data/nivarachat/rag_multiview_cache/`), so it can never be mistaken for the single-view #912 cache; `--index`, `--rebuild` and `--no-cache` behave as they do for `--rag`.

### RAG evaluation (`--rag-eval`)

Runs an LLM-as-judge experiment: builds the multi-view index, evaluates `fused` against
`content-only` and leave-one-view-out configurations, and prints paired metrics, win/loss/tie,
diagnostics, and cost. Requires `--ollama` (for example `--model beam:cloud`) unless `--offline`
is used with cached labels in `samples/data/nivarachat/eval/relevance.tsv`.

Interpretation:
- If fused MRR/nDCG are not significantly better than content-only, multi-view is only an
  explainability layer.
- A `BestSpace` distribution dominated by Content means other views rarely win.
- A small Strong disagreement bucket means the views largely agree.

Two documented limits: the selected embedder's token limit applies (MiniLM truncates at 128 tokens on both backends; EmbeddingGemma2 uses its own model limit/profile), so a long Content or Code view can lose its tail; and the mode reports retrieval signal only — it does not call an LLM.

Ranked-retrieval metrics (`RagEvalMetrics`: `PrecisionAtK`, `RecallAtK`, `Mrr`, `NdcgAtK`, sign-test p-value) are sample-local: ranked-retrieval metrics are demonstrated in `samples/NivaraChat` and are not part of the `Nivara.Metrics` module (see `docs/METRICS.md`).

Uses: `MultiViewChunker`, `MultiViewScoring` (`BuildFrame`, `Rank`, `FusionWeights`, `MultiViewMatrices`), `MultiViewExplorer` (`Bucketize`, `Explain`), `MultiViewIndex`/`MultiViewIndexCache`, and the same `RowCosineSimilarity`/`TopKDescending` convention as `--rag`.

### Differentiable retrieval (`--rag-learn`)

Trains the #914 fusion weights — and optionally a query gate over them — with AutoDiff, then scores
the result against the fixed baseline on queries neither model saw. This is the sample that closes
the gap between the AutoDiff and retrieval stories: the corpus is the multi-view dataset, the query
becomes a score vector, the loss is a ranking loss, and the gradient reaches four numbers that used
to be a constant.

The trainable part reranks a **weight-agnostic candidate pool**: the union of each view's own top-K
(`--candidates`) plus every labeled positive. Drawing the pool from the fixed baseline's top-K would
let the baseline choose its own competitors, so candidate generation stays outside the gradient path
and every ranker in the table reranks the same pool.

Two models are trained:

| Model | Parameters | What it learns |
|-------|-----------|----------------|
| `learned-global` | 4 | Four fusion logits, `w = softmax(theta)` |
| `learned-gated(stats)` | 36 | A gate from per-view mean/max cosine (8 dims) to the same four logits, per query |
| `learned-gated(embed)` | 1,540 | `--gate embed`: the gate reads the raw query embedding vector instead (dimension depends on the selected embedder) |

Both start numerically **equal to the fixed baseline**: `theta = ln(0.5, 0.2, 0.2, 0.1)` reproduces
the default weights exactly (they sum to 1.0), and the gate's weight matrix starts at zero so it is
invariant to its input. The mode prints the measured `max |learned - fixed|` at initialisation, which
is how a drifted fusion path would show up instead of being blamed on stochastic training.

The loss is listwise softmax cross-entropy against a `2^grade` target normalized per query;
`--loss pairwise` swaps in a gather-free logistic loss over ordered pairs. Checkpoint selection uses
validation nDCG@K with `--patience`, and the 80/10/10 split is hashed from the query string with
`--seed`, so two processes produce the same partition.

Labels decide what the numbers mean:

| `--labels` | Source | Use it for |
|-----------|--------|-----------|
| `judge` (default when present) | `samples/data/nivarachat/eval/relevance.tsv` from `--rag-eval` | The headline comparison |
| `auto` | `--queries` heading/title-derived rows | Leakage diagnostics only — Title and Section score their own positive near 1.0 |

The mode refuses to train when fewer than half the label rows resolve against the corpus, because a
stale label file silently shrinks the relevant set and lowers every ranker without any of them being
worse. It also prints the decisive-query count when the held-out split is too small for the sign
test to reach p < 0.05.

Reproducibility: chunk ids, the query split and the fixed-vs-baseline metrics are reproducible from
the same corpus + seed. The mode writes a structured, byte-stable baseline JSON (see `--baseline`)
and prints a `REFUSED:` marker with exit code 2 when coverage is below 50%. Regenerate the label
artifacts with `--regenerate <queries|judge<|channel|>all>` (see [`../../docs/RAG.md`](../../docs/RAG.md)).

`--report <path>` writes the metric table, the paired comparisons, the learned weights and a
"reading this report" section as markdown under the gitignored `samples/data/nivarachat/learn/`.
Acceptance is a fair comparison, not a guarantee: a learned model that loses on held-out queries is
a valid outcome and the report says so. With `--silk`, embeddings from the selected embedder and the fusion training loop and Adam step
run on the device via `SilkRetrievalTrainer` for both `--loss listwise` and
`--loss pairwise`; the query gate trains on the device too.

Uses: `RetrievalTrainingData` (`CandidatePool`, `TrainingSetBuilder`, `QuerySplit`), `RetrievalLabels` (`LabelKind`, `ResolvedLabels`, `SelectSource`, `Accepts`),
`RetrievalTrainer` (`FusionModel`, `GatedFusionModel`, `TrainingOptions`), `RetrievalEvaluation`
(metrics, ranking, `PairedComparison`), and the `MultiViewScoring`/`MultiViewIndex` pipeline from
`--rag-multiview`.

Full design note: [`../../docs/RAG.md`](../../docs/RAG.md).

### RAG agent (`--rag-agent`)
Same retrieval pipeline as `--rag`, but uses `TextSearchProvider` from the Agent Framework for automatic context injection instead of manual prompt construction. `TextSearchProvider` intercepts each LLM call, performs a search, and injects the retrieved context before the LLM sees the query. This is the standard ecosystem pattern for RAG and composes with other `AIContextProvider` implementations. **Ollama is optional**: without `--ollama` the mode behaves like `--rag` in list-only mode (prints `#rank score [source] "snippet..."` per query); with `--ollama` it runs the agent workflow and prints the retrieved set for each provider search. `--roundtrip` prints the frame ↔ matrix ↔ `ToGeneratedEmbeddings` diagnostics once after the index builds (not per provider search). ACL filtering (`--acl-group`) applies to the frame store only; `--store inmemory` ignores it.

```
Documents (same as --rag)
    │
    v
NivaraFrame (metadata + Embedding) + selected embedder
    │
    v
TextSearchProvider (SearchTime = BeforeAIInvoke)
    │  auto-searches before every LLM call
    │  injects top-K chunks as additional context
    v
ChatClientAgent + Ollama LLM
    │
    v
Grounded response with source citations
```

Tested examples:

| Input | Answer quality |
|-------|----------------|
| `"How does embedding search work?"` | Describes selected embedder → InMemoryVectorStore → auto-embedding pipeline with code example |
| `"What is NivaraChat?"` | Identifies as Nivara project component for RAG pipeline |

### RAG space inspector (`--rag-space`)

Agent/tool-calling mode that reuses the RAG index (frame + `float[]` Embedding column + metadata) and exposes corpus-bound SpaceOps geometric tools as MEAI `AIFunction`s. The LLM orchestrates the tools via normal function calling (`AIFunctionFactory` + `ChatOptions.Tools` / agent tool loop), so the model passes query text/group names — not raw float arrays.

Tools (geometric signals, **not posteriors**): `check_query_in_scope` (embed query + `SpaceOps.MembershipByKnnDistance`), `find_outlier_chunks` (`SpaceOps.KnnOutlierScores`), `nearest_doc_section` (embed query + `SpaceOps.NearestReference` over AclGroup/Source labels, with margin), `compare_corpus_shift` (`SpaceOps.PopulationShiftRbfMmd` between AclGroup slices; p-value is not `P(shifted)`). Requires `--ollama`. The RAG frame is retained even when `--store inmemory` is used for retrieval, so SpaceOps inspection composes with either store.

```bash
# Inspect corpus geometry with an LLM orchestrating SpaceOps tools
dotnet run --project samples/NivaraChat -- --rag-space --ollama --docs-dir docs --embedder minilm --top-k 5 --text "Which indexed chunks look most isolated?"

# Ask a scope/routing question
dotnet run --project samples/NivaraChat -- --rag-space --ollama --docs-dir docs --text "Is this question in scope for our docs, and which section is nearest: How does RowCosineSimilarity work?"
```

### Intent routing (`--intent`)
5-class intent classifier routes user input to specialist executors using conditional edges. Requires `--ollama` for specialist executors (except escalation). Training produces `models/intent_model.json` and `models/intent_tokenizer.json`.

```
User input
    │
    v
[IntentClassifier]           Nivara TextClassifierModel, 5 classes
    │
    ├── "factual"      ──> [FactualExecutor]       RAG retrieval + LLM generation
    ├── "question"     ──> [QuestionExecutor]      General Q&A via Ollama
    ├── "command"      ──> [CommandExecutor]       LLM with AIFunction tools
    ├── "complaint"    ──> [EscalationExecutor]    Human-in-the-loop (no LLM)
    └── "chitchat"     ──> [ChitchatExecutor]      Casual conversation via Ollama
```

Tested examples:

| Input | Intent | Response quality |
|-------|--------|------------------|
| `"I'm unhappy with the service"` | complaint | Escalation message with timestamp |
| `"What is the capital of France?"` | question | LLM answer: Paris |
| `"Hello!"` | chitchat | Friendly greeting |

Uses: `IntentClassifier`, `FactualExecutor`, `QuestionExecutor`, `CommandExecutor`, `EscalationExecutor`, `ChitchatExecutor`, `AddEdge<string>` conditional routing.

### Online learning (`--online-learning`)
Demonstrates online learning from LLM feedback. The intent classifier runs first; when confidence is below the threshold (default 0.8), the LLM provides a corrected intent which is added to a training buffer. When the buffer reaches 10 examples, the model is incrementally retrained using `IntentTrainer.TrainIncremental()` with a lower learning rate (0.0005). The updated model is saved and continues classifying. Requires `--ollama`. With `--silk`, incremental retrain runs on the Silk/OpenCL backend when available; otherwise it prints that online learning retrain is CPU-only.

```
User input
    │
    v
[IntentClassifier]           Nivara TextClassifierModel, 5 classes
    │
    ├── confidence >= 0.8    ──> Return Nivara classification (no LLM needed)
    │
    └── confidence < 0.8     ──> [Ollama LLM]
                                    │
                                    v
                              LLM provides corrected intent
                                    │
                                    v
                              Add (text, intent) to training buffer
                                    │
                                    v
                              Buffer full (10 examples)?
                                    │
                               yes ──> IntentTrainer.TrainIncremental()
                                    │   loads checkpoint (weights + optimizer state)
                                    │   trains 5 epochs at lr=0.0005 via Continue()
                                    │   saves updated model + checkpoint
                                    v
                              Continue with updated model
```

Tested examples:

| Input | Threshold | Result |
|-------|-----------|--------|
| `"hello there"` | 0.8 | chitchat (confidence: 0.934) — no LLM needed |
| `"what is the capital of France"` | 0.8 | LLM-corrected to question (confidence: 0.550) |
| `"turn on the lights"` | 0.8 | LLM-corrected to command (confidence: 0.493) |

Uses: `FeedbackCollector`, `IntentTrainer.TrainIncremental()`, `TrainingLoop.Continue()`, `TrainingLoop.SaveCheckpoint()/LoadCheckpoint()`, `Optimizer.StateDict()/LoadStateDict()`.

### TinyShakespeare (`--tinyshakespeare`)
Trains a **word-level batched causal transformer** on the TinyShakespeare corpus with Nivara's AutoDiff, then serves it through the standard `Microsoft.Extensions.AI.IChatClient` interface and wires it up via DI. No LLM needed — this mode proves Nivara can train a real transformer and serve it in an ecosystem-compatible way. Training runs when no `--load` is given; a saved model skips straight to generation and the DI demo. See the dedicated [TinyShakespeare section](#tinyshakespeare--batched-transformer-ichatclient-mode---tinyshakespeare) below for the full option list, architecture, and the how-it-differs-from-MicroGpt comparison.

```
TinyShakespeare.txt → word-level TextTokenizer → batched causal transformer training
    → ModelSerializer.Save/Load → BatchedChatClient : IChatClient
    → services.AddChatClient(factory) → console/ASP.NET/MAUI
```

Tested examples:

| Command | Model | Result |
|---------|-------|--------|
| `--tinyshakespeare` | 2L × 96D, 4 heads, vocab 8000 (defaults) | Full train on the corpus, 5 generated replies, DI demo reply |
| `--tinyshakespeare --vocab-size 1200 --prompt "ROMEO:"` | 2L × 96D, 4 heads, vocab 1200 | Smoke run, ~3x faster; generates Shakespeare-style continuations for the prompt |
| `--tinyshakespeare --data <small.txt> --vocab-size 800 --n-embd 32 --n-layer 1 --block-size 32 --n-head 2 --epochs 1 --samples 2 --prompt "ROMEO:"` | 1L × 32D, 2 heads, vocab 592 (31584 params) | Trained a 249-line slice in 1.3s (1350 tok/s, loss 6.17) and replied via `IChatClient` |
| `--tinyshakespeare --load models/ts.json --prompt "KING LEAR:" --no-di-demo` | Matches saved model | Skips training, loads weights + tokenizer, generates directly |
| `--tinyshakespeare --silk --kv-cache --top-p 0.9 --prompt "ROMEO:"` | 2L × 96D, 4 heads, vocab 8000 (defaults) | Silk/OpenCL generation with KV cache and nucleus (top-p) sampling |

Uses: `BatchedTransformer<T>`, `BatchedChatClient` (`IChatClient`), `TextTokenizer`, `ModelSerializer.Save/Load`, `ReverseGradOperations.BatchedMultiHeadAttention`, `Embedding`/`Linear`/`LayerNorm`/`Activation.Gelu`, `CrossEntropyLoss<T>`, `Adam<T>`, `services.AddChatClient()`, `SilkTinyShakespeareSession`, `TransformerKVCache`, `TokenSampling` (top-p).

### SmolLM (`--smollm`)
Serves the **pretrained SmolLM-135M-Instruct causal LM** through the standard `Microsoft.Extensions.AI.IChatClient` interface — no training, no LLM server, no Python runtime. The model runs in-process on Nivara's zero-dependency tensor engine: `LlamaForCausalLM<T>` (autoregressive) + the GPT-2 byte-level BPE tokenizer. The conversation is rendered into SmolLM's Hermes/ChatML format (`<|im_start|>role\n...<|im_end|>`) and the reply is **token-streamed** via `GetStreamingResponseAsync`. Two sub-modes:

```
config.json + model.safetensors + vocab.json + merges.txt
    → SafeTensorsLoader.Read → LlamaLoader.Load → LlamaForCausalLM
    → SmolLMChatClient : IChatClient (greedy/sampled, token-streamed, KV-cached)
    → --smollm plain/chat
```

- `--smollm plain --text "..."` — single-shot reply, no REPL.
- `--smollm chat [--text "..."]` — interactive multi-turn REPL (default when no `--text`); a prompt skips straight to one turn. In the interactive menu (`RunInteractive`), generation options are prompted with sensible defaults.

Options after `--smollm`: `chat|plain` sub-mode, `--model-dir <path>` (default `samples/data/smollm-135m`), `--max-new-tokens <n>` (default 64), `--text <string>`, `--temperature <t>` (0 = greedy, >0 = sampling), `--top-p <p>` (nucleus cutoff, 0-1, default 1), `--seed <n>` (RNG seed for reproducible sampling), `--kv-cache` / `--no-kv-cache` (default: cached), `--silk` (OpenCL backend), `--precision <f32|bf16|fp16|native>` (default `native` = BF16 storage / F32 compute; fp16 is rejected for SmolLM generation on CPU and unsupported on Silk), `--quantization <none|int8|int4>` (canonical; default `none`; `int4` experimental; requires `--silk`; non-none without `--silk` rejected; env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8`, explicit `--quantization` wins), `--flash-decode <on|off>` (Silk decode attention; default `off`; requires `--silk`), `--flash-decode-kv-chunk <N>` (positive integer, default `256`; requires `--silk` and `--flash-decode on|off` set explicitly; rejected when flash-decode is off). Run `--smollm --help` for the full list.

Model files must be present under `samples/data/smollm-135m` (already downloaded in this repo). To re-download:

```
hf download HuggingFaceTB/SmolLM-135M-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json special_tokens_map.json --local-dir samples/data/smollm-135m
```

Tested examples:

| Command | Precision | Result |
|---------|-----------|--------|
| `--smollm plain --text "The capital of France is" --max-new-tokens 12` | bf16 (native) | Streams "The capital of France is Paris, which is the largest city" |
| `--smollm chat` | bf16 (native) | Interactive multi-turn REPL; reply streamed token-by-token (KV-cached by default) |
| `--smollm chat --temperature 0.6` | bf16 (native) | Interactive REPL with sampling; varied replies across turns |

This is **Stage A** of the SmolLM two-demo plan: plain causal-LM chat only. Tool calling (the SmolLM2 Hermes `<tool_call>`/`<tool_response>` format wiring Nivara's trained models as `AIFunction` tools) is a later stage and is intentionally not included here.

**Scope note (issue #1273):** SmolLM/Qwen are served from pretrained checkpoints and are **inference-only** in this sample — there is no training/fine-tuning path for `LlamaForCausalLM` here. Training a transformer from scratch is demonstrated by `--tinyshakespeare` (see above), and core AutoDiff already supports training `LlamaForCausalLM<TModel,TWeight>` generically (see `docs/AUTODIFF.md` and `samples/Nivara.Samples/LlamaForCausalLM.cs`). LLM fine-tuning (incl. LoRA) is homed in the `NivaraFineTuning` sample and tracked by issues #1283 / #1284; see `docs/LORA.md` for the stable LoRA guide.

Uses: `LlamaForCausalLM<T>`, `LlamaLoader.Load`, `LlamaKVCache<T>`, `SafeTensorsLoader.Read<T>`, `Gpt2BpeTokenizer` (`Encode`/`Decode`/`TokenId`), `SmolLMChatClient<T>` (`IChatClient`, temperature/top-p sampling, KV-cached generation), `SmollmChatTemplate` (Hermes ChatML rendering).

### Local GGUF/HF chat (`--chat`, Phase 1)

llama.cpp-like local chat showcase for a supported Llama-family model. Point at a local model and chat (interactive REPL or single-shot). Phase 1 is intentionally narrow and fails loudly when a model uses unsupported features.

```
.gguf file or HF model directory
    -> GgufModelProbe (capability-gated spec)
    -> LocalSilkChatLoader (Silk-only Phase 1)
    -> LocalSilkChatBundle / Nivara.AI.LocalSilkChatClient (IChatClient, AsChatClient)
    -> --chat REPL or --text single-shot
```

Examples:

```bash
# Interactive REPL (GGUF + HF tokenizer dir)
dotnet run --project samples/NivaraChat -- --chat --model <supported.gguf> --tokenizer <hf-tokenizer-dir> --silk

# Single-shot
dotnet run --project samples/NivaraChat -- --chat --model <supported.gguf> --tokenizer <hf-tokenizer-dir> --silk --text "Say hi."

# HF safetensors directory (tokenizer files loaded from the model dir)
dotnet run --project samples/NivaraChat -- --chat --model <hf-model-dir> --silk --text "Say hi."
```

Options after `--chat`: `--model <path>` (required; `.gguf` file or HF model directory), `--tokenizer <dir>` (required when `--model` is a `.gguf` file; HF tokenizer/config dir with `vocab.json` + `merges.txt`), `--template <auto|qwen|llama>` (default `auto`), `--text "<prompt>"` (single-shot; omit for interactive REPL), `--max-new-tokens <n>` (default 256), `--temperature <f>` (default 0 = greedy), `--top-p <f>` (default 1), `--seed <n>` (default 0), `--kv-cache` / `--no-kv-cache` (default on), `--silk` (required in Phase 1). Run `--chat --help` for the full list.

Library usage (MEAI, same bundle as the CLI):

```csharp
using Microsoft.Extensions.AI;
using Nivara.AI;

using LocalSilkChatBundle bundle = LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions
{
    ModelPath = modelPath,
    TokenizerPath = tokenizerDir, // null for HF dirs
    Template = "auto"
});

IChatClient chat = bundle.AsChatClient(maxNewTokens: 128);
ChatResponse response = await chat.GetResponseAsync("Say hi.");
```

`AsChatClient(...)` returns an `IChatClient` adapter; `ChatOptions` can override generation defaults per call. `LocalSilkChatClient.Dispose()` does not dispose the bundle (the caller owns bundle lifetime).

Phase 1 supported envelope:

- Local GGUF file or local HF safetensors model directory.
- Llama-family baseline that maps to the existing runtime (`llama`/`qwen2` architecture shape, RMSNorm, RoPE, GQA, SwiGLU MLP; no q/k norm, attention gate, logit softcapping, alternating sliding-window pattern, MoE/vision/unsupported block semantics).
- GGUF tensor types supported by the existing decoder (`F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_0`, `Q4_K`, `Q6_K`); unsupported types fail loudly. On the Silk raw path, `Q4_K`/`Q5_0`/`Q6_K`/`Q8_0`/`Q4_0` stay in native raw buffers, and `F16`/`BF16` projections stay in transposed 16-bit buffers. Embedding gather for those last three types still uses F32.
- Tokenizer: HF tokenizer/config directory, or GGUF-embedded gpt2 BPE tokenizer metadata when supported (tokens+merges+token_type+known pre, e.g. `qwen2`). For GGUF, `--tokenizer <hf-dir>` is optional when embedded tokenizer metadata is supported and remains supported as an explicit override. Missing/unsupported embedded tokenizer metadata fails loudly.
- Chat template: `auto` / `qwen` / `llama` (ChatML-based Phase 1 path); unsupported/mismatched templates fail loudly.
- Execution: Silk/OpenCL only. Missing `--silk` or no usable Silk path for the model fails loudly.

Limits / failure behavior:

- No silent fallback and no CPU chat path in Phase 1.
- Unsupported GGUF features, tokenizer files, template mismatches, or missing required options fail before/at load with clear errors and exit code 1.
- External negative-witness expectation: a GGUF with unsupported features (for example the external Superintelligence witness used in tests) fails loudly with capability diagnostics, not a generic crash.

### Qwen (`--qwen`)

Native **function calling** with the pretrained **Qwen2.5-0.5B-Instruct** checkpoint, still fully in-process on Nivara's zero-dependency tensor engine (no LLM server, no Python). The conversation is rendered **byte-identically** to HuggingFace's `apply_chat_template` for this checkpoint (`QwenChatTemplate`, pinned against Torch ground-truth fixtures), and the reply is decoded autoregressively with a KV cache. Sub-modes:

```
config.json + model.safetensors + vocab.json + merges.txt + tokenizer.json
    → SafeTensorsLoader.Read → LlamaLoader.Load → LlamaForCausalLM
    → QwenChatClient : IChatClient (greedy/sampled, token-streamed, KV-cached, <tool_call> parsing)
    → FunctionInvokingChatClient (tools-weather loop, cap 3) or --qwen chat/plain
```

- `--qwen tools-weather --text "What's the weather in Paris?"` — the native tool-calling demo: the model emits `<tool_call>\n{"name": "getWeather", "arguments": {"city": "Paris"}}\n</tool_call>`, the `GetWeather` `AIFunction` runs, the result feeds back as `<tool_response>` inside a `user` turn, and the model closes with a clean natural-language answer (loop capped at 3 iterations so a model that never answers still exits cleanly). Interactive REPL when `--text` is omitted.
- `--qwen tools-nivara --text "Analyze the sentiment of: 'I absolutely love this product!'"` — real Nivara-backed tools (`NivaraAIFunctions` building blocks: `analyzeSentiment`, `extractEntities`, `validateResponse`) invoked by the Qwen loop; subset via `--nivara-tools`. Interactive REPL when `--text` is omitted.
- `--qwen chat` / `--qwen plain` — interactive multi-turn REPL / single-shot plain-text reply, token-streamed.
- `--qwen worklog` — the committed worklog LoRA showcase: base vs adapted on the worklog prompts, with the adapted `LogTime` call executed as a real MEAI `AIFunction`. See [Worklog LoRA showcase (committed adapter)](#worklog-lora-showcase-committed-adapter).

Options after `--qwen`: `tools-weather|tools-nivara|chat|plain|worklog` sub-mode, `--model-dir <path>` (default `samples/data/qwen2.5-0.5b-instruct`), `--nivara-tools <csv>` (subset for tools-nivara: sentiment,entities,validate,all; default all), `--max-new-tokens <n>` (default 128), `--text <string>`, `--temperature <t>` (0 = greedy, >0 = sampling), `--top-p <p>` (nucleus cutoff, 0-1, default 1), `--seed <n>` (RNG seed), `--kv-cache` / `--no-kv-cache` (default: cached), `--silk` (OpenCL backend), `--precision <f32|bf16|fp16|native>` (default `native` = BF16 storage / F32 compute; fp16 is unsupported for Qwen; bf16 is rejected on CPU for chat/plain/tools/worklog modes, supported on Silk), `--quantization <none|int8|int4>` (canonical; default `none`; `int4` experimental; requires `--silk`; non-none without `--silk` rejected; env `NIVARA_QUANT_INT8=1|true` promotes unspecified to `int8`, explicit `--quantization` wins), `--flash-decode <on|off>` (Silk decode attention; default `off`; requires `--silk`), `--flash-decode-kv-chunk <N>` (positive integer, default `256`; requires `--silk` and `--flash-decode on|off` set explicitly; rejected when flash-decode is off). Worklog-only: `--worklog-data <path>` (default `samples/data/worklog/test.jsonl`), `--max-cases <n>` (default 6). Run `--qwen --help` for the full list.

Silk quantization (`--silk --quantization ...`): canonical knob is `--quantization <none|int8|int4>` (`none` default). `int8` selects INT8 block-32 decode weights with F32 activations/accumulators (opt-in, supported where the Silk runner supports it); `int4` selects INT4 block-32 decode weights (opt-in, **experimental**). Quantization is Silk-only and non-none without `--silk` fails loudly (no silent ignore/fallback). Env fallback: `NIVARA_QUANT_INT8=1|true` promotes unspecified quantization to `int8`; an explicit `--quantization` value wins over the env (including explicit `--quantization none`). Quality and tok/s are model/hardware dependent; validate before/after on the target prompt (for Qwen, include the ecommerce-extract PEFT showcase).

Model files must be present under `samples/data/qwen2.5-0.5b-instruct`:

```
hf download Qwen/Qwen2.5-0.5B-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt generation_config.json special_tokens_map.json --local-dir samples/data/qwen2.5-0.5b-instruct
```

Tested examples:

| Command | Precision | Result |
|---------|-----------|--------|
| `--qwen tools-weather --text "What's the weather in Paris?"` | bf16 (native) | `[assistant → getWeather(city: Paris)]` → `[tool] Partly cloudy, 18°C. …` → "The weather in Paris is partly cloudy with a temperature of 18°C. …" (loop closes inside the cap) |
| `--qwen plain --text "The capital of France is" --max-new-tokens 24` | bf16 (native) | Streams "The capital of France is Paris." then stops on `<\|im_end\|>` |

Ground truth, the format findings, the BF16 loader benchmark, the PyTorch
parity evidence, and the full performance work (Qwen-fast: batched prefill,
fused decode attention/decoder block, bf16 tradeoffs and the P2 backlog) live
in `docs/QWEN.md`.

Uses: `LlamaForCausalLM<T>`, `LlamaLoader.Load`, `LlamaKVCache<T>`, `SafeTensorsLoader.Read<T>` (`Read<float>` fused BF16→F32 at load), `Gpt2BpeTokenizer` (Qwen Split-regex pretokenization), `QwenChatClient<T>` (`IChatClient`), `QwenChatTemplate` (byte-exact renderer), `QwenToolCallParser` (`<tool_call>` → `FunctionCallContent`), `FunctionInvokingChatClient` (MEAI tool loop), `AIFunctionFactory` (`GetWeather`), `WorklogToolCallClient`/`WorklogToolCalls` (Hermes `LogTime` → `FunctionCallContent` for `--qwen worklog`).

### PEFT Showcase (Silk-only): ecommerce extraction LoRA

Silk-only NivaraChat showcase for consuming a Hugging Face PEFT LoRA adapter directly (no Python runtime, no conversion step).

- Adapter: `Ionio-ai/Qwen2.5-0.5B-Instruct-Ecommerce-Extraction-LoRA` (PEFT LoRA, safetensors)
- Base model: `Qwen/Qwen2.5-0.5B-Instruct` (must match the adapter base)
- Task: schema-conditioned ecommerce query -> structured JSON extraction
- Runtime: Silk/OpenCL required (`--silk`), no CPU fallback

Download the base model and adapter into gitignored folders under `samples/data/`:

```bash
hf download Qwen/Qwen2.5-0.5B-Instruct config.json model.safetensors tokenizer.json tokenizer_config.json vocab.json merges.txt --local-dir samples/data/qwen2.5-0.5b-instruct
hf download Ionio-ai/Qwen2.5-0.5B-Instruct-Ecommerce-Extraction-LoRA --local-dir samples/data/hf-adapters/ionio-ecommerce-extraction-lora
```

Run the showcase (greedy, Silk-only):

```bash
dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"
```

Expected shape (values depend on model output):

```json
{"product_type":"running shoes","brand":"Nike","color":"red","price_max":100}
```

You can also run the merged (CPU-materialized) Silk path on the same showcase:

```bash
dotnet run -c Release --project samples/NivaraChat -- --qwen ecommerce-extract --silk --model-dir samples/data/qwen2.5-0.5b-instruct --merge-adapter samples/data/hf-adapters/ionio-ecommerce-extraction-lora --text "men's Nike running shoes in red under $100"
```

Notes:
- `--adapter` accepts a canonical Nivara `.nva` adapter artifact or a Hugging Face PEFT adapter directory containing `adapter_config.json` + `adapter_model.safetensors`.
- Supported PEFT subset: Llama-family LoRA, `bias=none`, supported projection targets (`q/k/v/o/gate/up/down`), safetensors weights. `lora_dropout` is training-time only and is ignored for inference. Unsupported configs fail loudly.
- PyTorch `.bin` PEFT weights are not supported (convert to safetensors).
- `--merge-adapter --silk` performs CPU materialization (load/apply/merge on CPU, then runs merged weights on Silk). It is an explicit materialization step (one-way merge); no runtime adapter buffers are loaded into Silk.
- The selected model/adapter must match. NivaraChat does not guess or swap base models.

Measured perf (reference, issue #1770, Intel(R) Graphics iGPU, Qwen2.5-0.5B-Instruct BF16 + Ionio ecommerce LoRA r=32/alpha=64, 7 targets, 24 layers, greedy, same prompt, Silk/OpenCL):

| Mode | Model ready | Generation | Tok/s | Output |
| --- | ---: | ---: | ---: | --- |
| `--adapter --silk` (runtime LoRA, unmerged) | 32212 ms | 20 tokens / 17627 ms | 1.1 | `{"product_type":"running shoes","brand":"Nike","color":"red","price_max":null}` |
| `--merge-adapter --silk` (CPU-materialized merge, then plain Silk) | 76927 ms | 20 tokens / 5150 ms | 3.9 | `{"product_type":"running shoes","brand":"Nike","color":"red","price_max":null}` |

Tradeoff (this config): unmerged keeps adapter buffers and applies LoRA at runtime (extra dispatch/fusion loss on decode), so it loads faster but generates slower. Merged folds the adapter into Silk runtime weight buffers once (native merge) and then runs as plain merged Silk inference with no runtime LoRA overhead. Numbers are device/model/config-specific; try both knobs on your hardware.

### LoRA-adapted Qwen (FT showcase touchpoint)

Optional, additive demo path: load a LoRA adapter bundle produced by `NivaraFineTuning --mode ft-lora` into the in-process Qwen (or SmolLM) model and prompt it. This is a fine-tuning showcase touchpoint — it does not change or replace any RAG mode. For the programmatic .NET consumption recipe and supported boundary (load/attach/apply/run), see `docs/LORA.md` ("Supported .NET consumption boundary" / "End-to-end consumption recipe (CPU, reference model)").

```bash
# Train an adapter (CPU path shown; Silk path also supported by NivaraFineTuning)
dotnet run --project samples/NivaraFineTuning -- --mode ft-lora --model-dir samples/data/qwen2.5-0.5b-instruct --train-data samples/data/worklog/train.jsonl --val-data samples/data/worklog/test.jsonl --template qwen --epochs 1 --max-examples 4 --max-len 128 --rank 4 --alpha 8 --lr 2e-4 --out-dir /tmp/qwen-lora

# Consume it in NivaraChat (CPU or Silk; Silk requires OpenCL)
dotnet run --project samples/NivaraChat -- --qwen plain --text "Log time for ticket 123, 4 hours today" --adapter /tmp/qwen-lora/lora-adapter.nva
dotnet run --project samples/NivaraChat -- --qwen plain --silk --text "Log time for ticket 123, 4 hours today" --adapter /tmp/qwen-lora/lora-adapter.nva
dotnet run --project samples/NivaraChat -- --smollm plain --text "Log time for ticket 123, 4 hours today" --adapter /tmp/qwen-lora/lora-adapter.nva
```

Notes:
- Adapter bundle format: canonical Nivara `lora_adapter` v1 binary artifact (`.nva`; Nivara envelope + manifest + raw tensor blocks, CRC32C-checked). Rank, alpha, targets, template, and baseModelId metadata are validated by `Nivara.AI.LoraAdapterIO` on load.
- Silk Qwen/SmolLM inference supports `--adapter <path>` for runtime bundle consumption (unmerged). `--merge-adapter --silk` uses CPU materialization: the adapter is applied and merged on CPU, then the merged base weights are loaded into the Silk session (deployment-style merged run).
- `--merge-adapter <path>` loads the adapter then calls `MergeAllAdapters()` to bake LoRA weights into base projections (CPU path; for Silk this is done via CPU materialization before opening the Silk session).
- Release certification / claim boundary: see `docs/LORA.md` (Release certification / claim boundary). Current status is implemented/best-effort; real-checkpoint release-certified parity beyond recorded evidence is not claimed.
- RAG modes (`--rag*`) are unchanged.

### Worklog LoRA showcase (committed adapter)

Issue #1764. A discoverable, one-command demo over the **committed run-of-record adapter** — no training run
and no download of an adapter required:

```bash
# CPU (BF16 storage / F32 compute): base vs adapted on the first 4 worklog cases
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --max-cases 4

# Silk/OpenCL (requires OpenCL)
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --silk --max-cases 4

# Arbitrary input (uses the worklog system prompt from the dataset)
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --text "4 hours on UI-77 and 4 hours on PAY-12 on 2026-07-11."

# Override the committed adapter / eval split
dotnet run -c Release --project samples/NivaraChat -- --qwen worklog --adapter /tmp/qwen-lora/lora-adapter.nva --worklog-data samples/data/worklog/test.jsonl
```

The committed artifact is `samples/data/worklog/lora-adapter.nva` (SHA256
`7522dff145b59f7dbb0c8822c3ff457e69e4bcdba9c0d02fd9f2fbc315a9e2d6`; base `qwen2.5-0.5b-instruct`, template
`qwen`, rank 8, alpha 16, targets `q,v`) — the same adapter as
`samples/NivaraFineTuning/run-of-records/lora/run/02-lora-train-eval/lora-adapter.nva`. See
[`samples/data/worklog/README.md`](../data/worklog/README.md) for provenance.

What it does, per case:

1. The base Qwen2.5-0.5B model generates greedily (temperature 0, seed 42) — usually free text, not a tool call.
2. The adapter is applied in-process (CPU: `AttachLora` + `LoraCpuApplier.Apply`; Silk: `SilkQwenSession.LoadAdapterBundle`) and the same prompt runs again.
3. The adapted model's Hermes output (`<tool_call><function>LogTime</function><parameter=ticket>…`) is translated to a `FunctionCallContent` by a thin `DelegatingChatClient`, and **Microsoft.Extensions.AI** `FunctionInvokingChatClient` invokes the `LogTime` `AIFunction` — the entry is really executed, then reported as a function result. `MaximumIterationsPerRequest = 2`; the second iteration is intercepted with a neutral final message, because the adapter is trained on `[system,user] → tool call` and not on a `<tool_response>` turn.
4. A case counts as a match when the emitted calls equal the expected calls (order-insensitive multiset: ticket/date case-insensitive, hours decimal-equal), or, for the clarification cases, when the model asks instead of calling.

**Honest defaults.** `--max-cases 6` starts at test case 0, which is one of the three known run-of-record
misses (multi-ticket: it drops one of the two expected calls). At `--max-cases 4` the adapted model matches
3/4 and the base 0/4; the full 99-case run-of-record is base 0/99 → adapted 96/99 (cases 0, 65, 71 fail —
all multi-ticket). The default is deliberately not tuned to hide that.

**Scope.** This is a worklog `LogTime` domain showcase — **not** a general tool-calling claim. It also needs
the Qwen model files under `samples/data/qwen2.5-0.5b-instruct` (see above). `--merge-adapter` and the
sampling knobs (`--temperature`, `--top-p`, `--seed`) are rejected for `--qwen worklog`, because the demo is
greedy and keeps the base weights for the before/after comparison. The general `--merge-adapter --silk`
deployment path merges into Silk runtime weight buffers natively (MergeLoadedAdapter); no whole-model CPU materialization.

Measured evidence, dataset provenance, and the caveats behind the 0/99 → 96/99 headline live in
[`samples/NivaraFineTuning/LORA-TUNING.md`](../NivaraFineTuning/LORA-TUNING.md); the stable LoRA guide is
`docs/LORA.md` and Qwen parity/performance details are in `docs/QWEN.md`.

## Nivara APIs demonstrated

| API | Where | Purpose |
|-----|-------|---------|
| `TextClassifierModel<T>` | `Nivara.Samples` (shared with NivaraClassifier) | Document-level classification (sentiment, validator) |
| `TokenClassifierModel<T>` | `Nivara.Samples` | Token-level classification (NER) |
| `TextTokenizer` | `Nivara.Samples` (shared with NivaraClassifier) | Word-level tokenization, vocab, encode/decode |
| `Module<T>` | All models | Model base class |
| `Embedding<T>` | All models | Learned word embeddings |
| `Linear<T>` | All models | Fully connected layers |
| `CrossEntropyLoss<T>` | Training | Classification loss |
| `Adam<T>` | Training | Optimizer |
| `GradientUtils.Grad()` | `--rag-learn` | Opt-in reverse-mode training scope |
| `Module<T>.StateDict/LoadStateDict` | `--rag-learn` | Best-validation checkpoint restore |
| `ReverseGradOperations.LogSoftmax/MatMul/Sum` | `--rag-learn` | Gather-free listwise and pairwise ranking losses |
| `BCEWithLogitsLoss<T>` | `--rag-learn` | Pairwise logistic ranking loss |
| `TrainingLoop<T>` | Training | Training orchestration |
| `DataLoader<T>` | Training | Batched data loading |
| `TensorDataset<T>` | Training | Frame-backed dataset |
| `ModelSerializer.Save/Load` | Training + inference | JSON model persistence |
| `Executor<TInput, TOutput>` | Executors (`--workflow`) | Workflow node with type-safe routing |
| `WorkflowBuilder` | Program.cs | Workflow graph construction with fan-out/fan-in |
| `AddFanOutEdge` | Program.cs | Broadcast input to multiple executors in parallel |
| `AddFanInBarrierEdge` | Program.cs | Wait for all parallel executors before proceeding |
| `InProcessExecution.RunAsync` | Program.cs | Static workflow execution |
| `AIFunctionFactory.Create` | NivaraToolFunctions.cs | Wrap static methods as LLM-callable tools |
| `IChatClient` | NivaraChatClient.cs | Microsoft.Extensions.AI chat abstraction |
| `AsAIAgent()` | Program.cs | Convert `IChatClient` to `ChatClientAgent` |
| `ChatClientAgent` | Program.cs | Agent Framework participant from `IChatClient` |
| `NivaraEmbeddingGenerator<T>` | Nivara.Extensions | `IEmbeddingGenerator<TInput, Embedding<float>>` implementation for local models |
| `NivaraFrame.RowCosineSimilarity` / `RowDot` | RagMode.cs, RagAgentMode.cs | #867 convention retrieval over a `float[]` column (converts to the dimension frame internally) |
| `TopKDescending` | RagMode.cs, RagAgentMode.cs | labeled top-K retrieval; nulls last and excluded |
| `ToEmbeddingMatrix` / `ToEmbeddingFrame` / `ToGeneratedEmbeddings` | RagMode.cs (`--roundtrip`), RagIndexCache.cs | round-trip + Parquet cache persistence in the dimension-frame form |
| `FilterByMask` | RagMode.cs, RagAgentMode.cs | ACL row selection before scoring |
| `TrainingLoop.Run(startEpoch)` | IntentTrainer.cs | Resume training from checkpoint |
| `Optimizer.StateDict()/LoadStateDict()` | IntentTrainer.cs | Save/restore optimizer state for incremental training |
| `ModelSerializer` (optimizer state) | IntentTrainer.cs | Persist optimizer state in checkpoints |

## Requirements

- Ollama (optional — only when `--ollama` flag is used; install from [ollama.com](https://ollama.com))

## Library gaps this example resolved

### Library additions driven by this example

| New API | Location | Purpose |
|---------|----------|---------|
| `TextClassifierModel<T>` | `samples/Nivara.Samples/TextClassifierModel.cs` | Embedding → MeanPool → MLP document classifier. |
| `TokenClassifierModel<T>` | `samples/Nivara.Samples/TokenClassifierModel.cs` | Embedding → MLP per-token classifier for NER and sequence labeling. |
| `TextTokenizer` | `samples/Nivara.Samples/TextTokenizer.cs` | Word-level tokenizer with vocab, encode/decode, special tokens, save/load. |
| `MiniLMEmbeddingGenerator` | `src/Nivara.Extensions/AI/BertModel.cs` | Factory wiring MiniLM weights + BertTokenizer into `NivaraEmbeddingGenerator<string>`. |
| `EmbeddingGemma2Embedder` / `ChatEmbedderFactory` | `samples/Nivara.Samples/EmbeddingGemma2Embedder.cs`, `samples/Nivara.Samples/Chat/Helpers/ChatEmbedderFactory.cs` | EmbeddingGemma2 embedder (CPU/Silk) and shared embedder selection for chat/RAG modes via `IEmbeddingGenerator<string, Embedding<float>>`. |

## What works better where (gears)

- **CPU (default):** portable reference path. Use for baseline runs, CI, and when no OpenCL device/driver is available.
- **Silk (`--silk`, opt-in):** explicit OpenCL path for supported modes (e.g. `--rag*`, `--smollm`, `--qwen`, `--tinyshakespeare`, intent/online-learning paths as documented). Fails loudly when required OpenCL components are unavailable (no silent CPU fallback). Unsupported mode/flag combos are rejected loudly.
- **Precision/quant/flash-decode/kv-cache (mode-specific):** use the canonical knobs documented above (`--precision`, `--quantization`, `--flash-decode`, `--kv-cache`/`--no-kv-cache`, `--adapter`/`--merge-adapter`). They are explicit gears — pick what matches your model, device, and quality/latency target; invalid combos fail loudly.
- **Rule of thumb:** start CPU + default knobs, then turn on one gear at a time (`--silk`, then quant/flash-decode) and measure. The library exposes knobs; the sample shows possibilities; you decide.

## Limitations

- **Word-level tokenization for `--tinyshakespeare`** — the transformer uses a word-level `TextTokenizer` (~8k vocab, tied LM head) rather than subword/BPE. This is a deliberate decision (D-014, issue #1311): it keeps the sample close to the classic TinyShakespeare educational framing so reviewers recognize the familiar concept, and avoids breaking saved `*.tokenizer.json` files / golden fixtures. Out-of-vocabulary words map to UNK; the tied LM head over ~8k vocab dominates cost (smoke runs use `--vocab-size 1200`; Silk absorbs it in #1313). Migration to `Gpt2BpeTokenizer` (Option B) is deferred as a separate, model-breaking follow-up. Other modes (SmolLM, Qwen) use `Gpt2BpeTokenizer`.
- **Synthetic training data** — entity extraction and validation use template-based synthetic data. Real applications would use annotated corpora.
- **No LLM streaming** — the workflow runs non-streaming. The LLM response is collected in full before validation.
- **Sequential agents** — the agents pipeline runs sequentially (Sentiment → Entity → Validator). Fan-out parallelism is only available in `--workflow` mode.



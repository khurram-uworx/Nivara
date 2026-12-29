# GGUF chat Phase 1: tokenizer + loader + runnable Silk chat bundle (#2124)

## GitHub issues log

- [ ] (none yet — record issues immediately when discovered during execution)

## Problem

Issue #2124 (milestone 1.5.10): build a Silk loader on top of the Phase 1 capability-gated model spec (#2123) so a supported local GGUF or HF safetensors model loads into a runnable Silk chat bundle (config, tokenizer, model, template).

Phase 1 constraints (docs/plan/GGUF-CHAT.md): Silk-only, no silent fallback, missing `--silk`/unusable Silk path fails loudly, do not break existing `--smollm`/`--qwen`. GGUF requires `--tokenizer <hf-dir>` (no GGUF-embedded tokenizer extraction). Auto-detect qwen vs llama template with explicit override; fail loudly when unresolved.

## Grounding / findings (G1)

- `GgufModelProbe.Probe/ProbeGguf/ProbeHfDirectory` (#2123) returns `LocalLlamaModelSpec` (arch, dims, heads, rope, tie/attention-bias, tokenizer hint, tensor names, capabilities). Capability gate already rejects unsupported arch/tensors/metadata loudly.
- `SilkQwenSession.OpenGgufQ4K` → `SilkQwenGpuRunner.FromGgufQ4K` → `GgufQwenModelReader.LoadRawMapped` (internal). GGUF tensor mapping/decoding is reused without making `GgufQwenModelReader` public.
- HF safetensors path: `SafeTensorsLoader.Read<BFloat16>` + `SilkQwenSession`/`SilkSmolLMSession` (existing SmolLM/Qwen modes).
- Tokenizer: `Gpt2BpeTokenizer` loads `vocab.json`+`merges.txt`, merges added tokens/split regex from `tokenizer.json`. Qwen uses added-token merge; SmolLM does not. `LlamaLoader.LoadConfigAndTokenizer` is the reference.
- Templates: `QwenChatTemplate.Render` / `SmollmChatTemplate.Render` (ChatML `<|im_start|>...<|im_end|>`). Qwen tool mode uses `QwenChatTemplate.BuildToolsSystemMessage`.
- Positive local witness: `C:\Users\khurram\.cache\huggingface\hub\models--Qwen--Qwen2.5-0.5B-Instruct-GGUF\snapshots\9217f5db79a29953eb74d5343926648285ec7e67\qwen2.5-0.5b-instruct-q4_k_m.gguf` (qwen2, Q4_K_M, 291 tensors, 26 kv, no rope_scaling/sliding_window metadata). HF tokenizer dir: `samples/data/qwen2.5-0.5b-instruct` (has tokenizer.json/tokenizer_config.json/vocab/merges; chat_template in tokenizer_config.json; added tokens include `<|im_start|>/<|im_end|>/<|endoftext|>`).
- Negative local witness: `C:\Users\khurram\.cache\huggingface\hub\models--plasmova--Superintelligence-1-GGUF\snapshots\4d083ae48965e014b7b140615ef62cb32f1201ad\Superintelligence-1-Q4_K_M.gguf` (superintelligence arch / unsupported features) — must fail loudly with capability diagnostics.

### Red flags / decisions (resolved with human)

1. **HF Qwen2.5 config false-positive gate failure (G1 finding):** `samples/data/qwen2.5-0.5b-instruct/config.json` contains `"sliding_window": 32768` + `"use_sliding_window": false`. `GgufModelProbe.ClassifyUnsupportedMetadataKey` currently rejects any key containing `sliding_window`, so the canonical supported HF Qwen2.5 dir is rejected. Fix: treat HF `sliding_window` as unsupported only when `use_sliding_window` is true (or explicit unsupported alternating pattern metadata). Keep GGUF conservative. Add regression test.
2. **Untied LM head (human decision: extend Silk runner):** `SilkQwenGpuRunner`/`SilkSmolLMGpuRunner` hardcode token-embedding weights as the LM head and ignore `lm_head.weight`. `GgufModelProbe` accepts `separate-lm-head`. Fix: support `lm_head.weight` when present (else tied path unchanged) across GGUF raw, HF float/bf16, and Qwen int4/int8 quantized paths; update all LM-head dispatch sites and Dispose. Add GPU parity test.
3. **Loader location (human decision):** public API in `Nivara.Extensions` (`Nivara.AI`) so it can reuse internal `GgufQwenModelReader` and be unit-tested from `Nivara.Tests`; thin chat adapter in `samples/NivaraChat/Shared`.
4. **Template auto-detect (human decision):** architecture + tokenizer validation. `qwen2`→Qwen, `llama`→Llama; validate required special tokens (`<|im_start|>`, `<|im_end|>` for ChatML) and reject unknown/conflicting template markers or missing tokens loudly; explicit override allowed and validated.

## Proposed changes

### A. Probe fix (G1 red flag)
- `src/Nivara.Extensions/AI/GgufModelProbe.cs`: make sliding-window rejection conditional. HF: reject only when `use_sliding_window == true` (or explicit unsupported alternating pattern metadata). GGUF: keep rejecting `sliding_window` key unless proven safe (Qwen2 GGUF in witness has no such key). Add reason text preserved.
- `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`: regression where HF config has `sliding_window` but `use_sliding_window:false` passes; one where `use_sliding_window:true` fails loudly.

### B. Silk untied LM head support
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`: add LM-head fields (`lmHeadTransposed`, `lmHeadQuantBuf`, `lmHeadQuantType`, `lmHeadInt8/Scale/NumBlocks`, `lmHeadInt4/Scale/NumBlocks`, `hasSeparateLmHead`). Resolve from `lm_head.weight` when present else alias/embed path as today.
  - GGUF raw constructor: upload/decode `lm_head.weight` (native quant buffer for supported Q4_K/Q5_0/Q6_K/Q8_0/F32; F32 transposed for prefill/full forward). Fallback to tokEmb when absent.
  - HF constructor(s): transpose/quantize `lm_head.weight` or fall back to tokEmb.
  - Update `RmsNormLmHead`, `RmsNormLmHeadQuant`, full `Forward` GEMM path, and Dispose to use LM-head fields.
- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`: same tied/untied selection for paths it supports.
- Tests (`Category("Gpu")`, SilkRuntime probe/Assert.Ignore): tiny model with distinct `lm_head.weight` produces exact CPU parity and differs from tied-embedding result.

### C. Public loader/bundle API (`Nivara.Extensions`, `Nivara.AI`)
- `LocalChatTemplateKind` enum (`Qwen`, `Llama`).
- `LocalSilkChatLoadOptions` record: `ModelPath` (required), `TokenizerPath` (required for GGUF), `TemplateOverride` (`auto|qwen|llama`), Silk required by Phase 1.
- `LocalSilkChatBundle : IDisposable` exposing `Spec`, `TemplateKind`, `Tokenizer`, `StopTokenIds`, `RenderPrompt(IEnumerable<ChatMessage>)`, session/device metadata and `CausalLmOps`-compatible delegates.
- `LocalChatTemplateResolver.Resolve(spec, override, chatTemplateText, tokenizer)` with loud validation.
- `LocalSilkChatLoader.Load(options)`:
  - Probe model (`GgufModelProbe.Probe`).
  - Resolve/load tokenizer (GGUF => options.TokenizerPath required; HF => model dir). Require `vocab.json`+`merges.txt`; merge added tokens/split regex from `tokenizer.json` when present.
  - Read template text (`tokenizer_config.json` then `tokenizer.json`), resolve template.
  - Require Silk path (Phase 1): fail loudly when Silk unavailable/missing (no silent CPU fallback).
  - GGUF: `SilkQwenSession.OpenGgufQ4K(ToSilkConfig(spec), ggufPath)`.
  - HF: load safetensors (`SafeTensorsLoader.Read<BFloat16>` / float as needed), open Silk session following existing Llama-family path.
  - Build stop ids / render prompt / ops; return bundle.
- Add `PublicAPI.Unshipped.txt` entries for new public types/members.

### D. NivaraChat adapter (thin)
- `samples/NivaraChat/Shared/SilkLocalChatClient.cs`: `CausalLmChatClientBase` over `LocalSilkChatBundle` (Encode uses special-token-aware prompt encoding like `SmolLMChatEncoding`, RenderPrompt uses resolved template, ops from bundle/session). No behavior change to existing modes.

### E. Docs/plan tracker
- Update `docs/plan/GGUF-CHAT.md` tracker row for #2124 to done with note; keep Phase 1 scope notes intact.

## Blast radius

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` (+ tests) — behavior change for HF configs carrying inactive `sliding_window`; GGUF path unchanged except refactor. Affects probe callers only (new loader, tests).
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs` — LM head selection; default tied path must remain bit-identical. Affects all Silk Qwen/SmolLM sessions (GPU tests/parity suites cover).
- New public API in `Nivara.Extensions` (`PublicAPI.Unshipped.txt`) — additive.
- `samples/NivaraChat/Shared` — additive adapter only; no changes to `--smollm`/`--qwen`/CLI modes.
- No changes to core `Nivara` package, no query/storage/AutoDiff behavior changes.

## Verification

- Targeted (autonomous): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~NivaraChatCliArgumentTests"`
- Targeted GPU (only where Silk available; tests self-skip): `FullyQualifiedName~SilkQwen*|FullyQualifiedName~SilkSmolLM*` as needed.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build Nivara.slnx -c Release`
- Pack validation if needed: `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Planned commits

1. `docs: plan GGUF chat Silk loader bundle (#2124)`
2. `fix: allow inactive sliding_window in HF probe and add loader tests` (probe red-flag + template/loader unit tests scaffolding as needed)
3. `feat: support untied lm_head in Silk Qwen/SmolLM runners`
4. `feat: add local Silk chat loader bundle for GGUF/HF models`
5. `test: cover local Silk chat loader and template resolution`
6. `docs: mark GGUF chat #2124 tracker progress` (and remove TODO when G2 clears)
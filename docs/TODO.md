# GGUF Chat Phase 2 — Embedded Tokenizer Extraction for Single-File Silk Chat (#2133)

## GitHub issues log

- [ ] #2133 — GGUF chat Phase 2: embedded tokenizer extraction for single-file Silk chat (this plan)

## Problem

Phase 1 (`--chat`, Silk-only) supports GGUF models only when an external HF tokenizer directory is supplied via `--tokenizer <hf-dir>`. `LocalSilkChatLoader.ResolveTokenizerDir` throws for GGUF without `--tokenizer` (`src/Nivara.Extensions/AI/LocalSilkChatLoader.cs:57-79`), and probe only records a coarse `TokenizerHint` (`src/Nivara.Extensions/AI/GgufModelProbe.cs:384-391`). The llama.cpp-like showcase should work from one GGUF file when tokenizer metadata is present and supported.

Real witnesses (local GGUF metadata, inspected):
- **Positive (supported target):** Qwen2.5-0.5B-Instruct GGUF (`tokenizer.ggml.model=gpt2`, `pre=qwen2`, has `tokens[151936]`, `merges[151387]`, `token_type[151936]`, `bos/eos/padding_token_id`, `add_bos_token=false`, `chat_template` present). BPE vocab+merges.
- **Negative (must fail loudly):** Superintelligence-1 GGUF (`tokenizer.ggml.model=llama`, `pre=default`, has `tokens/scores/token_type/special ids/chat_template`, NO merges). SentencePiece/llama-style; not safely representable by existing `Gpt2BpeTokenizer` semantics.

## Constraints / decisions (G1)

- Silk-only. No CPU chat/fallback. No silent fallback.
- Do not guess missing tokenizer semantics; incomplete/unknown metadata fails loudly with actionable diagnostic naming missing/unsupported capability.
- Keep existing HF-dir and GGUF+`--tokenizer` flows working.
- Keep Phase 1 compiler-like capability gate behavior.
- Supported embedded kind for this issue: **GGUF BPE (`tokenizer.ggml.model == "gpt2"`)** with complete metadata required for safe tokenization: `tokens` + `merges` + `token_type` + `bos/eos/unk/padding` ids as needed + known `tokenizer.ggml.pre` mapping. Unknown/missing pretokenizer semantics => fail loudly (no guessing). `llama`/other models => fail loudly as unsupported embedded tokenizer kind.
- `--tokenizer <hf-dir>` remains supported. When provided for GGUF, it wins as explicit tokenizer source (documented unambiguous override); embedded tokenizer metadata is not required in that case. When not provided, loader requires supported embedded tokenizer metadata.

## Proposed changes

1. **Probe/gate reports tokenizer capability explicitly** (`src/Nivara.Extensions/AI/GgufModelProbe.cs`, `LocalLlamaModelSpec`)
   - Add tokenizer capability reporting to the normalized spec (embedded tokenizer kind + support status/reason fields, or a dedicated capability object) so loader/CLI can make an explicit decision. Keep `TokenizerHint` for compatibility but make capability explicit.
   - Detect GGUF tokenizer metadata: `tokenizer.ggml.model`, `tokens`, `merges`, `scores`, `token_type`, `bos/eos/unknown/padding/add_bos/add_eos`, `pre`, `chat_template`.
   - Classify: supported `gpt2` BPE only when tokens+merges+token_type present and pre is known (`qwen2` supported by mapped regex; others only if explicitly mapped). Missing required piece => unsupported/missing with exact reason. Non-gpt2 (e.g. `llama`) => unsupported with exact reason.
   - Do NOT make GGUF probe reject models solely because external-tokenizer flow could still be used; instead expose capability so loader enforces "no --tokenizer => embedded must be supported". (Keeps GGUF+--tokenizer flow working.)
   - HF probe: tokenizer capability is HF dir/tokenizer files (existing behavior).

2. **Embedded GGUF BPE tokenizer builder** (new type under `src/Nivara.Extensions/AI/`, e.g. `GgufTokenizerBuilder` / `GgufBpeTokenizerBuilder`)
   - Build `Gpt2BpeTokenizer` from GGUF metadata for supported `gpt2` kind.
   - Map known `pre` values to pretokenizer regex/config:
     - `qwen2` => Qwen2 pretokenize pattern (Sequence: Split regex + ByteLevel), NFC normalization as per tokenizer behavior? (confirm via witness; Qwen2 tokenizer.json shows no NFC normalizer, has Split+ByteLevel). 
     - (only add mappings proven by witness; unknown => loud fail)
   - Vocab from `tokens` array (index = id). Merges from `merges` string array.
   - Added/special tokens from `token_type` (control/user_defined) and/or known special ids; ensure ChatML tokens (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`) resolve.
   - Validate completeness (token count, merge format, required special tokens for resolved template) and fail loudly on mismatch.

3. **Gpt2BpeTokenizer extensibility** (`src/Nivara.Extensions/AI/Gpt2BpeTokenizer.cs`)
   - Add a constructor/factory path that accepts vocab+merges plus pretokenizer regex / added tokens / normalizer options needed for GGUF-embedded BPE (without tokenizer.json file). Keep existing constructors intact.
   - Public API addition only if needed; prefer internal factory if possible. (check API surface impact)

4. **Loader/bundle integration** (`src/Nivara.Extensions/AI/LocalSilkChatLoader.cs`, `LocalSilkChatBundle.cs`, `LocalSilkChatLoadOptions.cs` docs)
   - `ResolveTokenizerDir`/loading: if GGUF and `TokenizerPath` provided => use HF tokenizer dir (existing path). If GGUF and no `TokenizerPath` => require supported embedded tokenizer capability and build tokenizer from GGUF metadata; fail loudly with exact missing/unsupported capability.
   - `ReadChatTemplateText`: for GGUF embedded case, use `tokenizer.chat_template` from GGUF metadata when no tokenizer dir is used (and still allow tokenizer dir override path to read JSON files).
   - Keep HF dir flow unchanged.

5. **CLI/support/docs** (`samples/NivaraChat/Modes/ChatMode.cs`, `samples/NivaraChat/NivaraChatCli.cs`, `samples/NivaraChat/SupportMatrix.cs`, `samples/NivaraChat/README.md`, `docs/plan/GGUF-CHAT.md`)
   - Update help/support/docs text to reflect Phase 2: GGUF may load without `--tokenizer` when embedded tokenizer metadata is supported; otherwise `--tokenizer <hf-dir>` required / unsupported metadata fails loudly.
   - Keep Silk-only and fail-loud messaging.

6. **Tests** (`tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`, `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs`, new/updated tokenizer tests)
   - Probe: reports supported gpt2 embedded tokenizer capability for synthetic GGUF with full BPE metadata; reports missing/unsupported capability for missing merges/tokens/pre/unknown model (including llama-style scores-only case).
   - Loader: GGUF without tokenizer path loads when embedded tokenizer metadata is supported (synthetic small GGUF + Silk-gated/runtime-safe test shape); GGUF without tokenizer path fails loudly with actionable diagnostic when metadata missing/unsupported; existing GGUF+tokenizer and HF-dir flows still pass.
   - Tokenizer builder: builds tokenizer from GGUF metadata and encodes/decodes known tokens/special tokens; fails loudly for incomplete metadata.
   - CLI/help/support matrix text assertions where existing tests cover them (if any).

## Blast radius

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` + `LocalLlamaModelSpec` (public record) — probe output and public API shape. Risk: public API/PackageValidation.
- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs` — tokenizer selection / chat template source / error messages.
- `src/Nivara.Extensions/AI/Gpt2BpeTokenizer.cs` — new constructor/factory; must not change existing behavior.
- New tokenizer builder type in `src/Nivara.Extensions/AI/`.
- `samples/NivaraChat/Modes/ChatMode.cs`, `SupportMatrix.cs`, `README.md`, `docs/plan/GGUF-CHAT.md`.
- Tests: `GgufModelProbeTests`, `LocalSilkChatLoaderTests`, possibly new tokenizer test.

## Verification

- Ask before running `dotnet test` (long-running/full or targeted as appropriate).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~GgufTokenizer"`.
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing.
- Snippet gate when docs change as needed.
- Manual witness (human-run / environment dependent): Qwen2.5 GGUF with no `--tokenizer` on Silk (`--chat --model <qwen2.5 gguf> --silk --text ...`).

## Planned commits

1. `docs: plan GGUF embedded tokenizer extraction for #2133`
2. `feat: report GGUF embedded tokenizer capability in probe`
3. `feat: build Gpt2BpeTokenizer from embedded GGUF BPE metadata`
4. `feat: load GGUF chat without external tokenizer when supported`
5. `docs: update chat help/support/plan for GGUF embedded tokenizer`
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

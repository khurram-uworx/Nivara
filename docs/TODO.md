# GGUF chat: embedded llama/SentencePiece tokenizer metadata (#2136)

## GitHub issues log

- [ ] #2136 — support embedded GGUF tokenizer extraction for `tokenizer.ggml.model=llama` (witness-driven). Created before this branch; tracked here.

## Problem

Issue #2136 (milestone 1.5.10): single-file Silk `--chat` rejects GGUF models whose embedded tokenizer metadata is `tokenizer.ggml.model=llama` (SentencePiece/llama-style: vocab + scores + token_type; may be unigram or BPE depending on model), even when the model architecture is otherwise supported by `GgufModelProbe`.

Current state (landed by #2133): embedded tokenizer extraction supports only gpt2 BPE (`tokenizer.ggml.model=gpt2`, tokens+merges+token_type, known pre `qwen2|gpt-2|gpt2`). Llama/SentencePiece metadata is detected and rejected loudly.

Evidence (current code/tests):
- `GgufModelProbe.DetectEmbeddedTokenizerCapability` (`src/Nivara.Extensions/AI/GgufModelProbe.cs:484`) returns unsupported for `model=llama` with reason mentioning "SentencePiece/llama-style tokenizer metadata is not supported..." (also notes scores/no-merges vs merges present).
- `GgufEmbeddedTokenizerCapability`/`GgufEmbeddedTokenizerKind` (`src/Nivara.Extensions/AI/GgufEmbeddedTokenizerCapability.cs`) model only `None|Gpt2Bpe`.
- `GgufTokenizerBuilder.BuildGpt2BpeTokenizer` (`src/Nivara.Extensions/AI/GgufTokenizerBuilder.cs:9`) is gpt2-only and returns concrete `Gpt2BpeTokenizer`.
- `LocalSilkChatLoader.LoadGgufSpecAndTokenizer` (`src/Nivara.Extensions/AI/LocalSilkChatLoader.cs:70`) hardcodes the gpt2 builder when embedded tokenizer is supported.
- `LocalSilkChatBundle`/`LocalChatTemplateResolver`/`LayaPromptBuilder` are typed to concrete `Gpt2BpeTokenizer`.
- Tests pin current fail-loudly behavior: `GgufTokenizerBuilderTests.BuildGpt2BpeTokenizer_LlamaModel_FailsLoudly`, `GgufModelProbeTests.ProbeGguf_EmbeddedTokenizerCapability_LlamaStyle_FailsCapability`, `LocalSilkChatLoaderTests.Probe_NegativeWitnessSuperintelligence_FailsWithCapabilityDiagnostics` (negative witness: `Superintelligence-1-Q4_K_M.gguf`, arch unsupported overall; tokenizer metadata is llama-style).

## Grounding / constraints (must hold)

- Witness-driven only. Do not guess tokenizer semantics.
- Requires a real supported-model GGUF witness (architecture passes `GgufModelProbe`) plus tokenization expectations/fixtures proving correctness.
- Distinguish llama BPE vs unigram semantics from metadata; fail loudly when metadata is incomplete/ambiguous.
- Silk-only, no silent fallback, no CPU chat path.
- Keep existing HF-dir and GGUF+`--tokenizer` flows working.

## G1 grounding notes (code + docs)

- Microsoft.ML.Tokenizers exposes `SentencePieceTokenizer.Create(stream, ...)` / `LlamaTokenizer.Create(stream, ...)` (docs via microsoft-learn MCP: LlamaTokenizer.Create / SentencePieceTokenizer.Create). These consume a SentencePiece `.model` protobuf stream, NOT GGUF `tokens+scores+token_type` arrays. Existing repo usage: `EmbeddingGemma2Tokenizer` uses `SentencePieceTokenizer.Create` from a `.model` file (different input shape than GGUF embedded metadata).
- GGUF embedded llama metadata shape (issue/witness): `tokenizer.ggml.model=llama`, tokens + scores + token_type present; merges may be absent (unigram/SentencePiece-style) or present (BPE-style) depending on model. The negative witness (Superintelligence) is scores+token_type, no merges, pre=default — but its architecture is unsupported by probe (not a supported-model witness).
- Local cache scan (2027-01-01): GGUFs present are Qwen2.5 q4_k_m (gpt2 tokenizer, supported), Superintelligence Q4_K_M (arch unsupported, llama tokenizer metadata), LFM3-Omni-2B Q4_K_M (arch `lfm3`, tokenizer model `gpt2` pre `lfm2`, not a llama-tokenizer witness). No cached GGUF has supported arch + `tokenizer.ggml.model=llama`.

## RED FLAG / decision needed (G1 — do not guess)

Blocked on acceptance-critical witness: the issue requires a real supported-model GGUF witness (architecture passes `GgufModelProbe`) with llama/SentencePiece tokenizer metadata plus tokenization expectations/fixtures proving correctness. No such witness is present locally.

Without a witness + expected token IDs/text, implementing the actual llama tokenizer decode/encode semantics would be guessing (violates issue constraints). The structural plumbing can be prepared, but the semantic tokenizer cannot be proven.

Options for human decision:
1. Provide/point to a supported-arch GGUF witness with `tokenizer.ggml.model=llama` (e.g. a small llama/mistral-family GGUF whose arch passes probe) and expected tokenization vectors (prompt -> token ids / ids -> text) so we can implement witness-driven.
2. Allow a narrow structural refactor only (capability/builder/loader abstraction + louder diagnostics distinguishing llama-unigram-vs-bpe metadata) but defer actual llama tokenizer construction until a witness is available (would NOT satisfy issue acceptance).
3. Identify a downloadable witness to add as a test fixture/reference (needs human approval; size/licensing/network).

## Proposed changes (if witness is provided)

1. **Capability model** (`GgufEmbeddedTokenizerCapability.cs`, `GgufModelProbe.cs`): extend kind/capability to represent supported llama tokenizer cases (distinguish BPE-vs-unigram by metadata: merges present+valid => llama-bpe candidate; scores present+no merges => llama-unigram candidate; ambiguous/missing required fields => unsupported with actionable reason). Keep existing gpt2 behavior unchanged.
2. **Tokenizer abstraction**: introduce a small internal tokenizer surface used by chat (`Encode`, `Decode`, `TokenId`, `VocabSize`/needed members) so `LocalSilkChatBundle` / `LocalSilkChatLoader` / `LocalChatTemplateResolver` are not hard-typed to `Gpt2BpeTokenizer`. Keep `Gpt2BpeTokenizer` implementing it (or adapter) with no behavior change.
3. **Builder** (`GgufTokenizerBuilder.cs`): add `BuildEmbeddedTokenizer(...)`/llama builder path based on proven witness semantics; keep `BuildGpt2BpeTokenizer` for gpt2 and compatibility.
4. **Loader** (`LocalSilkChatLoader.cs`): dispatch embedded-tokenizer build by capability kind; keep `--tokenizer` HF-dir override and existing errors.
5. **Tests**: probe/builder/loader tests for supported witness (expected tokenization), ambiguous/incomplete llama metadata failing loudly, and regressions for gpt2 embedded + HF-dir + GGUF+`--tokenizer`.
6. **Docs/plan note**: update `docs/plan/GGUF-CHAT.md` status only if required by the work.

## Blast radius (expected)

- `src/Nivara.Extensions/AI/GgufModelProbe.cs` (embedded tokenizer detection) — callers: probe tests, builder, loader.
- `src/Nivara.Extensions/AI/GgufEmbeddedTokenizerCapability.cs` (public-ish record/enum in Extensions) — API surface/compat risk.
- `src/Nivara.Extensions/AI/GgufTokenizerBuilder.cs` (builder) — loader + builder tests.
- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs` (load path) — chat mode.
- `src/Nivara.Extensions/AI/LocalSilkChatBundle.cs`, `LocalChatTemplateResolver.cs` (tokenizer type) — loader, chat client, template resolution.
- `src/Nivara.Extensions/AI/LayaPromptBuilder.cs` (takes Gpt2BpeTokenizer) — needs signature check/adaptation if abstraction introduced.
- Tests: `tests/Nivara.Tests/AI/GgufTokenizerBuilderTests.cs`, `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs`, `tests/Nivara.Tests/AutoDiff/GgufModelProbeTests.cs`, possibly chat/client tests.
- Public API/compat: changing exported types/members in `Nivara.Extensions` may trigger APICompat/PackageValidation; must run pack validation per AGENTS.md.

## Verification (planned)

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufTokenizerBuilderTests|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~LocalSilkChatClientTests"`
- Pack validation for both packages before push if public API affected.
- Do not run full suite unprompted.

## Planned commits

1. `docs: plan GGUF llama tokenizer support in TODO.md` (this plan; G1 blocker surfaced)
2. (after human decision) structural/semantic implementation commits, one logical change each
3. (after G2 clear) `docs: remove TODO.md — plan executed`

## Reminder

As each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log above.

# Follow-ups for #2133 (embedded GGUF tokenizer)

## GitHub issues log

- [ ] (none yet)

## Problem

PR #2135 closed the core #2133 gap. Remaining follow-ups suggested after implementation:

1. Expand embedded gpt2 BPE `pre` mappings only with proven witnesses.
2. Add SentencePiece/llama (`tokenizer.ggml.model=llama`, vocab+scores, no merges) only after witness-driven tokenizer implementation/proof.
3. Avoid reopening GGUF to re-read metadata in loader when probe already identified a supported embedded tokenizer.
4. Add a small direct `GgufTokenizerBuilder` unit test class for edge cases.

## G1 grounding / red flags

- Local GGUF witnesses inspected:
  - Qwen2.5 GGUF: `general.architecture=qwen2`, `tokenizer.ggml.model=gpt2`, `pre=qwen2`, tokens+merges+token_type+ids+chat_template. Supported by current implementation.
  - Superintelligence-1 GGUF: `general.architecture=superintelligence` (model itself unsupported by probe), `tokenizer.ggml.model=llama`, `pre=default`, tokens+scores+token_type+ids+chat_template, **no merges**. Tokenizer metadata looks SentencePiece/llama-unigram-shaped; cannot be implemented safely by guessing.
  - LFM3-Omni GGUF: `general.architecture=lfm3` (model unsupported by probe), `tokenizer.ggml.model=gpt2`, `pre=lfm2`, tokens+merges+token_type+ids+chat_template. Pre mapping is not proven/implemented.
- No local witness found for `pre=gpt-2`/`default` gpt2 BPE GGUF that is also a supported Llama-family model. Existing code has GPT-2 default pretokenize regex, but mapping GGUF `pre` names to it without a real witness would be guessing.
- SentencePiece/llama tokenizer implementation requires a proven algorithm/fixture (unigram vs BPE, normalization, byte fallback semantics). Superintelligence is not a runnable witness for our model runtime (architecture already unsupported) and provides no proof of expected tokenization outputs.

## Proposed safe work now

3. **Loader cleanup (safe):** read GGUF container metadata once in loader for GGUF path and reuse for tokenizer build/template extraction; keep probe as capability gate. No behavior change.
4. **Direct builder tests (safe):** add `GgufTokenizerBuilderTests` covering unsupported/missing metadata, invalid merge row, duplicate token, unknown pre, and successful build for the proven qwen2/gpt2 shape.

## Blocked / needs human decision

1. **More gpt2 pre mappings:** blocked until a real supported-model GGUF witness requires a specific `pre` value. Candidate only if witness proves expected tokenization.
2. **SentencePiece/llama tokenizer:** blocked pending witness-driven scope. Need a real supported GGUF witness whose model architecture passes probe but tokenizer is llama/scores-based, plus expected tokenization fixtures; otherwise implementation would guess.

## Blast radius

- `src/Nivara.Extensions/AI/LocalSilkChatLoader.cs` (GGUF load path only)
- `tests/Nivara.Tests/AI/GgufTokenizerBuilderTests.cs` (new)
- maybe small internal helper; no public API changes

## Verification

- Ask before running tests.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufTokenizerBuilderTests|FullyQualifiedName~GgufModelProbeTests|FullyQualifiedName~LocalSilkChatLoaderTests"`

## Planned commits

1. `docs: plan follow-ups for #2133`
2. `refactor: reuse GGUF metadata during embedded tokenizer load`
3. `test: cover GgufTokenizerBuilder edge cases`
4. `docs: remove TODO.md — plan executed` (after G2)

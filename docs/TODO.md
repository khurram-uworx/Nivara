# GGUF llama tokenizer follow-ups (issue #2136 / PR #2150)

## GitHub issues log

- [ ] (none yet) — create immediately if a real new follow-up is discovered during execution

## Problem

PR #2150 implemented embedded GGUF llama/SentencePiece tokenizer support for the proven Mistral witness. Follow-ups requested on the branch/PR:

1. More llama/SentencePiece witnesses: support only when real GGUF witnesses exist; keep fail-loud default for unknown/ambiguous metadata.
2. Proto-builder conformance hardening: add a small witness-harness/test matrix for SentencePiece proto reconstruction so future metadata variants do not regress Mistral.
3. API migration note: document the intentional `ILocalChatTokenizer` signature change in release notes/changelog (compat suppression already in place).

## Decisions / red flags (G1)

- Follow-up (1) cannot be fully implemented without additional real GGUF witnesses. No other local `tokenizer.ggml.model=llama` witness with a supported metadata shape is known/available in `D:\models` besides the Mistral file. I will not guess tokenizer semantics. Proposed handling on this PR: harden extension points/tests/docs so adding a new witness is mechanical, and record remaining witness acquisition/support as tracked follow-up only if human confirms a concrete witness to target. **Human input needed if they want (1) implemented now: provide a specific real GGUF witness path or approve HF download of a specific model.**

## Planned changes

- Tests (conformance hardening, witness-driven):
  - Extend `GgufTokenizerBuilderTests` Mistral witness assertions with a small explicit reference-vector table (additional prompts/edge strings already validated by the reference tokenizer) and round-trip checks; keep file-exists gated.
  - Add a metadata-shape guard test proving ambiguous/incomplete llama metadata stays fail-loud (already present; add any missing case discovered by grounding only if real/witness-backed).
  - Keep tests focused (no redundant cases).
- Code (only if needed by tests/grounding): no tokenizer-semantic changes expected; only tiny refactor for testability if required (avoid public API growth).
- Docs/changelog (migration note):
  - Add Unreleased changelog entry documenting intentional `ILocalChatTokenizer` introduction and `LayaPromptBuilder.BuildSequence` / `LocalChatTemplateResolver.Resolve` / `LocalSilkChatBundle.Tokenizer` signature/type change, with migration guidance.
  - Mention compat suppression is baseline-only / intentional.
- Docs coverage pins: only revise if docs/citation counts change; changelog is not under docs coverage pins.

## Verification

- Ask before running tests.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: `GgufTokenizerBuilderTests`, `GgufModelProbeTests`, `LocalSilkChatLoaderTests` (non-GPU filter as appropriate), `LocalSilkChatClientTests`.
- Build/pack only if public API surface changes again (not expected). If changed, run both pack validations.

## Planned commits

1. `docs: plan #2136 follow-ups in TODO.md`
2. `test: harden llama GGUF tokenizer witness conformance`
3. `docs: note ILocalChatTokenizer migration in changelog`
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Blast radius

- `tests/Nivara.Tests/AI/GgufTokenizerBuilderTests.cs` (test-only).
- Possibly `tests/Nivara.Tests/AI/LocalSilkChatLoaderTests.cs` / probe tests only if needed.
- `CHANGELOG.md` (docs/release note only).
- No runtime tokenizer behavior changes expected; no new public API expected.

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log.

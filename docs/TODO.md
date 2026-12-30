# MEAI follow-up gaps (PR #2131)

## GitHub issues log

- [ ] (none yet) — create issues immediately during execution for any deferred work/concern outside this plan; record number here.

## Problem

PR #2131 added the public `Nivara.AI.LocalSilkChatClient` MEAI adapter. Follow-up gaps remain: tests skip when local Qwen tokenizer files are missing (CI may not exercise the adapter), small MEAI polish/docs gap remains (`GetService(typeof(IChatClient))` and library-usage snippet), and the generation/MEAI plumbing is duplicated across sample-only types (`CausalLmChatClientBase`/`CausalLmGenerator`/`CausalLmOps`/`TokenSampling`) and the new library adapter.

## Proposed changes

1. **Self-contained adapter tests (gap 1)**
   - Replace Qwen-tokenizer-file dependency in `tests/Nivara.Tests/AI/LocalSilkChatClientTests.cs` with a tiny temp tokenizer fixture (vocab/merges/tokenizer.json containing ChatML special tokens) so tests run in CI without local model files.

2. **Promote shared generation primitives to library (gap 2B)**
   - Move `TokenSampling` (+ `SamplingHelper`/`TokenSampler` aliases), `CausalLmOps`, and `CausalLmGenerator` to `src/Nivara.Extensions/AI/` under namespace `Nivara.AI` (public, canonical).
   - Delete old copies from `samples/Nivara.Samples/Chat/Shared/`.
   - Update sample `CausalLmChatClientBase` and sample chat clients to use `Nivara.AI` primitives.
   - Refactor `Nivara.AI.LocalSilkChatClient` to use `CausalLmGenerator`/`CausalLmOps` (remove duplicated loop/sampling).

3. **Minor MEAI polish (gap 3)**
   - Return `this` from `LocalSilkChatClient.GetService(typeof(IChatClient))`.
   - Align `CausalLmChatClientBase.GetService` to return `this`/metadata for common MEAI service requests.
   - Add a short library-usage note/snippet in `samples/NivaraChat/README.md` showing `bundle.AsChatClient()`.

## Blast radius

- `src/Nivara.Extensions/AI/LocalSilkChatClient.cs`, new `TokenSampling.cs`/`CausalLmOps.cs`/`CausalLmGenerator.cs`.
- `src/Nivara.Extensions/PublicAPI.Unshipped.txt` (new public primitives).
- `samples/Nivara.Samples/Chat/Shared/*` (base + deleted moved files).
- Sample chat clients in `samples/NivaraChat` (using/namespace adjustments).
- `tests/Nivara.Tests/AI/LocalSilkChatClientTests.cs`.
- `samples/NivaraChat/README.md`.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests. Targeted: LocalSilkChatClientTests, LocalSilkChatLoaderTests, NivaraChatCliArgumentTests, SilkParityContractGateTests, and a small smollm/qwen/transformer-related test filter as feasible.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan MEAI follow-up gaps in TODO.md` (done)
2. `test: make LocalSilkChatClientTests self-contained`
3. `refactor: promote shared causal LM generation primitives to Extensions`
4. `refactor: use shared generation in LocalSilkChatClient and align sample base`
5. `docs: add MEAI library usage note and remove TODO.md`

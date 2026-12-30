# MEAI follow-up gaps (PR #2131)

## GitHub issues log

- [ ] (none yet) — create issues immediately during execution for any deferred work/concern outside this plan; record number here.

## Problem

PR #2131 added the public `Nivara.AI.LocalSilkChatClient` MEAI adapter. Follow-up gaps remain: tests skip when local Qwen tokenizer files are missing (CI may not exercise the adapter), and a small MEAI polish/docs gap remains (`GetService(typeof(IChatClient))` and library-usage snippet in README).

## Proposed changes

1. **Self-contained adapter tests (gap 1)**
   - Replace Qwen-tokenizer-file dependency in `tests/Nivara.Tests/AI/LocalSilkChatClientTests.cs` with a tiny temp tokenizer fixture (vocab/merges/tokenizer.json containing ChatML special tokens) so tests run in CI without local model files.
   - Keep assertions behavior-focused (metadata/service, dispose ownership, greedy response, streaming + ChatOptions override, cancellation).

2. **Minor MEAI polish (gap 3)**
   - Return `this` from `LocalSilkChatClient.GetService(typeof(IChatClient))` (common MEAI pattern).
   - Add a short library-usage note/snippet in `samples/NivaraChat/README.md` showing `bundle.AsChatClient()` + `GetResponseAsync`/`GetStreamingResponseAsync`.

3. **Deferred (needs confirmation)**
   - Gap 2 (unify SmolLM/Qwen sample MEAI adapters over time) is broader than this PR's scope/risk; propose tracking as a GitHub issue unless human asks to do it now.

## Blast radius

- `src/Nivara.Extensions/AI/LocalSilkChatClient.cs` (small GetService behavior).
- `tests/Nivara.Tests/AI/LocalSilkChatClientTests.cs` (test fixture only).
- `samples/NivaraChat/README.md` (docs snippet).
- No public API signature change; no loader/bundle/runtime behavior change.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LocalSilkChatClientTests|FullyQualifiedName~LocalSilkChatLoaderTests"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Planned commits

1. `docs: plan MEAI follow-up gaps in TODO.md`
2. `test: make LocalSilkChatClientTests self-contained`
3. `fix: expose IChatClient service and document MEAI usage`
4. `docs: remove TODO.md — plan executed`

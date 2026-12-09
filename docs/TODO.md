# Plan: #1769 NivaraChat Silk Qwen incremental streaming

## Problem
- Issue: https://github.com/khurram-uworx/Nivara/issues/1769 (milestone Nice-to-Haves)
- `samples/NivaraChat/Qwen/SilkQwenChatClient.cs` overrides `GetStreamingResponseAsync` and buffers the full generated token list (`GenerateIds(...).ToList()`) before yielding decoded tokens.
- Result: Silk Qwen streaming path (`--qwen ... --silk` plain/chat/ecommerce-extract streaming consumers) has no TTFT / incremental output even though generation is token-by-token.
- `samples/Nivara.Samples/Chat/Shared/CausalLmChatClientBase.cs` already provides incremental token streaming by iterating `GenerateIds(...)` lazily and yielding `DecodeToken(id)` per token.
- `samples/NivaraChat/SmolLM/SilkSmolLMChatClient.cs` does not override streaming and inherits the base behavior (correct reference).

## Acceptance criteria (from issue)
- [ ] `--qwen ...` Silk streaming path yields tokens incrementally (first token before full completion).
- [ ] Tool-call modes still parse complete responses correctly.
- [ ] No regression in existing NivaraChat Qwen tests/smoke paths.

## Proposed changes
1. **Fix (minimal):** Remove `SilkQwenChatClient.GetStreamingResponseAsync` override (`samples/NivaraChat/Qwen/SilkQwenChatClient.cs`) so it inherits `CausalLmChatClientBase.GetStreamingResponseAsync` (token-by-token), matching `SilkSmolLMChatClient`.
   - Keeps `GetResponseAsync` unchanged (it collects full text, invokes `turnCallback`, parses tool calls via `QwenToolCallParser.Parse`, returns function-call or text response).
   - Tool-loop modes (`QwenMode.RunToolsWeather` / `RunToolsNivara`) call `GetResponseAsync` via `FunctionInvokingChatClient` (non-streaming) — unaffected.
   - Streaming consumers (`QwenMode.RunSingleTurn` / `RunRepl` / `RunEcommerceExtract`) consume `GetStreamingResponseAsync` and only print `update.Text`; they benefit from incremental yielding.

2. **Regression test (practical, no model/GPU):** Add a small NUnit test in `tests/Nivara.Tests` that proves the base streaming contract is incremental/lazy (the mechanism the fix relies on). `Nivara.Tests` references `Nivara.Samples` (which exposes internals) but not `NivaraChat` exe, so test targets `CausalLmChatClientBase` via a fake subclass.
   - Fake subclass yields N token ids from `GenerateIds()` and records yield progress.
   - Enumerate `GetStreamingResponseAsync(...).GetAsyncEnumerator()` stepwise.
   - Assert first yielded update is observed before generation is fully exhausted (catches buffer-all-then-yield regression).

## Blast radius
- Code: `samples/NivaraChat/Qwen/SilkQwenChatClient.cs` (remove one override method). No public API, no package surface, no src/Nivara changes.
- Behavior change: Silk Qwen streaming becomes incremental (desired). Non-streaming/tool-call path unchanged.
- Dependents: `QwenMode` Silk paths create `SilkQwenChatClient` and consume `IChatClient.GetStreamingResponseAsync`; no signature/call-site changes.
- Tests: add one focused test in `tests/Nivara.Tests`; existing Qwen tests (`QwenToolsWeatherLoopTests`, `QwenToolsNivaraLoopTests`) remain unchanged (they use CPU `QwenChatClient` + `GetResponseAsync`).

## Verification
- (ask before running) `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`
- (ask before running) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~CausalLmChatClientBaseStreamingTests"`
- (ask before running, model-dependent; may skip) `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~QwenToolsWeatherLoopTests|FullyQualifiedName~QwenToolsNivaraLoopTests"`
- Manual smoke (human-run, needs model + Silk/OpenCL): `dotnet run --project samples/NivaraChat -c Release -- --qwen plain --silk --text "Write a short poem about rivers."` and confirm first tokens appear before completion.

## Planned commits
1. `docs: plan #1769 Silk Qwen incremental streaming`
2. `fix: stream Silk Qwen chat tokens incrementally` (code + regression test)

## GitHub issues log
- (none)

## Execution notes
- Follow AGENTS.md / iterative-work: one logical change per commit, no push until explicit human confirmation, ask before running tests.
- As each task executes, if deferred work/concern found outside plan, create GitHub issue immediately and record here.

# Plan: Issue #1933 — SpaceOps MEAI FunctionInvokingChatClient end-to-end test

## GitHub issues log

- [ ] #1933 — add deterministic end-to-end `FunctionInvokingChatClient` test for `SpaceOpsAIFunctions` (this plan)

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

Issue #1933 (open, enhancement/low): PR #1929 added `SpaceOpsAIFunctions` and direct-invocation tests (`tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs`) that call `tool.InvokeAsync(AIFunctionArguments)` directly. There is no test exercising MEAI's function-calling loop (`FunctionInvokingChatClient`) end-to-end:

- a model/chat client emits a `FunctionCallContent` for a SpaceOps tool,
- the loop resolves and invokes the `AIFunction` with JSON-shaped arguments,
- the tool result is fed back as `FunctionResultContent`/tool message,
- and the chat client uses that result in a final response.

## Blast radius

- **New file only (planned):** `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs` (test fixture next to existing sample tests).
- **No production code changes expected.** No changes to `samples/Nivara.Samples/SpaceOpsAIFunctions.cs` or `src/Nivara.Extensions/AI/SpaceOps*.cs`.
- **Existing tests touched:** none intended; `SpaceOpsAIFunctionsTests` remains as-is.
- **Dependencies/symbols exercised:** `Microsoft.Extensions.AI.FunctionInvokingChatClient`, `ChatOptions`, `ChatMessage`, `ChatRole`, `FunctionCallContent`, `FunctionResultContent`, `AIFunction`, `IChatClient` (MEAI 11.1.0, pinned in `Directory.Packages.props`); `Nivara.Samples.SpaceOpsAIFunctions`; `Nivara.AI.SpaceOps` / `NearestReferenceResult`.
- **Risk:** low. Test-only change. Main risk is assuming wrong MEAI 11.1.0 `FunctionInvokingChatClient` exception behavior for invalid tool args.

## Grounding / decisions (G1)

- Code-memory navigation confirmed:
  - `SpaceOpsAIFunctions.CreateNearestReferenceTool()` (`samples/Nivara.Samples/SpaceOpsAIFunctions.cs:63-90`) takes JSON-shaped flat args and delegates to `SpaceOps.NearestReference(...)`; result is `NearestReferenceResult` (`src/Nivara.Extensions/AI/SpaceOpsResults.cs:39-45`) with camelCase JSON fields `label`, `labelIndex`, `margin`, `bestScore`, `secondBestScore`, `semantics`.
  - Existing direct tests use `AIFunctionArguments` built from serialized JSON properties (`tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsTests.cs:617-636`).
  - Deterministic fake `IChatClient` pattern exists in `tests/Nivara.Tests/Samples/RagEvalJudgeTests.cs:11-38`.
  - `FunctionInvokingChatClient` loop pattern exists in `tests/Nivara.Tests/Qwen/QwenToolsWeatherLoopTests.cs` and `QwenToolsNivaraLoopTests.cs` (model-dependent; assert tool-call turn + tool result turn + final answer).
- Microsoft Learn / MEAI behavior to confirm before implementation:
  - `FunctionInvokingChatClient` constructor/options and how it surfaces function invocation exceptions (propagate vs convert to function-result error). Issue acceptance says "Invalid-input path surfaces a clear error rather than partial results"; test must assert the real MEAI 11.1.0 contract.
  - `FunctionCallContent` constructor/shape for JSON arguments.

**Red flag / decision needed (resolve before coding invalid-input assertion):** confirm whether MEAI 11.1.0 `FunctionInvokingChatClient` propagates tool exceptions by default or returns them as function-result content. Plan default: verify by inspecting installed package/API docs; if it propagates, assert `ThrowsAsync` with clear message; if it wraps, assert error result is surfaced clearly and no fabricated partial success.

## Proposed changes

1. **`tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs`** (new)
   - `[TestFixture]` `SpaceOpsAIFunctionsLoopTests` in `Nivara.Tests.Samples`.
   - Local sealed `FakeChatClient : IChatClient` (deterministic, scripted responses, records received messages/options).
   - Test 1 (happy path): `NearestReferenceTool_FunctionInvokingChatClient_InvokesToolAndConsumesResult()`
     - Fake client call 1 returns assistant message with `FunctionCallContent(callId, "spaceNearestReference", arguments)` using JSON-shaped args (query `[1,0]`, referenceLabelIndices `[0,1,2]`, referencesFlat `[1,0,0,1,-1,0]`, labels `["a","b","c"]`).
     - Fake client call 2 captures messages, verifies tool-result turn contains serialized result for the call, returns final assistant answer text.
     - Execute via `FunctionInvokingChatClient` (`MaximumIterationsPerRequest = 3`) with `ChatOptions { Tools = [SpaceOpsAIFunctions.CreateNearestReferenceTool()] }`.
     - Assert: tool call turn present; `ChatRole.Tool` / `FunctionResultContent` turn present; tool invoked exactly once; result JSON matches direct `SpaceOps.NearestReference(...)` values (`label`, `labelIndex`, `margin`, `bestScore`, `secondBestScore`) and `semantics` contains `"not a posterior"`; final assistant answer is present and conversation consumed the tool result.
   - Test 2 (invalid input): `NearestReferenceTool_FunctionInvokingChatClient_InvalidArguments_SurfacesClearError()`
     - Fake client emits tool call with invalid args (ragged `referencesFlat` or unknown `distance`).
     - Assert clear error surfaced (message contains `"not a multiple of vector dimension"` or `"Unknown distance"` as appropriate) and no partial success result/final normal answer is fabricated.
   - No timing/allocation assertions; no `[Category("Performance")]`; no model files.

## Verification

- Ask before running tests (user gave blanket go-ahead for this issue's targeted/PR verification; still report before long runs).
- Formatting: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsLoopTests"`
- Build: `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore` (if needed)

## Planned commits

1. `docs: plan SpaceOps FunctionInvokingChatClient loop test in TODO.md`
2. `test: add deterministic SpaceOps FunctionInvokingChatClient loop coverage` (new test fixture; includes invalid-input path if contract is clear)
3. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

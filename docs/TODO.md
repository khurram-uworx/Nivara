# Plan: PR #1960 follow-up — default MEAI error-recovery loop coverage

## GitHub issues log

- [ ] (none yet) — create immediately if deferred work/concern found

> Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not rely on memory or wait until the end of the plan.

## Problem

PR #1960 (#1933) added deterministic `FunctionInvokingChatClient` coverage for SpaceOpsAIFunctions with `MaximumConsecutiveErrorsPerRequest = 0` (immediate exception surfacing). It did not cover the MEAI default contract: on function invocation failure, `FunctionInvokingChatClient` captures the exception into a `FunctionResultContent` (generic error by default, detailed when `IncludeDetailedErrors=true`), feeds it back to the model, and allows the model to respond/self-correct unless consecutive errors exceed `MaximumConsecutiveErrorsPerRequest` (default 3).

Also suggested: consider shared fake `IChatClient` helper. The two existing fakes (`RagEvalJudgeTests.FakeChatClient`, `SpaceOpsAIFunctionsLoopTests.FakeChatClient`) have different shapes/purposes; extraction would add abstraction with no current reuse. Decision: do not extract; keep local fake (small, clear).

## Blast radius

- **Modified file:** `tests/Nivara.Tests/Samples/SpaceOpsAIFunctionsLoopTests.cs` (add one test).
- **No production code changes.** No docs/citations/ADR/API/pin changes expected.
- **Existing tests:** keep existing two loop tests and all SpaceOpsAIFunctionsTests unchanged.
- **Risk:** low (test-only). Must assert actual MEAI 11.1.0 default behavior (grounded): error captured as `FunctionResultContent.Exception`, result message is generic by default; no throw when under consecutive-error limit.

## Grounding (G1)

- Microsoft Learn / dotnet/extensions source (`FunctionInvokingChatClient`) confirms: default `IncludeDetailedErrors=false` gives generic error message; exception is attached to `FunctionResultContent.Exception`; `MaximumConsecutiveErrorsPerRequest` default 3; single failure is fed back to model (no throw) unless limit exceeded.
- Existing pattern in same fixture can be extended.

## Proposed changes

Add `NearestReferenceTool_FunctionInvokingChatClient_InvalidArguments_FeedsErrorBackToModel()`:
- Fake client call 1: emits invalid `spaceNearestReference` tool call (ragged `referencesFlat`).
- Fake client call 2: receives tool-result message; asserts `FunctionResultContent.Exception` is `ArgumentException` with expected message, `Result` is generic error string (no partial structured result), and no `label`/successful payload; returns final assistant message acknowledging error.
- Use default `FunctionInvokingChatClient` settings (`MaximumConsecutiveErrorsPerRequest` default, `IncludeDetailedErrors` default false).
- Assert loop completes with final assistant answer, 2 model calls total, tool-call + tool-result turns present.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --no-restore --filter "FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsTests|FullyQualifiedName~Nivara.Tests.Samples.SpaceOpsAIFunctionsLoopTests"`

## Planned commits

1. `docs: plan PR 1960 follow-up loop coverage in TODO.md`
2. `test: cover default MEAI tool-error recovery loop for SpaceOps`
3. `docs: remove TODO.md — plan executed` (after G2)

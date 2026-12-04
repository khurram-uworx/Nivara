# Plan: Issue #1635 — Wave 4 promote remaining Qwen utilities to `Nivara.Samples`

## Problem

Issue #1635 (milestone 1.5.6): promote remaining reusable Qwen/shared utilities so `Nivara.Samples` is the compile owner, enabling Wave 5 to drop `NivaraChat`/`NivaraInference` compile refs from `Nivara.Tests`.

Already done (do not redo): `QwenChatTemplate` promoted to `samples/Nivara.Samples/QwenChatTemplate.cs` (`Nivara.Samples.QwenChatTemplate`, public static).

Related: #1625 promotes `NivaraInference.Qwen.RunToolsSilk` and will touch overlapping Qwen/template/parser surface; expect `.csproj` merge conflicts. Wave 4 should make the canonical chat-side parser available in `Nivara.Samples` without duplicating work.

## Grounding / evidence (code-memory MCP + source inspection)

Symbols (code-memory `SymbolRecord`):
- `NivaraChat.Qwen.QwenToolCallParser` — internal static class, `samples/NivaraChat/Qwen/QwenToolCallParser.cs:16-106` (`namespace NivaraChat.Qwen`).
- `NivaraChat.Shared.TokenizePrefixCache` — public class, `samples/NivaraChat/Shared/TokenizePrefixCache.cs:7-51` (`namespace NivaraChat.Shared`); same file contains `PrefixTokenCache : TokenizePrefixCache` alias (:54).
- `NivaraChat.Shared.TokenSampling` — public static class, `samples/NivaraChat/Shared/TokenSampling.cs:6-113` (`namespace NivaraChat.Shared`); same file contains `SamplingHelper`/`TokenSampler` aliases.

Relationships/usages:
- `TokenizePrefixCache` referenced by fields in `NivaraChat.Qwen.QwenChatClient<TModel,TWeight>` (`samples/NivaraChat/Qwen/QwenChatClient.cs:20`), `SilkQwenChatClient` (`samples/NivaraChat/Qwen/SilkQwenChatClient.cs:14`), `NivaraChat.SmolLM.SmolLMChatClient<TModel,TWeight>` (`samples/NivaraChat/SmolLM/SmolLMChatClient.cs:27`), `SilkSmolLMChatClient` (`samples/NivaraChat/SmolLM/SilkSmolLMChatClient.cs:14`), and tests.
- `QwenToolCallParser` referenced by `QwenChatClient.cs:73`, `SilkQwenChatClient.cs:59`, `tests/Nivara.Tests/Qwen/QwenToolCallParserTests.cs`, and `tests/Nivara.Tests/Qwen/QwenChatTemplateTests.cs:62` (extra test reference; no change needed).
- `TokenSampling` referenced by `samples/NivaraChat/Shared/CausalLmGenerator.cs:44,80`, `samples/NivaraChat/Transformer/TransformerMode.cs:385,397`, and `tests/Nivara.Tests/Qwen/TokenSamplingParityTests.cs`.

NivaraInference uses its own `QwenToolParser.TryParseToolCall` and own `NivaraInference.QwenChatTemplate` copy (`samples/NivaraInference/Qwen.cs`) — outside Wave 4 scope; #1625 owns that.

No new package deps required: parser uses `Microsoft.Extensions.AI.FunctionCallContent` (`Microsoft.Extensions.AI.Abstractions` already referenced by `Nivara.Samples`); others BCL-only.

## Proposed changes (minimal, compile-ownership transfer only)

1. `samples/Nivara.Samples/Nivara.Samples.csproj`
   - Add compile links (same pattern as existing ModeContext/Helpers links):
     - `..\NivaraChat\Qwen\QwenToolCallParser.cs` -> `Link="NivaraChat\Qwen\QwenToolCallParser.cs"`
     - `..\NivaraChat\Shared\TokenizePrefixCache.cs` -> `Link="NivaraChat\Shared\TokenizePrefixCache.cs"`
     - `..\NivaraChat\Shared\TokenSampling.cs` -> `Link="NivaraChat\Shared\TokenSampling.cs"`

2. `samples/NivaraChat/NivaraChat.csproj`
   - Exclude those same files from NivaraChat compilation:
     - `<Compile Remove="Qwen\QwenToolCallParser.cs" />`
     - `<Compile Remove="Shared\TokenizePrefixCache.cs" />`
     - `<Compile Remove="Shared\TokenSampling.cs" />`

No source moves, no namespace renames, no test edits. Preserve namespaces (`NivaraChat.Qwen`, `NivaraChat.Shared`) as issue requests.

## Blast radius

- **Build graph:** `Nivara.Samples` gains 3 linked source files (compile owner). `NivaraChat` stops compiling those 3 files but keeps project reference to `Nivara.Samples` (already present). `Nivara.Tests` already references `Nivara.Samples`.
- **Visibility:** `QwenToolCallParser` is internal; `Nivara.Samples` already grants `InternalsVisibleTo` to `NivaraChat` and `Nivara.Tests` (verified in `Nivara.Samples.csproj`). NivaraInference does not get internals and does not use this type.
- **Runtime behavior:** none expected; same source compiled in a different referenced assembly, same namespaces.
- **Docs/tests pins:** no docs/citation changes planned. DocsCoveragePins revision only if needed (will review branch diff before PR).
- **Risk:** duplicate type definitions if remove/include mismatch (caught by build); #1625 merge conflict in the two csproj files (expected, noted).

## Verification steps

- `dotnet build Nivara.slnx -c Release` (after human confirmation / as needed).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Ask before running tests. Targeted tests (Release):
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~QwenToolCallParser|FullyQualifiedName~TokenizePrefixCache|FullyQualifiedName~TokenSampling"`
  - also run `FullyQualifiedName~QwenChatTemplateTests` (uses parser).
- Confirm no duplicate definitions / unintended namespace drift.

## Planned commits

1. `docs: plan issue #1635 Wave 4 utility promotion`
2. `refactor: promote Wave 4 Qwen utilities to Nivara.Samples` (csproj compile-ownership transfer only)
3. (only if needed) docs/pin follow-up from branch review
4. `docs: remove TODO.md — plan executed` (only after G2 review clears)

## GitHub issues log

- [ ] #1635 — this task (Wave 4 promote remaining Qwen utilities to Nivara.Samples)
- [ ] #1625 — related follow-up/overlap (RunToolsSilk promotion); not created by this task, coordinate only

No deferred work identified during planning; create/record issues immediately if discovered during execution.

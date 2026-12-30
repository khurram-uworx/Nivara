# GGUF chat Phase 1: `--chat` mode in NivaraChat (#2125)

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issue created during execution here)

## Problem

Phase 1 local GGUF/HF chat plumbing landed in #2123/#2124 (`GgufModelProbe`, `LocalSilkChatLoader` / `LocalSilkChatBundle`, `LocalChatTemplateResolver`, sample `SilkLocalChatClient`), but NivaraChat has no user-facing `--chat` mode. Issue #2125 exposes that path as a llama.cpp-like local chat showcase with strict Phase 1 constraints (Silk-only, no silent fallback, loud capability/template/tokenizer errors).

## Grounding (G1, before implementation)

- Ground via microsoft-learn MCP: confirm .NET `IChatClient` streaming (`GetStreamingResponseAsync`) / `ChatMessage` usage patterns used by the sample match current guidance; confirm no BCL API assumptions beyond existing sample usage.
- Ground in codebase via code-memory + source: `NivaraChatCli` delegated-mode pattern (`smollm`/`qwen`/`tinyshakespeare`), `Program` dispatch/help, `SupportMatrix` canonical contract, `SilkParityContractGateTests` NivaraChat contract, `LocalSilkChatLoader`/`LocalSilkChatBundle`/`SilkLocalChatClient` behavior.
- Verify issue-prescribed API names against actual code (`LocalSilkChatLoader.Load`, `LocalSilkChatLoadOptions.RequireSilk` default true, bundle render/encode/prefill/cached/argmax/reset/stop APIs) — no guessed names.
- Blast radius recorded below. Any decision/red flag surfaced here => stop and involve human.

## Proposed changes

1. **CLI wiring (delegated top-level mode)**
   - `samples/NivaraChat/NivaraChatCli.cs`: add `--chat` as delegated mode (`DelegatesArgs=true`) in `BuildModes()` so main CLI rejects unknown top-level mode but delegates arg validation to the chat sub-CLI (matches smollm/qwen/tinyshakespeare). No new main-CLI flags; chat owns its args.
   - `samples/NivaraChat/Program.cs`: add `case "--chat": await ChatMode.Run(args.Skip(1).ToArray()); break;` (and using); add help entry; keep `--interactive` unchanged.

2. **New mode `samples/NivaraChat/Modes/ChatMode.cs`** (namespace `NivaraChat.Modes`)
   - Parse args (fail loudly, exit 1): `--model <path>` (required), `--tokenizer <dir>` (required by loader for GGUF; CLI passes through), `--template auto|qwen|llama` (default auto), `--text <prompt>` (single-shot; omit => REPL), `--max-new-tokens <n>` (default sensible, e.g. 256), `--temperature <f>` (default 0/greedy), `--top-p <f>` (default 1), `--seed <n>` (default 0), `--kv-cache`/`--no-kv-cache` (default on), `--silk` (REQUIRED in Phase 1), `--help/-h`.
   - Reject unknown options, missing values, invalid numeric values, and unsupported Phase 1 knobs for this mode loudly. Reject missing `--silk` with actionable message (`--chat is Silk-only in Phase 1; add --silk`). Reject missing `--model`.
   - Load via `LocalSilkChatLoader.Load(new LocalSilkChatLoadOptions { ModelPath, TokenizerPath, Template, RequireSilk = true })`; let probe/loader errors surface (they are already actionable). Wrap unexpected load failures only if needed to preserve loud/clear exit 1.
   - Run via `SilkLocalChatClient` (`samples/NivaraChat/Shared/SilkLocalChatClient.cs`) with parsed generation options.
   - Single-shot (`--text`): print response and exit 0.
   - REPL (no `--text`): interactive loop, stream tokens to console, keep history (`List<ChatMessage>`), exit on `quit`/`exit` (and EOF). Show a small header (model, template, device) and prompt. No overload of `--interactive`.

3. **Support matrix / docs**
   - `samples/NivaraChat/SupportMatrix.cs`: add `--chat` to delegated surfaces; add `ComputeChatModeEntry`/sub-mode rows (or a dedicated delegated-surface row) documenting Silk-only, required `--model`/`--silk`, GGUF tokenizer rule, supported knobs, loud failures, no CPU fallback. Keep `RenderMarkdown()` canonical.
   - `samples/NivaraChat/README.md`: add `--chat` to mode list/usage and a `### Local GGUF/HF chat (--chat)` section with examples, supported Phase 1 envelope, and explicit limits (Silk-only, GGUF needs `--tokenizer`, unsupported features fail loudly, external negative-witness expectation). Regenerate/update the authoritative matrix block to match `SupportMatrix.RenderMarkdown()` (gate enforces).
   - `docs/plan/GGUF-CHAT.md`: update tracker row 3 to done/in-progress notes as appropriate and keep status accurate.

4. **Tests**
   - `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs`: add `--chat` delegated unknown-option rejection; missing `--model`; missing `--silk`; invalid `--template` value; invalid numeric knobs; unsupported/unknown knob rejected; missing value cases; valid args pass validation (`AssertPassedValidation` reaches model load / missing-model error, not parse error). Follow existing DLL-spawn pattern.
   - `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`: update NivaraChat contract assertions to include `--chat` delegated surface/tokens as required (delegated modes list, knob tokens, README/matrix tokens, surface coverage) while keeping existing smollm/qwen/tinyshakespeare assertions intact.
   - Optional small unit tests only if a pure parser/helper is extracted; avoid GPU-dependent tests.

5. **Plan lifecycle / G2**
   - Run targeted tests (ask before running). Run docs gates relevant to touched docs (`Nivara.Tests.Docs` scoped / snippet gate as needed per AGENTS). Run `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
   - Re-run G2 reviews (branch as a whole + against this TODO). Remove `docs/TODO.md` only when both clear.

## Verification

- Ask before running `dotnet test` / long-running commands.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraChatCliArgumentTests|FullyQualifiedName~SilkParityContractGateTests.NivaraChat|FullyQualifiedName~LocalSilkChatLoaderTests|FullyQualifiedName~GgufModelProbeTests"`
- Docs (if docs changed): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Manual smoke (user-run / environment-dependent): `dotnet run --project samples/NivaraChat -- --chat --model <supported.gguf> --tokenizer <hf-tokenizer-dir> --silk --text "hi"` and interactive REPL; negative: missing `--silk`, bad template, missing tokenizer for GGUF, unsupported GGUF witness.

## Blast radius

- Code: `samples/NivaraChat/Program.cs` (dispatch/help/menu text), `samples/NivaraChat/NivaraChatCli.cs` (delegated mode registration only), `samples/NivaraChat/SupportMatrix.cs` (matrix/render), new `samples/NivaraChat/Modes/ChatMode.cs` (+ possibly small shared helper).
- Tests: `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs`, `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` (NivaraChat contract sections only).
- Docs: `samples/NivaraChat/README.md`, `docs/plan/GGUF-CHAT.md`. No `src/` runtime changes expected (2124 already delivered loader/bundle); if a gap is found, stop and reassess.
- Risk: low-medium (sample-only). Main regression risk is breaking existing CLI validation/dispatch or contract-gate drift; mitigated by targeted CLI/gate tests and no changes to existing mode handlers.

## Planned commits

1. `docs: plan --chat mode for NivaraChat (#2125)`
2. `feat: add --chat mode to NivaraChat` (CLI dispatch + ChatMode + support matrix)
3. `test: cover --chat CLI validation and contract gates`
4. `docs: document --chat mode and update GGUF plan tracker` (if not bundled; keep logical)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Commit boundaries may adjust slightly to keep one logical change per commit; verification before each commit.)

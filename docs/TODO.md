# MEAI chat client layer for local Silk GGUF/HF chat

## GitHub issues log

- [ ] (none yet) — create issues immediately during execution for any deferred work/concern outside this plan; record number here.

## Problem

Issue #2125 landed the Phase 1 local-chat path (`LocalSilkChatLoader` -> `LocalSilkChatBundle`) and a NivaraChat `--chat` mode. The library experience is still low-level/manual (render prompt, encode, reset cache, prefill, read logits). The sample wraps the bundle with an internal MEAI `IChatClient` (`samples/NivaraChat/Shared/SilkLocalChatClient.cs` : `CausalLmChatClientBase`), but that adapter is sample-internal and ignores `ChatOptions`. Library users need an idiomatic MEAI surface.

## Goal

Add a public MEAI `IChatClient` layer in `Nivara.Extensions/AI` on top of `LocalSilkChatBundle`, keep the bundle as the low-level/advanced seam, and make the sample `--chat` mode use the library type.

## Proposed changes

1. **Library adapter (`src/Nivara.Extensions/AI/`)**
   - Add `public sealed class LocalSilkChatClient : IChatClient` (namespace `Nivara.AI`).
   - Ctor: `(LocalSilkChatBundle bundle, int maxNewTokens = 128, float? temperature = null, float? topP = null, int? seed = null, bool useKvCache = true)`.
   - Expose `ChatClientMetadata` ("Nivara", model/source from bundle spec).
   - Implement `GetResponseAsync` / `GetStreamingResponseAsync` with self-contained generation loop over bundle ops (`EncodePrompt`/`RenderPrompt`/`Prefill*`/`DecodeCached*`/`LastLogits*`/`ResetCache`/`IsStopToken`/`DecodeToken`).
   - **ChatOptions precedence (MEAI idiom):** use `ChatOptions.MaxOutputTokens`, `Temperature`, `TopP`, `Seed` when provided; fall back to ctor defaults.
   - Support greedy (temp<=0) and sampling (temp/topP/seed); respect cancellation; kv-cache path by default.
   - `Dispose()` is a no-op by default (bundle owns runtime; caller disposes bundle) — avoids double-dispose vs current sample pattern. (Decision A/D/C confirmed by human.)
   - Add `public static class LocalSilkChatBundleExtensions` with `AsChatClient(this LocalSilkChatBundle bundle, ...)` returning `IChatClient`.

2. **Sample wiring**
   - Update `samples/NivaraChat/Modes/ChatMode.cs` to use library `LocalSilkChatClient` / `AsChatClient`.
   - Delete duplicate `samples/NivaraChat/Shared/SilkLocalChatClient.cs` (only consumer is ChatMode after 2125).

3. **Public API / docs / tests**
   - Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` for new public type/methods.
   - Add focused tests in `tests/Nivara.Tests` for adapter (response/streaming shape, ChatOptions override, stop-token handling, empty/history prompt render via bundle, dispose does not dispose bundle). GPU-gated end-to-end only where existing Silk runtime pattern allows; otherwise unit-test the pure/contract parts.
   - Update README/docs only where needed (small library-usage snippet / note). No support-matrix change expected (CLI surface unchanged).

## Blast radius

- New public API in `Nivara.Extensions` (`Nivara.AI`): `LocalSilkChatClient`, `LocalSilkChatBundleExtensions.AsChatClient` (+ PublicAPI.Unshipped).
- Sample: `samples/NivaraChat/Modes/ChatMode.cs` (switch type), delete `samples/NivaraChat/Shared/SilkLocalChatClient.cs`.
- Tests: new adapter tests; existing `NivaraChatCliArgumentTests`, `SilkParityContractGateTests`, `LocalSilkChatLoaderTests` should remain green (CLI unchanged).
- No change to `LocalSilkChatBundle`, `LocalSilkChatLoader`, probe, or runtime behavior.
- Downstream risk: low (additive API). Only sample-internal type removed.

## Verification

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~LocalSilkChat|FullyQualifiedName~NivaraChatCliArgumentTests"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/push.
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Existing gates: SilkParityContractGateTests / support matrix unchanged.

## Planned commits

1. `docs: plan MEAI chat client layer in TODO.md`
2. `feat: add MEAI LocalSilkChatClient for local Silk bundles` (library adapter + PublicAPI + tests)
3. `refactor: use library MEAI chat client in NivaraChat --chat` (sample wiring + delete duplicate)
4. (if needed) docs/readme follow-up
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Grounding / G1 notes (to complete after this plan commit)

- Microsoft-learn: confirm `IChatClient` contract (`GetResponseAsync`/`GetStreamingResponseAsync`, `ChatOptions` fields, `ChatClientMetadata`, `ChatResponseUpdate` streaming, disposal/`GetService` expectations).
- Code-memory: confirm no other consumers of `NivaraChat.Shared.SilkLocalChatClient`; confirm bundle ops suffice for generation; confirm PublicAPI conventions.
- Decision/red flag: bundle disposal ownership (chosen: client does not dispose bundle). Confirm no existing code depends on client disposing bundle.

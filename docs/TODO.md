# Plan: #1810 — Use OllamaSharp MEAI decision client when released

## Problem

Issue #1810 (https://github.com/khurram-uworx/Nivara/issues/1810): PR #1809 moved the NivaraInference decision sample to MEAI `IDecisionClient` (MEAI001) and removed `TypeSafeAI`. For the remote Ollama/Ollaya engine path the sample uses a hand-rolled `SystemOneHttpDecisionClient` (`POST /v1/systemone`) because no released MEAI-native Ollama decision client package was available.

Blocker status (checked 2026-12-17): **unblocked**. OllamaSharp PR #408 ("Add IDecisionClient support for System One (AsIDecisionClient) and images in SystemOneRequest") merged 2026-12-17; released in NuGet `OllamaSharp` 5.5.4+ (latest 5.5.6, 2026-12-17). NuGet nuspec confirms `net11.0` TFM and `Microsoft.Extensions.AI`/`Microsoft.Extensions.AI.Abstractions` 11.1.0 dependency (matches repo).

## Decision / red flag (G1)

- The issue says "replace ... for the `ollama` engine path" and "Keep or retire the hand-rolled adapter based on whether non-OllamaSharp SystemOne endpoints still need support."
- `ollaya` is a different SystemOne endpoint (default engine, `http://localhost:11435`, model `laya:en`) that is not Ollama; OllamaSharp is an Ollama client. Compatibility of OllamaSharp against Ollaya is not established by the issue.
- **Chosen (defensible, issue-conformant):** use OllamaSharp `AsIDecisionClient()` for the `ollama` engine only; keep `SystemOneHttpDecisionClient` for `ollaya` (and any non-Ollama SystemOne endpoint). Do NOT retire the adapter. This preserves ollaya behavior and follows the issue's own keep/retire guidance.
- If the human prefers retiring the adapter and routing ollaya through OllamaSharp too, that is a follow-up decision (needs endpoint-compatibility validation against Ollaya).

## Proposed changes

1. **`Directory.Packages.props`** — add central exact-pinned version: `OllamaSharp` `5.5.6` (latest release containing #408). Reviewed dependency bump.
2. **`samples/NivaraInference/NivaraInference.csproj`** — add `<PackageReference Include="OllamaSharp" />` (CPM, no Version).
3. **`samples/NivaraInference/Decision.cs`** — change `CreateClient`:
   - `nivara` (in-process) => unchanged `NivaraLayaDecisionClient`.
   - `ollama` => create `OllamaApiClient(new Uri(url))` and return an owning `IDecisionClient` wrapper that delegates to `ollamaApiClient.AsIDecisionClient(model)` and disposes the underlying `OllamaApiClient` on dispose (because `AsIDecisionClient()` wrapper does NOT dispose the underlying client per its contract).
   - other HTTP SystemOne engines (`ollaya`, default) => keep `SystemOneHttpDecisionClient(url, model)`.
   - Preserve base URL and model selection (`OllamaApiClient(Uri)` + `AsIDecisionClient(model)`).
4. **`samples/NivaraInference/SystemOneHttpDecisionClient.cs`** — keep (needed for ollaya/non-Ollama SystemOne endpoints). Update XML doc to state it is the non-Ollama SystemOne HTTP adapter; Ollama uses OllamaSharp.
5. **`docs/research/MEAI-DECISION.md`** — update sample note to reflect ollama uses OllamaSharp `AsIDecisionClient()` while ollaya/non-Ollama SystemOne keeps the hand-rolled adapter.
6. **`samples/NivaraInference/README.md`** — mention Ollama path uses OllamaSharp MEAI decision client (NuGet), Ollaya keeps SystemOne HTTP adapter; no behavior change for users.
7. **Docs coverage pins** — no new `docs/*.md` file added/removed; citation counts unchanged by this plan (verify during review; update pins only if a citation/line anchor actually changes).

## Grounding (G1)

- Microsoft Learn / MEAI: `IDecisionClient` is MEAI001 experimental in `Microsoft.Extensions.AI` 11.1.0 (repo already uses 11.1.0; sample already suppresses MEAI001). No new MEAI surface assumed beyond `AsIDecisionClient()` returning `IDecisionClient`.
- OllamaSharp 5.5.6 (verified): `OllamaDecisionClientExtensions.AsIDecisionClient(this IOllamaApiClient client, string? defaultModelId = null)` returns `IDecisionClient`; disposing wrapper does NOT dispose underlying client; `OllamaApiClient` takes `Uri` and is `IDisposable`. NuGet deps: MEAI 11.1.0, net11.0 supported.
- code-memory navigation: `Decision.CreateClient` (Decision.cs:319-325) is the only construction/wiring site; `SystemOneHttpDecisionClient` referenced only in Decision.cs + its own file; no tests target the HTTP adapter class name; CLI arg tests cover decision engine/precision rules.
- Runtime/API probe: confirmed extension signature and disposal contract from OllamaSharp 5.5.6 source tag.

## Blast radius

- **Files changed:** `Directory.Packages.props`, `samples/NivaraInference/NivaraInference.csproj`, `samples/NivaraInference/Decision.cs`, `samples/NivaraInference/SystemOneHttpDecisionClient.cs` (doc comment only), `docs/research/MEAI-DECISION.md`, `samples/NivaraInference/README.md`, possibly `docs/TODO.md` (deleted at end).
- **Components/symbols:** `Decision.CreateClient` (private) — only caller of both decision client constructors. `SystemOneHttpDecisionClient` kept for ollaya. New small owning wrapper type in Decision.cs (private/sealed) for OllamaSharp path.
- **Downstream callers:** none outside `samples/NivaraInference/Decision.cs`.
- **Tests covering area:** `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` (CLI arg rules; no behavior change), `tests/Nivara.Tests/Inference/NivaraLayaDecisionMappingTests.cs` (mapping; unaffected). No existing test targets `SystemOneHttpDecisionClient`.
- **Risk:** low-medium. Runtime behavior for `ollama` engine depends on OllamaSharp SystemOne mapping parity with the validated endpoint; mitigated by keeping the hand-rolled adapter for ollaya and by the issue's prior manual validation note (same endpoint shape/model). Build/pack/format must stay clean.

## Verification

- `dotnet build samples/NivaraInference/NivaraInference.csproj -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push)
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~InferenceCliArgumentTests|FullyQualifiedName~NivaraLayaDecisionMappingTests"`
- Review branch diff against plan (G2) and confirm DocsCoveragePins unchanged (no docs file count/citation changes expected).

## Planned commits

1. `docs: plan #1810 OllamaSharp decision client in TODO.md`
2. `Use OllamaSharp decision client for ollama engine`
3. `docs: note OllamaSharp decision client for ollama path`
4. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1810 — use OllamaSharp MEAI decision client when released (this plan)

# NivaraVdm (Venn-style Vector Decision Model) — plan

## Goal

Build a platform-native sample (`samples/NivaraVdm`) that demonstrates a Venn/VDM-style decision flow on .NET without fighting the Microsoft.Extensions ecosystem:

- **MEAI** (`IEmbeddingGenerator<string,Embedding<float>>`) for embeddings (pluggable; default deterministic embedder for zero-setup, real MiniLM/other MEAI generator when configured).
- **MEVD** (`Microsoft.Extensions.VectorData`) for an app-owned outcome vector store (`VectorStoreCollection`) — load/search vectors via MEVD.
- **Nivara AutoDiff** to train a small decision head (Venn "family" equivalent) over frozen embeddings.
- **TypeSafe-compatible endpoint** (`POST /v1/systemone`) exposing typed decisions (choice / noul / score, plus `nearest_outcome` evidence) — the "Chat Completions / Responses API for decision models" shape already used by `NivaraInference`.

## Why this fits Nivara

Venn's portable core is "typed decisions over reusable, tagged embedding state + an app-owned outcome loop". Mapping:

| Venn concept | .NET / Nivara |
|---|---|
| Reader (frozen) | MEAI `IEmbeddingGenerator<string,Embedding<float>>` (MiniLM-like; Gemma2 270m embedder is a follow-up model port) |
| Profile/tag | `EmbeddingProfile` record (model/rev/dim/representation) asserted at boundary |
| Outcome store | MEVD `VectorStoreCollection<TKey,OutcomeRecord>` (vector+option+outcome+evidenceId+metadata) |
| `nearest_outcome` | MEVD vector search (per option, top-k) → NivaraFrame reduction (mean/count/spread/meanDistance/evidenceIds); null = no evidence |
| Fitted family (head) | AutoDiff `Module<float>` linear head trained on embedding dims (frozen reader); `ModelSerializer`/StateDict for save/load |
| Streaming/batch | NivaraFrame + (optional) `AsStream` for larger batches; sample keeps in-memory sized for clarity |
| TypeSafe endpoint | ASP.NET Core Minimal API `/v1/systemone` returning typed answers/confidence/evidence |

## Scope (this PR / branch)

1. `samples/NivaraVdm/` sample project (net11.0, web SDK for Minimal API).
2. MEVD-backed outcome store (`OutcomeRecord`, InMemory connector by default; record/collection shape compatible with real MEVD connectors).
3. `nearest_outcome` decision reducer (NivaraFrame-based, null-correct).
4. Small AutoDiff-trained linear choice head (`VdmChoiceHead : Module<float>`) trained from store embeddings (frozen reader). SILK note: training uses AutoDiff CPU (portable/correct); embedding can use existing Silk MiniLM generator when configured; SILK-accelerated head training is a follow-up (best-effort, per SILK-PARITY).
5. TypeSafe SystemOne Minimal API (`/v1/systemone`) + in-process demo run.
6. Deterministic fake embedder for zero-setup/demo + MEAI wiring point for real generator.
7. Tests: outcome reduction + head training/decision + endpoint mapping (targeted, no model weights).

Out of scope (follow-ups): real Gemma2-270m embedding model port (`IEmbeddingGenerator` backed by EmbeddingGemma-2 weights), full Venn parity (residual/numeric families, compiled outcome head, MMD/set ops), production auth/rate-limits, SILK head-trainer kernels.

## Design notes / grounding

- MEVD: `VectorStore.GetCollection<TKey,TRecord>()`, `EnsureCollectionExistsAsync()`, `UpsertAsync()`, `SearchAsync(value, top, options)` (Microsoft.Extensions.VectorData 11.x). Record uses `[VectorStoreKey]`, `[VectorStoreData]`, `[VectorStoreVector(dimensions)]`.
- MEAI: `IEmbeddingGenerator<string,Embedding<float>>.GenerateAsync(...)` / `NivaraEmbeddingGenerator<T>` adapter; existing `MiniLMEmbedder.CreateGenerator` shows the pattern.
- TypeSafe contract: reuse the SystemOne request/response shape already used in `samples/NivaraInference` (TypeSafeAI models / mapping) so the endpoint is contract-compatible.
- Null semantics: missing evidence -> null mean/spread/distance, not zero; null embeddings never scored as zero (Nivara convention).

## Blast radius

- New: `samples/NivaraVdm/*`, `docs/plan/VDM.md`, `docs/TODO.md` (temporary), `Nivara.slnx` entry, small README.
- Possible doc pin: `DocsCoveragePins.ExpectedDocumentCount` / citation pins only if docs/citations added (plan doc under docs/plan is scan-excluded? TODO is excluded; plan dir is under docs/plan — verify). No core library behavior changes.
- No changes to `src/Nivara` / `src/Nivara.Extensions` runtime code expected (sample-only), unless a tiny public-surface gap blocks the sample.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests for the new sample logic (added to Nivara.Tests or a small test project) — ask before running.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- Manual smoke: `dotnet run --project samples/NivaraVdm` (seeds store, trains head, prints nearest_outcome + head decision, serves /v1/systemone).

## GitHub issues log

- [ ] (to be created if deferred work found during execution)

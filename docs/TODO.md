# Plan: #1713 — make NivaraChat RAG/MultiView embedder-agnostic (Gemma parity)

## Problem

Issue #1713 (milestone 1.5.7): `--rag` / `--rag-agent` / `--rag-multiview` / `--rag-learn` are hard-wired to `MiniLMEmbedder.Handle` + fixed `samples/data/minilm` paths/messages, so `--embedder embeddinggemma2` cannot be used even though `--embed` and `--intent` already support both embedders via `EmbedderFactory`.

Evidence (current):
- `samples/Nivara.Samples/Chat/Helpers/RagSearch.cs` (`RagIndex`): `readonly MiniLMEmbedder.Handle` field/ctor; `BuildAsync` hardcodes `samples/data/minilm`, "Loading MiniLM embedding model...", `MiniLMEmbedder.Create/CreateGenerator`; in-memory store path constructs `MiniLMEmbedder.CreateGenerator` separately.
- `samples/Nivara.Samples/Chat/Helpers/MultiViewIndex.cs` (`MultiViewIndex`): `readonly MiniLMEmbedder.Handle` field/ctor; hardcoded minilm dir/messages; `EmbedAll(MiniLMEmbedder.Handle,...)` typed to MiniLM.
- `samples/NivaraChat/Helpers/EmbedderFactory.cs` already supports `minilm|embeddinggemma2` (CPU/Silk), validates model dir / `model.safetensors`, fails loudly, and returns `(IEmbeddingGenerator<string,Embedding<float>> Generator, string Name, int Dims)`. `EmbeddingMode`/`IntentMode` already use it.
- `EmbeddingGemma2Embedder.CreateGenerator(...)` already returns `IEmbeddingGenerator<string,Embedding<float>>` (like MiniLM). Both generators follow M.E.AI `IEmbeddingGenerator<TInput,TEmbedding>.GenerateAsync` pattern (grounded via microsoft-learn: IEmbeddingGenerator interface / embedding samples).
- Cache identity gap: `RagIndexCache` hash/manifest encodes docsDir|backend|chunkSize (+content hash/mtime/schema/dimension count) but no embedder/model identity (`RagIndexCache.cs` ComputeHash/Manifest/IsValid/TrySave). `MultiViewIndexCache` similar (includes ChunkerVersion, no embedder identity). Same backend+docs+chunkSize+dim could collide across models; filename collides regardless.

## Decision (Task 1, resolved by human)

Use the .NET-aligned `IEmbeddingGenerator<string, Embedding<float>>` abstraction (not a new custom handle interface): make RAG/MultiView consume `IEmbeddingGenerator` like `EmbeddingMode`/`IntentMode` do. Carry embedder identity metadata alongside the generator (small selection/info record from factory) for logging and cache-key/manifest safety. Keep `EmbeddingMode`/`IntentMode` behavior unchanged. No silent fallback.

## Proposed changes

1. **`EmbedderFactory` (samples/NivaraChat/Helpers/EmbedderFactory.cs)**
   - Add `EmbedderSelection`/info (Kind `minilm|embeddinggemma2`, ModelDir, DisplayName, Dimensions, Backend `cpu|silk`, ModelId) and a method returning `(IEmbeddingGenerator<string,Embedding<float>> Generator, EmbedderInfo Info)` (keep existing `Create` shape usable or adapt callers minimally; EmbeddingMode/IntentMode unchanged in behavior).
   - Keep existing validation: require `--embedder`, validate model dir + `model.safetensors`, throw clear errors, no fallback.
   - Expose `Resolve(...)`/`Create(...)` so RAG/MultiView can obtain generator+info (and the in-memory store path reuses the same generator).

2. **`RagIndex` / `RagSearch.cs` (samples/Nivara.Samples/Chat/Helpers/RagSearch.cs)**
   - Replace `MiniLMEmbedder.Handle` dependency with `IEmbeddingGenerator<string, Embedding<float>>` + embedder info (dimension/name/backend/model dir/model id) passed into ctor/factory.
   - `BuildAsync`: resolve embedder via factory (not hardcoded minilm). Print selected embedder name/backend/dimensions/model dir. Load generator once; reuse for frame embedding and `--store inmemory` vector store (`EmbeddingGenerator = generator`) instead of `MiniLMEmbedder.CreateGenerator`.
   - Embedding: use `GenerateAsync` (batch/single) and read `Embedding<float>.Vector.ToArray()`; preserve null/empty handling and batch fallback semantics. Dispose generator if `IDisposable`.
   - Cache: include embedder identity in cache hash/manifest/IsValid (`ModelId`/Kind + Dimension + Backend) so different embedders cannot reuse each other's cache. Bump schema/version or add manifest fields + hash input; reject stale/mismatched identity. Keep existing docs/content/mtime/chunk-size checks.
   - Remove MiniLM-only wording from messages/comments where now inaccurate.

3. **`RagIndexCache` (samples/Nivara.Samples/Chat/Helpers/RagIndexCache.cs)**
   - Extend `Manifest` with embedder identity (e.g. `EmbedderId`/`ModelId`/`EmbedderKind`) and include in hash/IsValid/TrySave/Load validation. Default/compat for missing field => invalid (no stale cross-model reuse).
   - Keep existing schema/version semantics; bump `SchemaVersion` if manifest shape changes.

4. **`MultiViewIndex` (samples/Nivara.Samples/Chat/Helpers/MultiViewIndex.cs)**
   - Replace `MiniLMEmbedder.Handle` dependency with `IEmbeddingGenerator<string,Embedding<float>>` + embedder info.
   - `BuildAsync`: resolve via factory; remove hardcoded minilm dir/messages; accurate backend/dimension/model logging.
   - `EmbedAll` takes generator (+ dim) / uses `GenerateAsync`; `EmbedQuery` uses `GenerateAsync` (make async or wrap safely; prefer async and update callers). Preserve null/empty behavior.
   - Cache metadata: include embedder identity/dimension/model in manifest/hash/IsValid (and expected identity where applicable). No cross-model reuse.
   - Update comments/messages to be model-agnostic (MiniLM token-limit note only where still true/model-scoped).

5. **`MultiViewIndexCache` (samples/Nivara.Samples/Chat/Helpers/MultiViewIndexCache.cs)**
   - Extend manifest/hash/IsValid/TrySave with embedder identity (model id/kind) alongside backend/dimension/chunker version. Bump schema version.

6. **Modes / CLI wiring (samples/NivaraChat)**
   - `RagMode`/`RagAgentMode`/`RagMultiViewMode`/`RagLearnMode`: no MiniLM-specific assumptions; they already delegate to index builders. Ensure they pass/allow `--embedder` selection (factory reads args; verify). Update any MiniLM-only console/summary wording.
   - `ModeContext` only if needed (prefer not; factory reads args). 
   - `Program.cs`/README: document `--embedder` for RAG/multiview/learn/eval where supported (and keep existing embed/intent behavior).

7. **Docs / comments**
   - `samples/NivaraChat/README.md`: RAG/multiview/learn/eval sections mention EmbeddingGemma2 where supported; remove MiniLM-only wording that is no longer true; keep model-specific notes model-scoped (MiniLM 128-token truncation note scoped to MiniLM). Update `--embedder` flag description to include RAG/multiview/learn.
   - XML/doc comments in `RagSearch.cs` / `MultiViewIndex.cs` no longer claim MiniLM-only.

8. **Tests**
   - Update `tests/Nivara.Tests/Samples/RagIndexCacheTests.cs` and `MultiViewIndexCacheTests.cs` for new manifest/hash identity fields and "different embedder identity => invalid/no reuse" cases.
   - Add focused tests for embedder selection/wiring logic that does not require real model weights (factory selection/validation behavior where testable; cache identity separation). Manual real-weight smoke documented.

## Grounding (G1)

- microsoft-learn MCP confirmed M.E.AI pattern: depend on `IEmbeddingGenerator<string,Embedding<float>>`, call `GenerateAsync(values)` / `GenerateVectorAsync`, read `Embedding<float>.Vector` (`Vector.Length` / `ToArray()`), metadata via `GetService(typeof(EmbeddingGeneratorMetadata))`. Matches existing `NivaraEmbeddingGenerator` and both MiniLM/Gemma generator wrappers.
- code-memory MCP used to map symbols/relationships: `RagIndex`/`RagSearch`/`MultiViewIndex`/`EmbedderFactory`/`MiniLMEmbedder.Handle`/`EmbeddingGemma2Embedder.Handle` and mode references (see issue checkout notes in session).
- Runtime-probe note: no new unstable .NET API members assumed; `IEmbeddingGenerator` usage follows existing repo pattern (`NivaraEmbeddingGenerator`, `MiniLMEmbeddingGenerator.Create*`, `EmbeddingGemma2Embedder.CreateGenerator`). Will confirm build/compile with targeted tests.

## Blast radius

- **Sample code only** (no `src/Nivara` / `src/Nivara.Extensions` public API changes expected): `samples/Nivara.Samples/Chat/Helpers/RagSearch.cs`, `MultiViewIndex.cs`, `RagIndexCache.cs`, `MultiViewIndexCache.cs`; `samples/NivaraChat/Helpers/EmbedderFactory.cs`; possibly `samples/NivaraChat/Modes/RagMode.cs,RagAgentMode.cs,RagMultiViewMode.cs,RagLearnMode.cs` (small/no-op if builders absorb change); `samples/NivaraChat/README.md`; `samples/NivaraChat/Program.cs` only if arg help/comments need sync.
- **Tests:** `tests/Nivara.Tests/Samples/RagIndexCacheTests.cs`, `MultiViewIndexCacheTests.cs` (+ maybe new small test file). No core library tests affected.
- **No public Nivara package API changes**; no DocsCoveragePins expected to change (no docs/*.md file added/removed, no citations changed) but must re-check before PR.
- **Risk:** cache invalidation for existing local RAG caches (acceptable; schema/manifest bump). Must not silently reuse cross-model cache.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/PR).
- Ask before running tests. Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagIndexCacheTests|FullyQualifiedName~MultiViewIndexCacheTests|FullyQualifiedName~EmbedderFactory"` (and any new sample tests).
- Build samples: `dotnet build samples/Nivara.Samples/Nivara.Samples.csproj -c Release` and `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`.
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (only if needed) and review DocsCoveragePins.
- Manual smoke (real weights, not CI): `--rag --embedder minilm|embeddinggemma2` (CPU/Silk), `--rag-agent ...`, `--rag-multiview ...`, `--rag-learn ...`, missing-weights error path.

## Planned commits

1. `docs: plan #1713 Gemma parity for RAG/MultiView in TODO.md`
2. `feat(samples): make RAG/MultiView embedder-agnostic via IEmbeddingGenerator`
3. `test(samples): cover embedder cache identity and selection`
4. `docs(samples): document Gemma parity for RAG/MultiView modes`
5. `docs: remove TODO.md — plan executed` (only after G2 review clears)

(Commits may be split/merged if needed; each stays one logical change.)

## GitHub issues log

- [ ] #1713 — Gemma parity: make NivaraChat RAG/MultiView embedder-agnostic (support EmbeddingGemma2) (this plan)
- [ ] (add any deferred/follow-up issues discovered during execution immediately)

## Execution notes

- Do not stage/commit unrelated dirty files already present on branch creation: `Directory.Packages.props`, `src/Nivara.Extensions/packages.lock.json` (user-local changes; leave untouched).
- Create GitHub issues during execution, not after.
- Ask before running tests / long-running verification.
- Push/PR only as explicitly requested by the human (user has requested push + PR targeting `khurram/1726` after review/tests).

## G2 pre-deletion review checklist

- (a) Branch work as a whole: each acceptance criterion met; no silent fallback; cache identity prevents cross-model reuse; inmemory store path agnostic; MiniLM path still works; no unrelated files committed.
- (b) Against this TODO: every proposed change landed or consciously amended; verification run; DocsCoveragePins checked if required; issues log updated.

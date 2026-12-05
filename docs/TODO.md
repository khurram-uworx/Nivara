# TODO — NivaraVdm (Venn-style Vector Decision Model) sample

Branch: `khurram/vdm` (base: `main`)

## Problem

Nivara has the primitives for a Venn/VDM-style flow (MEAI embedding glue, NivaraFrame row-similarity, AutoDiff training, Silk, TypeSafe decision contract in NivaraInference) but no end-to-end sample showing how they compose the platform-native way. We want a sample that loads vectors from a vector store using MEVD, trains a small Venn-VDM-like head using AutoDiff, and exposes it as a TypeSafe-compatible endpoint.

## Grounding (G1)

- MEVD (microsoft-learn): `VectorStore.GetCollection<TKey,TRecord>()` -> `EnsureCollectionExistsAsync()`; `UpsertAsync(record)` / batch upsert; search via collection `SearchAsync(...)` (MEVD 11.x abstraction). Records annotated with `[VectorStoreKey]`, `[VectorStoreData]`, `[VectorStoreVector(dimensions)]`. Package already used: `Microsoft.Extensions.VectorData.Abstractions` 11.0.1 + `CommunityToolkit.VectorData.InMemory` 1.0.1 (see `samples/NivaraChat/NivaraChat.csproj`).
- MEAI: `IEmbeddingGenerator<string,Embedding<float>>.GenerateAsync`; Nivara adapter exists (`NivaraEmbeddingGenerator<T>`, `NivaraEmbeddingExtensions`). Existing MiniLM MEAI generator pattern: `samples/Nivara.Samples/MiniLMEmbedder.cs`.
- TypeSafe contract: `TypeSafeAI` 1.0.0 package (pinned in Directory.Packages.props) used by `samples/NivaraInference/NivaraTypeSafeClient.cs` (`ITypeSafeClient`, `SystemOneRequest`/`SystemOneResponse` mapping). Endpoint will be contract-compatible with `/v1/systemone`.
- AutoDiff: `Module<float>`, `Linear<float>`, `ReverseGradOperations.Softmax/MatMul`, losses/optimizers, `GradientUtils.Grad()` (per docs/AUTODIFF.md). Training is CPU/portable; SILK trainer coverage is model-specific (per docs/SILK-PARITY.md) so head training uses AutoDiff CPU; SILK is used on the embedding side where available.
- Decision: Gemma2-270m embedding model port is **deferred** (architecture/loader/tokenizer parity needs a dedicated spike; not a safe quick add). Sample is MEAI-pluggable and defaults to deterministic embedder + supports existing MiniLM `IEmbeddingGenerator` pattern. Follow-up issue to be created.

## Proposed changes

1. Add `samples/NivaraVdm/NivaraVdm.csproj` (Sdk.Web, net11.0) referencing Nivara/Nivara.Extensions/Nivara.Samples + MEVD/MEAI/DI/TypeSafeAI packages.
2. Add MEVD record `OutcomeRecord` (key, option, outcome, evidenceId, text/metadata, `ReadOnlyMemory<float>` vector) and `OutcomeStore` service (ensure collection, upsert, search-by-option, `nearest_outcome` reduction using NivaraFrame).
3. Add `VdmChoiceHead` (AutoDiff `Module<float>`) + training from store embeddings (frozen reader) + predict.
4. Add TypeSafe SystemOne endpoint (`POST /v1/systemone`) and in-process demo: seed store -> nearest_outcome decision -> train head -> head decision -> serve endpoint.
5. Add deterministic `HashEmbeddingGenerator` (MEAI) for zero-setup; allow wiring real MEAI generator.
6. Add targeted tests in `tests/Nivara.Tests/Vdm/` for reducer/head/endpoint mapping.
7. Add `docs/plan/VDM.md` (captured plan) and wire sample into `Nivara.slnx`.

## Blast radius

- New files only: `samples/NivaraVdm/*`, `tests/Nivara.Tests/Vdm/*` (or minimal), `docs/plan/VDM.md`, `docs/TODO.md` (temp), `Nivara.slnx` sample entry.
- No changes to `src/Nivara` or `src/Nivara.Extensions` public/runtime behavior.
- No docs pin changes expected (docs/plan is under docs/plan; TODO is excluded by scan). Verify after implementation.

## Verification

- [ ] `dotnet build Nivara.slnx -c Release`
- [ ] targeted tests: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Vdm"` (ask before running)
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] smoke: `dotnet run --project samples/NivaraVdm` (demo mode)

## Planned commits

1. `docs: plan NivaraVdm sample in TODO and VDM plan`
2. `feat(samples): add NivaraVdm MEVD outcome store and AutoDiff head`
3. `feat(samples): expose NivaraVdm TypeSafe SystemOne endpoint`
4. `test: cover NivaraVdm reducer head and mapping`
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] (none yet)

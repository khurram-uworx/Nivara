# Plan: #1694 VectorData integration for embedding frames

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1694 (IO P5 optional, milestone 1.5.7).
Goal: optional adapter mapping Nivara embedding-frame rows (docs/EMBEDDINGS.md convention) to `Microsoft.Extensions.VectorData.Abstractions` record collections, with an upsert-oriented flow.

Why: Nivara already has MEAI embedding glue (`NivaraEmbeddingExtensions`) and a `float[]` embedding frame convention; a small adapter makes RAG/vector-search integration concrete without making VectorData a persistence format.

## Decision required (issue gate) — needs human confirmation

Issue states: "Confirm minimal supported record shape/mapping and package/placement (expected `Nivara.Extensions`) consistent with existing embedding integration."

**Recommended (default for this plan, pending confirmation):**
- **Placement/package:** `src/Nivara.Extensions/AI/NivaraVectorDataExtensions.cs`, namespace `Nivara.AI` (next to `NivaraEmbeddingExtensions`). Add `Microsoft.Extensions.VectorData.Abstractions` PackageReference to `src/Nivara.Extensions/Nivara.Extensions.csproj` (version already pinned in `Directory.Packages.props` = 11.0.1). No core changes. No VectorData dep in core.
- **Minimal mapping shape:** generic upsert helper over a caller-supplied record factory (caller owns MEVD-attributed record type; adapter owns frame traversal, dimension validation, null-row policy). This avoids reflection/attribute guessing and keeps the surface small.
  - Proposed API:
    - `NullEmbeddingRowPolicy` enum (`Skip` default, `Throw`) — explicit, aligns with "null is not a zero vector".
    - `static Task<int> UpsertEmbeddingFrameAsync<TKey,TRecord>(this VectorStoreCollection<TKey,TRecord> collection, NivaraFrame frame, Func<int, TRecord> recordFactory, string embeddingColumnName = "Embedding", int? dimension = null, NullEmbeddingRowPolicy nullRowPolicy = NullEmbeddingRowPolicy.Skip, CancellationToken cancellationToken = default) where TKey : notnull where TRecord : class`
  - Behavior: validates args; resolves/validates embedding dimension from non-null rows (reuses `tryResolveDimension`-equivalent logic; empty/all-null requires explicit dimension); for each row: if embedding is null => Skip or Throw per policy (never silently upsert a zero/missing vector); else calls `recordFactory(rowIndex)` and `await collection.UpsertAsync(record, cancellationToken)`. Returns count upserted.
  - Dimension validation: if a non-null vector length != resolved dimension, throw `InvalidOperationException` naming row/column/expected/actual (same convention as existing extensions).
- **Search-side usage:** example only (sample/docs), not a new query subsystem. Show frame -> collection upsert -> collection.SearchAsync / frame scoring path as documented.

Alternatives considered (not recommended unless requested): (B) concrete built-in record type — too narrow; (C) reflection/attribute-based property mapping — larger/ambiguous surface, harder to keep minimal.

## Grounding (G1)

- Code-memory MCP (symbols/SQL/find_related_code): confirmed `Nivara.AI.NivaraEmbeddingExtensions` (`src/Nivara.Extensions/AI/NivaraEmbeddingExtensions.cs:29-489`) is the integration point; it delegates to `NivaraFrame.RowCosineSimilarity/RowDot` and `TopKDescending`; null/dimension semantics are enforced by `resolveDimension/tryResolveDimension` and explicit null-replacement/repair policies.
- Existing sample pattern: `samples/Nivara.Samples/Chat/Helpers/RagSearch.cs` builds a convention frame and also shows MEVD upsert/search (`VectorStoreCollection<string, DocumentChunk>`, `EnsureCollectionExistsAsync`, `UpsertAsync`, `SearchAsync`) with `DocumentChunk` annotated by `[VectorStoreKey/Data/Vector]` (`DocumentChunk.cs`). Sample uses `CommunityToolkit.VectorData.InMemory`; abstractions package is the API surface.
- Microsoft-learn grounding: MEVD abstractions expose `VectorStoreCollection<TKey,TRecord>.UpsertAsync(record, ct)` / `EnsureCollectionExistsAsync` / `SearchAsync` (see MS docs "Vector search in .NET / Build a .NET vector search app / Use a vector database"; API shape matches sample compiled against pinned `Microsoft.Extensions.VectorData.Abstractions` 11.0.1). Plan uses only the abstractions-level upsert surface already used by the sample.
- Risk/red flag to confirm: MEVD 11.0.1 UpsertAsync return type/signature — sample compiles against pinned version; implementation will follow the actual pinned API (compile-verified). Batch `UpsertAsync(IEnumerable<>)` exists in some providers but not required; per-row upsert is minimal and matches sample/issue ("upsert-oriented flow").

## Proposed changes (files)

1. `src/Nivara.Extensions/Nivara.Extensions.csproj` — add `PackageReference Include="Microsoft.Extensions.VectorData.Abstractions"`.
2. `src/Nivara.Extensions/AI/NivaraVectorDataExtensions.cs` (new) — `NullEmbeddingRowPolicy` + `NivaraVectorDataExtensions.UpsertEmbeddingFrameAsync<TKey,TRecord>(...)` as above. XML docs; validates frame/collection/factory/column/dimension; null policy skip/throw; dimension mismatch throw with row context; returns upserted count.
3. `src/Nivara.Extensions/PublicAPI.Unshipped.txt` — add new public API entries.
4. `tests/Nivara.Tests/AI/NivaraVectorDataExtensionsTests.cs` (new) — mapping/null-policy/dimension behavior + basic integration against in-memory provider (CommunityToolkit.InMemory, already pinned) proving frame -> collection upsert/search.
5. `docs/EMBEDDINGS.md` — add "VectorData integration (optional)" section with gated snippet showing frame -> vector collection upsert/search (ADR-005 compliant).
6. `samples/Nivara.Samples/Chat/Helpers/DocumentChunk.cs` / `RagSearch.cs` (optional, only if needed) — prefer NOT changing sample behavior; sample already demonstrates MEVD. Add a small example only if acceptance requires it; otherwise satisfy "example demonstrates..." via docs snippet + tests are the example. (Default: no sample code change; doc snippet + tests are the example.)
7. `docs/TODO.md` — this plan; delete before concluding (G2).

## Verification

- Ask before running `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push/PR).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraVectorDataExtensionsTests|FullyQualifiedName~NivaraEmbeddingExtensionsTests|FullyQualifiedName~RagSearchTests"`
- Docs gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Build: `dotnet build Nivara.slnx -c Release`.

## Planned commits

1. `docs: plan #1694 VectorData embedding-frame adapter in TODO.md`
2. `feat: add VectorData embedding-frame upsert adapter`
3. `test: cover VectorData embedding-frame adapter`
4. `docs: document VectorData embedding-frame integration` (and PublicAPI/DocsCoveragePins as required)
5. `docs: remove TODO.md — plan executed` (only after G2 passes)

## Blast radius

- New public surface in `Nivara.Extensions` only (`Nivara.AI`): one extension method + one small enum; `PublicAPI.Unshipped.txt` updated. No existing public API changed/removed.
- New package ref in Extensions: `Microsoft.Extensions.VectorData.Abstractions` (already centrally pinned). No core package refs.
- No core code touched (`src/Nivara` untouched). No persistence format. No changes to existing embedding extension behavior.
- Docs: `docs/EMBEDDINGS.md` gains a section (gated snippet) => doc snippet gate / DocsCoveragePins may need update (citation count / cited docs count) — must review.
- Tests: new test class only; existing embedding/RAG tests unaffected.

## GitHub issues log

- [ ] (none yet) — create immediately if any deferred work/concern is found during execution.

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue now (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not wait until the end.

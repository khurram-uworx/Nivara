# PR 1999 follow-up — complete SpaceOps tool-surface gaps

## GitHub issues log

- [ ] #1931 — promoted SpaceOps MEAI wrappers (PR #1999). This follow-up addresses gaps found during PR completion.

Deferred work / concerns discovered during execution (create issue immediately and record here):
- (none yet)

## Problem

PR #1999 promoted `SpaceOpsAIFunctions` (flat-array MEAI wrappers) to `Nivara.Extensions`. Two gaps remain:

1. **Wrapper-only result records:** `SpaceOps.KnnOutlierScores` / `SpaceOps.LeaveOneOutCentroidDistances` return `IReadOnlyList<double>` (semantics only in XML docs). The promoted wrapper owns the only typed "values + semantics" result records (`SpaceOpsAIFunctions.KnnOutlierScoresResult` / `LeaveOneOutCentroidDistancesResult`, nested, PublicAPI.Unshipped only). Core primitive and MEAI wrapper should share a canonical result shape.
2. **Corpus-bound tools still sample-only:** `RagSpaceOpsTools` (`samples/Nivara.Samples/Chat/Helpers/RagSpaceOpsTools.cs`) composes SpaceOps over a RAG corpus frame + embed delegate but depends on sample types (`RagIndex`, `RagChunk`). The frame already carries the metadata columns (`ChunkId`,`Source`,`Title`,`AclGroup`,`Content`,`Embedding`), so the composition can be made package-supported without sample-type dependencies.

## Decision needed (G1 — requires human confirmation)

### Gap 1 — result record shape

- **A (recommended for "complete engineering", breaking):** Move to top-level `Nivara.AI.KnnOutlierScoresResult` / `Nivara.AI.LeaveOneOutCentroidDistancesResult` (values + semantics). Change core `SpaceOps.KnnOutlierScores*` / `LeaveOneOutCentroidDistances*` overloads (list/span/frame) to return the rich result. Update wrapper to return/pass through the same core record (remove nested wrapper records). Update callers/tests/samples. Requires `CompatibilitySuppressions.xml` entries for intentional return-type breaks (baseline 1.5.8) + PublicAPI updates. Cleaner single canonical result.
- **B (additive, no break):** Add top-level result records plus new core method names returning them; keep existing `IReadOnlyList<double>` methods. Wrapper uses new methods. No compat suppression, but duplicates surface and leaves old semantics-poor methods as the obvious ones.

### Gap 2 — corpus-bound tools

- **Recommended:** Add `Nivara.AI.SpaceOpsCorpusAIFunctions` (name TBD) in Extensions taking `(NivaraFrame frame, Func<string, CancellationToken, Task<float[]?>> embedQuery, string embeddingColumnName = "Embedding", string? aclGroupFilter = null, int defaultTopN = 5, string chunkIdColumnName = "ChunkId", string sourceColumnName = "Source", string titleColumnName = "Title", string aclGroupColumnName = "AclGroup")` (or a small options record). Reads metadata from frame columns; no `RagChunk`/`RagIndex` dependency. Keep `RagSpaceOpsTools` as thin sample adapter over the package API for `RagIndex` convenience.

## Grounding (G1)

- Code-memory: `SpaceOps.KnnOutlierScores`/`LeaveOneOutCentroidDistances` are public in `src/Nivara.Extensions/AI/SpaceOps.Knn.cs` and `SpaceOps.cs`; frame overloads in `SpaceOps.Frame.cs`; used by `RagSpaceOpsTools`, `SpaceOpsAIFunctions`, VDM sample, and VDM/SpaceOps tests. `RagSpaceOpsTools` is used by `RagIndex.CreateSpaceOpsTools`, `RagSpaceMode`, and `RagSpaceOpsToolsTests`.
- microsoft-learn not required for this API-shape refactor (no new external .NET/MEAI API). MEAI pattern unchanged.
- Existing promoted wrapper is in PublicAPI.Unshipped (not shipped) so nested-record shape can be revised before release.

## Blast radius (depends on decision)

- Gap 1A: `SpaceOps.cs`, `SpaceOps.Knn.cs`, `SpaceOps.Frame.cs`, `SpaceOpsResults.cs` (or new file), `SpaceOpsAIFunctions.cs`, `PublicAPI.Unshipped.txt`, `CompatibilitySuppressions.xml` (intentional breaks), `RagSpaceOpsTools.cs`, VDM sample, SpaceOps tests, SpaceOpsAIFunctions tests, docs.
- Gap 2: new `SpaceOpsCorpusAIFunctions.cs` in Extensions, `RagSpaceOpsTools.cs` becomes adapter, `PublicAPI.Unshipped.txt`, tests (`RagSpaceOpsToolsTests`), docs/samples.

## Verification

- Ask before running tests.
- Targeted: `FullyQualifiedName~SpaceOps|FullyQualifiedName~RagSpaceOpsTools|FullyQualifiedName~SpaceOpsAIFunctions|FullyQualifiedName~Docs`
- Build: `dotnet build Nivara.slnx -c Release`
- Pack validation both packages.
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Smoke: `dotnet run --project samples/NivaraVdm/NivaraVdm.csproj -c Release -- --space-ops-tools --embedder hash`

## Planned commits

1. `docs: plan SpaceOps follow-up gaps in TODO.md`
2. (gap 1) core result-record refactor + wrapper/test updates
3. (gap 2) corpus SpaceOps tool surface + adapter/test/docs updates
4. `docs: remove TODO.md — plan executed`

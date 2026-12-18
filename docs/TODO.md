# SpaceOps corpus-bound AI Functions for NivaraChat (`--rag-space`)

## GitHub issues log

- [ ] (none yet — record any deferred work/follow-up discovered during execution here immediately via `gh issue create --repo khurram-uworx/Nivara`)

## Problem

SpaceOps landed (`Nivara.AI.SpaceOps` — nearest reference, k-NN outlier scores, cosine k-NN membership, permutation RBF MMD population shift, compare-choice-logits) with frame-native overloads and a generic MEAI `AIFunction` wrapper (`samples/Nivara.Samples/SpaceOpsAIFunctions.cs`, flat `float[]` JSON inputs) demoed by `NivaraVdm --space-ops-tools`. What's missing is an end-to-end, .NET-idiomatic showcase that composes SpaceOps with the MEAI/embedding/RAG stack NivaraChat already owns: an LLM agent calling corpus-bound SpaceOps tools over a real indexed doc corpus (not hardcoded vectors), so developers see the "MEVD/MEAI store+embed + SpaceOps geometric decision" pattern in a chat/agent workflow.

## Goal / user-visible outcome

Add a `--rag-space` mode to NivaraChat ("Retrieval Space Inspector"): build the existing RAG index (frame + `float[]` Embedding column + metadata) and expose corpus-bound SpaceOps tools as MEAI `AIFunction`s that an Ollama-backed LLM orchestrates via function calling. The tools answer scikit-like geometric questions over the real corpus (not posteriors): in-scope/membership gate, outlier chunks, nearest doc section with margin, population shift between corpus slices.

## Proposed changes

1. **Expose minimal RagIndex accessors** (`samples/Nivara.Samples/Chat/Helpers/RagSearch.cs`)
   - Add `public NivaraFrame? Frame => frame;` (needed for frame-native SpaceOps).
   - Add `public IReadOnlyList<RagChunk> Chunks => chunks;`
   - Add `public Task<float[]?> EmbedAsync(string text, CancellationToken ct = default)` (embeds a single query via the existing generator; returns null on failure) so tools can embed query text without taking raw float arrays.
   - Add `public string? AclGroupFilter => aclGroup;` and `public int TopK => topK;` (small, read-only; used by mode/tooling).
   - No behavior change to existing retrieval.

2. **Corpus-bound SpaceOps AIFunction factory** (new `samples/Nivara.Samples/Chat/Helpers/RagSpaceOpsTools.cs`)
   - `RagSpaceOpsTools.CreateAll(RagIndex index, int defaultTopN = 5)` returns MEAI `AIFunction`s built with `AIFunctionFactory.Create` (MEAI idiom) closing over the loaded index.
   - Tools (all descriptions repeat "geometric / not a posterior" and the relevant caveats, mirroring `SpaceOpsAIFunctions`):
     - `check_query_in_scope` (`query`, `k=0`, `quantile=0.95`): embed query via `index.EmbedAsync` -> `SpaceOps.MembershipByKnnDistance(candidate, frame, "Embedding", k, quantile)`. Returns membership + distance + cutoff + semantics. Clear error if no frame / <2 members.
     - `find_outlier_chunks` (`k=5`, `topN=5`): `SpaceOps.KnnOutlierScores(frame, "Embedding", k)` then join to chunk metadata, return top-N most isolated rows (chunkId/source/title/score). Notes "larger = more isolated; squared Euclidean; not a posterior".
     - `nearest_doc_section` (`query`, `distance="cosine"`): embed query -> group references by `AclGroup` (fallback `Source`) into label indices + labels (Ordinal, stable), take per-row embedding vectors -> `SpaceOps.NearestReference(query, referenceLabelIndices, references, labels, distance)`. Returns label/margin/best/second/semantics. Errors clearly if <2 labels.
     - `compare_corpus_shift` (`groupA`, `groupB`, `bandwidth=1.0`, `permutations=199`, `seed=42`, `alpha=0.05`): slice frame rows by `AclGroup` (case-insensitive match) into two `NivaraFrame`s -> `SpaceOps.PopulationShiftRbfMmd(frameA, frameB, "Embedding", ...)`. Returns shifted/pValue/effectSize/permutations/bandwidth/alpha/test. Description states "p-value is not P(shifted)". Enforces/relies on SpaceOps row limits (clear error).
   - Tools throw clear `ArgumentException/InvalidOperationException` on bad input (consistent with existing SpaceOpsAIFunctions). No raw float-array parameters (corpus-bound ergonomic choice).
   - Helper: read embedding rows from frame into `ReadOnlyMemory<float>[]` (or float[][]) for NearestReference list overload; handle null embedding rows with a clear error (suggest rebuild / no silent zero).

3. **New mode** (`samples/NivaraChat/Modes/RagSpaceMode.cs`)
   - `RagSpaceMode.Run(ModeContext ctx)`: print header; `RagIndex.BuildAsync(ctx)` (reuses index/cache/embedder/ACL options). Require frame (`index.UseFrame` && `index.Frame != null`) — if `--store inmemory` / no frame, fail loudly with actionable message (no silent fallback). Require `--ollama` (agent tool loop) — validated in CLI but defend in mode.
   - Build tools via `RagSpaceOpsTools.CreateAll(index, ctx.TopK)`, create `ChatClientAgent` with `ChatOptions`/tools (AIFunctionFactory-created) and instructions telling it to use tools for geometric corpus inspection and to surface "not a posterior / p-value is not P(shifted)" caveats; run single-shot `--text` or REPL (same pattern as `ToolsMode`/`RagAgentMode`).
   - Print tool list + caveat banner on startup. Dispose index.

4. **CLI wiring** (`samples/NivaraChat/NivaraChatCli.cs`, `samples/NivaraChat/Program.cs`)
   - Add mode `--rag-space` (RequiresOllama=true, DelegatesArgs=false). Allowed flags = ragBase (`CommonFlags + EmbedderFlags + RagFlags`) + `LlmFlags`. (No threshold/learn/eval/multiview-only flags.)
   - Program.cs: parse route `case "--rag-space": await RagSpaceMode.Run(ctx); break;` and add to usage printout/options text as needed.

5. **Docs** (`samples/NivaraChat/README.md`, and small note in `samples/NivaraChat/ARCHITECTURE.md` only if needed)
   - Add mode to "What it does" / modes list, CLI options table, and a short "RAG space inspector (`--rag-space`)" section with example commands and the "geometric, not a posterior" note. Mention it reuses RAG index + embedder + MEAI tool-calling.
   - Keep examples honest (requires `--ollama` and a built index/model; frame store only).

6. **Tests** (NUnit 4.x, `tests/Nivara.Tests/`)
   - New `tests/Nivara.Tests/Samples/RagSpaceOpsToolsTests.cs` (or similar) covering: `CreateAll` returns 4 named tools with caveated descriptions ("not a posterior"; shift mentions "p-value is not P(shifted)"); schemas expose expected params/defaults and no raw float-array corpus params; tools throw clear errors when frame missing / <2 members / unknown group / <2 labels. Use a small synthetic `NivaraFrame` + a fake in-memory `IEmbeddingGenerator` / a minimal RagIndex test seam (or construct via frame+chunks path) — prefer real small frame over mocks; avoid over-mocking.
   - If RagIndex is hard to construct in tests, factor tool creation to accept `(NivaraFrame frame, IReadOnlyList<RagChunk> chunks, Func<string,CancellationToken,Task<float[]?>> embed)` so tests are deterministic without model files; RagIndex supplies the delegate. (Decide during implementation; keep public surface minimal.)

## Grounding (G1)

- MEAI tool-calling idiom grounded via microsoft-learn MCP: `AIFunctionFactory.Create` + `ChatOptions.Tools` + function invocation (`UseFunctionInvocation` / `FunctionInvokingChatClient`) per https://learn.microsoft.com/dotnet/ai/quickstarts/use-function-calling and https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai; `IChatClient`/`IEmbeddingGenerator` abstractions per same. MEVD is the vector-store abstraction (collection/record/search) per https://learn.microsoft.com/dotnet/ai/conceptual/mevd-library; SpaceOps complements it (geometric decisions over vectors you already have) — per `docs/DECISION-MODELS.md`.
- Codebase grounding: `SpaceOps` frame/span overloads and semantics (`src/Nivara.Extensions/AI/SpaceOps*.cs`); existing MEAI tool pattern (`samples/Nivara.Samples/SpaceOpsAIFunctions.cs`, `samples/Nivara.Samples/NivaraAIFunctions.cs`, `samples/NivaraChat/Tools/NivaraToolFunctions.cs`, `samples/NivaraChat/Modes/ToolsMode.cs`, `samples/NivaraChat/Qwen/QwenMode.cs`); RAG frame/index convention (`samples/Nivara.Samples/Chat/Helpers/RagSearch.cs`, `RagMode.cs`, `RagAgentMode.cs`, `docs/EMBEDDINGS.md`).
- AIFunctionFactory.Create supports method/delegate forms (incl. async) — confirm with compile probe during implementation if needed; keep delegate signatures simple and JSON-friendly.

## Blast radius

- `samples/Nivara.Samples/Chat/Helpers/RagSearch.cs` — small additive public members on `RagIndex` (no behavior change to existing retrieval/ranking/cache). Affects callers that construct/use RagIndex (RAG modes) — read-only additions only.
- New `samples/Nivara.Samples/Chat/Helpers/RagSpaceOpsTools.cs` — new type, no existing callers.
- New `samples/NivaraChat/Modes/RagSpaceMode.cs` — new mode, no existing callers.
- `samples/NivaraChat/NivaraChatCli.cs` — adds one mode spec + flag validation entry; existing modes unaffected (validated by existing CLI/arg tests).
- `samples/NivaraChat/Program.cs` — adds one switch case + usage line.
- `samples/NivaraChat/README.md` (+ maybe ARCHITECTURE.md) — docs only.
- New test `tests/Nivara.Tests/Samples/RagSpaceOpsToolsTests.cs` — new tests only.
- No changes to `src/Nivara` / `src/Nivara.Extensions` public API, no package version/baseline changes, no `PublicAPI.Unshipped.txt` changes. No `docs/` gated snippets expected beyond maybe none (README is under samples, not docs gate).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (autonomous): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~RagSpaceOpsToolsTests|FullyQualifiedName~SpaceOpsAIFunctionsTests"` (and any nearby affected sample tests if present).
- Ask before running broader/full suite.
- Manual smoke (human-run, needs model + ollama): `dotnet run --project samples/NivaraChat -- --rag-space --ollama --docs-dir docs --embedder minilm --top-k 5 --text "which chunks look like outliers?"` (and an in-scope query). Not run by agent without confirmation.

## Planned commits

1. `docs: plan rag-space SpaceOps AI functions mode in TODO.md`
2. `feat: expose RagIndex frame/embed accessors for SpaceOps tools` (RagSearch.cs)
3. `feat: add corpus-bound SpaceOps MEAI tools for RAG index` (RagSpaceOpsTools.cs + tests)
4. `feat: add NivaraChat --rag-space mode and CLI wiring` (RagSpaceMode + NivaraChatCli + Program + README)
5. `docs: remove TODO.md — plan executed` (after G2 review clears)

(Adjust if a step splits naturally; keep one logical change per commit.)

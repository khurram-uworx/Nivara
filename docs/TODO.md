# SpaceOps follow-ups (same PR)

## GitHub issues log

- [ ] (none yet — record any deferred work/follow-up discovered during execution here immediately via `gh issue create --repo khurram-uworx/Nivara`)

## Problem

PR #1967 adds `--rag-space` (Ollama-orchestrated) and corpus-bound SpaceOps MEAI tools over a frame-backed RAG index. Two gaps remain: (1) no fully-local (no Ollama) agent-loop smoke path for the same tools, and (2) SpaceOps tools require the frame store so the MEVD `--store inmemory` path cannot be inspected with SpaceOps.

## Proposed changes

1. **Local `--qwen tools-space` submode (no Ollama)**
   - Extend Qwen arg parsing/help to accept `tools-space` and RAG index args (`--docs-dir --embedder --embedder-model-dir --model-dir --top-k --acl-group --store --index --rebuild --no-cache --batch-size --chunk-size`).
   - Add `RunToolsSpace` that builds `RagIndex` (reusing existing pipeline/embedder), creates corpus-bound `RagSpaceOpsTools`, and runs the existing Qwen native tool loop (`FunctionInvokingChatClient`, cap 3) — same pattern as `tools-nivara`.
   - Works in both CPU and Silk Qwen execution paths (tool set is independent of Qwen backend; embedding uses ctx.UseSilk as today).
   - Validates: requires frame-backed index for SpaceOps (clear error for inmemory).

2. **MEVD/inmemory -> SpaceOps one-line path**
   - Make `RagIndex` retain the `NivaraFrame` (and chunks/embeddings) even when `--store inmemory` is selected (frame is needed for SpaceOps geometry; MEVD collection remains the retrieval backend).
   - Add `RagIndex.CreateSpaceOpsTools(int defaultTopN = 5)` convenience returning `RagSpaceOpsTools.CreateAll(...)`.
   - Relax `--rag-space` / `tools-space` frame-store rejection to allow inmemory (frame is retained). Keep fail-loud when frame is genuinely unavailable.
   - Update README/CLI help text.

3. **Tests**
   - Extend `RagSpaceOpsToolsTests` for `RagIndex.CreateSpaceOpsTools`/frame-retained path where practical (or direct frame+chunks path).
   - Update `NivaraChatCliArgumentTests` / Qwen arg validation tests for new accepted args/mode.

## Grounding (G1)

- MEAI AIFunctionFactory + function invocation is the same idiom used by `--qwen tools-nivara` and `--tools`.
- MEVD is the vector-store abstraction; SpaceOps operates on vectors the caller already has (docs/DECISION-MODELS.md). Retaining the frame alongside an MEVD inmemory collection composes both without replacing MEVD search.
- Codebase: `QwenMode.cs` (tools-nivara/weather), `RagIndex.BuildAsync`, `RagSpaceOpsTools`, `NivaraChatCli`.

## Blast radius

- `samples/Nivara.Samples/Chat/Helpers/RagSearch.cs` — retain frame for inmemory; add convenience method.
- `samples/NivaraChat/Qwen/QwenMode.cs` (+ QwenOptions) — new submode/args.
- `samples/NivaraChat/Modes/RagSpaceMode.cs`, `samples/NivaraChat/NivaraChatCli.cs`, README/help — relax inmemory rejection / document.
- Tests in `tests/Nivara.Tests`.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests for RagSpaceOpsTools + NivaraChat CLI arg tests.
- Manual smoke: `--qwen tools-space` with local minilm + docs/adr (no Ollama).

## Planned commits

1. `docs: plan rag-space follow-ups in TODO.md`
2. `feat: retain RAG frame for SpaceOps when using inmemory store`
3. `feat: add --qwen tools-space local SpaceOps tool loop`
4. `test: cover rag-space inmemory and qwen tools-space args`
5. `docs: remove TODO.md — plan executed`

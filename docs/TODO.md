# Plan: #1712 docs parity sweep for EmbeddingGemma2 (MiniLM-first leftovers)

## Problem

Issue #1712 (milestone 1.5.7): user-facing docs present MiniLM as the embedding example/model in many places, but EmbeddingGemma2 is already implemented (CPU + Silk session/runner/tokenizer in `src/Nivara.Extensions/AI` and `src/Nivara.Extensions/Silk`, `Nivara.Samples.EmbeddingGemma2Embedder`, `ChatEmbedderFactory` support for `minilm|embeddinggemma2`, NivaraInference `embeddinggemma2` mode, GPU parity tests). Docs lag the code and can imply MiniLM is the only supported embedder.

## Scope / coordination boundaries

- **In scope:** doc prose/parity updates listed in #1712.
- **Out of scope (do not duplicate):** NivaraInference CLI support-matrix/test/release-runner wiring (inference-matrix/benchmark issue); NivaraChat RagSearch/MultiViewIndex code refactor (RAG/MultiView issue). Prose updates in those READMEs are allowed only where they do not conflict with those issues.
- **Evidence boundary:** #1703 owns real-checkpoint parity/perf evidence artifact. Reference existing evidence (`release/vCurrent/embeddinggemma2-inference.md`) where appropriate; do not invent numbers.
- **Historical content:** keep blog posts / historical benchmark narratives accurate; do not rewrite history except clearly misleading labels.

## Task 1 classification (decision gate)

| File | Classification | Action |
| --- | --- | --- |
| `README.md` | must update for parity | Add EmbeddingGemma2 alongside MiniLM embedder/inference mention in samples roster. |
| `GETTING-STARTED.md` | must update for parity | Mention EmbeddingGemma2 alongside MiniLM inference pipeline. |
| `samples/README.md` | must update for parity | Mention EmbeddingGemma2 in NivaraInference/NivaraChat descriptions where embedding is described. |
| `samples/NivaraInference/README.md` | mixed | Update intro/model-family/weights/quick-start/benchmark examples to include embeddinggemma2 where natural; avoid touching support-matrix/release-command wiring owned by inference-matrix issue (verify no conflict). |
| `docs/EMBEDDINGS.md` | must update for parity | Add EmbeddingGemma2 section/example (CPU/Silk/MEAI generator, 768-dim/profile notes) or make examples model-generic; keep MiniLM example valid. |
| `docs/RAG.md` | must update for parity | Make basic RAG/multiview text not MiniLM-only where Gemma is supported; call out model-specific limits accurately. |
| `docs/SILK-PARITY.md` | must update for parity | Add `embeddinggemma2` to CLI mode parity/library rows/RAG row as supported; keep evidence references factual. |
| `docs/SILK-PARITY-EVIDENCE.md` | must update for parity | Add Gemma evidence reference (#1703 / `release/vCurrent/embeddinggemma2-inference.md`) or mark TBD explicitly where needed. |
| `samples/NivaraChat/README.md` | mixed / defer-sensitive | Update embedder selection / RAG / multiview prose to mention `--embedder embeddinggemma2` where already supported by factory/CLI; avoid RAG/MultiView code-refactor claims. |
| `docs/ACCELERATION.md` | model-specific (mostly) | Keep MiniLM/DistilBERT perf numbers; only touch if it claims MiniLM is the only embedder. |
| `docs/BFLOAT16.md`, `docs/HALF-F16.md` | model-specific | Leave unless misleading; they document precision behavior for specific models. |
| `docs/DISTELBERT.md` | model-specific | Leave (about DistilBERT/MiniLM family). |
| `docs/LAYA.md` | model-specific | Leave. |
| `docs/DECISION-MODELS.md`, `docs/SILK.md`, `docs/SAFETENSORS.md`, `docs/plan/VDM.md` | already mention Gemma / mixed | Review for stale MiniLM-only phrasing; minimal edits only. |
| `docs/blog/*`, `CHANGELOG.md`, `docs/ROADMAP-SUGGESTION.md`, `release/*` | historical/release evidence | Leave (historical). |

## Proposed changes

1. **README.md** — add EmbeddingGemma2 to the samples/inference roster sentence (next to MiniLM inference pipeline) so top-level readers discover it.
2. **GETTING-STARTED.md** — same parity mention.
3. **samples/README.md** — mention EmbeddingGemma2 in NivaraInference and/or NivaraChat sample descriptions.
4. **samples/NivaraInference/README.md** — add `embeddinggemma2` to front model list, download/weights, quick-start run/benchmark examples, and any summary text that lists MiniLM but omits Gemma; keep commands factual (`embeddinggemma2 [--silk] [benchmark]`).
5. **docs/EMBEDDINGS.md** — add EmbeddingGemma2 subsection/example showing `EmbeddingGemma2Embedder` / `ChatEmbedderFactory` / Silk option and 768-dim/profile differences; keep MiniLM example valid.
6. **docs/RAG.md** — make "Basic RAG" / multiview wording model-generic where appropriate ("MiniLM/Gemma embedder" or "selected embedder") while keeping MiniLM-specific dimension/behavior notes accurate.
7. **docs/SILK-PARITY.md** — add `embeddinggemma2` row in CLI mode parity table and mention in library/RAG rows where supported.
8. **docs/SILK-PARITY-EVIDENCE.md** — add embeddinggemma2 evidence reference to `release/vCurrent/embeddinggemma2-inference.md` (#1703) and note CPU-vs-Silk parity gate.
9. **samples/NivaraChat/README.md** — update embedder selection / RAG / multiview prose to mention `--embedder embeddinggemma2` where already supported by factory/CLI; avoid code-refactor territory.
10. **Consistency pass** — rg over touched docs; confirm remaining MiniLM-only mentions are intentional.

## Blast radius

- **Files/components:** docs and sample READMEs only (listed above). No `src/` or `tests/` code changes expected.
- **Symbols:** none changed; references only to existing public/sample symbols (`EmbeddingGemma2Embedder`, `ChatEmbedderFactory`, `SilkEmbeddingGemma2Session`, NivaraInference `embeddinggemma2` mode).
- **Downstream risk:** documentation-only. Risk is stale/misleading claims or conflicts with in-flight doc issues. Mitigated by scope boundaries and consistency rg pass.
- **Tests/gates:** docs snippet gate / docs coverage tests (`FullyQualifiedName~Nivara.Tests.Docs`) may be affected if fenced C# blocks are added/changed. `DocsCoveragePins` only changes if doc files/citations are added/removed — not expected.

## Verification

- `git diff --stat` / review each touched doc for accidental historical rewrites.
- `rg -n "MiniLM|minilm|EmbeddingGemma|embeddinggemma" README.md GETTING-STARTED.md samples/README.md docs/EMBEDDINGS.md docs/RAG.md docs/SILK-PARITY.md docs/SILK-PARITY-EVIDENCE.md samples/NivaraChat/README.md samples/NivaraInference/README.md` (consistency pass; confirm remaining MiniLM-only mentions intentional).
- Ask before running long tests. Before PR: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` and `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (per AGENTS.md pre-PR docs rule). Record result.
- Review DocsCoveragePins: no new docs files/citations expected => no pin change; confirm explicitly.

## Planned commits

1. `docs: plan #1712 Gemma embedding docs parity sweep`
2. `docs: add EmbeddingGemma2 to top-level and sample entrypoints`
3. `docs: update embedding, RAG, and Silk parity docs for EmbeddingGemma2`
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

(If a DocsCoveragePins adjustment is needed, add a focused commit before removal.)

## GitHub issues log

- [ ] #1712 — this plan (existing issue).

Deferred work/concerns discovered during execution: create issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record here (do not wait until end of plan).

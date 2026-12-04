# Plan: #1665 namespace/path cleanup for promoted sample helpers

## Problem

Waves 1-6 of the CLI-reference removal refactor (#1618, #1619, #1620, #1625, #1635, #1636, #1637) transferred compile ownership to `Nivara.Samples` via linked `Compile` items and kept source paths/namespaces stable to avoid citation/doc churn. The result works, but physical file locations now lie about ownership (files live under `NivaraChat`/`NivaraClassifier`/`NivaraInference` while `Nivara.Samples` compiles them), and the `.csproj` link/remove dance is easy to misread.

Issue: #1665 (optional follow-up). No behavior change intended.

## Decision (flagged for G1 / human confirmation)

**Default (recommended, low risk): path cleanup only; keep namespaces stable.**

- *Path cleanup*: move promoted source files physically under `samples/Nivara.Samples/` so compile ownership and physical location agree. Remove the now-unneeded cross-project `<Compile Include ... Link ...>` items from `Nivara.Samples.csproj` and the matching `<Compile Remove ...>` entries from the CLI sample projects. This eliminates the link/remove dance.
- *Namespace cleanup*: **keep existing namespaces** (`NivaraChat.Helpers`, `NivaraChat.Modes`, `NivaraChat.Qwen`, `NivaraChat.Shared`, `NivaraChat.Transformer`, `NivaraClassifier`, `NivaraInference`). Rationale: the wave precedent already moved 3 NivaraInference files to `samples/Nivara.Samples/Inference/` while keeping the `NivaraInference` namespace; renaming namespaces would touch many `using` directives/call sites across samples + docs with no behavior benefit and higher regression risk. The issue lists namespace/path cleanup as optional; this plan treats "namespace cleanup" as "no misleading namespace/location mismatch introduced by this move" (namespaces remain the original logical names, which is already the established convention for the NivaraInference files).

**If the human wants namespace renames too** (e.g. `NivaraInference` -> `Nivara.Samples.Inference`, or `NivaraChat.Helpers` -> something under `Nivara.Samples`), stop and confirm the target naming scheme before executing; that is a higher-blast-radius follow-up.

## Proposed changes (path-only, namespace-stable)

### Target layout (physical files move under Nivara.Samples)

Mirror the original logical grouping under `samples/Nivara.Samples/` (consistent with existing `Inference/` folder):

- `samples/NivaraChat/Modes/ModeContext.cs` -> `samples/Nivara.Samples/NivaraChat/Modes/ModeContext.cs`
- `samples/NivaraChat/Helpers/*.cs` (promoted set = all except `WriterCriticLoop.cs`, `FeedbackCollector.cs`) -> `samples/Nivara.Samples/NivaraChat/Helpers/*.cs`
- `samples/NivaraChat/Transformer/{BatchedTransformer.cs,PositionEncoding.cs,TransformerKVCache.cs}` -> `samples/Nivara.Samples/NivaraChat/Transformer/...`
- `samples/NivaraChat/Qwen/{QwenChatClient.cs,QwenSampleTools.cs,QwenToolCallParser.cs}` -> `samples/Nivara.Samples/NivaraChat/Qwen/...`
- `samples/NivaraChat/Shared/{CausalLmChatClientBase.cs,CausalLmGenerator.cs,CausalLmOps.cs,TokenizePrefixCache.cs,TokenSampling.cs}` -> `samples/Nivara.Samples/NivaraChat/Shared/...`
- `samples/NivaraClassifier/BenchStats.cs` -> `samples/Nivara.Samples/NivaraClassifier/BenchStats.cs`
- `samples/NivaraInference/QwenTooling.cs` -> `samples/Nivara.Samples/Inference/QwenTooling.cs` (joins existing QwenHelpers/QwenToolLoop/NivaraTypeSafeLayaMapping)

Files that remain in their original CLI projects (not promoted / intentionally local):
- `samples/NivaraChat/Helpers/WriterCriticLoop.cs` (stays; NivaraChat keeps compiling it)
- `samples/NivaraChat/Helpers/FeedbackCollector.cs` (stays)
- all other NivaraChat Modes/Executors/Transformer/Qwen/Shared files not listed above (stay)
- all other NivaraClassifier files (Benchmark.cs, DataGenerator.cs, Program.cs, etc.)
- all other NivaraInference files (Program.cs, Qwen.cs, NivaraTypeSafeClient.cs, etc.)

### Project file updates

- `samples/Nivara.Samples/Nivara.Samples.csproj`: remove the linked `<Compile Include="..\NivaraChat\..." ...>` / `<Compile Include="..\NivaraClassifier\..." ...>` / `<Compile Include="..\NivaraInference\QwenTooling.cs" ...>` entries. The moved files will be picked up by SDK-style default globbing under `samples/Nivara.Samples/`.
- `samples/NivaraChat/NivaraChat.csproj`: remove stale `<Compile Remove ...>` entries for files that no longer exist under NivaraChat; keep only the real local-only compile shape (`Helpers\WriterCriticLoop.cs`, `Helpers\FeedbackCollector.cs` remain; no need to remove files that are gone, but clean up the dead Remove entries for clarity).
- `samples/NivaraClassifier/NivaraClassifier.csproj`: remove `<Compile Remove="BenchStats.cs" />` (file no longer there).
- `samples/NivaraInference/NivaraInference.csproj`: remove `<Compile Remove="QwenTooling.cs" />` (file no longer there).

### Docs/citations/reference updates

- Update symbol-anchored doc citations that point at old physical paths for moved files (e.g. `samples/NivaraChat/Helpers/...` -> `samples/Nivara.Samples/NivaraChat/Helpers/...`, `samples/NivaraClassifier/BenchStats.cs` -> `samples/Nivara.Samples/NivaraClassifier/BenchStats.cs`, `samples/NivaraInference/QwenTooling.cs` -> `samples/Nivara.Samples/Inference/QwenTooling.cs`).
- Update any doc prose that names old physical paths (if any). Namespaces stay the same, so namespace-sensitive prose should not need changes.
- Recalculate `DocsCoveragePins` only if citation counts / cited-document counts / code-citation counts change (G1/G2 rule: count changes require explicit arithmetic).

### What NOT to change

- No namespace renames.
- No behavior changes.
- No changes to `src/` public API.
- No new compile-time reference from `Nivara.Tests` to CLI projects (and no existing one to add back).
- Do not touch unrelated untracked/local files (`samples/data/compare_minilm_embeddings_cs.bin` is present in worktree and unrelated).

## Blast radius

- **Files moved (physical only, content unchanged):** 1 (ModeContext) + 110 helper .cs files (all Helpers except 2) + 3 Transformer + 3 Qwen + 5 Shared + 1 BenchStats + 1 QwenTooling = 124 files moved.
- **Project files edited:** `samples/Nivara.Samples/Nivara.Samples.csproj`, `samples/NivaraChat/NivaraChat.csproj`, `samples/NivaraClassifier/NivaraClassifier.csproj`, `samples/NivaraInference/NivaraInference.csproj`.
- **Code consumers of moved types:** unchanged by path-only move because namespaces and assembly ownership (Nivara.Samples) remain the same; `InternalsVisibleTo` already covers NivaraChat/NivaraInference/NivaraClassifier/Nivara.Tests/Nivara.PerformanceTests.
- **Docs likely affected (path citations/prose):** grep shows `NivaraChat.Helpers` references in docs (`docs/RAG.md`, `docs/SILK.md`, `docs/EMBEDDINGS.md`, `docs/METRICS.md`, `docs/blog/rag/*`) and possibly other docs citing moved file paths. Must re-scan citations.
- **Tests:** no test source should need changes for a path-only move; but docs/snippet/coverage gates may need pin updates if citation counts change.
- **Risk:** low-medium mechanical risk (missed csproj cleanup or missed doc citation path) caught by build + docs gates. No runtime behavior change.

## Planned commits

1. `docs: plan #1665 sample-helper path cleanup in TODO.md` (this plan)
2. `refactor: move promoted NivaraChat sample sources under Nivara.Samples` (move files + update Nivara.Samples/NivaraChat csproj links/removes)
3. `refactor: move promoted classifier/inference sample sources under Nivara.Samples` (BenchStats + QwenTooling moves + csproj cleanup)
4. `docs: update citations/paths for promoted sample source moves` (if needed; includes DocsCoveragePins arithmetic if counts changed)
5. `docs: remove TODO.md — plan executed` (only after G2 passes)

(Commits 2/3 may be combined if small/clean; keep one logical change per commit.)

## Verification steps

- `dotnet build Nivara.slnx -c Release` (after moves)
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Samples|FullyQualifiedName~Qwen|FullyQualifiedName~Inference"`
- If docs/citations changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Confirm no compile-time ProjectReference from `Nivara.Tests` to NivaraChat/NivaraClassifier/NivaraInference (structural invariant).

## GitHub issues log

- (none yet) — create issues immediately if deferred work/concerns are discovered during execution.

## G1 grounding notes (to complete after plan commit)

- [ ] Confirm Nivara.Samples SDK-style default Compile glob behavior means moved-in files are compiled automatically (so links must be removed, not just files moved).
- [ ] Confirm no doc citations reference moved file paths (or list them).
- [ ] Confirm QwenTooling is only the file/name used by csproj; types inside are `QwenChatTemplate`/`QwenToolParser` (namespace `NivaraInference`) — no type/name rename needed.
- [ ] Confirm NivaraChat remaining local helpers (WriterCriticLoop, FeedbackCollector) stay in NivaraChat and are not in the promoted set.
- [ ] Reconfirm `Nivara.Tests` has no compile-time project refs to CLI sample projects.

## G2 pre-deletion review (before removing TODO)

- [ ] (a) Branch work as a whole: re-read #1665, confirm root cause/goal met (physical ownership/location aligned, links cleaned up), no unrelated changes, no duplicate compile ownership.
- [ ] (b) Against this TODO: every item above mapped to landed work / verified result.
- [ ] DocsCoveragePins reviewed/revised if required.
- [ ] Formatting + build + targeted tests + docs gates (as applicable) green.

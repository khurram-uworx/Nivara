# Plan: #1665 namespace/path cleanup for promoted sample helpers

## Problem

Waves 1-6 of the CLI-reference removal refactor (#1618, #1619, #1620, #1625, #1635, #1636, #1637) transferred compile ownership to `Nivara.Samples` via linked `Compile` items and kept source paths/namespaces stable to avoid citation/doc churn. The result works, but physical file locations now lie about ownership (files live under `NivaraChat`/`NivaraClassifier`/`NivaraInference` while `Nivara.Samples` compiles them), and the `.csproj` link/remove dance is easy to misread.

Issue: #1665 (optional follow-up). No behavior change intended.

## Decision (resolved by human at G1)

**Chosen: path + namespace rename (complete cleanup).** Human confirmed: "Path + namespace rename please; lets do the complete and fine job once and for all."

- *Path cleanup*: move promoted source files physically under `samples/Nivara.Samples/` so compile ownership and physical location agree. Remove the now-unneeded cross-project `<Compile Include ... Link ...>` items from `Nivara.Samples.csproj` and the matching `<Compile Remove ...>` entries from the CLI sample projects.
- *Namespace cleanup*: rename namespaces to match the Nivara.Samples ownership/location:

| Old namespace | New namespace | New folder |
|---|---|---|
| `NivaraChat.Helpers` | `Nivara.Samples.Chat.Helpers` | `samples/Nivara.Samples/Chat/Helpers/` |
| `NivaraChat.Modes` (ModeContext only) | `Nivara.Samples.Chat.Modes` | `samples/Nivara.Samples/Chat/Modes/` |
| `NivaraChat.Qwen` | `Nivara.Samples.Chat.Qwen` | `samples/Nivara.Samples/Chat/Qwen/` |
| `NivaraChat.Shared` | `Nivara.Samples.Chat.Shared` | `samples/Nivara.Samples/Chat/Shared/` |
| `NivaraChat.Transformer` | `Nivara.Samples.Chat.Transformer` | `samples/Nivara.Samples/Chat/Transformer/` |
| `NivaraClassifier` (BenchStats only) | `Nivara.Samples.Classification` | `samples/Nivara.Samples/Classification/` |
| `NivaraInference` | `Nivara.Samples.Inference` | `samples/Nivara.Samples/Inference/` (existing folder; includes QwenTooling.cs move-in) |

Notes: NivaraChat files that remain in the NivaraChat project keep their existing `NivaraChat.*` namespaces; they will gain `using Nivara.Samples.Chat.*` as needed. Existing `Nivara.Samples.Inference/*` files (QwenHelpers/QwenToolLoop/NivaraTypeSafeLayaMapping) also get namespace rename (namespace currently `NivaraInference`).

## Proposed changes (path + namespace rename)

### Target layout (physical files move under Nivara.Samples)

- `samples/NivaraChat/Modes/ModeContext.cs` -> `samples/Nivara.Samples/Chat/Modes/ModeContext.cs` (namespace `Nivara.Samples.Chat.Modes`)
- `samples/NivaraChat/Helpers/*.cs` (promoted set = all except `WriterCriticLoop.cs`, `FeedbackCollector.cs`) -> `samples/Nivara.Samples/Chat/Helpers/*.cs` (namespace `Nivara.Samples.Chat.Helpers`)
- `samples/NivaraChat/Transformer/{BatchedTransformer.cs,PositionEncoding.cs,TransformerKVCache.cs}` -> `samples/Nivara.Samples/Chat/Transformer/...` (`Nivara.Samples.Chat.Transformer`)
- `samples/NivaraChat/Qwen/{QwenChatClient.cs,QwenSampleTools.cs,QwenToolCallParser.cs}` -> `samples/Nivara.Samples/Chat/Qwen/...` (`Nivara.Samples.Chat.Qwen`)
- `samples/NivaraChat/Shared/{CausalLmChatClientBase.cs,CausalLmGenerator.cs,CausalLmOps.cs,TokenizePrefixCache.cs,TokenSampling.cs}` -> `samples/Nivara.Samples/Chat/Shared/...` (`Nivara.Samples.Chat.Shared`)
- `samples/NivaraClassifier/BenchStats.cs` -> `samples/Nivara.Samples/Classification/BenchStats.cs` (`Nivara.Samples.Classification`)
- `samples/NivaraInference/QwenTooling.cs` -> `samples/Nivara.Samples/Inference/QwenTooling.cs` (`Nivara.Samples.Inference`)
- Existing in place but namespace-renamed: `samples/Nivara.Samples/Inference/{QwenHelpers.cs,QwenToolLoop.cs,NivaraTypeSafeLayaMapping.cs}` (`NivaraInference` -> `Nivara.Samples.Inference`)

Files that remain in their original CLI projects (not promoted / intentionally local, namespaces unchanged):
- `samples/NivaraChat/Helpers/WriterCriticLoop.cs`, `samples/NivaraChat/Helpers/FeedbackCollector.cs`
- all other NivaraChat Modes/Executors/Transformer/Qwen/Shared files not listed above
- all other NivaraClassifier files (Benchmark.cs, DataGenerator.cs, Program.cs, etc.)
- all other NivaraInference files (Program.cs, Qwen.cs, NivaraTypeSafeClient.cs, etc.)

### Namespace/reference updates

- Update `namespace` declarations in all moved/renamed files.
- Update `using` directives / fully-qualified names in consumers across `samples/` and `tests/` (NivaraChat remaining files, NivaraClassifier, NivaraInference, Nivara.Tests, Nivara.Samples internal cross-refs).
- Keep namespaces of non-promoted NivaraChat/NivaraClassifier/NivaraInference files as-is.

### Project file updates

- `samples/Nivara.Samples/Nivara.Samples.csproj`: remove cross-project linked `<Compile Include ...>` entries (SDK-style default glob will pick up moved files).
- `samples/NivaraChat/NivaraChat.csproj`: remove stale `<Compile Remove ...>` entries for files no longer under NivaraChat.
- `samples/NivaraClassifier/NivaraClassifier.csproj`: remove `<Compile Remove="BenchStats.cs" />`.
- `samples/NivaraInference/NivaraInference.csproj`: remove `<Compile Remove="QwenTooling.cs" />`.

### Docs/citations/reference updates

- Update symbol-anchored doc citations to new physical paths and new fully-qualified symbol names where namespace changed.
- Update doc prose mentioning old namespaces/paths where applicable.
- Recalculate `DocsCoveragePins` only if citation counts / cited-document counts / code-citation counts change (explicit arithmetic required).

### What NOT to change

- No behavior changes.
- No changes to `src/` public API.
- No new compile-time reference from `Nivara.Tests` to CLI projects.
- Do not touch unrelated untracked/local files (`samples/data/compare_minilm_embeddings_cs.bin` is present in worktree and unrelated).

## Blast radius

- **Files moved/renamed:** 1 (ModeContext) + 110 helper .cs files (all Helpers except 2) + 3 Transformer + 3 Qwen + 5 Shared + 1 BenchStats + 1 QwenTooling = 124 files moved; plus 3 existing Nivara.Samples/Inference files namespace-renamed in place.
- **Project files edited:** `samples/Nivara.Samples/Nivara.Samples.csproj`, `samples/NivaraChat/NivaraChat.csproj`, `samples/NivaraClassifier/NivaraClassifier.csproj`, `samples/NivaraInference/NivaraInference.csproj`.
- **Code consumers to update (namespace/using changes):** NivaraChat remaining sources that referenced promoted `NivaraChat.Helpers/Qwen/Shared/Transformer/Modes` types; NivaraClassifier/Benchmark+DataGenerator if referencing BenchStats namespace; NivaraInference sources (`Qwen.cs`, `NivaraTypeSafeClient.cs`, etc.) referencing `NivaraInference.*`; Nivara.Samples internal refs; tests under `tests/Nivara.Tests` referencing old namespaces/paths. Assembly ownership remains Nivara.Samples; `InternalsVisibleTo` already covers NivaraChat/NivaraInference/NivaraClassifier/Nivara.Tests/Nivara.PerformanceTests.
- **Docs affected (paths + namespaces):** `docs/RAG.md`, `docs/EMBEDDINGS.md`, `docs/SILK.md`, `docs/SILK-PARITY.md`, `docs/QWEN.md`, `docs/METRICS.md`, `docs/blog/rag/*` (path citations and/or namespace prose). Must rescan.
- **Risk:** medium mechanical risk (missed using/qualified-name/citation update) caught by build + tests + docs gates. No runtime behavior change intended.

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

# Plan: NivaraChat samples principal — fail loudly on wrong knobs (#924)

## Problem

Issue #924 proposes auto-falling back to CPU when Silk/OpenCL is unavailable. That conflicts with the Nivara samples principal already used by NivaraInference/NivaraFineTuning: expose knobs, but if the user selects a wrong/unsupported knob fail loudly (no silent widen/fallback/ignore). NivaraChat currently has inconsistent validation and silent `--silk` fallback.

## Decision (resolved by user direction)

- Do **not** implement #924's auto-fallback. `--silk` is an explicit knob: when selected and Silk/OpenCL is unavailable (or the selected mode/path cannot honor it), fail loudly with an actionable message. CPU is used only when `--silk` is not selected.
- "Wrong knob" = unknown mode/flag, flag not applicable to selected mode, missing required flag, invalid enum/range value, or unsupported combination. Error must be clear and non-zero exit.

## Proposed changes

1. **README (`samples/NivaraChat/README.md`)**
   - Add `Philosophy / Overview` and `Argument validation` sections mirroring NivaraInference/NivaraFineTuning.
   - State no-silent-fallback/ignore rule; document `--silk` semantics; document exit-1 validation.
   - Add authoritative mode/knob support matrix (grouped by mode families) + note that tests enforce it.

2. **Central CLI validation (`samples/NivaraChat/Program.cs` + small validator/helper)**
   - Reject unknown mode => stderr error + usage + exit 1.
   - Reject unknown flags/typos => error + exit 1.
   - Reject flags not applicable to selected mode (wrong knob).
   - Validate required flags per mode (`--ollama` for handoff/tools/critic/online-learning/rag-eval; `--embedder` required for --embed/--intent as documented; existing embedder defaults for RAG modes preserved).
   - Validate value domains/ranges: `--store frame|inmemory`, `--top-k>0`, `--chunk-size>0`, `--batch-size>0`, `--threshold 0..1`, `--runs>=1`, `--temperature>=0`, `--epochs>=1`, `--lr>0`, `--weight-decay>=0`, `--patience>=0`, `--candidates>=0`, `--seed` int, `--train-queries>=0`, `--max-queries/max-examples>=0`, `--head-epochs>=0`, `--head-lr>=0`, `--update-batch>=0`, `--gate/loss/labels/regenerate` allowed values.
   - Reject conflicting toggles where ambiguous (`--rebuild` + `--no-cache`).
   - Normalize required-option failures to loud non-zero exit (replace "print Error and return").

3. **Silk fail-loudly (no silent fallback)**
   - `samples/Nivara.Samples/Chat/Helpers/SilkTextClassifier.cs` / `SilkTokenClassifier.cs`: add throwing `Create(...)` (or make TryCreate path used by explicit knob throw) with actionable message; keep no silent CPU fallback when `--silk` selected.
   - Update call sites: `Modes/AgentsMode.cs, HandoffMode.cs, ToolsMode.cs, CriticMode.cs, IntentMode.cs, OnlineLearningMode.cs, WorkflowMode.cs, Qwen/QwenMode.cs` to use throwing create when `ctx.UseSilk` is true.
   - Audit/fix `Modes/RagAdaptiveEvalMode.cs` (currently reports "cpu (silk unavailable)" / fallback messaging) to follow principal; fail loudly when `--silk` requested but unavailable.
   - Keep `MiniLMEmbedder.CreateSilk` hard-fail; improve message only if needed. Do not add auto-fallback (resolves #924 by opposite decision).

4. **Sub-CLIs (`--smollm`, `--qwen`, `--tinyshakespeare`)**
   - Validate unknown flags/submodes and invalid values; reject wrong knobs loudly with exit 1.
   - Keep `--help` behavior.

5. **Tests**
   - Add `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs` mirroring Inference/FineTuning tests.
   - Cover unknown mode/flag, wrong-flag-for-mode, missing required `--ollama`/`--embedder`, invalid enums/ranges, conflicting toggles, and the `--silk` fail-loudly contract (validator-level, no GPU dependency).

6. **Docs coverage pins**
   - If README/matrix changes affect docs coverage counts/pins, update `DocsCoveragePins`/tests per AGENTS.md.

## Blast radius

- `samples/NivaraChat/Program.cs` (CLI parsing/dispatch/exit behavior) - all CLI entry.
- `samples/NivaraChat/Modes/*.cs` + `Qwen/QwenMode.cs` + `SmolLM/SmollmMode.cs` + `Transformer/TransformerMode.cs` (arg validation / silk selection / required-flag handling).
- `samples/Nivara.Samples/Chat/Helpers/SilkTextClassifier.cs`, `SilkTokenClassifier.cs` (silk creation contract) - used by NivaraChat modes/Qwen.
- `samples/Nivara.Samples/MiniLMEmbedder.cs` / `ChatEmbedderFactory.cs` / `samples/NivaraChat/Helpers/EmbedderFactory.cs` (embedder knob validation; already mostly loud).
- `samples/NivaraChat/README.md` (docs/matrix).
- Tests: new `tests/Nivara.Tests/NivaraChat/NivaraChatCliArgumentTests.cs`; possible existing tests unaffected (only LoraAdapterLoaderTests in NivaraChat test folder).
- No src/Nivara core runtime behavior changes expected; sample + sample-helper surface only.

## Verification

- Ask before running tests (AGENTS.md).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before push).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~NivaraChatCliArgumentTests|FullyQualifiedName~ChatEmbedderFactoryTests|FullyQualifiedName~LoraAdapterLoaderTests"`.
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Build sample: `dotnet build samples/NivaraChat/NivaraChat.csproj -c Release`.

## Planned commits

1. `docs: plan NivaraChat fail-loudly knob validation (#924)`
2. `docs: add NivaraChat samples principal and knob matrix`
3. `feat: validate NivaraChat CLI knobs and fail loudly`
4. `fix: fail loudly when --silk is unavailable (#924)`
5. `test: cover NivaraChat CLI argument validation`
6. (if needed) docs/pin fixes
7. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #924 — auto-fallback to CPU when Silk unavailable (this work resolves by enforcing fail-loudly principal; do not auto-fallback)

## Grounding / G1 notes

- Ground against existing in-repo principal: `samples/NivaraInference/README.md` + `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`; `samples/NivaraFineTuning/README.md` + `tests/Nivara.Tests/FineTuning/FineTuningCliArgumentTests.cs`.
- Use code-memory MCP for symbol/relationship navigation before edits.
- If grounding reveals a mode/knob semantic that needs a product decision beyond the #924 direction already given, stop and ask.

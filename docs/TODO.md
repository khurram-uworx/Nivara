# Issue #1857 — NivaraChat support-matrix + CI contract gate

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issues here immediately when discovered)

## Problem

Issue #1857 (`khurram-uworx/Nivara`, milestone 1.5.8): NivaraChat must have the same enforceable CPU/Silk mode+knob contract as NivaraInference/NivaraFineTuning.

Source-verified gap (issue):
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` enforces NivaraInference/FineTuning support-matrix/README/contract alignment (CI-safe, no OpenCL/model files).
- NivaraChat has no equivalent support-matrix/contract gate; mode/knob handling is ad hoc (`samples/NivaraChat/Program.cs`, `SmolLM/SmollmMode.cs`, `Qwen/QwenMode.cs`).

Acceptance:
- Add a canonical NivaraChat support matrix (modes x device x knobs/precision/quant/flash-decode/adapter etc. as applicable).
- Add CI-safe contract tests that fail on drift between code/README/matrix (same pattern as Inference/FineTuning).
- Cover all Silk-advertised NivaraChat surfaces (RAG, SmolLM, Qwen, TinyShakespeare, Laya/adaptive paths as applicable).

## Grounding (G1) — codebase / pattern (no new .NET tensor API surface)

Reference pattern (read, code-memory mapped):
- `samples/NivaraInference/SupportMatrix.cs` (`SupportMatrix`: `ModelOrder`, `SupportedModes`/`SilkModes`-driven `ComputeEntries/Evaluate/ValidatePrecisionSelection/RenderMarkdown`; emits `### Precision/mode/device support matrix (authoritative)` markdown). `samples/NivaraInference/Program.cs` exposes `SupportedModes`/`SilkModes` and handles `matrix` arg before dispatch (`Console.Write(SupportMatrix.RenderMarkdown())`).
- `samples/NivaraFineTuning/SupportMatrix.cs` (`FtModes/DistilBertModes/ComputeEntries/Evaluate/RenderMarkdown`). `Program.cs` also supports `matrix`.
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` gates: parse source dicts/fields, compare to expected; run `dotnet <NivaraInference.dll> matrix` and assert README authoritative section == rendered markdown (normalized); assert FineTuning README section == `NivaraFineTuning.SupportMatrix.RenderMarkdown()`; assert `ComputeEntries()` encodes precision rules; assert `docs/SILK-PARITY.md` contains required tokens. Existing NivaraChat coverage is knob-token only (`NivaraChat_KnobContract_SourceTokensPresent`) + doc knob-section tokens; no NivaraChat mode/device matrix or README-matrix parity.
- `Nivara.Tests.csproj` references `NivaraFineTuning` project (so FineTuning `SupportMatrix` type callable) but not NivaraChat/NivaraInference; Inference gate uses built DLL `matrix` command + source parsing. NivaraChat is an exe sample; follow the DLL/source pattern (no new test-project reference needed).

NivaraChat current contract sources (ad hoc / to be made canonical):
- Main CLI: `samples/NivaraChat/Program.cs` (mode switch + `PrintUsage`; `--silk` parsed as `UseSilk`; mode list is the real dispatch). `samples/NivaraChat/NivaraChatCli.cs` (`Modes`/`BuildModes`, flag sets, `Validate/ValidateOrExit`; delegated modes `--tinyshakespeare/--smollm/--qwen` have `DelegatesArgs=true`; requires `--ollama` for handoff/tools/critic/intent/online-learning/rag-eval; requires `--embedder` for embed/intent; rejects unknown/wrong flags/values/conflicts; no CPU fallback rule stated in README and enforced by mode code paths).
- Sub-CLIs: `samples/NivaraChat/SmolLM/SmollmMode.cs` (`SmollmOptions`, submodes `chat|plain`, knobs: model-dir/max-new-tokens/temperature/top-p/seed/kv-cache/no-kv-cache/silk/precision(f32|bf16|fp16|native)/quantization(none|int8|int4)/flash-decode(on|off)+kv-chunk/adapter/merge-adapter/text/help; loud validation; fp16 rejected for CPU SmolLM generation and rejected on Silk; quant non-none requires --silk; flash-decode requires --silk/explicit rules). `samples/NivaraChat/Qwen/QwenMode.cs` (`QwenOptions`, submodes `tools-weather|tools-nivara|tools-space|chat|plain|ecommerce-extract|worklog`; knobs include silk/precision/quantization/flash-decode(+kv-chunk)/adapter/merge-adapter/kv-cache/temperature/top-p/seed/max-new-tokens plus RAG/tool/worklog/ecommerce-specific options; loud validation; ecommerce-extract requires --silk+adapter/merge-adapter+text; worklog rejects merge-adapter and sampling knobs; fp16 rejected; bf16 rejected on CPU non-silk path except Silk allows bf16/native/f32 per code). `samples/NivaraChat/Transformer/TransformerMode.cs` (`TransformerOptions`; options: n-embd/n-layer/block-size/n-head/epochs/batch-size/max-batch/max-seq/lr/beta1/beta2/vocab-size/seed/temperature/top-p/max-new-tokens/samples/data/prompt/text/save/load/no-di-demo/kv-cache/no-kv-cache/silk/help; uses SampleArgs parsing, no precision/quant/flash-decode/adapter knobs).
- Silk-advertised/actual surfaces (issue scope): RAG embedder/index modes (`--rag/--rag-adaptive/--rag-adaptive-eval/--rag-agent/--rag-multiview/--rag-eval/--rag-learn/--rag-space` + `--embed` uses Silk embedder), Laya/adaptive (`RagAdaptiveMode`/`RagAdaptiveEvalMode` Laya decision head/encoder + optional Silk head trainer/parity path, loud fail when --silk requested but unavailable), RAG learn fusion training on Silk (`RagLearnMode`), domain classifier/token-classifier/training/online-learning paths (`Agents/Workflow/Handoff/Tools/Critic/Intent/OnlineLearning/Training/IntentTrain` accept --silk in CLI and use Silk classifiers/trainers where wired), SmolLM/Qwen/TinyShakespeare sub-CLIs.
- Docs: `samples/NivaraChat/README.md` has manual "Mode/knob support (main CLI, authoritative)" table (not compared to code). `docs/SILK-PARITY.md` already contains NivaraChat knob rows/tokens (partially pinned by gate).

Grounding decision/risk check (G1): no new .NET API / tensor type usage; this is contract/matrix/test/docs alignment. No unresolved assumption requiring human decision identified: we will model support as "declared/supported" vs "rejected/not applicable" based on existing code/README behavior, not invent new behavior. Any ambiguous surface will be represented as N/A/rejected per current code and called out.

## Proposed changes

1. **Canonical matrix (code):** add `samples/NivaraChat/SupportMatrix.cs` (`namespace NivaraChat;`) with deterministic, source-of-truth support data + `RenderMarkdown()`:
   - Main CLI mode matrix (all non-delegated modes): mode, Silk (`--silk`) support/applicability, requires `--ollama`, requires `--embedder`, key knob groups (RAG/index, eval/learn, adaptive eval, threshold) as applicable, notes (e.g. Silk used for embedder/classifiers/Laya/training as applicable; no silent fallback). Backed by explicit mode lists matching `NivaraChatCli.BuildModes()`/`Program` dispatch.
   - Delegated sub-CLI matrix for Silk-advertised surfaces: `smollm` (`chat|plain`), `qwen` (`tools-weather|tools-nivara|tools-space|chat|plain|ecommerce-extract|worklog`), `tinyshakespeare` (default run) with device/knob applicability: `--silk`, `--precision` values/default, `--quantization`, `--flash-decode/--flash-decode-kv-chunk`, `--kv-cache/--no-kv-cache`, `--adapter/--merge-adapter`, and key mode-specific constraints (smollm fp16 reject CPU gen/Silk; qwen fp16 reject; qwen cpu bf16 reject; qwen ecommerce-extract requires silk+adapter+text; worklog constraints; tinyshakespeare has no precision/quant/flash-decode/adapter knobs but supports silk+kv-cache). Keep rules aligned to current code (no behavior change).
   - Laya/adaptive explicit rows/notes (rag-adaptive, rag-adaptive-eval) showing Silk covers embeddings + Laya encoder/head path / parity as applicable.
   - Render markdown with an authoritative heading (e.g. `### NivaraChat mode/knob support matrix (authoritative)`) and stable conventions/special-cases text.

2. **CLI hook for gate:** add `matrix` command handling in `samples/NivaraChat/Program.cs` before validation/dispatch (mirrors Inference) to print `SupportMatrix.RenderMarkdown()`.

3. **README alignment:** replace/anchor the manual matrix in `samples/NivaraChat/README.md` with the authoritative rendered matrix section (same heading/format as SupportMatrix) so gate can compare section-to-rendered markdown. Keep surrounding explanatory text, but remove drift-prone duplicate manual table.

4. **Docs alignment:** update `docs/SILK-PARITY.md` NivaraChat entries only as needed to match the canonical matrix (add/adjust explicit mode/surface tokens for RAG, SmolLM, Qwen, TinyShakespeare, Laya/adaptive). No behavior claims beyond code.

5. **CI-safe gate tests:** extend `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs` with NivaraChat assertions:
   - Parse NivaraChat source facts (main mode names from `NivaraChatCli.BuildModes()` / Program mode switch tokens; delegated submode lists / key knob tokens where stable) and compare to expected canonical sets.
   - Run `dotnet <NivaraChat.dll> matrix` (resolve via existing DLL resolver pattern) and assert README authoritative section equals rendered matrix (normalized), mirroring Inference.
   - Assert key Silk-advertised surface/knob/exception tokens present in README and/or SILK-PARITY (RAG, SmolLM, Qwen, TinyShakespeare, Laya/adaptive; precision/quant/flash-decode/adapter/kv-cache/no-fallback as applicable).
   - Keep tests CI-safe (no OpenCL, no model files).

6. **No behavior changes** to runtime mode handling except adding the `matrix` command output path.

## Blast radius

- `samples/NivaraChat/SupportMatrix.cs` (new): canonical contract data/rendering only.
- `samples/NivaraChat/Program.cs`: early `matrix` command branch before validation; no existing mode behavior changes.
- `samples/NivaraChat/README.md`: replace manual matrix section with authoritative rendered section.
- `docs/SILK-PARITY.md`: NivaraChat-related rows/tokens only (if needed).
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`: new/expanded NivaraChat contract assertions.
- Possible knock-on: README/doc snippet/coverage gates only if markdown fences/citations change (not expected). `DocsCoveragePins` unchanged unless doc file/citation counts change.

Risk: low runtime risk (matrix command + docs/tests). Main risk is drift/mismatch in declared matrix vs actual code; mitigated by source-parsed expectations and existing knob-contract tests.

## Verification (ask before running tests / long commands)

- `dotnet build Nivara.slnx -c Release` (after code changes).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkParityContractGateTests"` (ask before running).
- If docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; note this is the longer docs suite).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push/PR.
- No full `dotnet test` suite without explicit human confirmation.

## Planned commits

1. `docs: plan NivaraChat support-matrix contract gate in TODO.md` (this plan)
2. `feat: add canonical NivaraChat support matrix command` (SupportMatrix.cs + Program.cs matrix hook)
3. `docs: align NivaraChat README/SILK-PARITY with support matrix`
4. `test: gate NivaraChat support-matrix and knob contract drift` (SilkParityContractGateTests)
5. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## G1 status

- Codebase grounding: done (reference Inference/FineTuning pattern + NivaraChat CLI/sub-CLI/docs/gate surfaces via code-memory + source reads).
- Microsoft-learn MCP grounding: not applicable to new .NET API usage (no new BCL/tensor API; contract/docs/test alignment only).
- Decisions/red flags needing human input before implementation: none identified. If matrix wording exposes a real behavior ambiguity during implementation, stop and escalate.
# TODO: Silk parity matrix (#1556)

## Problem

Issue [#1556](https://github.com/khurram-uworx/Nivara/issues/1556) (`SILK-PARITY-01`, 1.5.5, high) asks for a single published source of truth that makes “Silk parity with CPU paths” measurable for the next release. Parity is currently described implicitly across `docs/SILK.md`, `docs/ACCELERATION.md`, `docs/LORA.md`, `docs/QWEN.md`, `docs/DISTELBERT.md`, `docs/HALF-F16.md`, `docs/DECISION-MODELS.md`, and sample READMEs. Without a matrix, “first-class and in parity for everything” is not verifiable and release claims can drift.

## Confirmed decisions (from human, 2026-10-21)

- **Canonical doc:** `docs/SILK-PARITY.md` (approved).
- **1.6 target:** 100% CPU/Silk parity across the full claimed surface — inference, training, supported data types, and native weights. Period.
- **Delivery:** phased across smaller 1.5.x releases (1.5.4 shipped, `main` is 1.5.5 development). No rush; shape up incrementally. Scope is 100% but can be phased.

## Proposed changes

1. **Create `docs/SILK-PARITY.md`** (single source of truth).
   - State contract at top: this doc is the parity contract; “Not listed => not a release claim”.
   - Define parity axes (mirror `docs/plan/SILK-CPU-PARITY.md`, published doc is contract): API/ergonomics, feature/capability, numerical/behavioral, precision/quant/feature matrix, training parity, release evidence.
   - Define status labels: `Supported (release claim)`, `Supported (best-effort / documented limits)`, `Not supported (by design)`.
   - State 1.6 target: 100% CPU/Silk parity for inference, training, supported data types, native weights; phased in 1.5.x.
   - **Inference parity table** with complete structure. Seed rows from known surfaces: MiniLM/DistilBERT/DistilBERT+SST-2 (`SilkBertEncoderRunner`), ModernBERT (`SilkModernBertGpuRunner`/`SilkModernBertSession`), Laya (`SilkLayaHeadGpuRunner`/`SilkLayaSession`), SmolLM (`SilkSmolLMGpuRunner`/`SilkSmolLMSession`), Qwen (`SilkQwenGpuRunner`/`SilkQwenSession`), TinyShakespeare (`SilkTinyShakespeareGpuRunner`/`SilkTinyShakespeareSession`), MobileNetV2/ResNet18, GPU classifiers (`GpuTextConvClassifier`, `GpuTextLinearClassifier`, `GpuTokenClassifier`), causal LM LoRA adapter decode (`SilkLoraAdapterLoader`/`SilkLoraDecodeOps`).
   - **Training parity table** with complete structure. Seed rows: `SilkDistilBertTrainer`, `SilkLayaHeadTrainer`, `SilkModernBertHeadTrainer`, `SilkTinyShakespeareTrainer`, `SilkLlamaLoRATrainer` (causal LM LoRA), classifier training paths where claimed.
   - Columns (practical, covering axes): Surface, CPU path, Silk path, Data types / native weights, API/ergonomics, Feature/capability, Numeric/behavioral evidence, Release evidence / gates, Current status, 1.6 target, Phase/milestone, Gaps / follow-up issue.
   - Populate known cells from existing docs; mark unknowns `TBD` with follow-up issue pointers (#1563, #1566, #1567, #1568, #1569 as applicable). Do not claim release certification without evidence.
   - Explicitly call out non-goals/out-of-scope surfaces so “everything” is not implied.
2. **Cross-link from `docs/SILK.md` and `docs/ACCELERATION.md`** to `docs/SILK-PARITY.md`.
3. **Update `docs/plan/SILK-CPU-PARITY.md`** only if needed to fix stale facts discovered (e.g. #1548 state) — keep additive/minimal.
4. **Update docs coverage pins** if adding the new doc moves counts (`DocsCoveragePins.ExpectedDocumentCount` and any citation/reference counts moved by the new doc/links). Extend pin arithmetic comments; do not bump numbers without reason.

## Blast radius

- **New file:** `docs/SILK-PARITY.md`.
- **Edited docs:** `docs/SILK.md`, `docs/ACCELERATION.md`, possibly `docs/plan/SILK-CPU-PARITY.md` (small factual fix only).
- **Test pins:** `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` (and possibly no other test files unless counts require). `DocsCoverageTests` asserts all six pins.
- **No production code changes.** No public API changes. No runtime behavior changes.
- **Downstream:** docs gates (`Nivara.Tests.Docs` namespace) are the primary verification. Snippet gate only affected if we add fenced C# blocks (avoid; use tables/prose).

## Verification

- `git status` / `git diff` before each commit.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commits touching docs/cs (ask before running long commands as needed; format is quick).
- Ask before running tests. When confirmed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (docs namespace; covers snippet gate and pin tests). Targeted pin test first if helpful.
- Before deleting TODO (G2): review branch as a whole and against this plan; confirm pins/comments are deliberate.

## Planned commits

1. `docs: plan Silk parity matrix in TODO.md (#1556)`
2. `docs: add SILK-PARITY.md parity matrix and cross-links (#1556)` (includes pin updates if needed)
3. `docs: remove TODO.md — plan executed (#1556)` (only after G2 clears)

## GitHub issues log

- [ ] #1556 — Silk parity: define axes and publish single parity matrix (inference + training) (this plan)

## Grounding / G1 notes

- G1 required after this plan commit: ground via microsoft-learn MCP and code-memory MCP; confirm no API/behavior claims in the matrix contradict official docs or code. Escalate any decision/red flag to human before implementation.
- Code-memory already used for surface inventory: Silk runners/sessions/trainers/classifiers/LoRA/quant/runtime types under `src/Nivara.Extensions/Silk/` and AI seam interfaces in `src/Nivara.Extensions/AI/GpuSeam.cs`, `GpuTrainingSeam.cs`.
- #1548 state drift observed: plan doc says open, GH shows CLOSED. Verify before editing plan doc.

# TODO: #1557 Native Training ADR / mixed-precision contract

Issue: https://github.com/khurram-uworx/Nivara/issues/1557
Branch: `khurram/1557`
Skill: `iterative-work`

## Problem

Nivara has native-weight *inference* (`TModel` compute / `TWeight` storage, BF16/F16/F32 paths, `SafeTensorsLoader` zero-hop native reads, `StateDictLoader` mixed-target bind/slice/widen) but training is mostly single-T f32 (`TrainingLoop<T>`, `DataParallelTrainer<T>`, `Optimizer<T>`, `Module<T>.GetParameters()` returns `Parameter<T>`). LoRA SFT already exercises a mixed seed path (`Train<float,BFloat16>`: frozen BF16 base + F32 adapters + `AdamW<float>`), but there is no authoritative contract for trainable native weights, master weights, optimizer state, or checkpoints. Without an ADR, implementation issues (#1558-#1565) will drift.

This is a **decision gate**. No behavior/code changes except ADR/docs needed for the decision.

## Grounding (G1) - completed before implementation

- [x] Microsoft Learn MCP grounding: confirmed `BFloat16`/`Half`/`Single`/`Double` implement `IFloatingPointIeee754<T>` and `IBinaryFloatingPointIeee754<T>` in .NET 11; `BitConverter` exposes BFloat16 bit conversions in .NET 11 (`BFloat16ToInt16Bits`, `Int16BitsToBFloat16`, `GetBytes`, `ToBFloat16`) - AGENTS caution about BFloat16/Half API parity remains relevant as a verification habit, but the specific BFloat16 BitConverter example is stale on .NET 11. No Microsoft Learn first-party "mixed precision training" framework pattern for .NET analogous to PyTorch AMP; Nivara contract is library-specific and grounded in existing codebase patterns.
- [x] Code-memory MCP navigation: located key symbols and relationships (Module/Parameter/Linear/Embedding/Optimizer/Adam/AdamW/SGD/TrainingLoop/DataParallelTrainer/ModelSerializer/TypeConverter/TypeValidator/LoRALinear/StateDictLoader). Confirmed lossy narrowing sites (`Linear.cs:186`, `Embedding.cs:230`) and mixed-param surface gaps (`Module.RegisterMixedParameters`/`MixedParameterObjects` internal, `GetParameters/StateDict/LoadStateDict` single-T).
- [x] Blast radius: docs-only. New `docs/adr/012-native-training-mixed-precision-contract.md`; update `docs/plan/NATIVE-TRAINING.md`; update `AGENTS.md` ADR index. Possible `DocsCoveragePins` arithmetic update if citation/doc counts change. No `src/` or behavior changes. No red flags requiring human decision beyond the ADR's own decision-gate scope; issue provides recommended defaults (Tier A default, extend existing APIs, F32 master, LoRA SFT first).

## Proposed changes

### 1. New ADR: `docs/adr/012-native-training-mixed-precision-contract.md`

Follow ADR-011/ADR-001 style (Status/Date/Issue/Context/Decision/Consequences; add Migration/Compatibility and Acceptance Gates as issue requests).

ADR must explicitly decide:

- **Tier boundary**
  - Tier A (this campaign, default): mixed-precision native-weight training. Native BF16/F16 storage at rest, F32 compute, F32 master/optimizer state for trainable native weights. Native storage synced from master at defined boundaries. Existing f32 training/inference behavior unchanged.
  - Tier B (deferred, separate campaign unless explicitly approved): true narrow-compute training (BF16/Half forward/backward/optimizer), loss scaling/stability policy, narrow kernel coverage. Do not silently fold into Tier A.
- **Master-weight ownership** - recommend F32 master weights owned by parameter/module master view (or optimizer-owned; ADR must pick one and justify). Define when native `TWeight` storage is synced (post-optimizer-step sync, explicit sync, checkpoint save/export boundaries). Define behavior for frozen native weights (no master required).
- **API shape** - extend existing `Optimizer<TModel>` / `Module<TModel>` / `TrainingLoop<TModel>` flow; preserve behavior. No parallel "NativeTrainingLoop"/"MixedPrecisionOptimizer" unless justified (not expected). New APIs must follow existing generic patterns and XML-doc/public-surface rules.
- **Mixed-parameter surface** - define how `RegisterMixedParameters<TWeight>` / trainable native weights interact with `GetParameters()`, `StateDict()`, `LoadStateDict()`, `Freeze/Unfreeze`, and optimizer parameter groups. Preserve existing behavior for currently-frozen/mixed inference registrations where possible; make trainable-native path explicit.
- **Backward/grad semantics** - trainable native weights accumulate grads in F32/master path; narrowing only on sync. Frozen native weights keep current behavior. Identify current lossy narrowing sites: `Linear.cs:186` (`TWeight.CreateChecked(bGradArr[i])`), `Embedding.cs:230` (`TWeight.CreateChecked(gAcc[i])`).
- **Checkpoint format** - define representation for native storage dtype, master/optimizer state, and old f32 checkpoint loading. Specify format versioning/additive-field strategy compatible with `ModelSerializer` v2 formats (`nivara-ss-v2`, `nivara-ckpt-v2`) or a deliberate, documented migration.
- **First proving ground** - LoRA SFT canonical path first (`samples/NivaraFineTuning/WorklogLoraSftTrainer.cs`), then one full fine-tune/trainable-native-weight proof (DistilBERT or small Llama) as acceptance gate.

ADR should also include:
- Current-state inventory (symbols/files, seeds, gaps) with file references.
- Non-goals (no breaking public API without explicit approval, no new core deps, no silent dtype-cast magic, no Silk native-training parity claim without gates, CPU reference authoritative).
- Acceptance gates for implementation issues (#1558-#1565): API compatibility, parity/correctness, checkpoint compatibility, perf/correctness, docs/capability-matrix updates.
- Traceability to `docs/plan/NATIVE-TRAINING.md` and issue index.

### 2. Update `docs/plan/NATIVE-TRAINING.md`

- Add ADR reference/status: #1557 -> ADR-012 (Proposed/Accepted as decided). Update decision log rows with ADR-012.
- Keep issue index/statuses consistent; mark #1557 planned/in-progress/done as appropriate.
- Add a short "ADR" section/link near top or in coordination notes.

### 3. Update `AGENTS.md` ADR index

- Add ADR-012 one-line entry in "Architectural Decisions (ADRs)" section. `AdrIndexTests` requires listed ADRs to match files and summaries; adding the ADR file requires index update.

## Verification

- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (after changes).
- [ ] Docs snippet gate / docs tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` - required because adding `docs/adr/012-*.md` and touching docs/AGENTS plan may affect docs coverage/gates. Also verifies AdrIndexTests.
- [ ] Review branch diff for accidental behavior/code changes.
- [ ] Confirm `DocsCoveragePins` changes only if counts actually changed (new ADR doc adds to ExpectedDocumentCount? ADRs are under `docs/adr/`, top-level doc count covers `docs/*.md` only per AGENTS note; verify with tests). Citations in ADR count toward citation pins - extend arithmetic if added.

## Planned commits

1. `docs: plan #1557 native training ADR in TODO.md`
2. `docs: add ADR-012 native training mixed-precision contract` (ADR + plan update + AGENTS ADR index + any required DocsCoveragePins arithmetic updates)
3. `docs: remove TODO.md — #1557 plan executed` (only after G2 reviews clear)

## Blast radius

- **New file**: `docs/adr/012-native-training-mixed-precision-contract.md` - docs only.
- **Updated docs**: `docs/plan/NATIVE-TRAINING.md` (traceability/status), `AGENTS.md` (ADR index entry).
- **Possible test pin updates**: `tests/Nivara.Tests/Docs/DocsCoveragePins.cs` only if citation/document counts change; `AdrIndexTests` requires AGENTS ADR index entry for new ADR file.
- **No runtime/code behavior changes**. No `src/` or `samples/` or non-doc test behavior changes expected.
- **Downstream impact**: unblocks decision-dependent implementation issues #1558-#1565 by establishing contract; no API/behavior change yet.

## GitHub issues log

- [ ] None created during planning. Capture any deferred concerns discovered during grounding/review immediately via `gh issue create --repo khurram-uworx/Nivara` and record here.

## Deferred / follow-ups

- Implementation issues #1558-#1565 are tracked in `docs/plan/NATIVE-TRAINING.md`; this ADR does not implement them.
- Any red flag/decision surfaced by G1 grounding must be escalated to human before implementation.

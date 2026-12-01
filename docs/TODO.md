# TODO: Issue #1581 — Silk ModernBERT head trainer parity/smoke tests (khurram/1581)

## Reminder (iterative-work)
- As each task executes, if deferred work/concerns are found outside this plan, create a GitHub issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record it in the **GitHub issues log** below (do not rely on memory/compaction).
- Ask before running `dotnet test` (and any long-running verification). Prefer targeted tests first.

## Problem
Issue [#1581](https://github.com/khurram-uworx/Nivara/issues/1581): add explicit parity/smoke evidence for `SilkModernBertHeadTrainer` (or document a justified non-parity boundary) so `docs/SILK-PARITY.md` can move beyond sample/doc-only evidence.

Current state (from code-memory + repo inspection):
- `SilkModernBertHeadTrainer` (`src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs`) implements Forward/Backward (CPU-side grad accumulation after downloads) / `AdamUpdate` / `ZeroGradients` / `ExportCheckpoint` (via `SilkModernBertHeadWeights.Export()`).
- CPU head-training reference: `ModernBertHeadTraining.Train` in `samples/Nivara.Samples/ModernBertHeadTraining.cs` (frozen encoder + head trained with AutoDiff Adam + CrossEntropy). Sample wrappers: `samples/NivaraInference/ModernBert.TrainHead.cs` (CPU) and `ModernBert.TrainHeadGpu.cs` (Silk demo/round-trip smoke).
- No dedicated `*SilkModernBertHeadTrainer*Tests*.cs` under `tests/` (confirmed via glob + `code-memory.sql_query` on symbols). `docs/SILK-PARITY.md` row “ModernBERT head training” already records this gap and points to #1581.

## Blast radius (stated for G1)
**Planned changes (additive):**
- New test file(s) under `tests/Nivara.Tests/Gpu/` for `SilkModernBertHeadTrainer` (GPU-gated, `[Category("Gpu")]`), likely following `SilkLayaHeadTrainerTests.cs` patterns (fixtures + direct runtime/trainer usage). Possible file names (to be finalized during implementation): `SilkModernBertHeadTrainerTests.cs` and/or `SilkModernBertHeadTrainerSmokeTests.cs` (mirroring naming used elsewhere: Laya has `Tests.cs`, `SmokeTests.cs`, `Bf16ParityTests.cs`).
- Possible new test fixture helper (internal static class) under `tests/Nivara.Tests/Gpu/` (e.g. `SilkModernBertHeadBf16Fixtures.cs` style not required; maybe `SilkModernBertHeadFixtures.cs`) if tests need deterministic weights/inputs — keep scope minimal.
- Docs updates (only if needed by change): `docs/SILK-PARITY.md` row 54 to record new test names/categories/hardware assumptions and evidence status; if `docs/MODERNBERT.md` fine-tuning section references test evidence, update there only if in-scope and necessary.

**Key source symbols/files touched by tests (read-only intent):**
- `src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs`, `src/Nivara.Extensions/Silk/SilkModernBertHeadWeights.cs`, `src/Nivara.Extensions/Silk/SilkRuntime.cs`, `src/Nivara.Extensions/Silk/SilkLauncher.cs` (Gelu/GeluBackward exist but trainer currently uses a manual relu-like backward approx — see G1 decision below).
- CPU reference: `samples/Nivara.Samples/ModernBertHeadTraining.cs`, `samples/Nivara.Samples/ModernBertClassificationHead.cs`.
- Existing parity fixtures/patterns: `tests/Nivara.Tests/Gpu/SilkLayaHeadTrainerTests.cs`, `tests/Nivara.Tests/Gpu/SilkLayaHeadBf16Fixtures.cs`.

**Downstream/risk notes:**
- GPU tests require OpenCL device; tests should `Assert.Ignore` when no device (match existing patterns).
- Changes are test/docs focused; no production API changes intended unless a small testability gap is discovered (must be escalated to human before doing so).

## G1 decision point (must be resolved before heavy implementation)
**Observation (important):**
- `ModernBertClassificationHead<TModel,TWeight>.Forward` uses `ReverseGradOperations.GeluExact(...)` (real GELU). CPU `ModernBertHeadTraining.Train` uses this head.
- `SilkModernBertHeadTrainer.Forward` uses `SilkLauncher.Gelu(...)` (forward GELU kernel). Backward currently does:
  ```text
  dHiddenPre = dHiddenAct * g, g = x > 0 ? 1f : 0f  (relu-like approx), comment says "gelu approx derivative (relu-like); acceptable for demo"
  ```
- `SilkLauncher.GeluBackward` exists (kernel path) but is **not** used by `SilkModernBertHeadTrainer.Backward`.

**Implications for parity tests (per issue scope):**
- **Forward/logits parity (Silk `Forward` vs CPU `ModernBertClassificationHead` on same weights/inputs):** feasible as a numeric comparison if GELU forward behavior is compatible enough; tolerances must be stated (e.g. `1e-4f` style like Laya forward) or justified.
- **Checkpoint export/reload smoke:** feasible (export keys `head.hidden.*`, `head.classifier.*` via `SilkModernBertHeadWeights.Export()`; reload with `ModernBertClassificationHead<float,float>.LoadWeights`).
- **Backward/optimizer-step (“gradients, optimizer step/checkpoint export as appropriate”) parity vs CPU `ModernBertHeadTraining.Train`:** **not directly comparable** under current Silk backward (relu-like GELU derivative) vs CPU head (GeluExact). Doing a training-step weight match like `SilkLayaHeadTrainerTests.TrainingStep_CpuWeightsMatchSilk` would fail or be misleading unless we replicate the same (approx) backward in a CPU reference — but that would test an artificial reference, not the intended CPU training path.

**Plan options (pick one or a combined minimal set; human must choose at G1 if ambiguous):**
1. **Smoke-focused (recommended baseline):** GPU-gated tests covering (a) `Forward` vs CPU `ModernBertClassificationHead` on a deterministic synthetic case with stated tolerance, (b) `Backward` + `AdamUpdate` runs without error + `ExportCheckpoint()` round-trips via `LoadWeights` (and optionally sanity: weights change), and document that full training-step parity vs `ModernBertHeadTraining.Train` is blocked by GELU-backward approximation (non-parity boundary) and point to a follow-up issue if desired. Update `docs/SILK-PARITY.md` row 54 with test names/categories/hardware assumptions and this boundary.
2. **Also add a “Silk-behavioral” gradient/step parity test:** construct a CPU reference that mimics Silk’s exact backward behavior (relu-like derivative on hidden pre-GELU) for the same head math, then compare one Adam step weights — proving Silk implementation is self-consistent, but explicitly not the same as CPU `ModernBertHeadTraining.Train`. Still document the GELU-backward gap vs production CPU path.
3. **Fix Silk backward to use real GELU derivative** (use `SilkLauncher.GeluBackward` / correct formula). This is a behavior change in `SilkModernBertHeadTrainer` (production code), larger blast radius and risk; only do if human explicitly approves (separate concern from “add tests”). Not assumed here.

**I need the human to clear G1:** confirm the preferred test scope (option 1 baseline, or 1+2, or also approve option 3). If no guidance, I will proceed with **option 1 (smoke-focused + documented boundary)** and create a follow-up GitHub issue for the GELU-backward parity gap if it is not already tracked.

## Proposed approach (if option 1 baseline)
- Add GPU-gated test(s) in `tests/Nivara.Tests/Gpu/` (e.g. `SilkModernBertHeadTrainerTests.cs`), `[Category("Gpu")]`, device via `SilkRuntime` with `Assert.Ignore` when no OpenCL device (pattern from `SilkLayaHeadTrainerTests`).
- **Test A (forward logits parity):**
  - Build a deterministic `ModernBertClassificationHead<float,float>` (e.g. `skipWeightInitialization` or construct then load fixed weights) and export/load into `SilkModernBertHeadWeights`-style checkpoint keys used by `SilkModernBertHeadWeights.Export()` format? Or easier: create `SilkModernBertHeadTrainer` with chosen `hiddenDim/numClasses`, then copy initial weights by downloading/exporting isn’t enough for “set weights”. Need a controlled way: either add a test-only helper path is invasive; alternatively construct trainer (random init) then overwrite buffers by uploading the same arrays that CPU head uses. I must inspect `SilkModernBertHeadWeights` fields/exports and how to load. (Implementation detail to verify in code: `Export()` downloads current weights; to set weights, upload to `HiddenW/HiddenB/ClassW/ClassB` via `runtime.Upload(...)`.) So for parity: initialize CPU head with known weights, export via `StateDictLoader`-compatible dict shape? Or build dict with keys `head.hidden.weight`, `head.hidden.bias`, `head.classifier.weight`, `head.classifier.bias` (same as `SilkModernBertHeadWeights.Export()` returns). Then load CPU head from that dict (`ModernBertClassificationHead.LoadWeights`) and also upload those arrays into a fresh `SilkModernBertHeadTrainer`’s weight buffers. That gives same weights on both sides.
  - Input: a deterministic `float[]` CLS vector of length `hiddenDim`.
  - Compare `SilkModernBertHeadTrainer.Forward(cls)` vs `cpuHead.Forward(ReverseGradTensor.FromMatrix(cls,1,hiddenDim,false))` (or squeeze) logits elementwise with stated tolerance (propose `1e-4f` max abs diff unless observed different; verify).
- **Test B (backward+Adam+export reload smoke):**
  - Run one forward, construct `dLogits` (e.g. softmax-crossentropy-like gradient for a chosen label, or just a fixed vector), call `Backward(dLogits)`, `AdamUpdate(lr, wd)`, then `ExportCheckpoint()` and reload via `ModernBertClassificationHead.LoadWeights(exported, hiddenDim, numClasses)`. Assert no throw and expected keys present. Optionally assert at least one weight tensor changed after a step (sanity).
- **Update `docs/SILK-PARITY.md`:** in the “ModernBERT head training” row (line ~54), add test file(s)/names, categories (`Gpu`), hardware/driver assumptions note (OpenCL GPU required), tolerances used, and explicitly state the GELU-backward approximation boundary (if option 1) and any follow-up issue link if created.

## Planned commit list (tentative)
1. `docs: plan issue 1581 in TODO.md` (this file)
2. `test(gpu): add SilkModernBertHeadTrainer parity/smoke tests` (new test file(s) + any minimal fixture helper)
3. `docs: update SILK-PARITY and/or MODERNBERT evidence for SilkModernBertHeadTrainer tests` (if needed)
4. Any follow-up fix commits if review finds issues (review gate G2)

## Verification steps (ask before running)
- `dotnet build Nivara.slnx -c Release` (after each meaningful change)
- Targeted GPU tests (only after human confirms): e.g.
  - `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainer"` (note: `--filter` may still pull non-Gpu in name? better to be explicit; alternatively run specific class). Also consider `--filter "Category=Gpu"` is not how NUnit categories are filtered in dotnet test in all cases — follow existing repo convention; check how other Gpu tests are run in practice or use full class filter.)
- Docs checks if docs touched: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`, and if any fenced ```csharp blocks added/changed run snippet gate filters for Docs namespace as per AGENTS.md (`dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`). (Expect none unless we add fenced code to docs.)

## GitHub issues log
- (none yet) — if we create follow-ups (e.g. GELU-backward parity gap), add them here with numbers.

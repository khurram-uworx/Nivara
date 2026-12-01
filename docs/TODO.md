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

## G1 decision point — CLEARED (human chose option 2)
**Observation (important):**
- `ModernBertClassificationHead<TModel,TWeight>.Forward` uses `ReverseGradOperations.GeluExact(...)` (real GELU). CPU `ModernBertHeadTraining.Train` uses this head.
- `SilkModernBertHeadTrainer.Forward` uses `SilkLauncher.Gelu(...)` (forward GELU kernel). Backward currently does:
  ```text
  dHiddenPre = dHiddenAct * g, g = x > 0 ? 1f : 0f  (relu-like approx), comment says "gelu approx derivative (relu-like); acceptable for demo"
  ```
- `SilkLauncher.GeluBackward` exists (kernel path) but is **not** used by `SilkModernBertHeadTrainer.Backward`. Other Silk trainers (Laya/DistilBert/TinyShakespeare) use `SilkLauncher.GeluBackward`.

**Human decision (G1 cleared):** **Option 2 — Smoke+Silk-behavioral step**. Add forward logits parity + backward/Adam/export smoke+checkpoint reload, plus a training-step weight-consistency test against a CPU reference that replicates Silk's *current* relu-like backward (explicitly labeled Silk-behavioral, not CPU GeluExact parity). Document GELU-backward approximation as a justified non-parity boundary in `docs/SILK-PARITY.md`; create follow-up issue for GELU-backward parity gap if not already tracked. No production behavior change.

**Implications:**
- **Forward/logits parity:** Silk `Forward` vs CPU `ModernBertClassificationHead` on same weights/inputs; stated tolerance (verify during implementation; start at `1e-4f` like Laya forward, adjust only with evidence).
- **Checkpoint export/reload smoke:** `Backward`+`AdamUpdate`+`ExportCheckpoint()` round-trips via `ModernBertClassificationHead.LoadWeights`.
- **Training-step weight consistency:** compare Silk step to a CPU reference that mirrors Silk's actual backward math (relu-like GELU derivative) and same Adam — explicitly named/labeled as Silk-behavioral. Not a substitute for CPU GeluExact training parity; boundary documented.

## Proposed approach (G1-cleared: option 2, Smoke+Silk-behavioral step)
- Add GPU-gated test(s) in `tests/Nivara.Tests/Gpu/`, `[Category("Gpu")]`, device via `SilkRuntime` with `Assert.Ignore` when no OpenCL device (pattern from `SilkLayaHeadTrainerTests`).
- **Deterministic fixture/setup:** create `SilkModernBertHeadTrainer(runtime, hiddenDim, numClasses)`; export initial weights via `trainer.ExportCheckpoint()` (keys `head.hidden.weight/bias`, `head.classifier.weight/bias`), then `ModernBertClassificationHead<float,float>.LoadWeights(exported, hiddenDim, numClasses)` for CPU head. This gives identical starting weights without invasive test hooks. Alternatively build a known dict and upload to trainer weight buffers (`runtime.Upload(trainer.weights.HiddenW, ...)` is not possible since `weights` is private) — exporting trainer init is simplest. Verify during implementation.
- **Test A (forward logits parity):** deterministic CLS input; compare `SilkModernBertHeadTrainer.Forward(cls)` vs CPU `ModernBertClassificationHead` forward logits elementwise; state tolerance (target `1e-4f` max abs diff, adjust only with measured evidence). Note: CPU head uses `GeluExact`; Silk forward uses `SilkLauncher.Gelu` — confirm compatibility.
- **Test B (backward+Adam+export reload smoke):** forward, fixed `dLogits`, `Backward`, `AdamUpdate`, `ExportCheckpoint()`; assert expected keys present and checkpoint reloads via `ModernBertClassificationHead.LoadWeights`. Optionally assert weight changed.
- **Test C (Silk-behavioral training-step weight consistency):** same starting weights/input/dLogits/lr/wd on Silk trainer and a CPU reference that replicates Silk's *actual* backward math (including relu-like GELU derivative `g = x>0?1:0` on `lastHiddenPre`) and the same Adam formula/constants. Compare exported weights after one step with stated tolerance. Label/name clearly as Silk-behavioral (not CPU GeluExact parity). Do **not** claim parity with `ModernBertHeadTraining.Train`'s GeluExact path.
- **Docs update:** `docs/SILK-PARITY.md` row "ModernBERT head training" — add test names/categories/hardware assumptions/tolerances, record GELU-backward approximation as non-parity boundary vs CPU GeluExact training path, link follow-up issue.
- **Follow-up issue:** create GitHub issue for GELU-backward parity gap (SilkModernBertHeadTrainer uses relu-like GELU derivative; `SilkLauncher.GeluBackward` exists and other trainers use it) and record in log.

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
- [ ] #1583 — SilkModernBertHeadTrainer GELU backward uses relu-like approx (blocks CPU GeluExact training parity); created during #1581 G1/execution.
- [x] (fixed in-branch) SilkModernBertHeadWeights.Export labeled [out,in] but downloaded raw [K,N] device buffer without transpose; Backward indexed device buffer as [out,in]. Fixed with human approval: Backward indexes [K,N], Export transposes to [out,in] for LoadLinear compatibility.

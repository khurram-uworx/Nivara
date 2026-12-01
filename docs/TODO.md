# TODO: #1583 — SilkModernBertHeadTrainer GELU backward parity

## Problem

`SilkModernBertHeadTrainer.Backward` computes the hidden GELU derivative with a relu-like approximation (`g = x > 0 ? 1f : 0f`) and a demo comment (`src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs:111-119`). Forward uses `SilkLauncher.Gelu` (exact GELU, A&S erf approximation kernel, bit-identical to `gemm_row4_gelu` epilogue). Other Silk trainers use `SilkLauncher.GeluBackward` for the real GELU backward.

The CPU head-training reference (`ModernBertClassificationHead<TModel,TWeight>.Forward` uses `ReverseGradOperations.GeluExact`; `ModernBertHeadTraining.Train` trains that head) therefore has different backward semantics than the Silk trainer. CPU↔Silk training-step/gradient parity against the GeluExact path is not apples-to-apples.

Issue: https://github.com/khurram-uworx/Nivara/issues/1583
Branch: `khurram/1583`

## Grounding (G1)

- **microsoft-learn MCP**: grounded GELU definition/derivative against official .NET/math docs as needed; the repo's canonical CPU GeluExact is `GradKernels.GeluExact` / `GradKernels.GeluExactGradient` (`src/Nivara/AutoDiff/Operations/GradKernels.cs:214-241`) and `ReverseGradOperations.GeluExact` (`src/Nivara/AutoDiff/Operations/ReverseGradOperations.cs:1536-1564`).
- **code-memory MCP**: navigated symbols/relationships for `SilkModernBertHeadTrainer`, `GeluBackward`, `GeluExact`, `ModernBertClassificationHead`, `ModernBertHeadTraining`; confirmed `SilkLauncher.GeluBackward` exists and is used by `SilkDistilBertTrainer`, `SilkLayaHeadTrainer`, `SilkTinyShakespeareTrainer`.
- **Existing behavior/tests**: `tests/Nivara.Tests/Gpu/SilkModernBertHeadTrainerTests.cs` (#1581) encodes Silk-behavioral relu-like step parity and explicitly marks it NOT GeluExact training parity; see #1583. `docs/SILK-PARITY.md:54` records ModernBERT head training as best-effort with limited numeric parity evidence.

### Decisions / red flags (G1)

- **G1 decision (resolved by issue guidance + code shape):** switch to real GELU backward (not keep relu-like boundary). Issue says "switch to real GELU backward via `SilkLauncher.GeluBackward` / equivalent formula" and treat as production behavior change.
- **Implementation choice (human-cleared at G1):** use `SilkLauncher.GeluBackward` GPU kernel, not a CPU equivalent formula. `SilkModernBertHeadTrainer.Backward` remains mostly CPU-side for grad accumulation, but the GELU derivative step uploads `dHiddenAct` to an existing device scratch buffer (`hiddenAct`), runs `GeluBackward(runtime, hiddenAct, hiddenOut, hiddenAct, hiddenDim)` using the cached pre-activation in `hiddenOut`, then downloads `dHiddenPre`. This aligns with other Silk trainers and uses the real kernel.
- **Numeric alignment note:** Silk forward `gelu_exact` uses A&S erf approximation; Silk `gelu_backward` kernel uses OpenCL `erf()` builtin; CPU `GradKernels.GeluExact` forward uses A&S and gradient uses `T.Erf`. Parity tests should use stated tolerances and compare against CPU GeluExact training-step behavior.

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs`**
   - Replace relu-like GELU derivative in `Backward` with exact GELU derivative computed from `lastHiddenPre` (pre-activation), matching `GradKernels.GeluExactGradient`/Silk gelu_backward math.
   - Remove demo/acceptable-for-demo comment; add concise comment stating exact GELU derivative for GeluExact parity.
   - Keep rest of backward/forward/AdamUpdate semantics unchanged unless required.

2. **`tests/Nivara.Tests/Gpu/SilkModernBertHeadTrainerTests.cs`**
   - Update `TrainingStep_WeightsMatchSilkBehavioralCpuReference` (currently mirrors relu-like derivative) to mirror exact GELU derivative / compare against CPU GeluExact training-step behavior, with stated tolerance. Rename/comment accordingly.
   - Add/extend GPU-gated parity test comparing Silk trainer step (forward/backward/AdamUpdate) against CPU `ModernBertClassificationHead<float,float>` / GeluExact training-step reference with stated tolerances.
   - Keep forward logits parity and smoke/export-reload tests; adjust tolerance/comments only if needed.

3. **`docs/SILK-PARITY.md`**
   - Update ModernBERT head training row (`:54`) to reflect #1583 resolution: GeluExact backward parity evidence added, tests exist (#1581/#1583), keep best-effort/release-evidence caveats as appropriate. Add #1583 reference.

4. **`docs/TODO.md` cleanup**
   - Remove plan file after G2 reviews clear.

## Blast radius

- **Direct code**: `src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs` (Backward GELU derivative only; public API unchanged).
- **Tests**: `tests/Nivara.Tests/Gpu/SilkModernBertHeadTrainerTests.cs` (GPU-gated, Category=Gpu). May affect any test assuming old relu-like step behavior - grep shows this is the only dedicated test.
- **Docs**: `docs/SILK-PARITY.md` row 54; issue refs #1581/#1583/#1568/#1569.
- **Samples**: `samples/NivaraInference/ModernBert.TrainHeadGpu.cs` uses trainer but does not assert derivative semantics; no change expected.
- **No public API/ABI shape change**; behavior change in training backward is intentional and documented.

## Verification

- `dotnet build Nivara.slnx -c Release` (ask before long test runs; build is fine).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted GPU tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkModernBertHeadTrainerTests"`
- If docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running; includes snippet gate/count pins - check DocsCoveragePins impact).
- Grep for stale relu-like-GELU-derivative comments referencing SilkModernBertHeadTrainer.

## Planned commits

1. `docs: plan #1583 GeluExact backward parity in TODO.md`
2. `fix: use exact GELU backward in SilkModernBertHeadTrainer`
3. `test: align SilkModernBertHeadTrainer GPU parity tests with GeluExact`
4. `docs: record #1583 ModernBERT head GELU backward parity`
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1583 — SilkModernBertHeadTrainer GELU backward uses relu-like approx, blocking CPU GeluExact training parity (this plan)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the GitHub issues log. Don't rely on memory or wait until the plan finishes — compaction can lose it.

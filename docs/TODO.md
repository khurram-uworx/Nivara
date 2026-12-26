# Plan: VDM head CPU performance (#1909)

Branch: `khurram/1909` (confirmed). Base: `main` at `e4fe14db`.

Issue: https://github.com/khurram-uworx/Nivara/issues/1909

Human decisions already cleared before this plan was written:

- Keep the temperature fit as the existing 201-point grid plus golden-section refine. Do not switch to Newton unless a post-speedup measurement shows the scan is still the bottleneck, and stop to ask before any solver change.
- Keep `Train(examples, epochs)` as one Adam step per example. Add an explicit overload with `batchSize` only if the profile shows the per-example graph is the cost. Do not change the default trajectory.

## GitHub issues log

Follow-ups found during this work are listed here and held for human confirmation. Do not file them until the human says to. The session instruction overrides the skill's create-immediately rule.

- [ ] (not filed) cosine head still has its own copy of the grid/golden fitter in `VdmCosineAbstentionChoiceHead` — out of scope for #1909

## Problem

`VdmLinearChoiceHead.CalibrateTemperature` already caches logits once (`float[][]` plus labels). The repeated cost is `NegativeLogLikelihood`: 201 grid evaluations (`i = 0..FitGridSteps`, `log(T)` in `[-5, 5]`, step `0.05`) plus up to 80 golden-section evaluations. `T = 1` is exactly grid index 100 (`log(T) = 0`). Strict `<` keeps the earlier point on a tie. The refine bracket is one grid step around the best point. A worse refine falls back to the grid best.

`Train` builds one AutoDiff graph per example: `ToArray`, one-hot allocation, `FromMatrix`, `linear.Forward`, mean cross-entropy, `Backward`, `Adam.Step`, `ZeroGrad`. The 9-example × 300-epoch hash demo was ~900 ms. `Linear.Forward` already takes a batch on axis 0, and `CrossEntropyLoss.Forward(logits, int[])` already accepts class indices. A silent batch would change the Adam step count. Samples and tests call `Train(examples, epochs: 300)` and depend on the per-example trajectory.

No Silk/GPU head path. Do not add one.

## Probe lifecycle

Checked before building anything:

- `tests/Nivara.SimdProbe/Program.cs` modes are kernel-vs-BCL (`correctness`, `benchmark`, `scalar`, `transpose`, `tensor-api`). None measure `VdmLinearChoiceHead`.
- `tests/Nivara.PerformanceTests` flags (`--metrics`, `--cpu-gemm`, `--cpu-distilbert-train-profile`, and the rest) do not time this head. `--metrics` is the closest pattern: a standalone human-run `--<mode>` that prints a table and is not part of the scenario gate.

Nothing existing fits the shape. Do not start a temp harness. Add `--vdm-head-profile` directly to `tests/Nivara.PerformanceTests`, following `MetricsProbe`. The question is an end-to-end head profile, not a kernel-vs-BCL decision, so `Nivara.SimdProbe` is the wrong home.

## Proposed changes

### 1. Profile probe (always; no production behavior change)

New `tests/Nivara.PerformanceTests/VdmHeadProfileProbe.cs`, wired in `Program.Main` the same way as `--metrics` (early return, before `ParseArgs`).

- Flag: `--vdm-head-profile`
- Release warning if the build is Debug (`Debugger.IsAttached` is not the check; use the same optimized-build signal as other probes, or `#if DEBUG`).
- Synthetic embeddings, `Random(1)` for data only. Head init noise does not matter for timing.
- Cells: examples 1_000 and 10_000; options 3, 20, 100; dims 384 and 768.
- Separate timers: `CalibrateTemperature(apply: false)` and one `Train` epoch. Warmup once, then median of 3. Do not run 300 epochs at 10k.
- One extra cell matching the issue note: 9 examples, 3 options, dim 384, 300 epochs, single timed run, so the ~900 ms claim has a comparable number.
- Print the table. Also write `release/vCurrent/vdm-head-profile.txt` when that directory exists or can be created. Do not commit the output file.
- Document the flag in `tests/Nivara.PerformanceTests/README.md` under on-demand helper modes. No `docs/*.md` citation, so coverage pins do not move for this commit.

Command, human-run if the matrix is long; the agent may run it once in Release because #1909's acceptance criteria require before/after numbers and the optimization is conditional on them:

```text
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --vdm-head-profile
```

Gate: if both legs sit in the noise relative to a useful budget (calibration well under a second at 10k×100, train well under the demo's per-step cost scaled up), record a no-change finding and do not touch production math. Allocation cleanup that cannot change numerics may still land on `Train` if the profile shows allocation, not FLOPs.

### 2. Calibration scan (only if the profile says the fit is hot)

Keep `FitLogTemperatureMin/Max`, `FitGridSteps`, `FitRefineIterations`, the strict `<` tie rule, the one-step bracket, the golden-section `phi`, the `1e-9` stop, and the "refined NLL worse than grid → keep grid" fallback. Do not change the search.

Speed up the evaluation only:

- After the existing per-example `ForwardLogits` cache, pack rows into one row-major `float` buffer (or keep `float[][]` if packing does not win and would risk a copy-order change). Labels stay an `int[]`.
- `NegativeLogLikelihood` walks spans. Use `TensorPrimitives` only on a flat buffer whose length clears `Vector<float>.Count * 4`, and only if a throwaway numeric check shows the fitted temperature still matches the scalar `Math.Exp` path. If vectorized `Exp` moves the fitted temperature, keep the scalar `Math.Exp` / log-sum-exp order. Equivalence beats the SIMD win.
- Do not replace `ForwardLogits` or `Predict`. Calibration keeps taking logits from `ForwardLogits`.

### 3. Training (only the parts the profile justifies)

Leave this signature unchanged:

```csharp
public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs = 200)
```

It stays one Adam step per example, example order, no shuffle. `FinalLoss` stays the mean of the per-example losses on the last epoch.

Safe cleanup on that path, if it does not change the update: validate labels and dimensions once before the epoch loop; pack embeddings once; reuse the one-hot row and the input buffer across steps. Do not reorder `Backward` / `Step` / `ZeroGrad`.

If the profile shows the per-example graph dominates, add an overload (not an optional parameter on the shipped method):

```csharp
public TrainingSummary Train(IReadOnlyList<LabeledExample> examples, int epochs, int batchSize)
```

- `batchSize == 1` calls the existing method.
- `batchSize > 1`: one forward, backward, and Adam step per contiguous mini-batch; mean cross-entropy via `CrossEntropyLoss.Forward(logits, int[])`; tail batch included; no shuffle. This is a different optimizer trajectory. Say so in the XML doc.
- `batchSize <= 0` throws `ArgumentOutOfRangeException`.
- `FinalLoss` for the overload is the mean of per-example losses over the last epoch (weight the tail by its row count, do not average batch-means equally).
- Add the member to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
- CHANGELOG Unreleased / Added: one line. The sample CLI is unchanged.
- Prose note in `docs/DECISION-MODELS.md` and, if it names the train call, `samples/NivaraVdm/README.md`. No new fenced csharp block. No new `docs/*.md` citation. If a docs reference is unavoidable, update `DocsCoveragePins` arithmetic in the same commit.

Do not ship the overload if the profile says training is already cheap at the sizes in the issue. Record that finding instead.

### 4. Tests

`tests/Nivara.Tests/Vdm/VdmLinearChoiceHeadTests.cs`. Filter: `FullyQualifiedName~Nivara.Tests.Vdm`.

Internal test seam, not a public seed: an internal constructor (or internal parameter copy) so `Nivara.Tests` can build two heads from `KaimingUniformInitializer<float>(seed)`. Bias stays the default zeros. Do not add a public constructor parameter.

- Calibration equivalence: `apply: false` twice returns the same temperature. Fitted NLL `<=` baseline NLL. Temperature and NLL match a test-local copy of today's scalar grid + golden search on the same `ForwardLogits` rows, within `1e-12` (tighter if the scalar path is preserved exactly).
- Default `Train`: two seeded heads, same examples, same logits and `FinalLoss`.
- Overload, only if it ships: `batchSize == 1` matches the default method on a seeded head (logits and `FinalLoss`). `batchSize > 1` is deterministic and finite, and the test does not claim weight equality with the per-example run. Non-positive `batchSize` throws.

Existing head/client tests stay as they are. Do not edit their inputs or epoch counts.

## Blast radius

- `Nivara.AI.VdmLinearChoiceHead.CalibrateTemperature` — callers: `VdmLinearChoiceHeadTests`, `VdmDecisionClientTests`. Cosine head is a separate method and is not called from here.
- `Nivara.AI.VdmLinearChoiceHead.Train` — callers: `samples/NivaraVdm/Program.cs` (two sites, both `epochs: 300`), `VdmLinearChoiceHeadTests`, `VdmDecisionClientTests`, `VdmSampleTests`. An overload does not change those call sites.
- `NegativeLogLikelihood` / `RefineLogTemperature` are private. No external caller.
- `ForwardLogits`, `Predict`, `IsCalibrated`, `VdmTemperatureCalibration` stay as they are.
- Public surface change only if the overload ships: `PublicAPI.Unshipped.txt`, XML docs, CHANGELOG, one prose sentence. Shipped `Train(... epochs = 200)` token stays.
- Tests: `Nivara.Tests` already has `InternalsVisibleTo` on Extensions. `Nivara.PerformanceTests` does too, but the probe should use only the public API.
- Docs pins: `docs/TODO.md` is excluded from the snippet scan. A README-only probe note should not move pins. A `docs/DECISION-MODELS.md` prose edit moves a pin only if it adds a citation or a `docs/*.md` reference.

Relationship index was empty at plan time (code-memory indexing stuck at 95%, `RelationshipRecord` had no rows). Call sites above are from symbol lookup plus a direct search. Re-check relationships before editing if the index has finished.

## Measurements (before)

Release, `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --vdm-head-profile`, 2026-12-26, .NET 11.0.1, X64. Median of 3 after 1 warmup. Table also at `release/vCurrent/vdm-head-profile.txt` (not committed).

| leg | examples | options | dim | ms | bytes |
|---|---:|---:|---:|---:|---:|
| calibrate | 1000 | 3 | 384 | 60.574 | 2.6e6 |
| train 1 epoch | 1000 | 3 | 384 | 270.994 | 1.8e7 |
| calibrate | 1000 | 3 | 768 | 57.040 | 4.2e6 |
| train 1 epoch | 1000 | 3 | 768 | 50.123 | 2.9e7 |
| calibrate | 1000 | 20 | 384 | 301.703 | 2.9e6 |
| train 1 epoch | 1000 | 20 | 384 | 107.942 | 7.1e7 |
| calibrate | 1000 | 20 | 768 | 307.928 | 4.5e6 |
| train 1 epoch | 1000 | 20 | 768 | 200.274 | 1.3e8 |
| calibrate | 1000 | 100 | 384 | 1601.633 | 4.1e6 |
| train 1 epoch | 1000 | 100 | 384 | 568.077 | 3.3e8 |
| calibrate | 1000 | 100 | 768 | 1655.208 | 5.9e6 |
| train 1 epoch | 1000 | 100 | 768 | 1243.908 | 6.3e8 |
| calibrate | 10000 | 3 | 384 | 770.628 | 2.6e7 |
| train 1 epoch | 10000 | 3 | 384 | 249.960 | 1.8e8 |
| calibrate | 10000 | 3 | 768 | 697.639 | 4.1e7 |
| train 1 epoch | 10000 | 3 | 768 | 407.361 | 2.9e8 |
| calibrate | 10000 | 20 | 384 | 3774.521 | 2.8e7 |
| train 1 epoch | 10000 | 20 | 384 | 1106.400 | 7.1e8 |
| calibrate | 10000 | 20 | 768 | 3233.861 | 4.3e7 |
| train 1 epoch | 10000 | 20 | 768 | 2155.185 | 1.3e9 |
| calibrate | 10000 | 100 | 384 | 15889.859 | 3.8e7 |
| train 1 epoch | 10000 | 100 | 384 | 5963.827 | 3.2e9 |
| calibrate | 10000 | 100 | 768 | 14810.295 | 5.4e7 |
| train 1 epoch | 10000 | 100 | 768 | 13287.379 | 6.3e9 |
| train 300 epochs | 9 | 3 | 384 | 77.652 | 4.9e7 |

Calibration time tracks examples × options, not embedding dimension. The repeated NLL scan is the cost (about 15 s at 10k × 100). The 9 × 300 demo is 78 ms in Release, not the ~900 ms note.

## Measurements (after)

Same command, same machine, after the packed parallel scan and per-example buffer reuse. Not an interleaved A/B. Medians of 3.

| leg | examples | options | dim | before ms | after ms |
|---|---:|---:|---:|---:|---:|
| calibrate | 1000 | 3 | 384 | 60.574 | 81.093 |
| calibrate | 1000 | 3 | 768 | 57.040 | 92.478 |
| calibrate | 1000 | 20 | 384 | 301.703 | 74.899 |
| calibrate | 1000 | 20 | 768 | 307.928 | 81.691 |
| calibrate | 1000 | 100 | 384 | 1601.633 | 245.309 |
| calibrate | 1000 | 100 | 768 | 1655.208 | 517.455 |
| calibrate | 10000 | 3 | 384 | 770.628 | 159.279 |
| calibrate | 10000 | 3 | 768 | 697.639 | 145.396 |
| calibrate | 10000 | 20 | 384 | 3774.521 | 637.568 |
| calibrate | 10000 | 20 | 768 | 3233.861 | 622.053 |
| calibrate | 10000 | 100 | 384 | 15889.859 | 2570.981 |
| calibrate | 10000 | 100 | 768 | 14810.295 | 2369.925 |
| train 300 epochs | 9 | 3 | 384 | 77.652 | 80.823 |

Cells at or above 8192 logit elements (the parallel threshold) are about 3–6× faster. The two 1k × 3 cells stay on the serial scan and are not faster; the gap is inside separate-run noise and is not treated as a regression. Per-example train time is unchanged in the large cells (10k × 100 × 768: 13287 ms before, 13780 ms in the matrix, 13048 ms in the later batch probe's batch-1 cell). Buffer reuse does not remove the per-step graph.

Mini-batch overload, `--vdm-head-batch`, one epoch, 100 options, median of 3. This is a different Adam trajectory.

| examples | dim | batch 1 ms | batch 32 ms | batch 256 ms | full-batch ms |
|---:|---:|---:|---:|---:|---:|
| 1000 | 384 | 552.623 | 53.593 | 24.400 | 18.343 |
| 1000 | 768 | 1388.803 | 79.533 | 41.573 | 32.119 |
| 10000 | 384 | 5671.730 | 491.206 | 217.714 | 180.811 |
| 10000 | 768 | 13047.571 | 927.096 | 386.593 | 297.919 |

Full-batch at 10k × 100 × 768 is about 44× the per-example epoch and allocates about 107 MB instead of 6.3 GB. It does not reproduce the per-example weights.

Training allocates gigabytes per epoch at 10k × 100 and takes 6–13 s per epoch there. The per-example graph is the cost. Both optimizations in this plan are warranted. `TensorPrimitives.Exp` is not used for the fit: a different exp is allowed to flip a grid comparison, and the cleared decision is to keep the fitted temperature. The scan stays `Math.Exp` in the current order, packed into one buffer, with parallel row contributions summed left to right when `rows * options >= 8192`.

## Verification

- `dotnet build Nivara.slnx -c Release` after the probe, and again after any production change.
- Probe command above, Release, before any math change. Record the table in the PR. Run it again after a math change and record both.
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`.
- If `docs/` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR.
- Do not start the full suite unless the human asks.

## Planned commits

1. `docs: plan VDM head CPU performance in TODO.md` — this file.
2. `test: add VDM head Release profile probe` — probe + README note. No production change.
3. Measurement note in this file (the numbers, or the no-change finding). Not a behavior commit.
4. `perf: speed VDM temperature scan without changing the fit` — only if warranted. Includes equivalence tests.
5. `perf: reuse VDM head training buffers` — only if the default path cleanup is real and numerically identical.
6. `feat: add batched VDM head training overload` — only if the profile justifies it. PublicAPI, CHANGELOG, prose, tests.
7. Fix commits only if a later review finds a gap.
8. `docs: remove TODO.md — plan executed` — only after both G2 reviews clear.

## Non-goals

- Silk or any GPU head path.
- Merging the cosine fitter.
- Changing `IsCalibrated` / `Calibrated` meaning.
- Newton/bisection solver, unless a later measurement forces a new human decision.
- Changing the shipped `Train` signature or the sample's call.

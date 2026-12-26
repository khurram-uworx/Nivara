# Plan: close the VDM temperature-fit gaps on khurram/1909

Branch: `khurram/1909` (confirmed, already tracking `origin/khurram/1909`, PR #2087). Do not open a new branch. Do not file follow-up issues; land the work here and update the PR.

## GitHub issues log

No new issues. The human said to fix these gaps on this branch instead of filing them.

## Problem

PR #2087 sped up `VdmLinearChoiceHead` calibration by packing logits and summing parallel row contributions in order. Two gaps remain:

- `VdmCosineAbstentionChoiceHead.CalibrateTemperature` still has its own copy of the 201-point grid and 80-iteration golden-section refine over jagged `double[][]` rows. It does not get the packed scan.
- The linear fit still evaluates negative log-likelihood about 280 times. At 10k examples and 100 options that is still about 2.4 s. A derivative solve was deferred because it changes the fitted temperature. The human has now asked for that gap to be closed on this branch.

## Contract

Both heads keep the same public methods and the same result type. The search changes.

- Domain stays `log(temperature)` in `[-5, 5]`, so temperature stays in `[exp(-5), exp(5)]`.
- The objective is still mean negative log-likelihood. NLL is convex in inverse temperature `u = 1/T`, not necessarily in `log(T)`. Solve on `u`.
- The solve is deterministic: bisection on the sign of `dNLL/du`, fixed iteration cap, no RNG.
- Fitted NLL is less than or equal to the `T = 1` baseline. If the candidate is non-finite or worse than `T = 1`, return `T = 1` and the baseline NLL.
- The fitted temperature may differ from today's grid-plus-golden result. Tests stop requiring temperature equality with that grid. They require the new NLL to be no worse than that grid on the fixture, within `1e-8`, plus determinism, the range, and the `T = 1` guarantee.
- Row NLL math stays `Math.Exp` in the current per-row order. `TensorPrimitives.Exp` is still not used. Parallelism is only a left-to-right sum of independent row contributions, and only when the packed element count is at least 8192.

## Proposed changes

### 1. Shared fitter

New internal type `src/Nivara.Extensions/AI/VdmTemperatureFit.cs`. Not public. No `PublicAPI` edit.

- Rectangular `float` rows for the linear head (already packed).
- Variable-length `double` rows for the cosine head, packed with an offset table because each example can have a different option count plus the implicit `none` logit.
- One row pass computes the NLL contribution and `dNLL/du = E_p[z] - z_label` with the same stable softmax.
- Bisection on `u` in `[exp(-5), exp(5)]`. If the derivative does not change sign, the convex minimum is the bound on that side. Compare the candidate with `u = 1` and keep the lower NLL.
- Delete the private grid, golden-section, and NLL copies from both heads. Both `CalibrateTemperature` methods call the shared fitter after they have built logits and labels.

### 2. Docs

- XML docs on both `CalibrateTemperature` methods: bounded inverse-temperature solve, same range, deterministic, NLL no worse than `T = 1`. Do not describe a 201-point grid.
- CHANGELOG Unreleased / Changed: one line. The public signatures do not change.
- `docs/DECISION-MODELS.md` only if a sentence still implies the old grid. No new citation, no new docs reference, so `DocsCoveragePins` should not move.

### 3. Tests

- `VdmLinearChoiceHeadTests`: replace temperature-equality with the grid by NLL no worse than a test-local copy of the old grid, determinism, range, and NLL `<=` baseline. Keep the large 256 by 32 case so the parallel path is still pinned.
- `CosineAbstentionChoiceHeadTests`: existing NLL `<=` baseline tests stay. Add determinism and a packed-scan case whose NLL matches a test-local scalar row sum at the returned temperature.

### 4. Measurements

Re-run `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --vdm-head-profile` after the fitter lands, or at least record the calibration columns if the train columns are unchanged and the run is too long to repeat in full. Update the PR body with the new calibration numbers. The mini-batch table does not change.

## Blast radius

- `VdmLinearChoiceHead.CalibrateTemperature` — callers: `VdmLinearChoiceHeadTests`, `VdmDecisionClientTests`. `Train` is not part of this change.
- `VdmCosineAbstentionChoiceHead.CalibrateTemperature` — callers: `CosineAbstentionChoiceHeadTests`. `Score` / `ComputeLogitsCore` stay. The fitter only replaces the search after logits exist.
- `VdmTemperatureCalibration` shape is unchanged.
- No sample call site names the grid. `samples/NivaraVdm` does not calibrate the cosine head.

## Measurements (inverse-temperature solve)

Same `--vdm-head-profile` command, Release, .NET 11.0.1, X64, median of 3 after 1 warmup. Not interleaved with the earlier runs. Train was not changed by this commit; those columns are noise relative to the previous profile and are not a new claim.

Calibration milliseconds, original grid, then packed parallel grid, then this solve:

- 1k × 3 × 384: 60.6, 81.1, 31.7
- 1k × 3 × 768: 57.0, 92.5, 5.7
- 1k × 20 × 384: 301.7, 74.9, 8.4
- 1k × 20 × 768: 307.9, 81.7, 9.7
- 1k × 100 × 384: 1601.6, 245.3, 23.3
- 1k × 100 × 768: 1655.2, 517.5, 38.1
- 10k × 3 × 384: 770.6, 159.3, 36.4
- 10k × 3 × 768: 697.6, 145.4, 57.1
- 10k × 20 × 384: 3774.5, 637.6, 116.7
- 10k × 20 × 768: 3233.9, 622.1, 58.3
- 10k × 100 × 384: 15889.9, 2571.0, 142.7
- 10k × 100 × 768: 14810.3, 2369.9, 563.5

The 10k × 100 × 768 cell is about 26× the original grid. The remaining dim-768 time is mostly `ForwardLogits`, which this change does not replace. Fitted NLL on the linear fixtures is no worse than the old grid within 1e-8.

## Verification

- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` if `docs/` changes
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Profile command above, Release
- Do not start the full suite

## Planned commits

1. `docs: plan shared VDM temperature solve in TODO.md`
2. `perf: share a bounded inverse-temperature fit across VDM heads`
3. Fix commits only if review finds a gap
4. `docs: remove TODO.md — plan executed` after both reviews clear

## Non-goals

- Changing `Train` or the mini-batch overload
- A Silk path
- `TensorPrimitives.Exp` in the NLL row
- Filing GitHub issues for these gaps

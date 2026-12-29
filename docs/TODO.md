# Issue #1299 — follow-ups from PR #2122

## GitHub issues log

- [ ] #1299 — frame-level batching follow-ups surfaced while implementing PR #2122 (tracked here; no duplicate issues filed)

## Problem

PR #2122 shipped additive frame-batch entry points on `TrainingLoop<T>` and `DataParallelTrainer<T>`, but left four bounded follow-ups:

1. `FrameDataset` (`src/Nivara/Data/FrameDataset.cs`) is `internal` to core, so external callers cannot feed `frame.Shuffle(...).Batch(...)` into the new public training constructors; `NivaraClassifier` sample migration was blocked.
2. `DataParallelTrainer<T>`'s per-epoch frame-batch provider calls `.ToArray()` over materialized `Batch<T>` tensors for the whole epoch, which holds every batch tensor in memory at once.
3. `DataParallelTrainer<T>` frame constructors only accept `string[] labelColumns`, unlike `TrainingLoop<T>`'s single `string labelColumn` convenience overloads.
4. Reproducing `DataLoader`'s `seed + epoch` reshuffle requires callers to manually restate that convention in every per-epoch provider.

## Proposed changes

1. **Expose `FrameDataset` publicly.** Promote `TrainTestSplit`, `DatasetExtensions`, `FrameDataset`, and the `Dataset`/`Datasets`/`NivaraDataset` static aliases to `public` with XML docs (CS1591 is an error); keep `FrameDatasetCore` internal. Add all public symbols to `src/Nivara/PublicAPI.Unshipped.txt`. No behavior changes to split/shuffle/batch/chunk/stratified ops.
2. **Migrate `samples/NivaraClassifier/Program.cs`** from `TensorDataset`/`DataLoader` to `TrainingLoop` over `epoch => trainFrame.Shuffle(opt.Seed + epoch).Batch(opt.BatchSize)`. Same `seed + epoch` RNG → exact batch-order parity with the previous sample behavior.
3. **Lazy per-chunk batch materialization in `DataParallelTrainer<T>`.** Store the per-epoch `IReadOnlyList<NivaraFrame>` (cheap `Slice` views) and call `TensorDataset<T>.CreateBatch` inside `getBatch(i)` on the worker that owns chunk `i`, preserving parallel semantics and gradient summation while avoiding epoch-wide `Batch<T>` tensor retention. Add a test pinning deferred enumeration/materialization.
4. **Single-label convenience overloads on `DataParallelTrainer<T>`** (`string labelColumn` for both the frame constructor and frame-batch provider constructor), mirroring `TrainingLoop<T>`; update `PublicAPI.Unshipped.txt` and add tests.
5. **`BatchPerEpoch` helper on `FrameDataset`.** Add `BatchPerEpoch(NivaraFrame frame, int batchSize, int epoch, bool shuffle = true, int? seed = null)` to `FrameDatasetCore` and all public entry points (`DatasetExtensions.BatchPerEpoch`, `FrameDataset.BatchPerEpoch`, aliases). Uses `seed + epoch` (or `epoch` when `seed` is null) exactly as `DataLoader.GetBatches(epoch)`; add parity tests across multiple epochs, with/without explicit seed, and `shuffle: false`.
6. **Docs and coverage pins.** Update `docs/AUTODIFF.md` with `BatchPerEpoch` guidance and the sample migration; check `DocsCoveragePins` (documents, citations, code citations, references) and revise only if coverage actually moved.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~TrainingTests|FullyQualifiedName~DataParallelTests|FullyQualifiedName~FrameDatasetTests|FullyQualifiedName~InferenceCliArgumentTests"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet pack src/Nivara/Nivara.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci` and same for `Nivara.Extensions`

## Blast radius

- `src/Nivara/Data/FrameDataset.cs` — public API expansion (~6 types, ~11 methods each, XML docs); downstream: all consumers, tests (`FrameDatasetTests`, `TrainingTests`, `DataParallelTests`), samples (`NivaraClassifier`).
- `src/Nivara/PublicAPI.Unshipped.txt` — additive public API entries only; package validation must stay clean against the shipped baseline.
- `src/Nivara/AutoDiff/Training/DataParallelTrainer.cs` — frame-batch provider path only; existing `DataLoader` path unchanged.
- `samples/NivaraClassifier/Program.cs` — training entry point; CLI arguments and options unchanged.
- `tests/Nivara.Tests/Data/FrameDatasetTests.cs`, `tests/Nivara.Tests/AutoDiff/DataParallelTests.cs` — new parity/lazy/single-label tests.
- `docs/AUTODIFF.md` and `DocsCoveragePins` review.

## Planned commits

1. `docs: plan PR #2122 follow-ups in TODO.md`
2. `Expose FrameDataset publicly with XML docs`
3. `Add BatchPerEpoch helper to FrameDataset`
4. `Migrate NivaraClassifier sample to frame-level batching`
5. `Materialize DataParallelTrainer frame batches lazily per chunk`
6. `Add single-label constructors to DataParallelTrainer`
7. `Add tests for public FrameDataset, BatchPerEpoch, lazy and single-label paths`
8. `Update docs and check coverage pins`
9. `docs: remove TODO.md — follow-ups completed`

# Issue #1299 — Wire TrainingLoop to frame-level batching (FrameDataset)

## GitHub issues log

- [ ] #1299 — Wire `TrainingLoop` / `DataParallelTrainer` to frame-level batching produced by `FrameDataset` (the issue being implemented)

## Problem

`FrameDataset` (issue #1291) delivers frame-level `SplitTrainTest`, `Shuffle`, `Batch`/`Chunk`, and `StratifiedSplit`, but `TrainingLoop<T>` and `DataParallelTrainer<T>` still consume `DataLoader<T>`/`TensorDataset<T>` directly. Split/shuffle/batch are therefore still training-loop internals rather than data operations feeding training.

## Proposed changes

1. **Single frame-batch materializer.** Add an internal helper on `TensorDataset<T>` to materialize a `Batch<T>` from a `NivaraFrame` batch and feature/label column names (row range `0..RowCount`), reusing `GetBatch`'s `ArrayPool<T>`, `[batch, cols]` shape, `requiresGrad` flags, and ADR-001 null rejection. Keep `GetBatch(ReadOnlySpan<int>)` intact for the `DataLoader` path.
2. **Additive `TrainingLoop<T>` entry points.**
   - `Func<int, IEnumerable<NivaraFrame>> batchesForEpoch` (per-epoch provider; supports exact parity with `DataLoader` per-epoch seeded reshuffle via `epoch => frame.Shuffle(seed + epoch).Batch(size)`).
   - `IEnumerable<NivaraFrame> batches` convenience (fixed sequence, wrapping `epoch => batches`).
   - Both accept feature column names and a single/multiple label column names; internally supply `Func<int, IEnumerable<Batch<T>>>` to the existing epoch loop. `Loader` property stays `DataLoader<T>` for back-compat and throws `InvalidOperationException` when accessed on frame-backed instances. Existing `DataLoader` ctor and behavior unchanged.
3. **Additive `DataParallelTrainer<T>` entry points.**
   - Frame-source convenience ctor `(model, NivaraFrame frame, featureColumns, labelColumns, batchSize, shuffle, seed, lossFn, optimizer, epochs, maxDop)` that constructs `TensorDataset`+`DataLoader` internally and preserves the existing index-chunking/parallel semantics exactly.
   - Frame-batch provider ctor `(model, Func<int, IEnumerable<NivaraFrame>> batchesForEpoch, featureColumns, labelColumns, lossFn, optimizer, epochs, maxDop)` where the caller owns shuffling and the trainer runs the existing forward/backward/gradient-sum logic over materialized per-epoch batches.
4. **Tests** in `tests/Nivara.Tests/AutoDiff/TrainingTests.cs` and `DataParallelTests.cs`:
   - Parity of `TrainingLoop` frame batches vs hand-rolled `DataLoader` (unshuffled fixed sequence and seeded per-epoch shuffled provider), including identical loss curves.
   - Same seed => identical batches and loss curves end-to-end.
   - ADR-001 null rejection across the new boundary.
   - Parity/determinism of the new `DataParallelTrainer` entry points.
5. **Optional sample migration** (`samples/NivaraClassifier`) only if low-risk and no behavior change.
6. **Docs** — update `docs/AUTODIFF.md` canonical training pattern if appropriate; check `DocsCoveragePins` counts (documents, citations, code citations) and revise only if required by changed coverage.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~TrainingTests|FullyQualifiedName~DataParallelTests|FullyQualifiedName~FrameDatasetTests"`
- Docs gate when `docs/` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`

## Blast radius

- `src/Nivara/AutoDiff/Training/TensorDataset.cs` — additive internal helper, `GetBatch` unchanged; covered by `TrainingTests`.
- `src/Nivara/AutoDiff/Training/TrainingLoop.cs` — additive ctor overloads and a `Func<int, IEnumerable<Batch<T>>>` provider field; existing ctor/`Run`/`Continue`/checkpoint hooks unchanged; `Loader` property documented. Downstream: tests (`TrainingTests`, `SerializationTests`), samples (`NivaraClassifier`, `NivaraChat`, `CrossFrameworkFraudNet`).
- `src/Nivara/AutoDiff/Training/DataParallelTrainer.cs` — additive ctor overloads and extraction of the per-epoch batch-execution core; existing ctor/`Run` unchanged. Downstream: `DataParallelTests`.
- Public API surface: additive only (new ctors), gated by `PublicApiAnalyzers` / `PublicAPI.*.txt` updates and package validation.
- Docs: any change to `docs/*.md` or `File.cs:NN` citations requires `DocsCoveragePins` review.

## Planned commits

1. `docs: plan issue #1299 in TODO.md`
2. `Add frame-batch materializer to TensorDataset`
3. `Add frame-batching entry points to TrainingLoop`
4. `Add frame-batching entry points to DataParallelTrainer`
5. `Add parity and determinism tests for frame-batched training`
6. `Migrate NivaraClassifier sample to frame-level batching` (optional)
7. `Update docs and coverage pins` (if required)
8. `docs: remove TODO.md — plan executed`

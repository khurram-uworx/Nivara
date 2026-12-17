# SpaceOps frame-native overloads and result frames (#1905)

## Problem

`SpaceOps` (`Nivara.AI`) only accepts `IReadOnlyList<ReadOnlyMemory<float>>` vector collections.
Callers holding embeddings in a `NivaraFrame` (`float[]` embedding column or `E0..E{n-1}`
dimension columns) must materialise per-vector `ReadOnlyMemory<float>` wrappers, and results are
plain records rather than Nivara frames that compose with filtering/sorting/joining.

Frame-native overloads and result frames are needed while keeping the existing list API as the
dependency-light core.

## Decisions adopted (recommended defaults from planning)

- **Buffering:** zero-copy row-major access is impossible for the documented `float[]` embedding
  column and for multi-dimension matrix frames (`NivaraFrame.TryGetRowMajorSpan<T>` only returns
  true for single-column frames; `CopyToRowMajor` fills nulls with `default`). Adapters instead
  read the embedding column once into one flat row-major `float[]` buffer and call new flat
  `ReadOnlySpan<float>` core overloads; no per-row `ReadOnlyMemory<float>` wrappers are created.
  Do not route through `ToEmbeddingMatrix` (intermediate per-dimension columns + zero-fill hazard).
- **Null policy:** reuse `NullEmbeddingReplacement` delegate. Any null embedding row with no
  replacement policy throws `InvalidOperationException` naming column, row, and policy; never
  silently maps nulls to zero vectors. All-null columns require an explicit `dimension`.
- **Population shift frame input:** two frames (`populationA`, `populationB`); the replacement
  policy receives the row index local to each frame.
- **Result schemas:** follow the issue lists exactly (no `Semantics` column). `Row` (int, 0-based
  original row index) is always included in `KnnOutlierScoresFrame`; optional source label column
  can be copied by name.
- **Adapter host:** partial `SpaceOps` in `src/Nivara.Extensions/AI/SpaceOps.Frame.cs`.
- **Flat core overloads:** cover k-NN outlier scores, leave-one-out centroid distances, membership
  by k-NN distance, nearest reference, and population-shift RBF MMD. `CompareChoiceLogits` already
  has flat and row overloads.

## Proposed changes

### 1. Flat row-major core overloads (`src/Nivara.Extensions/AI/SpaceOps*.cs`)

Add `ReadOnlySpan<float>` row-major overloads with `(rowCount, dimension)` shape validation
(positive counts, checked `rowCount * dimension`, exact span length) for:

- `SpaceOps.KnnOutlierScores`
- `SpaceOps.LeaveOneOutCentroidDistances`
- `SpaceOps.MembershipByKnnDistance`
- `SpaceOps.NearestReference`
- `SpaceOps.PopulationShiftRbfMmd`

Refactor shared kernels to operate on one flat `double[]` row-major buffer with per-row span
slicing of `TensorPrimitives.Dot`, replacing per-row `double[][]` allocations. Existing
`IReadOnlyList<ReadOnlyMemory<float>>` overloads adapt into the same shared core preserving
validation order/key phrases, float64 accumulation, 1e-12 norm floor, 4096-row k-NN matrix
threshold/on-the-fly path, xoshiro256**/SplitMix64 permutations, row limits, and non-posterior
semantics.

### 2. Frame adapters and result frames (`src/Nivara.Extensions/AI/SpaceOps.Frame.cs`)

- Private extraction helper resolving `float[]` column, dimension (explicit or inferred), homogeneous
  lengths (row-indexed errors), and null-replacement policy; fills one flat `float[]` row-major buffer.
- Frame extensions: `KnnOutlierScores`, `KnnOutlierScoresFrame`, `MembershipByKnnDistance`,
  `MembershipFrame`, `NearestReference`, `NearestReferenceFrame`, `PopulationShiftRbfMmd`,
  `PopulationShiftFrame`.
- `NearestReference` derives distinct labels from a label column in deterministic ordinal order and
  throws clearly on null labels.
- Result frames use typed `NivaraColumn` columns:
  - `KnnOutlierScoresFrame`: `Row`, `OutlierScore`, optional copied label column.
  - `MembershipFrame`: `IsMember`, `Distance`, `ReferenceCutoff`, `K`, `Quantile`.
  - `NearestReferenceFrame`: `Label`, `LabelIndex`, `Margin`, `BestScore`, `SecondBestScore`.
  - `PopulationShiftFrame`: `Shifted`, `PValue`, `EffectSize`, `Permutations`, `Bandwidth`,
    `Alpha`, `Test`.

### 3. Tests (`tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs`)

- Flat vs list parity bit-for-bit across all ops, including on-the-fly threshold path, zero vectors,
  seeded population shift.
- Null-free contiguous frame, sliced/chunked non-contiguous frame, frame with metadata columns.
- Null-bearing column: default throws; replacement policy honored; differs from zero-fill; all-null
  column with/without explicit dimension.
- Result frame schemas/order/one-row frames, filtering/sorting/joining via query/frame APIs.
- Invalid shape/dimension/finiteness/cancellation errors.

### 4. Public API and docs

- Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` with new public symbols.
- Add a frame-based example to the “Space operations” section of `docs/DECISION-MODELS.md` and update
  `DocumentationSnippetTests` ungated/total counts and arithmetic comment.
- Check `DocsCoveragePins` only if citations change; update when required.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace` and `--verify-no-changes --no-restore`
- Human confirmation required before full-suite runs; targeted filters may run as needed.

## Blast radius

- `src/Nivara.Extensions/AI/SpaceOps.cs`, `SpaceOps.Knn.cs`, `SpaceOps.PopulationShift.cs`,
  new `SpaceOps.Frame.cs`, `SpaceOpsResults.cs` (unchanged records), `PublicAPI.Unshipped.txt`.
- Existing `SpaceOps` list/row callers (samples `NivaraVdm`, `SpaceOpsAIFunctions`, tests) keep
  signatures; shared core refactor must preserve exact results/messages.
- `docs/DECISION-MODELS.md` and documentation snippet count pins.
- New tests under `tests/Nivara.Tests/Vdm/`.

## Planned commits

1. `docs: plan SpaceOps frame overloads in TODO.md`
2. `feat: add flat row-major SpaceOps overloads`
3. `feat: add SpaceOps frame adapters and result frames`
4. `test: cover SpaceOps frame overloads and null policy`
5. `docs: document and baseline SpaceOps frame APIs`
6. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] (none yet)

Reminder: as each task executes, create a GitHub issue immediately for any deferred work or
concern and record its number here; do not wait until the end of the plan.

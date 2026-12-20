# Issue 1903 — SpaceOps: Silk GPU pairwise distance/kernel and batched MMD

## GitHub issues log

- (none yet)

## Problem

Issue #1903 asks for an opt-in Silk (OpenCL) GPU path for the quadratic SpaceOps
(`NearestReference`-adjacent distance work, k-NN/membership distance matrix, and RBF-MMD population
shift), reusing existing `SilkLauncher.Gemm`/`GemmNt` kernels. CPU `SpaceOps` remains the
dependency-light default; GPU is opt-in via `SilkRuntime`.

Source: https://github.com/khurram-uworx/Nivara/issues/1903 (OPEN, enhancement/medium).
Dependency PR #1901 is merged; `SpaceOps` is on `main`.

## Grounding (G1) / constraints

- CPU reference semantics live in `src/Nivara.Extensions/AI/SpaceOps*.cs` (namespace `Nivara.AI`):
  - `SpaceOps.PopulationShift.cs`: `PopulationShiftRbfMmdCore` builds float64 norms, an `n*n` RBF
    kernel `exp(-0.5*(sqrt(max(0,||i||^2+||j||^2-2*dot))/bandwidth)^2)` (diag 1, symmetric), observed
    `Quadratic(K,w,n,scratch)` (`TensorPrimitives.Dot`), then deterministic xoshiro256** (SplitMix64
    seed) permutations with p-value `(1+exceed)/(permutations+1)`. Limits default 512/1024.
  - `SpaceOps.Knn.cs`: `KnnOutlierScoresCore` computes squared-Euclidean distance matrix for
    `n <= PairwiseMatrixThreshold (4096)` else on-the-fly; k-th via bounded max-heap. Membership
    normalizes with 1e-12 norm floor (zero vectors valid), cosine distance `max(0,1-dot)`, member
    self k-th quantile cutoff.
  - `SpaceOps.cs`: validation/copy helpers (`CopyRowMajor` float->double), `IsFinite`, distance
    scoring. Results in `SpaceOpsResults.cs` preserve non-posterior semantics.
- Silk surface (`src/Nivara.Extensions/Silk/`, namespace `Nivara.Silk`):
  - `SilkRuntime` is `public sealed unsafe class : IDisposable` (`Allocate/Upload/Download/Run/Finish/Release`).
  - `SilkLauncher` is `internal static` (same assembly). `Gemm(a,b,c,aRows,aCols,bCols)` = A*B
    (float32, row-major). `GemmNt(a,b,c,aRows,aCols,bCols)` = A*B^T (B stored as bCols x aCols).
  - For row-major X (n x d), Gram `G=X*X^T` uses `GemmNt(runtime, x, x, g, n, d, n)`.
- Precision: CPU is float64; Silk GEMM is float32. GPU path must document/stay within a stated
  precision bound; permutation stream must remain the reference xoshiro256** sequence.

## Proposed changes

1. **`src/Nivara.Extensions/Silk/SilkSpaceOps.cs`** (new, `namespace Nivara.Silk`, public static).
   - `PairwiseSquaredEuclideanDistances(SilkRuntime runtime, ReadOnlySpan<float> rowMajor, int rowCount, int dimension)` (and list overload) -> `double[]` n*n (or row-major) / expose Gram-derived distances.
   - `PairwiseCosineDistances(...)` (Gram-derived; zero-norm => 0 per reference norm floor semantics where applicable).
   - `RbfKernelFromSquaredDistances(...)` / `RbfKernel(SilkRuntime runtime, ...)` elementwise over distances.
   - `KnnOutlierScores(SilkRuntime runtime, ...)` mirroring `SpaceOps.KnnOutlierScores` overloads: GPU Gram (`GemmNt`) -> CPU-derived squared-Euclidean distance matrix -> CPU bounded max-heap k-th selection (initially). Fallback/guard for large n documented (matrix path only; respects existing threshold/limits as appropriate).
   - `MembershipByKnnDistance(SilkRuntime runtime, ...)` mirroring `SpaceOps.MembershipByKnnDistance`: GPU Gram -> CPU cosine distances (1e-12 norm floor) + CPU heap/quantile cutoff. Preserves result semantics.
   - `PopulationShiftRbfMmd(SilkRuntime runtime, ...)` mirroring `SpaceOps.PopulationShiftRbfMmd`: validate same inputs/limits; build Gram via GPU, derive RBF kernel on CPU (float64) from Gram-derived distances; build deterministic weight permutations (reference xoshiro256**); batch permutation quadratics via GEMM(s) (`W*K` then diagonal of `T*W^T` / rowwise dot) with float32 GEMM but stated precision bound; return `PopulationShiftResult`.
   - Internal helpers: row-major copy/validation reuse `SpaceOps` patterns (internal access in same assembly where possible) or local validation matching CPU messages; buffer alloc/upload/download/release via `SilkRuntime`.
2. **Public API baseline** — add new public symbols to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.
3. **Tests** (`tests/Nivara.Tests/Vdm/` or `tests/Nivara.Tests/Silk/`):
   - CPU/GPU parity tests `[Category("Gpu")]` for Gram-derived distances, RBF, KnnOutlierScores, MembershipByKnnDistance, PopulationShiftRbfMmd (fixed seed) within stated precision bound; skip cleanly when OpenCL unavailable.
   - CPU-only fallback/argument-validation tests in normal suite (no GPU) where feasible (validation paths / CPU fallback selection).
4. **Docs** — `docs/DECISION-MODELS.md` gains a short "GPU (Silk, opt-in)" subsection describing CPU/GPU boundary and precision; no fenced csharp block (avoids snippet-gate count churn) unless needed. If a fenced block is added, update docs gate counts per AGENTS.
5. **Perf probe (optional, human-run only)** — extend `tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs` or add a Silk mode; record command/artifact notes, do not run benchmarks.

## Verification

- `dotnet build Nivara.slnx -c Release`
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SpaceOps|FullyQualifiedName~Silk"`
- Docs gate if docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace` + `--verify-no-changes --no-restore`
- Benchmarks human-run only (n=512/1024, d=128/384/768), not executed by agent.

## Blast radius

- New public type `SilkSpaceOps` in `Nivara.Extensions` (Silk namespace) — additive only; no changes to `SpaceOps` behavior/signatures.
- Uses internal `SilkLauncher`/`SilkKernels`/`SilkRuntime` (same assembly) — no core changes.
- Touches PublicAPI.Unshipped for Nivara.Extensions only.
- Risk: float32 vs float64 numeric drift; OpenCL availability/driver quirks (GPU tests must skip cleanly). No change to default CPU path.

## Planned commits

1. `docs: plan SpaceOps Silk GPU path in TODO.md`
2. `feat: add SilkSpaceOps GPU distance and MMD operations`
3. `test: add SilkSpaceOps parity and validation coverage`
4. `docs: document SpaceOps Silk GPU boundary` (if needed) / update docs counts
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

## Reminder

As each task executes, if you find deferred work or a concern outside this plan, create a GitHub
issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in the
GitHub issues log above.

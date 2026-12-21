# 1906: OpenBLAS Gram-matrix experiment for SpaceOps k-NN / membership / MMD

## GitHub issues log

- [ ] #1906 — SpaceOps: OpenBLAS Gram-matrix experiment for k-NN/membership/MMD (this plan)

## Problem

`KnnOutlierScoresCore` (`src/Nivara.Extensions/AI/SpaceOps.Knn.cs:162`), `MembershipByKnnDistanceCore` (`src/Nivara.Extensions/AI/SpaceOps.Knn.cs:229`), and `PopulationShiftRbfMmdCore` (`src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs:148`) spend most time in O(n^2*d) pairwise dot products. `Nivara.Extensions.Blas` already provides an opt-in OpenBLAS path (`NivaraBlas` / `IGemmProvider` / `OpenBlasGemmProvider` with `MatMul(double, ..., bTransposed)` / `Dgemm`; registration via `ProviderRegistry` / `GemmProviders.Current`, visible to Extensions through core `InternalsVisibleTo`).

Issue: https://github.com/khurram-uworx/Nivara/issues/1906

## Blast radius

- **Code (change):** `src/Nivara.Extensions/AI/SpaceOps.Knn.cs` (KnnOutlierScoresCore, MembershipByKnnDistanceCore), `src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs` (PopulationShiftRbfMmdCore; `Quadratic` stays as-is). Possibly a small private Gram helper in `SpaceOps` (`src/Nivara.Extensions/AI/SpaceOps.cs`) to avoid duplication.
- **Code (optional, user-suggested):** `src/Nivara.Extensions/Blas/NivaraBlas.cs` + `BlasOptions` + `src/Nivara.Extensions/PublicAPI.Unshipped.txt` if we add a "required/throwOnFailure" registration option (see Decisions).
- **No change:** public SpaceOps signatures/behavior, frame overloads (`SpaceOps.Frame.cs`), Silk (`SilkSpaceOps.cs`), core provider seam, default scalar path.
- **Tests:** `tests/Nivara.Tests/Vdm/SpaceOpsVectorOpsTests.cs`, `SpaceOpsPopulationShiftTests.cs`, `SpaceOpsFrameTests.cs` (existing must stay green); add parity tests (BLAS vs scalar) in VDM test area. BLAS registration tests live under `tests/Nivara.Tests/` (Blas*).
- **Docs:** `docs/BLAS.md` (mention SpaceOps Gram opt-in / numerical note if needed); no new gated fenced csharp blocks planned. `DocsCoveragePins` unchanged unless a doc/citation count changes.

## Decisions / red flags (resolve before implementation)

1. **(user-raised) Forced/required registration option**: expose a `ThrowOnFailure` (default false) on `BlasOptions` and `required/throwOnFailure` arg on `UseBlas`/`EnterBlas` so benchmarks/tests can fail loudly when BLAS is unavailable instead of silently running scalar. Preserve current bool/null behavior when false. *Proposed; confirm shape/name with human (G1).*
2. **Memory/threshold for Gram**: KnnOutlierScores currently materializes an `n*n` distance matrix only when `n <= PairwiseMatrixThreshold (4096)` and uses on-the-fly otherwise. Gram also needs `n*n`. Plan: use Gram only when a GEMM provider is registered AND `n <= PairwiseMatrixThreshold`; keep on-the-fly for `n > 4096` so default/memory profile is unchanged. Membership currently has no `n*n` matrix (on-the-fly self distances); Gram would allocate `n*n` — plan: use Gram when provider registered (opt-in) and document the allocation; realistic member counts are small. PopulationShift already allocates `n*n` kernel and is capped (<=1024 combined default) — natural fit.
3. **Precision**: both paths double (`double MatMul` / Dgemm vs `TensorPrimitives.Dot` over double). Accumulation order differs => not bit-identical; parity tests will assert within a stated tight bound (and exact where mathematically identical). Default path remains bit-identical to today (no code path change when provider is null).
4. **No public SpaceOps API change**: gate is internal `GemmProviders.Current is { } provider` (same as TensorsHelper). No new mandatory dependency.

## Proposed changes (logical units)

### Commit 1 — plan
- This file.

### Commit 2 — (optional, if confirmed) BLAS registration "required/throwOnFailure" option
- Add `ThrowOnFailure` to `BlasOptions` (default false). Thread through `UseBlas`/`EnterBlas` overloads (optional arg, default false) so required failure throws `InvalidOperationException` with `LastDiagnostic`; non-required preserves existing return-null/false behavior.
- Update `PublicAPI.Unshipped.txt` for Extensions if signature/property added.
- Tests: registration-required throws when unavailable / does not throw when available-or-not-required as appropriate (follow existing Blas test patterns).

### Commit 3 — Gram-matrix path for KnnOutlierScoresCore
- Add private helper (e.g. `TryBuildGramMatrix` / `BuildGram`) that allocates `double[n*n]` and calls `provider.MatMul(rows, rows, gram, m:n, k:dimension, n:n, bTransposed:true)`; returns null when no provider.
- In `KnnOutlierScoresCore`, when provider registered and `n <= PairwiseMatrixThreshold`: build Gram, compute per-row k-th nearest using `max(0, G[i,i]+G[j,j]-2*G[i,j])` (no separate distance matrix; read Gram on-the-fly per row) or reuse a distance buffer — preserve existing heap/selection logic. Keep existing matrix path (distance-matrix) for no-provider case and existing on-the-fly path for `n > PairwiseMatrixThreshold`.
- Cancellation checks preserved.

### Commit 4 — Gram-matrix path for MembershipByKnnDistanceCore
- When provider registered: build Gram over normalized members (`n*n`). Self k-th cosine distance per row uses `max(0, 1 - G[i,j])` (diagonal ~1; clamp). Candidate distances still computed against normalized members (cheap O(n*d), one candidate) OR via dot with normalized rows; keep simple/correct.
- Preserve default on-the-fly path when no provider.

### Commit 5 — Gram-matrix path for PopulationShiftRbfMmdCore
- When provider registered: compute Gram via MatMul. Build RBF kernel from Gram (save diagonal, then `kernel[i,j]=exp(-0.5*(sqrt(max(0, Gii+Gjj-2*Gij))/bandwidth)^2)`, diagonal 1). Can transform in place over a single rented n*n buffer (copy diag to n-length array) or use separate buffers (n<=1024 so trivial). Keep `Quadratic` and permutation logic unchanged.
- Preserve default path when no provider.

### Commit 6 — parity tests (BLAS vs scalar)
- Add tests that run the same inputs through scalar/default and BLAS-registered paths and assert within stated precision bound (and exact where expected). Cover: KnnOutlierScores (k=1,k=2, n<=threshold matrix case; include >threshold on-the-fly case to confirm unchanged/default selection), MembershipByKnnDistance (quantile/k/default-k), PopulationShiftRbfMmd (fixed seed => deterministic permutation stream; compare p-value/effect/shifted within bound; include small-n closed-form case).
- Tests skip/guard cleanly when OpenBLAS not available (follow existing BLAS test conventions; use `NivaraBlas.EnterBlas` scoped registration). Do not make OpenBLAS a required test dependency.

### Commit 7 — docs / pins / cleanup
- Update `docs/BLAS.md` (or add a short note) documenting SpaceOps Gram opt-in, double-precision preserved, numerical-difference note, and "no change when not registered". Only if factual.
- Revisit `DocsCoveragePins` only if counts changed (run docs tests).
- G2 reviews, then `git rm docs/TODO.md` commit.

## Verification

- `dotnet build Nivara.slnx -c Release` (warnings-as-errors).
- `dotnet format Nivara.slnx whitespace` + `--verify-no-changes --no-restore` before committing.
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"` and any new BLAS-parity test filter.
- Docs tests if docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Benchmarks (human-run only, per AGENTS / issue): n=512/1024, d=128/384/768; include n=1024 population-shift cap and n=4096 k-NN matrix threshold; interleaved A/B, median ratio; report speedup or negative result. Do not run myself unless explicitly approved.

## G1 grounding notes (to fill after plan commit)

- [ ] microsoft-learn grounding (TensorPrimitives/GEMM/BLAS-relevant? confirm no new .NET API assumptions)
- [ ] code-memory blast radius confirmed (KnnOutlierScoresCore/MembershipByKnnDistanceCore/PopulationShiftRbfMmdCore callers = public overloads + frame overloads only; Quadratic internal)
- [ ] decision 1 (forced option) confirmed with human

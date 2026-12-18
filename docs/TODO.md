# Plan: Issue #1939 — SpaceOps MMD quadratic uses TensorPrimitives (trust platform)

## GitHub issues log

- [ ] #1939 — SpaceOps MMD: evaluate opt-in TensorPrimitives quadratic path under explicit parity policy (this work)

## Problem

`SpaceOps.PopulationShiftRbfMmd` computes the biased quadratic MMD (`w^T K w`) in `Quadratic(double[] kernel, double[] weights, int n)` (`src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs:209-221`) using a scalar nested loop. It is called once for the observed statistic and once per permutation (default 199) from `PopulationShiftRbfMmdCore` (`:180`, `:189`).

PR #1936 measured a `TensorPrimitives.Dot`-based form (same shape as `tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs`) and kept scalar because SIMD summation order changed a seeded reference tie case:
- `n=512`: 70.58 ms → 20.40 ms (3.46× faster), `n=1024`: 288.09 ms → 86.65 ms (3.32× faster) (Release x64, median of 7 interleaved rounds, 199 permutations, `--spaceops-mmd`).
- Tie case: identical 3+3 populations — scalar seeded `P=0.1`, effect `1.1102230246251565E-16`; TensorPrimitives `P=1`, effect `0`.

The tie is a mathematically degenerate case (true MMD is 0); the scalar result is a floating-point accumulation-order artifact, not a mathematical invariant. `TensorPrimitives.Dot` is the first-party platform API for this reduction and is already used in the same file for kernel construction (`:154`, `:168`).

Decision (human, 2026-12-18): **trust the platform and keep things consistent and simple**. Use `TensorPrimitives.Dot` as the default (no opt-in flag / no dual path). Accept the documented cross-OS/architecture reduction-order contract.

## Grounding (G1)

- Microsoft Learn (verified): `TensorPrimitives.Dot<T>` / `Dot(ReadOnlySpan<double>, ReadOnlySpan<double>)` computes BLAS1 dot without intermediate product storage. Official remarks: "This method may call into the underlying C runtime or employ instructions specific to the current architecture. Exact results may differ between different operating systems or architectures." Same contract on `Sum`; .NET floating-point guide states vectorized reductions may add elements in a different order depending on hardware vector width, so rounded results can differ — "Each order is valid".
- No more-specific TensorPrimitives API exists for a bilinear/quadratic form; `Dot` is the correct primitive (row dot + outer dot). `FusedMultiplyAdd` is element-wise (not a reduction). `Distance`/`SumOfSquaredDifferences` are not drop-in replacements for the kernel's clamped `max(0, ||a||^2+||b||^2-2*dot)` formula.
- Codebase pattern: `SpaceOps.PopulationShift.cs` already imports `System.Numerics.Tensors` and uses `TensorPrimitives.Dot` for norms/pairwise dot. `tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs` already contains the candidate A/B form (`QuadraticTensorPrimitives`).
- Blast radius assessment: see below.

## Proposed changes

1. **`src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs`** (core change)
   - `PopulationShiftRbfMmdCore`: rent a `double[n]` scratch buffer from `ArrayPool<double>.Shared` for the quadratic row-products (in addition to the existing `kernel` rent). Pass it to `Quadratic`. Return both buffers in `finally`.
   - `Quadratic`: replace scalar nested loop with the TensorPrimitives form:
     - `for i: products[i] = TensorPrimitives.Dot(kernel.AsSpan(i * n, n), weights)`
     - `return TensorPrimitives.Dot(weights, productsSpan)`
     - Signature becomes `static double Quadratic(double[] kernel, double[] weights, int n, double[] scratch)` (or span-based) — internal/private, no public API change.
   - XML remarks (both `PopulationShiftRbfMmd` overloads): add a short note that the quadratic reduction uses `TensorPrimitives.Dot` and that floating-point reduction order may differ across OS/architectures per the TensorPrimitives contract; a fixed seed reproduces the permutation stream, but exact p-value/effect can differ at floating-point ties across architectures.

2. **`tests/Nivara.Tests/Vdm/SpaceOpsPopulationShiftTests.cs`** (test update)
   - Reframe `PopulationShiftRbfMmd_IdenticalPopulations_PreservesReferenceTieOrder` to assert the mathematical/platform-valid invariant for identical populations (no shift; p-value not significant; effect size near zero / non-negative tiny value), not the scalar accumulation-order tie artifact (`P==0.1`, `EffectSize > 0` from 1e-16 noise). Rename to reflect invariant (e.g. `IdenticalPopulations_ReportsNoShiftWithNearZeroEffect`).
   - Keep `PopulationShiftRbfMmd_IdenticalPopulations_ReturnsPValueOne` (already asserts invariant-style properties) and all other existing tests unchanged.
   - Rationale (recorded): the previous pinned values encoded scalar-order tie-break behavior; both 0.0 and 1e-16 effect are valid IEEE reductions. Trusting the platform means asserting semantics, not a specific accumulation order.

3. **No public API / no PublicAPI.Unshipped.txt change** — signature and public surface unchanged. Behavioral note is documented in XML remarks; no opt-in switch.

4. **Docs** — no `docs/DECISION-MODELS.md` change required (issue suggested it only if an opt-in path ships). XML remarks carry the contract note.

## Blast radius

- **Code:** `src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs` only (private `Quadratic` + `PopulationShiftRbfMmdCore` + XML remarks). No changes to `SpaceOps.Frame.cs` overload signatures/behavior, `SpaceOpsResults.cs`, or public API.
- **Callers:** `PopulationShiftRbfMmdCore` is the single internal core used by both public overloads (`IReadOnlyList<ReadOnlyMemory<float>>` and row-major span) and the frame overloads delegate to the span overload. All routes go through this core.
- **Tests:** `tests/Nivara.Tests/Vdm/SpaceOpsPopulationShiftTests.cs` (direct), `tests/Nivara.Tests/Vdm/SpaceOpsFrameTests.cs` (frame route, asserts result matches direct path — should remain green). Perf probe `tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs` is unaffected (standalone copy of both forms).
- **Risk:** numerical tie-break behavior at exact floating-point ties may differ across OS/arch (documented TensorPrimitives contract, accepted by decision). Non-degenerate cases (separated populations, closed-form) remain covered by existing tests.

## Verification

- [ ] `dotnet build Nivara.slnx -c Release`
- [ ] Ask before running tests; then `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOpsPopulationShiftTests|FullyQualifiedName~Nivara.Tests.Vdm.SpaceOpsFrameTests"`
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- [ ] (human-run, not agent-run/polled) `dotnet run --no-build -c Release --project tests/Nivara.PerformanceTests -- --spaceops-mmd` — sequential, record medians.
- [ ] Review branch (G2): branch-as-a-whole + branch-vs-TODO; confirm `DocsCoveragePins` unaffected (no docs/citation changes).

## Planned commits

1. `docs: plan #1939 SpaceOps MMD quadratic via TensorPrimitives`
2. `perf: use TensorPrimitives.Dot for SpaceOps MMD quadratic` (code + test reframe + remarks)
3. (only if needed) fix commit from G2 review
4. `docs: remove TODO.md — plan executed` (after G2 clears)

## Notes

- Follow AGENTS.md: do not push; ask before running tests; do not use `/dev/null`; whitespace format gate before push.
- No new public API; no `PublicAPI.Unshipped.txt` edit expected.
- Probe/harness: existing `--spaceops-mmd` mode already covers this; no new probe needed.

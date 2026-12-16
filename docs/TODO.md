# Plan: SpaceOps TensorPrimitives-powered MMD quadratic form (#1904)

## Problem

`SpaceOps.Quadratic` in `src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs`
computes `w^T K w` with a scalar nested loop. `PopulationShiftRbfMmd` calls it
once for the observed statistic and once per permutation (default 199), so the
quadratic form is the dominant cost after kernel construction. The same file
already uses `TensorPrimitives.Dot` for row norms and pairwise kernel distances.

## Proposed changes

1. Replace the scalar inner/outer reductions in `Quadratic` with
   `TensorPrimitives.Dot` per row plus a final `TensorPrimitives.Dot(weights, products)`.
2. Hoist the pooled scratch buffer into `PopulationShiftRbfMmd` (rent once from
   `ArrayPool<double>.Shared`, pass `Span<double>` to `Quadratic`, return in
   `finally`) so each permutation does not rent/return a buffer. Slice the rented
   buffer to `n` before use.
3. Keep the public API unchanged; `Quadratic` is private and has one caller.
4. Add a human-run A/B performance helper mode (`--spaceops-mmd`) to
   `tests/Nivara.PerformanceTests` comparing scalar and TensorPrimitives
   quadratic forms at `n = 512` (256+256) and `n = 1024` (512+512) with 199
   permutations, using interleaved A/B rounds after warmup, plus an end-to-end
   `PopulationShiftRbfMmd` measurement. No timing assertions in normal tests.
5. Probe lifecycle: no existing `Nivara.SimdProbe` or `Nivara.PerformanceTests`
   mode covers SpaceOps MMD. Stage a temporary probe under
   `C:\Users\khurram\AppData\Local\Temp\opencode\`, evaluate, then promote the
   reusable A/B harness to `tests/Nivara.PerformanceTests` and delete the temp
   copy.

## Parity / summation-order decision

`TensorPrimitives.Dot` uses SIMD reduction order, which may differ in the last
bits from scalar left-to-right accumulation and may depend on CPU vector width.
Before finalizing, compare old vs new seeded `PopulationShiftRbfMmd` outputs
(p-value and effect size) on representative inputs, including exact-tie-prone
symmetric/identical populations. If seeded p-values change at ties or
bit-for-bit cross-machine reproducibility is required, stop and ask the human
whether to keep the scalar loop for reference parity or document the SIMD
summation-order difference. Otherwise document the change in the commit/PR.

## Blast radius

- `src/Nivara.Extensions/AI/SpaceOps.PopulationShift.cs` (private `Quadratic`
  and scratch buffer in `PopulationShiftRbfMmd`).
- `tests/Nivara.Tests/Vdm/SpaceOpsPopulationShiftTests.cs` (targeted coverage;
  add seeded/parity test if stable).
- `tests/Nivara.PerformanceTests/Program.cs`, new helper file(s), and
  `tests/Nivara.PerformanceTests/README.md` (human-run benchmark mode).
- No public API changes, no `PublicAPI.*.txt` changes, no docs pin changes
  expected (do not edit `docs/DECISION-MODELS.md` unless documenting the
  summation-order behavior).

Dependency trace via code-memory: `SpaceOps.Quadratic` is called only by
`SpaceOps.PopulationShiftRbfMmd`; `PopulationShiftRbfMmd` is covered by
`Nivara.Tests.Vdm.SpaceOpsPopulationShiftTests`.

## Verification steps

- `dotnet build Nivara.slnx -c Release`
- Targeted tests:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOpsPopulationShiftTests"`
- Targeted SpaceOps namespace tests:
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Vdm.SpaceOps"`
- `dotnet format Nivara.slnx whitespace`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Run the `--spaceops-mmd` benchmark in Release and record measured results.
- Docs gate only if docs changed; review `DocsCoveragePins` at G2.

## Planned commits

1. `docs: plan SpaceOps MMD TensorPrimitives work in TODO.md`
2. `perf: use TensorPrimitives for SpaceOps MMD quadratic form`
3. `test: cover seeded SpaceOps MMD parity/ties` (if new test is warranted)
4. `perf: add SpaceOps MMD A/B benchmark mode`
5. `docs: remove TODO.md - plan executed`

## GitHub issues log

- [ ] None discovered yet — record any deferred work here immediately.

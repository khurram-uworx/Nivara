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

Decision (G1, human-cleared): adopt TensorPrimitives only if the seeded p-value
parity corpus is unchanged; otherwise keep the scalar loop and document the
measured negative result.

Measured parity corpus (same inputs, Release, X64):

- before (scalar): identical 3x3 P=0.1, effect=1.1102230246251565E-16
- after (TensorPrimitives): identical 3x3 P=1, effect=0
- other 8 corpus cases: p-values unchanged; two effect sizes differed in the
  last bit
- official docs state TensorPrimitives.Dot exact results may differ across
  OS/architectures

Outcome: parity failed -> reverted to the scalar loop, added the design comment
and a regression test pinning the reference tie order. Benchmark helper results
(Release, X64, median of 7 interleaved rounds, 199 permutations):

- n=512: scalar 70.58 ms, SIMD 20.40 ms (3.46x faster)
- n=1024: scalar 288.09 ms, SIMD 86.65 ms (3.32x faster)
- exact-tie probe: scalar observed=1.232595164407831E-32, SIMD observed=0
- synthetic n=512/1024 p-values matched (observed deltas -1.889E-17/-4.151E-18)

Probe lifecycle: temp parity harness first at
`C:\Users\khurram\AppData\Local\Temp\opencode\spaceops-mmd-parity` (baseline vs
modified source); reusable A/B promoted to
`tests/Nivara.PerformanceTests/SpaceOpsMmdProbe.cs` as `--spaceops-mmd`;
temporary copy to be deleted after branch review.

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

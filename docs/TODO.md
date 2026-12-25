# Issue 2059 follow-up: process-first cold and GEMV alternatives

The 2026-12-25 product comparison on PR #2062 is not a speed claim. Two gaps remain in that record. Address them on `khurram/2059` and update the existing PR. Do not open new GitHub issues.

Reminder: deferred work that is outside this plan is listed at the bottom and is not filed unless the human asks.

## GitHub issues log

- [x] #2059 — product comparison recorded. These gaps stay on that PR.

## Problem

1. Process-first cold is missing. `TimeProductSession` runs after the raw section, which has already compiled the CLBlast kernel and called OpenBLAS. The printed cold is the first sample of that line, not the first call in the process.
2. The GEMV loss is unexplained. Resident `Gemv` lost to one-thread OpenBLAS on hidden-768 (5.06×) and vocab (3.89×, and 3.61× managed). The record does not say whether another legal product submission of the same math does better.

## Proposed changes

No product API change. `ClBlastDeviceBlas.Gemv` stays the NoTrans short call. `FillCache` is not called. A wrong transpose still fails. Double is not in these runs.

### Process-first cold

Add `clblast-cold` beside the existing `clblast` mode. It is a separate process and the first CLBlast use in that process. No smoke cases, no raw P/Invoke section, no `CLBlastClearCache`.

For each float probe shape, print one cold sample only:

- managed: first `GradKernels.MatMulTransposedB` after `UseManaged`
- OpenBLAS: first same call while `UseOpenBlas(threadCount: 1, openBlasThreads: 1)` is held, or UNAVAILABLE
- resident: upload once outside the sample, then the first `Gemm`/`Gemv` plus `Queue.Finish`

Check the product download against the existing reference. Small transposed-B GEMM still rejects a non-transposed reading. Do not print steady. The warm steady table already exists.

### GEMV alternative

On the three probe GEMV shapes only, in the same cold process after the cold samples, time one extra resident submission and its steady median. The math is the existing GEMV: `y[n] = A[n, k] * x[k]`.

The alternative is the short GEMM call with `m=1`, `n=outputs`, `k=inputs`, `bTransposed: true`, B stored `[n, k]`. That is the same orientation `MultiplyCore` uses for single-row GEMV. It is not a new API.

Print it on its own line: `resident-gemm`. Upload excluded, finish included. Check it against the GEMV reference. If it matches the wrong layout, fail. Do not replace the `Gemv` line and do not change `ClBlastDeviceBlas.Gemv`.

If this call beats one-thread OpenBLAS on hidden-768 or vocab, the record says so and names the call. Switching the short `Gemv` to that call is not part of this plan.

## Verification

One command at a time, Release, AC power:

```powershell
dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-cold
```

Do not re-run `clblast`. The 2026-12-25 table stays. Add a dated section next to it. Update the BLAS document only to point at the new cold and GEMV lines. No speed claim unless this run shows a resident benefit over both host-span and managed on the shapes a caller would keep resident, which the previous run already refused for GEMV.

`dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR update. Docs pins: no new `File.cs:NN` citation and no new document file. Confirm `DocsCoverageTests` if a path mention is added.

## Planned commits

1. `docs: plan process-first CLBlast cold and GEMV alternative in TODO.md`
2. Add `clblast-cold` and the GEMV-as-GEMM line
3. Record that run
4. `docs: remove TODO.md — plan executed`

## Blast radius

- New mode string in `tests/Nivara.GpuProbe/Program.cs`. No other mode changes.
- New methods on `ClBlastProbe`. `TimeProductSession` and the published four-line table stay.
- No change to `ClBlastDeviceBlas`, `NivaraBlas`, or core contracts.
- Downstream tests: existing GPU fixture still owns wrong-transpose and `-2044`. This mode does not weaken them.

## Out of scope

- Changing `Gemv` to call GEMM internally.
- A host-span adapter.
- `FillCache`.
- Replacing the 2026-12-25 steady table.

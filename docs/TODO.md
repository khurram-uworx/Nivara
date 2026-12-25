# Issue 2059: record resident CLBlast against host-span and managed

Measure the product CLBlast session against host-span OpenBLAS and the managed path. The existing tables in `docs/research/CLBLAST.md` exclude upload and are not that evidence. Do not write a speed claim in `docs/BLAS.md` until this record exists.

Reminder: if a task surfaces deferred work, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold it in memory. The human asked to approve follow-up issues before they are opened, so record candidates here and ask before `gh issue create`.

## GitHub issues log

- [ ] #2059 — record resident device GEMM/GEMV against host-span OpenBLAS and managed (this plan)

## Problem

`TimeProductSession` in `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` prints one product-API line: transposed-B SGEMM `64x128x96`, cold and steady, upload excluded, `Queue.Finish` included. It does not print OpenBLAS or managed on that call, and it does not cover GEMV.

The raw probe already times CLBlast (upload excluded, `clFinish` included) against OpenBLAS for the Nivara shapes. Those ratios are not the product-session evidence. A wrong transpose must still fail. Double remains a capability skip on `-2044`, not a float conversion.

## Proposed changes

Extend the existing `clblast` mode. Do not add a mode, a host-span adapter, or a `FillCache` call.

For each float probe shape, print four lines. Cold is the first sample of that line. Steady is the median of `--rounds` after that cold. Buffer creation stays outside both samples.

Shapes, already listed in `docs/research/CLBLAST.md`:

- GEMM transposed-B: `64x128x96`, `8x768x768`, `256`, `512`, `1024x1024x64` (`m`, `k`, `n`).
- GEMV: `n=768 k=768`, `n=4096 k=4096`, `n=30522 k=768`.

Lines, in this order:

1. Managed. `NivaraBlas.UseManaged()`, then `GradKernels.MatMulTransposedB`. That is the same entry `MultiplyCore` uses when `GemmProviders` / `GemvProviders` are clear. GEMV is the single-row form (`aRows == 1`).
2. Host-span OpenBLAS. `UseOpenBlas(threadCount: 1, openBlasThreads: 1)`, then the same `GradKernels` call. Dispose the scope before the device samples. Missing DLL prints UNAVAILABLE and is not a numeric failure.
3. Resident. Buffers uploaded once, outside the timer. Sample is `ClBlastDeviceBlas.Gemm` / `Gemv` plus `Queue.Finish`.
4. Round-trip. Each sample is `CopyToDevice` plus that call plus `Queue.Finish` plus `CopyToHost`. Copies are already blocking. Finish stays in the sample because the resident call includes it. Round-trip cold is after resident cold, so it is not a second kernel compile.

The raw section above this block may already have compiled the CLBlast kernel and called OpenBLAS. The printed header says so. This is not a speed claim.

After the four timings, check the product download against the existing full reference (`FloatTol` `1e-3`). For GEMM shapes with `m*k*n` at or below 8,000,000, a result that matches the non-transposed reading still fails. Double is not a column in this table. `RunNivaraDgemm` stays the `-2044` skip.

`docs/research/CLBLAST.md` gets a dated section after the Release run. Name the machine, what each column includes, and cold versus steady. The old upload-excluded tables stay as history. `docs/BLAS.md` gets a speed sentence only if resident steady beats both OpenBLAS and managed on the shapes a caller would keep resident, and that sentence must say the round-trip is a different line. A mixed result is "there is not one".

`tests/Nivara.GpuProbe/README.md` describes the four lines. No new `File.cs:NN` citation, so the doc pins should not move. Confirm at review.

## Verification

1. `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release`
2. One command, alone, after the Release build. The human is on AC power for this run:

```powershell
dotnet run -c Release --no-build --project tests/Nivara.GpuProbe -- clblast
```

`lib/clblast.dll` (CLBlast 1.7.0) and `lib/libopenblas.dll` are present. Persist the log. Do not run a second copy in parallel.

3. If `docs/` changes add or remove a citation or a document, update `DocsCoveragePins` in the same commit. Prose without a `File.cs:NN` citation should not move the pins.
4. Before the PR: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`. Docs namespace tests only if a gated fence or a pin moves. Ask is already granted for the PR test plan.

## Planned commits

1. `docs: plan issue 2059 resident CLBlast measurement in TODO.md`
2. Print resident, round-trip, OpenBLAS, and managed times from the CLBlast probe
3. Record the Release product comparison (and a BLAS.md sentence only if the numbers support one)
4. `docs: remove TODO.md — plan executed`

## Blast radius

- `ClBlastProbe.TimeProductSession` is called only from `ClBlastProbe.Run`. No production caller.
- `NivaraBlas.UseClBlast`, `UseOpenBlas`, and `UseManaged` are existing public methods. This probe does not change them.
- `ClBlastDeviceBlas.Gemm` / `Gemv` do not upload or finish. `CopyToDevice` / `CopyToHost` are blocking (`clEnqueue*Buffer` blocking `1`). `Queue.Finish` is the explicit fence.
- Managed versus OpenBLAS is registration state in `TensorsHelper.MultiplyCore`, not a new kernel. Timing managed inside an OpenBLAS scope would record OpenBLAS again. The probe must call `UseManaged()` first and dispose the OpenBLAS scope before the device samples.
- Downstream tests: `ClBlastDeviceBlasGpuTests` already reject a wrong transpose and skip double on capability. This change does not alter that contract. The probe's existing layout guard and `-2044` skip stay.
- Docs pins: no new `docs/*.md` file and no new `File.cs:NN` citation planned. `docs/TODO.md` is excluded from the doc scan.

## Probe lifecycle

No temp harness. `tests/Nivara.GpuProbe` `clblast` mode already owns this question. The change adds cases to that mode.

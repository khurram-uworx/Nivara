# Fair CLBlast / OpenBLAS comparison, and retire the research note

CLBlast is in the product (`NivaraBlas.UseClBlast`). `docs/research/CLBLAST.md` is still a research record. The OpenBLAS timings a reader would compare it with live in `tests/Nivara.SimdProbe/BLAS.md`, from a different host, a different thread policy, and a different definition of the sample. Those numbers must not share a row.

The visible comparison is one table in `docs/BLAS.md`, filled from a new same-host GpuProbe run. Each engine is timed in the configuration we recommend. Resident and round-trip both stay, because they are different trips.

## GitHub issues log

- No issues yet. Create one at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record it here. Do not hold follow-ups in memory.

## Problem

- `docs/research/CLBLAST.md` is the only home of the CLBlast probe record, and `docs/BLAS.md` plus `tests/Nivara.GpuProbe/README.md` still point at it.
- A reader who wants "which BLAS moves this shape" has to reconcile two harnesses. SimdProbe `blas` is hybrid OpenBLAS (`threadCount = ProcessorCount`, `openBlasThreads = 1`), milliseconds, Haswell-class, 20 interleaved rounds. GpuProbe `clblast` product lines are one OpenBLAS thread, microseconds, Intel Graphics, and a block of samples per leg. The December research tables say they are not a ranking.
- `docs/BLAS.md` currently says the 2026-12-25 product comparison does not show a resident benefit. That sentence belongs to the old one-thread run and must not be copied forward.

## Probe lifecycle

Step 0: `clblast` and `clblast-cold` already exist in `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`. They answer "does the call work, and what did the historical product session print?" They do not interleave the recommended OpenBLAS config with resident and round-trip. No temp harness. Add a sibling mode `clblast-compare` in the same file. Do not change `clblast` or `clblast-cold` output.

## Proposed changes

### 1. `clblast-compare`

Wire `"clblast-compare"` in `tests/Nivara.GpuProbe/Program.cs` to `ClBlastProbe.RunCompare(rounds)`. Default rounds for this mode is 20 when `--rounds` is omitted? The process-wide default is 5 (`KernelGate.DefaultRounds`). Do not change that default for other modes. `RunCompare` treats a passed `rounds` as the steady count. The documented command passes `--rounds 20`.

Shapes, same multiply as SimdProbe `blas` and the existing product session:

- GEMM transposed-B: `square-256` (256, 256, 256), `square-512` (512, 512, 512), `tall-1024x64` (1024, 1024, 64), `batched-8x768` (8, 768, 768). `MatMulTransposedB(a, b, c, m, k, n)` and `Gemm(..., m, n, k, bTransposed: true)` with B stored `[n, k]`.
- GEMV: `hidden-768` (n=768, k=768), `hidden-4096` (n=4096, k=4096), `vocab-30522x768` (n=30522, k=768). This is SimdProbe `vocab-768x30522` (K=768, N=30522). One name in the new output.

Legs, interleaved, alternating which leg is first each round:

1. Managed: `UseManaged`, then `GradKernels.MatMulTransposedB`.
2. OpenBLAS hybrid: `UseOpenBlas(threadCount: ProcessorCount, openBlasThreads: 1)`, then the same call. This is the recommended CPU config and the usage-table column.
3. OpenBLAS 1-thread: same call with `threadCount: 1, openBlasThreads: 1`. Printed by the probe so the old research comparison can be reconciled. Not a column in `docs/BLAS.md`.
4. CLBlast resident: buffers uploaded once, outside the sample. Sample is `Gemm`/`Gemv` plus `Queue.Finish`.
5. CLBlast round-trip: `CopyToDevice` of both operands, the call, `Finish`, `CopyToHost`.

Protocol:

- Correctness before timing. Full reference, `maxAbs <= 1e-3`. A failure is a non-zero exit, not a timed row.
- One untimed call per leg first, so the CLBlast compile is not in the median. Official `Stopwatch` guidance discards the first iteration for the same reason. Print that first sample as cold, separately.
- Then `rounds` interleaved steady samples. Median. One unit: microseconds (`Stopwatch.Elapsed.TotalMicroseconds`, already used by this probe; `TimeSpan.TotalMicroseconds` is the documented property).
- Print `Stopwatch.IsHighResolution`, `Stopwatch.Frequency`, `ProcessorCount`, device/platform from `UseClBlast`, OpenBLAS diagnostic, and AC line status via `GetSystemPowerStatus` if the call succeeds. Do not pin thread affinity. The docs note multiprocessor timer skew; affinity would make the run less like the product.
- Missing DLL or no GPU: exit 2 and `UNAVAILABLE`. Not a numeric failure.
- `FillCache` is not called. Double is not in this table.
- Do not register a host-span provider from the CLBlast session. Dispose each `UseOpenBlas` scope before the next leg so the process-wide slot is not left on OpenBLAS when managed or CLBlast runs.

### 2. Docs

After the Release run, and only from that output:

- `docs/BLAS.md`: one table, steady medians, columns Managed, OpenBLAS hybrid, CLBlast resident, CLBlast round-trip. Caption states date, host, device, power, runtime, DLL versions as printed, thread counts, and what each column includes. Replace the research link with `tests/Nivara.GpuProbe/CLBLAST.md`. Replace the opening sentence that says every measurement lives in the SimdProbe doc. Replace the 2026-12-25 "no resident benefit" sentence with a reading of the new table. No cross-column ratio that hides the trip difference. A ratio is allowed only as resident/hybrid and round-trip/hybrid, labeled as one observation.
- `tests/Nivara.GpuProbe/CLBLAST.md`: how to run `clblast`, `clblast-cold`, and `clblast-compare`. The new table is the comparison. December captures move here and are labeled prior observations, not columns in the new table. Keep the "not a Silk replacement" and memory-model notes. Do not duplicate the API contract that `docs/BLAS.md` already owns; point at it.
- Delete `docs/research/CLBLAST.md`.
- `tests/Nivara.GpuProbe/README.md`: the CLBlast section points at `CLBLAST.md`, and names `clblast-compare`. Do not add CLBlast to the eight-way kernel table.
- `tests/Nivara.SimdProbe/BLAS.md`: one sentence that its table is the historical CPU A/B and is not a column in the cross-backend table.
- `docs/ACCELERATION.md`: the BLAS probe pointer names both the SimdProbe record and the GpuProbe CLBlast record.
- Pins, arithmetic extended, not a bare bump:
  - `ExpectedDocumentCount`: 61 − 1 = 60. The new file is under `tests/` and is not in the document scan.
  - `ExpectedDocumentReferenceCount`: 831 − 1 = 830 if `docs/BLAS.md` replaces `[research/CLBLAST.md](research/CLBLAST.md)` with a `tests/.../CLBLAST.md` path, and the GpuProbe README keeps one sibling link (`](CLBLAST.md)` or a backticked bare `CLBLAST.md` still counts). Re-measure with the docs fixture before committing the pin. Do not guess if the scan disagrees.
  - Citation pins do not move. No new `File.cs:NN` citations. No new gated csharp fences.

## Grounding (G1)

- Timer: [Stopwatch](https://learn.microsoft.com/dotnet/api/system.diagnostics.stopwatch?view=net-11.0) is the documented elapsed-time type. Use `StartNew` and `Elapsed`, matching this probe. `TimeSpan.TotalMicroseconds` exists. The class remarks say the first execution can skew a summary, and that multiprocessor HAL bugs can disagree across processors. Warmup plus interleaving is the response. No affinity pin.
- Blast radius: `ClBlastProbe.Run` has no indexed downstream callers beyond the GpuProbe switch. No change under `src/`. Callers of `UseOpenBlas` / `UseClBlast` are unchanged. Tests that cover the product session (`ClBlastDeviceBlasTests`) do not parse probe stdout.
- Assumption, already agreed: the usage table omits the 1-thread OpenBLAS column. The probe still prints it. Not a new decision.

## Verification

- `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release` before the run.
- `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20`, output saved under `C:\Users\khurram\AppData\Local\Temp\opencode\`. Exit status of that process, not of a filter. This run was requested. It is not a Qwen benchmark.
- Transcribe the table from that file. Do not invent a digit.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the last code commit.
- Targeted docs fixture after the pin edit: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs.DocsCoverageTests"`. Ask is satisfied by the instruction to test the branch changes. Do not start the unfiltered suite.

## Planned commits

1. `docs: plan CLBlast fair comparison in TODO.md`
2. `Add clblast-compare to the GpuProbe` — mode only, no transcribed numbers.
3. `Record the same-host BLAS comparison and retire the research note` — docs, pins, deletion. Numbers only after the run.
4. Fix commits if review or the run finds a real gap.
5. `docs: remove TODO.md — plan executed` after both G2 reviews clear.

## Blast radius

- Edited: `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`, `tests/Nivara.GpuProbe/Program.cs`, `tests/Nivara.GpuProbe/README.md`, new `tests/Nivara.GpuProbe/CLBLAST.md`, `docs/BLAS.md`, `docs/ACCELERATION.md`, `tests/Nivara.SimdProbe/BLAS.md`, `tests/Nivara.Tests/Docs/DocsCoveragePins.cs`.
- Deleted: `docs/research/CLBLAST.md`.
- Not edited: `src/`, public API, `clblast` / `clblast-cold` print contract, SimdProbe `blas` mode.

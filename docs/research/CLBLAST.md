# CLBlast probe (OpenCL BLAS assessment)

Captured 2026-12-23 from the standalone GpuProbe in PR 2019. This is a research record for CLBlast as a possible OpenCL BLAS backend: what it is, what the probe proved, and what it means for Nivara's existing BLAS seam.

> Status: the product session is `NivaraBlas.UseClBlast` (`ClBlastDeviceBlas`). It does not register `IGemmProvider` or `IGemvProvider`. PR 2019 proved the raw P/Invoke. PR 2055 added the Nivara call shapes, a full reference, the in-process cache measurement, and the discovery/fp64 contract below. Setup, the fp64 skip, and the cache default are in [../BLAS.md](../BLAS.md). Issue 2059's product comparison is recorded below. It does not show a resident-buffer benefit over both host-span and managed. The tables above exclude upload and are not that comparison.

Standalone probe for [CLBlast](https://github.com/CNugteren/CLBlast) (Apache-2.0, OpenCL BLAS). Goal: assess whether CLBlast can cover the same operation level as Nivara's OpenBLAS support (S/D GEMM + S/D GEMV), and understand the integration shape.

This probe is **separate from `Nivara.Silk`** and uses **no `Silk.NET.OpenCL` types**. It P/Invokes the system OpenCL ICD loader (`OpenCL.dll`) for device/context/queue/buffer handles and P/Invokes `clblast.dll` for BLAS calls.

## Run

```powershell
# place CLBlast 1.7.0 windows-x64 clblast.dll at lib/clblast.dll (gitignored)
dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast
```

Optional: `--rounds N` (default 5) controls steady-state timing samples.

## DLL

- Canonical location: `lib/clblast.dll` (repo root, gitignored) — same convention as `lib/libopenblas.dll`.
- Official Windows x64 asset: `CLBlast-1.7.0-windows-x64.7z` from https://github.com/CNugteren/CLBlast/releases/tag/1.7.0 (extract `CLBlast-1.7.0-windows-x64/bin/clblast.dll`).
- Missing DLL / no OpenCL GPU => clear `UNAVAILABLE` message and exit code 2 (no silent fallback).
- Discovery order: `lib/clblast.dll` relative to the executable, then the working directory, then beside the executable. The contract section below is the same rule the probe prints.

## What the probe covers

Same operation level as OpenBLAS support (`IGemmProvider` / `IGemvProvider`):

| Case | CLBlast call | Nivara/OpenBLAS equivalent shape |
|---|---|---|
| SGEMM | `CLBlastSgemm` (RowMajor, NoTrans, NoTrans) | small smoke GEMM |
| DGEMM | `CLBlastDgemm` (RowMajor, NoTrans, NoTrans) | small smoke GEMM; SKIP on `-2044` |
| SGEMV | `CLBlastSgemv` (RowMajor, NoTrans) | small smoke GEMV (`y = A*x`, A `[n,k]`) |
| DGEMV | `CLBlastDgemv` (RowMajor, NoTrans) | small smoke GEMV; SKIP on `-2044` |
| SGEMM transposed-B | `CLBlastSgemm` (RowMajor, A NoTrans lda=k, B Trans ldb=k, C ldc=n) | `CallSgemm` when `bTransposed` is true. B is stored `[n,k]` |
| DGEMM transposed-B | same convention, double | small double check of that convention |
| SGEMV Nivara | `CLBlastSgemv` (RowMajor, NoTrans, lda=k, inc=1) | `MultiplyCore` single-row path: `n` = outputs, `k` = inputs |

Current Nivara-shaped shapes, all checked in full (float expected buffer is `TensorPrimitives.Dot` over every output, not a 256-element sample):

- GEMM transposed-B: `64x128x96`, `8x768x768`, `256`, `512`, `1024x1024x64` (`m`, `k`, `n`).
- GEMV: `n=768 k=768`, `n=4096 k=4096`, `n=30522 k=768`.
- Double transposed-B GEMM: `32x64x48`, scalar reference. SKIP on `-2044`, not FAIL.

A small transposed-B result that matches the non-transposed reference fails as `LAYOUT MISMATCH`. That full wrong-layout check runs when `m*k*n` is at or below 8,000,000 (`64x128x96` and `8x768`), plus a synthetic host guard on every run. Larger shapes are proved by the full right-layout max-abs, not by a second full wrong-layout reference.

Correctness is max-abs versus that reference (float tol `1e-3`, double tol `1e-9`). Timing reports cold (first call) and steady-state median/min/max over N rounds. The OpenBLAS column is one host call at `threadCount=1` and `openBlasThreads=1`. If that DLL is missing, the column prints UNAVAILABLE and CLBlast still runs. CLBlast time excludes upload and includes `clFinish`.

## Measured result (2026-12-23, local)

Host: Intel Iris Xe (OpenCL 3.0 NEO, `Intel(R) OpenCL Graphics`), Windows x64, .NET 11.0.1, CLBlast 1.7.0.

| Case | Shape | Correctness | Cold | Steady median (n=5) |
|---|---|---:|---:|---:|
| sgemm | m=64 k=128 n=96 | PASS (maxAbs 1.12e-8) | 23.9 ms* | 179.2 us (min 164.6, max 463.2) |
| dgemm | m=32 k=64 n=48 | SKIP (`CLBlastNoDoublePrecision`, -2044) | - | - |
| sgemv | n=256 k=512 | PASS (maxAbs 4.47e-8) | 551.5 ms* | 193.5 us (min 153.5, max 218.7) |
| dgemv | n=128 k=256 | SKIP (`CLBlastNoDoublePrecision`, -2044) | - | - |

\*Cold includes CLBlast kernel selection/tuning/compilation overhead. The first-ever sgemm cold run observed in the same session was ~12.6 s before warmup/cache; rerun cold was 23.9 ms. Treat cold numbers as environment/cache dependent.

## Measured result (2026-12-25, local, issue 2021)

Host: `Intel(R) Graphics` (`Intel(R) Corporation`), platform `Intel(R) OpenCL Graphics`, OpenCL 3.0 NEO, Windows x64, .NET 11.0.1, CLBlast 1.7.0. OpenBLAS 0.3.34 DYNAMIC_ARCH NO_AFFINITY Haswell, one Nivara thread and `openBlasThreads=1` (not the hybrid row-parallel wrapper).

Command: `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast --rounds 5`. Exit 0. The host layout guard rejected a synthetic non-transposed buffer (`LAYOUT MISMATCH`, wrongAbs=0) and accepted the transposed-B buffer.

This device accepted fp64, so the smoke DGEMM/DGEMV cases passed here. That does not retire the 2026-12-23 skip: fp64 remains device-gated.

This table is the layout-guard process, before the reference became full for every shape. An earlier process in the same session paid 6720 ms on the first sgemm. This process's cold column is not that first compile. Two processes disagreed on vocab GEMV steady time (4.14 ms, then 12.3 ms). Treat the ratio as one observation, not a ranking. The 6720 ms versus 59.5 ms gap is not a CLBlast on-disk tuner cache: the 1.7.0 C API has no cache path, and the later `CLBlastClearCache` measurement did not reproduce a multi-second cold.

Smoke cases (NoTrans):

| Case | Shape | Correctness | Cold | Steady median (n=5) |
|---|---|---:|---:|---:|
| sgemm | m=64 k=128 n=96 | PASS (maxAbs 1.12e-8) | 59.5 ms | 43.0 us (min 40.3, max 146.6) |
| dgemm | m=32 k=64 n=48 | PASS (maxAbs 6.94e-18) | 38.6 ms | 83.9 us (min 47.3, max 115.3) |
| sgemv | n=256 k=512 | PASS (maxAbs 4.47e-8) | 23.6 ms | 114.8 us (min 110.2, max 200.5) |
| dgemv | n=128 k=256 | PASS (maxAbs 1.39e-17) | 22.4 ms | 168.4 us (min 89.3, max 190.3) |

Nivara-shaped cases. CLBlast time is the call through `clFinish` and excludes upload. OpenBLAS time is the host call. The ratio is steady CLBlast / steady OpenBLAS. A ratio below 1 does not include the upload a product call would pay. maxAbs matched the earlier process; the times did not.

| Case | Shape | Verify | CLBlast | OpenBLAS | Steady ratio |
|---|---|---|---|---|---:|
| sgemm transposed-B | m=64 k=128 n=96 | full | PASS 7.45e-9; cold 896 us; steady 58.7 us | PASS 2.24e-8; cold 14.7 ms; steady 91.9 us | 0.64 |
| sgemm transposed-B | m=8 k=768 n=768 | full | PASS 5.96e-8; cold 1391 us; steady 290.3 us | PASS 2.98e-7; cold 1040 us; steady 542.9 us | 0.53 |
| sgemm transposed-B | m=256 k=256 n=256 | sampled(256) | PASS 5.13e-8; cold 867 us; steady 188.9 us | PASS 5.13e-8; cold 883 us; steady 571.6 us | 0.33 |
| sgemm transposed-B | m=512 k=512 n=512 | sampled(256) | PASS 1.38e-7; cold 2713 us; steady 1210.9 us | PASS 7.14e-8; cold 7008 us; steady 4328.3 us | 0.28 |
| sgemm transposed-B | m=1024 k=1024 n=64 | sampled(256) | PASS 4.35e-7; cold 3117 us; steady 1804.7 us | PASS 1.15e-7; cold 3315 us; steady 2422.8 us | 0.74 |
| sgemv | n=768 k=768 | full | PASS 5.96e-8; cold 506 us; steady 257.8 us | PASS 4.32e-7; cold 1383 us; steady 80.8 us | 3.19 |
| sgemv | n=4096 k=4096 | sampled(256) | PASS 8.32e-6; cold 3577 us; steady 1956.1 us | PASS 1.25e-6; cold 5656 us; steady 5408.2 us | 0.36 |
| sgemv | n=30522 k=768 | sampled(256) | PASS 4.22e-7; cold 15.1 ms; steady 12.3 ms | PASS 4.67e-8; cold 6195 us; steady 7105.2 us | 1.73 |
| dgemm transposed-B | m=32 k=64 n=48 | full | PASS 6.94e-18; cold 603 us; steady 107.2 us | PASS 6.94e-18; cold 3558 us; steady 27.4 us | 3.91 |

Largest float error in that sampled run was the hidden-4096 GEMV (8.32e-6). Those sampled rows are superseded by the full-proof run below.

## Full proof (2026-12-25, same host, later process)

Every Nivara-shaped line is now `full`: the expected buffer is a complete `TensorPrimitives.Dot` reference, not 256 samples. Exit 0. Layout guard still rejected the synthetic non-transposed buffer.

`CLBlastClearCache` after the smoke sgemm: the preceding call was 272 us; the next call was 10.6 ms. That is an in-process kernel reload, not the 6720 ms first-ever compile from the cold process. The 1.7.0 C header has `CLBlastClearCache` and `CLBlastFillCache(device)` and no cache-path argument. `CLBlastCache` does not exist. `CLBlastFillCache` is not called here; the header says it pre-initializes every kernel.

Recommended default for a future backend: none. Do not invent a Nivara cache directory. An explicit `CLBlastFillCache` warmup would be opt-in, because the header says it pre-initializes every kernel. The multi-second first compile survived `CLBlastClearCache` and was already gone in a later process. That surviving warmth is outside this C API. This run did not locate the OpenCL driver cache file, so the doc does not name one.

| Case | Shape | CLBlast | OpenBLAS | Steady ratio |
|---|---|---|---|---:|
| sgemm transposed-B | m=64 k=128 n=96 | PASS 2.61e-8; cold 972 us; steady 418.8 us | PASS 2.61e-8; cold 6976 us; steady 119.8 us | 3.50 |
| sgemm transposed-B | m=8 k=768 n=768 | PASS 2.68e-7; cold 1131 us; steady 358.6 us | PASS 8.94e-8; cold 1931 us; steady 1219.8 us | 0.29 |
| sgemm transposed-B | m=256 k=256 n=256 | PASS 5.22e-8; cold 1304 us; steady 346.6 us | PASS 5.22e-8; cold 1413 us; steady 1211.1 us | 0.29 |
| sgemm transposed-B | m=512 k=512 n=512 | PASS 1.79e-7; cold 6775 us; steady 1294.2 us | PASS 1.04e-7; cold 13.6 ms; steady 10.5 ms | 0.12 |
| sgemm transposed-B | m=1024 k=1024 n=64 | PASS 4.77e-7; cold 5806 us; steady 1734.0 us | PASS 1.49e-7; cold 6974 us; steady 6433.1 us | 0.27 |
| sgemv | n=768 k=768 | PASS 4.47e-7; cold 4690 us; steady 442.2 us | PASS 2.98e-8; cold 1221 us; steady 86.0 us | 5.14 |
| sgemv | n=4096 k=4096 | PASS 9.18e-6; cold 7261 us; steady 14.8 ms | PASS 2.38e-7; cold 7193 us; steady 8716.7 us | 1.70 |
| sgemv | n=30522 k=768 | PASS 4.47e-7; cold 39.5 ms; steady 26.5 ms | PASS 5.96e-8; cold 9596 us; steady 14.1 ms | 1.88 |
| dgemm transposed-B | m=32 k=64 n=48 | PASS 6.94e-18; cold 10.3 ms; steady 163.0 us | PASS 6.94e-18; cold 7354 us; steady 77.9 us | 2.09 |

Largest full-proof float error was hidden-4096 GEMV (9.18e-6), still under 1e-3. Ratios moved again relative to the sampled-era table. They remain one warm-cache observation, not a ranking.

## Product comparison (2026-12-25, issue 2059)

Command: Release build of this tree, then `dotnet run -c Release --no-build --project tests/Nivara.GpuProbe -- clblast`. Exit 0. Host: `Intel(R) Graphics` (`Intel(R) Corporation`), platform `Intel(R) OpenCL Graphics`, OpenCL 3.0 NEO, Windows x64, .NET 11.0.1, CLBlast 1.7.0, OpenBLAS present at `threadCount=1` and `openBlasThreads=1`. AC was connected (battery status 2, not discharging). Layout guard rejected the synthetic non-transposed buffer and accepted the transposed-B buffer. Every product check passed. Largest product max-abs was hidden-4096 GEMV (9.18e-6), under 1e-3. This device accepted fp64 in the raw section, so `-2044` was not hit. The product table does not convert double. `FillCache` was not called.

This section is the product session, not the raw P/Invoke ratios above. Order per shape: managed, OpenBLAS, resident, round-trip. Cold is the first sample of that line. Steady is the median of 5 after that cold. The raw section had already compiled the CLBlast kernel and called OpenBLAS, so these colds are not a process-first compile. Round-trip cold is after resident cold, so it is not a second kernel compile. Resident is `Gemm`/`Gemv` plus `Queue.Finish`, upload excluded. Round-trip is `CopyToDevice` plus that call plus `Queue.Finish` plus `CopyToHost`. Managed is `GradKernels.MatMulTransposedB` after `UseManaged`. OpenBLAS is the same call while `UseOpenBlas(threadCount: 1, openBlasThreads: 1)` is held. Times are microseconds.

| Case | Shape | Managed | OpenBLAS | Resident | Round-trip |
|---|---|---|---|---|---|
| sgemm transposed-B | m=64 k=128 n=96 | cold 3351; steady 1173.7 | cold 279; steady 78.3 | cold 2454; steady 26.1 | cold 438; steady 61.1 |
| sgemm transposed-B | m=8 k=768 n=768 | cold 6041; steady 4772.2 | cold 280; steady 250.1 | cold 281; steady 183.8 | cold 433; steady 407.1 |
| sgemm transposed-B | m=256 k=256 n=256 | cold 74676; steady 12532.1 | cold 433; steady 270.0 | cold 288; steady 131.1 | cold 336; steady 201.5 |
| sgemm transposed-B | m=512 k=512 n=512 | cold 34780; steady 25561.6 | cold 2716; steady 2272.1 | cold 941; steady 934.3 | cold 1703; steady 1438.1 |
| sgemm transposed-B | m=1024 k=1024 n=64 | cold 13871; steady 12932.0 | cold 1553; steady 1214.8 | cold 1000; steady 1091.1 | cold 1951; steady 1649.1 |
| sgemv | n=768 k=768 | cold 938; steady 652.6 | cold 150; steady 31.6 | cold 1720; steady 159.9 | cold 1431; steady 651.4 |
| sgemv | n=4096 k=4096 | cold 21400; steady 19428.0 | cold 2627; steady 2435.4 | cold 1813; steady 1709.4 | cold 10541; steady 9759.4 |
| sgemv | n=30522 k=768 | cold 7476; steady 3801.6 | cold 3583; steady 3531.8 | cold 13790; steady 13737.5 | cold 26650; steady 26176.9 |

Steady ratios, resident or round-trip divided by the CPU column. Below 1 means that device line was faster in this run. This is one warm-cache observation, not a ranking. Square-256 managed cold (74.7 ms) is the first managed call of that size and is not the steady number.

| Case | Shape | Resident / OpenBLAS | Resident / managed | Round-trip / OpenBLAS |
|---|---|---:|---:|---:|
| sgemm transposed-B | m=64 k=128 n=96 | 0.33 | 0.02 | 0.78 |
| sgemm transposed-B | m=8 k=768 n=768 | 0.73 | 0.04 | 1.63 |
| sgemm transposed-B | m=256 k=256 n=256 | 0.49 | 0.01 | 0.75 |
| sgemm transposed-B | m=512 k=512 n=512 | 0.41 | 0.04 | 0.63 |
| sgemm transposed-B | m=1024 k=1024 n=64 | 0.90 | 0.08 | 1.36 |
| sgemv | n=768 k=768 | 5.06 | 0.25 | 20.61 |
| sgemv | n=4096 k=4096 | 0.70 | 0.09 | 4.01 |
| sgemv | n=30522 k=768 | 3.89 | 3.61 | 7.41 |

There is not a defensible resident-buffer benefit over both host-span and managed. Resident steady beat both on every GEMM shape here, including a thin 0.90 on `1024x1024x64`. It did not on GEMV: hidden-768 was 5.06× OpenBLAS, and vocab was 3.89× OpenBLAS and 3.61× managed. hidden-4096 resident beat both, and its round-trip did not. Round-trip beat OpenBLAS on three GEMMs and lost on `8x768`, `1024x64`, and every GEMV. A call that uploads every time is not the resident column. No speed claim follows from this table.

## Process-first cold (2026-12-25, later process)

Command: `dotnet run -c Release --no-build --project tests/Nivara.GpuProbe -- clblast-cold`. Exit 0. Same host and AC connected (battery status 2, not discharging). This process does not run the smoke cases or the raw section, and it does not call `FillCache`. Cold is one sample. Only the first resident sample is the first CLBlast submit in the process. Later shapes are the first call of that shape after that submit, not another process-first compile. The 19.6 ms first GEMM is an in-process compile, not the historical multi-second first-ever compile. The driver disk cache is outside this C API.

| Case | Shape | Managed cold | OpenBLAS cold | Resident cold |
|---|---|---:|---:|---:|
| sgemm transposed-B | m=64 k=128 n=96 | 8279 | 4543 | 19574 |
| sgemm transposed-B | m=8 k=768 n=768 | 6499 | 462 | 235 |
| sgemm transposed-B | m=256 k=256 n=256 | 11267 | 348 | 202 |
| sgemm transposed-B | m=512 k=512 n=512 | 32255 | 2638 | 1162 |
| sgemm transposed-B | m=1024 k=1024 n=64 | 16509 | 1518 | 962 |
| sgemv | n=768 k=768 | 848 | 331 | 9683 |
| sgemv | n=4096 k=4096 | 17102 | 2664 | 1778 |
| sgemv | n=30522 k=768 | 27096 | 3859 | 3420 |

Times are microseconds. Product checks passed. Largest max-abs was again hidden-4096 GEMV (9.18e-6).

GEMV shapes also time the same math as transposed-B GEMM with `m=1` (`resident-gemm`). That cold is the first GEMM after `Gemv`, not a second `Gemv` compile. Steady is the median of 5 after that cold. OpenBLAS steady is the same scope as the process-first cold. This is not a `Gemv` replacement, and `ClBlastDeviceBlas.Gemv` is unchanged.

| Shape | OpenBLAS steady | resident-gemm steady | resident-gemm / OpenBLAS |
|---|---:|---:|---:|
| n=768 k=768 | 26.4 | 150.6 | 5.70 |
| n=4096 k=4096 | 2259.0 | 11242.2 | 4.98 |
| n=30522 k=768 | 3632.1 | 16858.5 | 4.64 |

`resident-gemm` does not beat one-thread OpenBLAS on any probe GEMV shape. On hidden-4096 it is much slower than the earlier `Gemv` steady (1.71 ms in the warm process). The short `Gemv` remains the better device submission, and it still does not beat OpenBLAS on hidden-768 or vocab. Those two losses are not fixed by submitting the math as GEMM. No speed claim follows.

## Contract

- Discovery order, as the probe prints it: `lib/clblast.dll` relative to the executable, then the working directory, then beside the executable. Canonical location remains `lib/clblast.dll` at the repo root.
- Missing DLL or no OpenCL GPU: exit 2 and an `UNAVAILABLE` line that names the miss. Not a numeric failure.
- fp64: `CLBlastNoDoublePrecision` (-2044) is SKIP, not FAIL. The 2026-12-23 Iris Xe capture skipped. The 2026-12-25 Intel Graphics capture passed. A pass does not mean every device has fp64.
- Placement: the product session is `NivaraBlas.UseClBlast` (`ClBlastDeviceBlas`). It is not in `Nivara.Silk` and it does not register the host-span GEMM provider.

## What we learned

- **It works from .NET with raw P/Invoke.** CLBlast can be driven with no Silk.NET package dependency and no Nivara.Silk dependency: OpenCL ICD for context/queue/buffers, CLBlast for GEMM/GEMV.
- **API shape matches CBLAS semantics.** Layout/transpose constants and row-major leading dimensions map the same way as OpenBLAS (`RowMajor=101`, `NoTrans=111`, `Trans=112`).
- **Memory model is the real mismatch.** CLBlast is a device-buffer API (`cl_mem` + `cl_command_queue*`), while Nivara's existing BLAS seam is host-span (`IGemmProvider`/`IGemvProvider` take `ReadOnlySpan<T>` / `Span<T>`). A host-span adapter would force upload/compute/download per call (perf-defeating and misleading as a "backend"). A real integration needs a separate device-buffer seam.
- **Transposed-B matches the OpenBLAS call.** On the 2026-12-25 run, B stored `[n,k]` with `ldb=k` passed the CPU reference and was not closer to the non-transposed interpretation. GEMV uses `n` = outputs and `k` = inputs, the single-row `MultiplyCore` orientation. The earlier probe section that called vocab GEMV as `n=768, k=30522` was the swapped shape; that section is gone.
- **The timing ratio is not an integration result.** CLBlast steady time excludes upload. OpenBLAS time is one host-span call at 1 thread. A product call that uploads every invocation would not see these ratios. Vocab GEMV steady ratio was 0.54, then 1.73, then 1.88 on the full-proof run. That is three observations, not a ranking.
- **Double precision is device-gated.** CLBlast exposes Dgemm/Dgemv, but the device must support fp64. The 2026-12-23 Iris Xe capture returned `CLBlastNoDoublePrecision` (-2044) and the probe recorded SKIP, not failure. The 2026-12-25 Intel Graphics NEO capture accepted fp64 and passed. SKIP remains the contract for `-2044`.
- **First call can be expensive, and the expensive part is not `CLBlastClearCache`.** The first process in this session paid 6720 ms on the first sgemm. After `CLBlastClearCache`, the next sgemm was 10.6 ms, not 6720 ms. The 1.7.0 C API has no cache path. Leave cache handling at the default (none) until a backend exists; do not invent a directory. `CLBlastFillCache` would compile every kernel and is not the default.
- **Not a replacement for hand-authored Silk kernels.** CLBlast's value is generic tuned OpenCL GEMM/GEMV and portability; Silk remains the place for fused/quantized/shape-specialized kernels.

## Integration implication

- Do **not** plug CLBlast behind the existing host-span `IGemmProvider`/`IGemvProvider` as a real backend. The product session does not.
- The device-buffer seam is [ADR-013](../adr/013-device-buffer-blas-seam.md): core-neutral contracts, Extensions-only CLBlast/OpenCL implementation, explicit queue/buffer ownership, and no hidden host copies.
- Setup is in `docs/BLAS.md`. This file remains the probe record. Cache handling stays at the default (none) unless a caller opts into `CLBlastFillCache`. The 2059 table is not a speed claim.

## Sources

- Probe code: `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` (PR 2019; Nivara-shaped cases, full reference, and cache measurement in PR 2055).
- CLBlast: https://github.com/CNugteren/CLBlast (v1.7.0, Apache-2.0) and C API header `include/clblast_c.h`.
- Nivara existing BLAS seam: `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs`, `src/Nivara.Extensions/Blas/`.
- Nivara docs: `docs/BLAS.md`, `tests/Nivara.SimdProbe/BLAS.md`.
- Follow-ups: issue 2020's seam is the product session named in the status block. Issue 2021's probe cases are the tables above. Issue 2022's cache finding and issue 2023's discovery/fp64 contract are the sections above. Issue 2059 is the product comparison. It does not support a speed claim.
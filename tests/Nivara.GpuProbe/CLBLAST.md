# CLBlast probe (GpuProbe)

> **Production/usage doc:** [docs/BLAS.md](../../docs/BLAS.md) — opt-in API, the same-host comparison table, and the constraints.
>
> **CPU-only record:** [tests/Nivara.SimdProbe/OPENBLAS.md](../Nivara.SimdProbe/OPENBLAS.md). That table is a different harness. Do not read it as a column next to the numbers here.

The probe is `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`. It does not use `Nivara.Silk` or `Silk.NET.OpenCL`. The product session is `NivaraBlas.UseClBlast` (`ClBlastDeviceBlas`). It does not register `IGemmProvider` or `IGemvProvider`.

## Run

```powershell
dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20
dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast
dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-cold
```

`clblast-compare` is the comparison. `clblast` is the historical assessment (raw P/Invoke, then the product session at one OpenBLAS thread). `clblast-cold` is a separate process-first cold run. Missing `lib/clblast.dll` or no OpenCL GPU exits 2 with `UNAVAILABLE`. A numeric miss is exit 1.

DLL: `lib/clblast.dll` at the repo root (gitignored). Official Windows x64 asset: `CLBlast-1.7.0-windows-x64.7z` from the CLBlast 1.7.0 release, file `bin/clblast.dll`. OpenBLAS, when a column needs it, is `lib/libopenblas.dll`.

## What `clblast-compare` times

Seven shapes, the same multiply as SimdProbe `blas`. GEMV `vocab-30522x768` is SimdProbe `vocab-768x30522` (`n=30522`, `k=768`).

| Leg | Registration | What the sample includes |
|---|---|---|
| Managed | `UseManaged` | `GradKernels.MatMulTransposedB` |
| OpenBLAS hybrid | `threadCount = ProcessorCount`, `openBlasThreads = 1` | The same host call. This is the usage-table column. |
| OpenBLAS 1-thread | `threadCount = 1`, `openBlasThreads = 1` | The same host call. Printed here. Omitted from `docs/BLAS.md`. |
| CLBlast resident | `UseClBlast` | `Gemm`/`Gemv` plus `Queue.Finish`. The upload is once, outside the sample. |
| CLBlast round-trip | same session | `CopyToDevice`, the call, `Finish`, `CopyToHost` |

Registration changes sit outside the sample. Cold is the first timed call of that leg on that shape and is not in the median. Only the first resident submit pays the CLBlast compile. Steady rounds are interleaved and rotate which leg is first. `FillCache` is not called. Double is not in this table. Correctness is `maxAbs <= 1e-3` before a row is published.

## Comparison (2026-12-26, AC)

Command: `dotnet run -c Release --no-build --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20`. Exit 0. This binary prints `median (min, max)` and copies the resident result out before round-trip runs.

Host: Windows 10.0.26300, .NET 11.0.1, x64, 16 logical processors. Device `Intel(R) Graphics`. OpenBLAS 0.3.34 `DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64`. CLBlast loaded from `lib/clblast.dll`. AC online, charging (`batteryFlag=8`), battery 59%. `Stopwatch` high-resolution, frequency 10,000,000.

Cells are steady median, then `(min, max)`, microseconds. The usage table in `docs/BLAS.md` omits `openblas-1t`. This is one observation, not a ranking. A median ratio is not a win when the ranges overlap.

| Shape | Managed | Hybrid | 1-thread | Resident | Round-trip |
|---|---:|---:|---:|---:|---:|
| square-256 | 5601.6 (4314.6, 8475.4) | 478.4 (249.1, 952.0) | 453.6 (323.9, 984.7) | 200.2 (108.5, 1353.8) | 309.0 (232.2, 812.6) |
| square-512 | 26940.6 (22813.5, 31014.7) | 1115.8 (797.7, 1621.2) | 7873.9 (3495.3, 8306.4) | 1704.3 (905.0, 2228.5) | 1557.0 (1276.4, 2925.8) |
| tall-1024x64 | 11181.0 (2347.6, 14327.9) | 769.0 (556.7, 1115.9) | 4408.7 (1479.2, 4526.0) | 1501.2 (907.7, 2192.2) | 1685.3 (1418.9, 2765.0) |
| batched-8x768 | 1447.8 (521.5, 1843.2) | 1397.0 (856.7, 1815.5) | 887.5 (260.0, 1093.3) | 229.2 (175.4, 343.5) | 630.6 (398.2, 733.7) |
| hidden-768 | 140.7 (138.4, 158.1) | 64.3 (63.7, 69.2) | 63.8 (63.5, 75.3) | 116.3 (115.0, 286.5) | 517.8 (503.5, 1092.9) |
| hidden-4096 | 5520.8 (2523.0, 13380.5) | 4838.2 (2081.2, 8250.9) | 4922.2 (2108.8, 5555.9) | 2065.9 (1808.0, 3047.3) | 11990.1 (9608.7, 14703.7) |
| vocab-30522x768 | 6968.4 (3806.0, 9056.2) | 7023.1 (3943.8, 9102.2) | 6434.1 (3892.8, 8632.6) | 13826.9 (12910.4, 15085.2) | 28986.5 (25484.5, 31516.6) |

Largest max-abs was hidden-4096 GEMV (`9.17912e-6`), under `1e-3`. Resident and round-trip max-abs matched on every shape after the resident buffer was read back first, so that match is the two submits agreeing, not one read counted twice. Hybrid and 1-thread still agree on the GEMV shapes and disagree on the large GEMMs.

## Prior captures

These are not columns in the AC table. The battery run below is the same command on the same machine before AC was connected. It printed medians only, and its resident check ran after round-trip had written the device buffer. The sampled-era table from 2026-12-25 was superseded the same day by a full reference and is not repeated.

### 2026-12-26 battery (superseded)

AC offline, battery 59% (`batteryFlag=0`). Steady median, microseconds. Not the usage table.

| Shape | Managed | Hybrid | 1-thread | Resident | Round-trip |
|---|---:|---:|---:|---:|---:|
| square-256 | 13450.0 | 843.5 | 1386.7 | 989.0 | 723.7 |
| square-512 | 5582.7 | 3103.3 | 9711.6 | 2027.1 | 2839.2 |
| tall-1024x64 | 4248.0 | 1630.5 | 5301.8 | 2059.4 | 3008.7 |
| batched-8x768 | 1747.9 | 1487.7 | 983.6 | 281.6 | 844.4 |
| hidden-768 | 154.9 | 73.9 | 72.0 | 148.0 | 613.2 |
| hidden-4096 | 4987.6 | 4354.2 | 3857.9 | 2281.4 | 12635.5 |
| vocab-30522x768 | 8040.8 | 7254.4 | 7493.4 | 5270.3 | 18023.3 |

### 2026-12-23 smoke (Iris Xe)

`Intel(R) OpenCL Graphics`, OpenCL 3.0 NEO, CLBlast 1.7.0. fp64 returned `CLBlastNoDoublePrecision` (`-2044`) and was SKIP, not FAIL. That skip is still the contract. A later device that accepts fp64 does not retire it.

| Case | Shape | Correctness | Cold | Steady median (n=5) |
|---|---|---:|---:|---:|
| sgemm | m=64 k=128 n=96 | PASS (maxAbs 1.12e-8) | 23.9 ms | 179.2 us |
| dgemm | m=32 k=64 n=48 | SKIP (`-2044`) | - | - |
| sgemv | n=256 k=512 | PASS (maxAbs 4.47e-8) | 551.5 ms | 193.5 us |
| dgemv | n=128 k=256 | SKIP (`-2044`) | - | - |

Cold includes kernel selection. A first-ever sgemm in that session was about 12.6 s. Treat cold as cache-dependent.

### 2026-12-25 full proof (Intel Graphics)

Same device class as the 2026-12-26 run, not the same process and not hybrid OpenBLAS. CLBlast time excludes upload and includes `clFinish`. OpenBLAS is one host call at `threadCount=1` and `openBlasThreads=1`. Every line is a full `TensorPrimitives.Dot` reference. Exit 0. This device accepted fp64.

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

`CLBlastClearCache` after a smoke sgemm moved the next call from 272 us to 10.6 ms. That is an in-process reload, not a multi-second first compile. The 1.7.0 C API has `CLBlastClearCache` and `CLBlastFillCache` and no cache-path argument. Cache default remains none.

### 2026-12-25 product session (issue 2059)

Same command family as `clblast`, after the raw section had already compiled kernels. Order per shape was managed, OpenBLAS 1-thread, resident, round-trip. Not interleaved. Not hybrid. AC was online. The reading at the time: there was not a resident benefit over both 1-thread OpenBLAS and managed on every shape. Vocab resident was slower than both. That sentence is about this table, not about the 2026-12-26 hybrid comparison.

| Case | Shape | Managed | OpenBLAS 1t | Resident | Round-trip |
|---|---|---|---|---|---|
| sgemm transposed-B | m=64 k=128 n=96 | cold 3351; steady 1173.7 | cold 279; steady 78.3 | cold 2454; steady 26.1 | cold 438; steady 61.1 |
| sgemm transposed-B | m=8 k=768 n=768 | cold 6041; steady 4772.2 | cold 280; steady 250.1 | cold 281; steady 183.8 | cold 433; steady 407.1 |
| sgemm transposed-B | m=256 k=256 n=256 | cold 74676; steady 12532.1 | cold 433; steady 270.0 | cold 288; steady 131.1 | cold 336; steady 201.5 |
| sgemm transposed-B | m=512 k=512 n=512 | cold 34780; steady 25561.6 | cold 2716; steady 2272.1 | cold 941; steady 934.3 | cold 1703; steady 1438.1 |
| sgemm transposed-B | m=1024 k=1024 n=64 | cold 13871; steady 12932.0 | cold 1553; steady 1214.8 | cold 1000; steady 1091.1 | cold 1951; steady 1649.1 |
| sgemv | n=768 k=768 | cold 938; steady 652.6 | cold 150; steady 31.6 | cold 1720; steady 159.9 | cold 1431; steady 651.4 |
| sgemv | n=4096 k=4096 | cold 21400; steady 19428.0 | cold 2627; steady 2435.4 | cold 1813; steady 1709.4 | cold 10541; steady 9759.4 |
| sgemv | n=30522 k=768 | cold 7476; steady 3801.6 | cold 3583; steady 3531.8 | cold 13790; steady 13737.5 | cold 26650; steady 26176.9 |

Times are microseconds. Largest max-abs was again hidden-4096 GEMV (`9.18e-6`).

### Process-first cold (2026-12-25, `clblast-cold`)

AC online. Only the first resident sample is the first CLBlast submit. The 19.6 ms first GEMM is an in-process compile, not the historical multi-second compile. Times are microseconds.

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

GEMV shapes also timed the same math as transposed-B GEMM with `m=1` (`resident-gemm`). That steady did not beat 1-thread OpenBLAS on any probe GEMV shape (ratios 5.70, 4.98, 4.64). It is not a `Gemv` replacement. `ClBlastDeviceBlas.Gemv` is unchanged.

## What the probe established

- CLBlast can be driven from .NET with OpenCL ICD handles and `clblast.dll`. No Silk.NET package.
- Layout constants match CBLAS (`RowMajor=101`, `NoTrans=111`, `Trans=112`). Transposed-B stores B as `[n, k]` with `ldb=k`.
- The memory model does not match the host-span seam. A per-call upload/download adapter is the thing ADR-013 refused. The product session does not register `IGemmProvider` or `IGemvProvider`.
- fp64 is device-gated. `-2044` is SKIP in `clblast`, and `UnsupportedCapability` in the product session. It does not convert the buffer to float.
- CLBlast is not a replacement for hand-authored Silk kernels.

## Files

- `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` — `clblast`, `clblast-cold`, `clblast-compare`.
- `src/Nivara.Extensions/Blas/ClBlastDeviceBlas.cs` — product session. Unchanged by the comparison mode.
- [docs/BLAS.md](../../docs/BLAS.md) — usage and the published table.
- [docs/adr/013-device-buffer-blas-seam.md](../../docs/adr/013-device-buffer-blas-seam.md) — why the device seam is separate.

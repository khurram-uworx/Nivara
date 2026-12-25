# CLBlast probe (OpenCL BLAS assessment)

Captured 2026-12-23 from the standalone GpuProbe in PR 2019. This is a research record for CLBlast as a possible OpenCL BLAS backend: what it is, what the probe proved, and what it means for Nivara's existing BLAS seam.

> Status: **probe-only** (no `src/` integration). CLBlast is not wired into Nivara. Use this doc as the local reference until/unless the follow-up issues promote it into product code.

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

A transposed-B result that matches the non-transposed reference is a layout-mismatch failure, not a pass. Large shapes are labeled `sampled(256)`; that is not a full proof.

Correctness is checked against a simple CPU reference (max-abs error; float tol `1e-3`, double tol `1e-9`). Timing reports cold (first call) and steady-state median/min/max over N rounds.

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

An earlier process in the same session, before CLBlast's on-disk tuner cache was warm, paid 6720 ms on the first sgemm. The table below is the later process (the one that includes the layout guard). Its cold column is not a first-ever compile. Two back-to-back processes also disagreed on steady time (vocab GEMV 4.14 ms, then 12.3 ms). Treat the ratio as one observation, not a ranking.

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

Largest float error was the sampled hidden-4096 GEMV (8.32e-6), still under the 1e-3 gate. Sampled rows are not a full-matrix proof.

## What we learned

- **It works from .NET with raw P/Invoke.** CLBlast can be driven with no Silk.NET package dependency and no Nivara.Silk dependency: OpenCL ICD for context/queue/buffers, CLBlast for GEMM/GEMV.
- **API shape matches CBLAS semantics.** Layout/transpose constants and row-major leading dimensions map the same way as OpenBLAS (`RowMajor=101`, `NoTrans=111`, `Trans=112`).
- **Memory model is the real mismatch.** CLBlast is a device-buffer API (`cl_mem` + `cl_command_queue*`), while Nivara's existing BLAS seam is host-span (`IGemmProvider`/`IGemvProvider` take `ReadOnlySpan<T>` / `Span<T>`). A host-span adapter would force upload/compute/download per call (perf-defeating and misleading as a "backend"). A real integration needs a separate device-buffer seam.
- **Transposed-B matches the OpenBLAS call.** On the 2026-12-25 run, B stored `[n,k]` with `ldb=k` passed the CPU reference and was not closer to the non-transposed interpretation. GEMV uses `n` = outputs and `k` = inputs, the single-row `MultiplyCore` orientation. The earlier probe section that called vocab GEMV as `n=768, k=30522` was the swapped shape; that section is gone.
- **The timing ratio is not an integration result.** CLBlast steady time excludes upload. OpenBLAS time is one host-span call at 1 thread. A product call that uploads every invocation would not see these ratios. The ratio also moved between two processes on the same day (vocab GEMV 0.54, then 1.73), so it is not a stable ranking.
- **Double precision is device-gated.** CLBlast exposes Dgemm/Dgemv, but the device must support fp64. The 2026-12-23 Iris Xe capture returned `CLBlastNoDoublePrecision` (-2044) and the probe recorded SKIP, not failure. The 2026-12-25 Intel Graphics NEO capture accepted fp64 and passed. SKIP remains the contract for `-2044`.
- **First call can be expensive.** CLBlast may tune/compile/select kernels on first use; cache/tuning behavior needs its own evaluation before product integration.
- **Not a replacement for hand-authored Silk kernels.** CLBlast's value is generic tuned OpenCL GEMM/GEMV and portability; Silk remains the place for fused/quantized/shape-specialized kernels.

## Integration implication (not implemented)

- Do **not** plug CLBlast behind the existing host-span `IGemmProvider`/`IGemvProvider` as a real backend.
- A real path requires the separate device-buffer GEMM/GEMV seam decided by [ADR-013](../adr/013-device-buffer-blas-seam.md): core-neutral contracts, Extensions-only CLBlast/OpenCL implementation, explicit queue/buffer ownership, and no hidden host copies.
- When/if promoted into product code, add a CLBlast/OpenCL device-buffer section in `docs/BLAS.md` (this file remains the probe/research record).

## Sources

- Probe code: `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` (PR 2019).
- CLBlast: https://github.com/CNugteren/CLBlast (v1.7.0, Apache-2.0) and C API header `include/clblast_c.h`.
- Nivara existing BLAS seam: `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs`, `src/Nivara.Extensions/Blas/`.
- Nivara docs: `docs/BLAS.md`, `tests/Nivara.SimdProbe/BLAS.md`.
- Follow-ups: issue 2020 (device-buffer seam), 2021 (Nivara-shaped cases / transposed-B), 2022 (tuner cache/cold start), 2023 (DLL discovery/diagnostics/fp64 contract).
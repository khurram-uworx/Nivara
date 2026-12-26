# OpenBLAS CPU probe (SimdProbe / PerformanceTests)

> **Production/usage doc:** [docs/BLAS.md](../../docs/BLAS.md) — opt-in `NivaraBlas` API, ownership, and constraints.
>
> **Series context:** CPU-side counterpart to the GPU probe docs under [tests/Nivara.GpuProbe/](../Nivara.GpuProbe/README.md). This page records the BLAS probe/measurement work (no package reference in core; the provider lives in `Nivara.Extensions`).

This document captures the probe that justified the OpenBLAS opt-in seam: where to run it, what it measures, and the 2026-11-10 measured record. It is intentionally probe-focused (like `tests/Nivara.GpuProbe/SILK.md` is for the Silk spike).

The table below is the historical CPU A/B (hybrid threads, this harness). It is not a column in the cross-backend comparison. That comparison is the same-host `clblast-compare` table in [docs/BLAS.md](../../docs/BLAS.md). The harness is [../Nivara.GpuProbe/CLBLAST.md](../Nivara.GpuProbe/CLBLAST.md).

## 1. What the probes do

There are two probe surfaces (different harnesses, same binding/provider family):

| Probe | Command | What it compares | Notes |
|---|---|---|---|
| **SimdProbe `blas` mode** | `dotnet run -c Release --project tests/Nivara.SimdProbe -- blas` | Managed `GradKernels.MatMulTransposedB` vs OpenBLAS-backed path for representative GEMM (`aRows > 1`) and GEMV (`aRows == 1`) shapes | Correctness gate first (`maxAbs(leg - double truth) <= 1e-3`), warmups, then interleaved A/B rounds reporting medians. Uses hybrid shape (`threadCount = ProcessorCount`, `openBlasThreads = 1`). Exit `2` if DLL missing. |
| **PerformanceTests `--cpu-gemm` / `--cpu-gemv`** | `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --cpu-gemm` (and `--cpu-gemv`) | In-tree managed legs (`AutoDiff`, `BTranspose`, `Blocked`, ...) vs multiple OpenBLAS legs (`Blas 1t`, `Blas 1t-NT`, `Blas Nt`, `Blas hybrid`) | The historical decision probe. Reports per-shape tables and projected Laya forward roll-up; also prints OpenBLAS config/corename. `--cpu-gemv` compares GEMV (`aRows == 1`) against `cblas_sgemv`. |

**Always run in Release.** Debug compares an unoptimized Nivara build against an optimized native library and can report false gaps.

## 2. Setup (OpenBLAS DLL)

No NuGet package. The probe resolves `libopenblas.dll` at runtime.

1. Download official OpenBLAS **v0.3.34** (x64):  
   https://github.com/xianyi/OpenBLAS/releases/tag/v0.3.34  
   Asset: `OpenBLAS-0.3.34-x64.zip` (39 MB).
2. Extract `libopenblas.dll` to `lib/libopenblas.dll` at the repository root (`lib/` is gitignored).
3. Re-run the probe.

The probe prints `openblas_get_config()` and `openblas_get_corename()` on successful initialization. If the DLL is missing, it reports the expected path/download URL and exits with the probe’s “missing DLL” code (SimdProbe: `2`).

**Why OpenBLAS (not MKL) for the probe:** OpenBLAS 0.3.34 was a single 49 MB DLL with only `KERNEL32.dll` + `msvcrt.dll` imports, easy to drop in locally. MKL was much larger and had no comparable official NuGet/runtime drop-in for this probe. Both answer the same “tuned native BLAS vs managed” question; MKL was not measured on this box. See [docs/BLAS.md](../../docs/BLAS.md#why-openblas-and-why-mkl-is-not-shipped).

## 3. SimdProbe `blas` mode (quick A/B)

The SimdProbe mode is a small, repeatable A/B used to sanity-check shape-dependent behavior with the actual provider wiring.

Representative result recorded in `tests/Nivara.SimdProbe/README.md` (Haswell-class, OpenBLAS 0.3.34, .NET 11, Release):

| shape            | M    | K    | N     | managed ms | blas ms | ratio  |
|------------------|------|------|-------|-----------:|--------:|-------:|
| square-256       | 256  | 256  | 256   | 12.76      | 0.69    | 18.56x |
| square-512       | 512  | 512  | 512   | 4.04       | 2.18    | 1.85x  |
| tall-1024x64     | 1024 | 1024 | 64    | 2.89       | 1.03    | 2.81x  |
| batched-8x768    | 8    | 768  | 768   | 1.09       | 1.78    | 0.61x  |
| hidden-768       | -    | 768  | 768   | 0.11       | 0.06    | 1.87x  |
| hidden-4096      | -    | 4096 | 4096  | 3.56       | 3.47    | 1.03x  |
| vocab-768x30522  | -    | 768  | 30522 | 8.27       | 6.36    | 1.30x  |

All legs passed the `maxAbs <= 1e-3` gate in that run.

**Reading:** wins are shape-dependent. Small-batch / some shapes can regress; others win clearly. This is why BLAS remains opt-in.

## 4. PerformanceTests probe (2026-11-10 decision record)

The full decision record below comes from the 2026-11-10 probe run (i5-1135G7, 4C/8T, AVX-512 enabled, 31.7 GB RAM, .NET 11.0.100-rc.3, AC power, Balanced). OpenBLAS 0.3.34 (`DYNAMIC_ARCH NO_AFFINITY MAX_THREADS=64`, LP64). Four runs, all gate PASS on every row.

### GEMM legs (projected Laya forward, GEMM only)

| leg | SkylakeX (AVX-512) | GMAC/s | Haswell (AVX2) | GMAC/s |
|---|---:|---:|---:|---:|
| AutoDiff (managed) | 14286 | 13 | 14147 | 13 |
| BTranspose (managed) | 16889 | 11 | 16545 | 11 |
| Blocked (managed) | 14788 | 12 | 14364 | 13 |
| Blas 1t | 8988 | 21 | 11038 | 17 |
| Blas 1t-NT | 9368 | 20 | 11224 | 16 |
| Blas Nt | 2191 | 84 | 2612 | 71 |
| Blas hybrid | 2112 | 87 | 2358 | 78 |

Notes from the record:
- Run-to-run spread: AutoDiff 11238-15018 ms, Blas 1t 4851-11038 ms, Blas 8t 2178-4838 ms, Blas hybrid 1878-2261 ms. The hybrid ratio to the managed kernel is the stable quantity.
- `Blocked` did **not** beat the in-tree kernel on this box (S=512 regime), so “just add a managed tiled kernel” was not the win.
- `Blas Nt` (OpenBLAS’s own pool) was erratic at small M due to wake-up/oversubscription behavior (`min` vs `median` diverged strongly). `Blas hybrid` (Nivara row parallelism + OpenBLAS single-threaded per chunk) was the stable integration shape.
- AVX2 (Haswell) was close enough to AVX-512 on the hybrid to keep the AVX2 fallback viable.

### Decision (applied)

- **Adopt the seam, opt-in.** Native BLAS wins materially on the measured GEMM regime (hybrid ~6.0–6.8x over managed in that projection) but behavior/benefit is shape-dependent and threading-sensitive.
- **Default remains managed.** No default-on wiring. Registration is explicit (`NivaraBlas`).
- **Hybrid shape recommended** when using the provider for GEMM: Nivara owns row parallelism; keep OpenBLAS threads at 1 (or otherwise avoid oversubscription).
- **GEMV is a separate path** (`IGemvProvider`, `cblas_sgemv/cblas_dgemv`) and is measured separately (`--cpu-gemv`, SimdProbe GEMV shapes).

## 5. Correctness / measurement rules

- **Gate:** `maxAbs(leg - double-precision truth) <= 1e-3` for probe legs (same spirit across probes). Correctness is pass/fail; timings are evidence.
- **Do not compare across runs/machines casually.** Same-host, same power mode, Release build.
- **Threading matters.** Two thread pools oversubscribe. Record/report thread settings when capturing numbers.
- **ABI guard.** The binding rejects ILP64 OpenBLAS builds (`USE64BITINT`); LP64 only.

## 6. Files

- `tests/Nivara.SimdProbe/BlasProbe.cs` — SimdProbe `blas` mode.
- `tests/Nivara.PerformanceTests/CpuGemmProbe.cs` / PerfTests README (`--cpu-gemm`, `--cpu-gemv`) — decision probe harness.
- `src/Nivara.Extensions/Blas/*` — provider + interop used by probes and production opt-in.
- `docs/BLAS.md` — user-facing usage/constraints.

## 7. References

- [docs/BLAS.md](../../docs/BLAS.md)
- [docs/ACCELERATION.md](../../docs/ACCELERATION.md)
- [tests/Nivara.SimdProbe/README.md](README.md)
- [tests/Nivara.PerformanceTests/README.md](../Nivara.PerformanceTests/README.md)
- Issues/context (historical): #458, #435, #1117/#1193, #133/#444 (seam shape), #1382 (SimdProbe A/B).
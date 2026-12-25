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
| SGEMM | `CLBlastSgemm` (RowMajor, NoTrans, NoTrans) | `cblas_sgemm` row-major GEMM |
| DGEMM | `CLBlastDgemm` (RowMajor, NoTrans, NoTrans) | `cblas_dgemm` row-major GEMM |
| SGEMV | `CLBlastSgemv` (RowMajor, NoTrans) | `cblas_sgemv` row-major GEMV (`y = A*x`, A `[n,k]`) |
| DGEMV | `CLBlastDgemv` (RowMajor, NoTrans) | `cblas_dgemv` row-major GEMV |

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

## What we learned

- **It works from .NET with raw P/Invoke.** CLBlast can be driven with no Silk.NET package dependency and no Nivara.Silk dependency: OpenCL ICD for context/queue/buffers, CLBlast for GEMM/GEMV.
- **API shape matches CBLAS semantics.** Layout/transpose constants and row-major leading dimensions map the same way as OpenBLAS (`RowMajor=101`, `NoTrans=111`, `Trans=112`).
- **Memory model is the real mismatch.** CLBlast is a device-buffer API (`cl_mem` + `cl_command_queue*`), while Nivara's existing BLAS seam is host-span (`IGemmProvider`/`IGemvProvider` take `ReadOnlySpan<T>` / `Span<T>`). A host-span adapter would force upload/compute/download per call (perf-defeating and misleading as a "backend"). A real integration needs a separate device-buffer seam.
- **Double precision is device-gated.** CLBlast exposes Dgemm/Dgemv, but the OpenCL device must support fp64; this iGPU returns `CLBlastNoDoublePrecision` (-2044). The probe reports SKIP, not failure.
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
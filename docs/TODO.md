# Plan: CLBlast GpuProbe (standalone) — `iceman/clblast-probe`

## GitHub issues log

- [ ] (none yet — create immediately if deferred work/concerns are found during execution)

## Problem

We have opt-in OpenBLAS support behind a clean provider seam (`IGemmProvider`/`IGemvProvider` in core; `Nivara.Extensions.Blas` registers OpenBLAS). The question: can we embrace CLBlast (OpenCL BLAS, https://github.com/CNugteren/CLBlast, Apache-2.0, v1.7.0 ships `CLBlast-1.7.0-windows-x64.7z`) to the same *level* as OpenBLAS?

This branch does the first concrete step: a standalone GpuProbe mode that proves we can P/Invoke and drive CLBlast from .NET on this box (correctness + timing), separate from Nivara.Silk, so we understand the real integration shape before committing to an API.

## Grounding (G1) — facts / decisions to confirm

- **Code seam (code-memory + source):** `Nivara.IGemmProvider`/`IGemvProvider` are host-span interfaces (`ReadOnlySpan<float/double>`). `ProviderRegistry.Current` (single atomic slot) is read by `TensorsHelper.MultiplyCore` (`src/Nivara/Tensors/TensorsHelper.cs:126` GEMV, `:164` GEMM). OpenBLAS impl is `src/Nivara.Extensions/Blas/` (`OpenBlasInterop` hand-written CBLAS P/Invoke; `OpenBlasGemmProvider`/`OpenBlasGemvProvider`; `NivaraBlas` registration). Core knows no OpenBLAS name.
- **CLBlast API shape (confirmed from `clblast_c.h`):** `CLBlastSgemm/Dgemm/Sgemv/Dgemv` take `(layout, a_transpose, [b_transpose], m,n,k, alpha, cl_mem a_buffer, a_offset, a_ld, ..., cl_mem c_buffer, c_offset, c_ld, cl_command_queue* queue, cl_event* event) -> CLBlastStatusCode`. Operates on OpenCL `cl_mem` + `cl_command_queue` (device memory), not host spans. Layout/transpose constants match CBLAS (`RowMajor=101`, `NoTrans=111`, `Trans=112`).
- **Key mismatch (red flag, not resolvable by assumption):** CLBlast cannot satisfy `IGemmProvider`/`IGemvProvider` without per-call host<->device copies, which defeats the point. Therefore this probe is **not** an OpenBLAS-provider drop-in; it validates the CLBlast P/Invoke + OpenCL-handle interop and measures it. A real integration needs a device-buffer seam (distinct from the CPU host-span seam) — follow-up decision.
- **"Separate from Silk" (interpretation to confirm):** no dependency on `Nivara.Silk` / `SilkRuntime` / `SilkKernels`. The probe will P/Invoke `clblast.dll` directly (raw). For OpenCL context/queue/device selection the probe will use `Silk.NET.OpenCL` (already a probe dependency, used by existing `OpenCl/SilkLeg.cs`/`GatherScaleProbe.cs`) to obtain handles; CLBlast calls receive those raw `nint` handles. This keeps CLBlast binding independent of our Silk backend while reusing the existing probe device-selection pattern. (If the human wants zero Silk.NET.OpenCL too, we can switch to raw OpenCL P/Invoke for context setup.)
- **Not a KernelGate leg:** KernelGate requires dot16+silu+gemv; CLBlast provides BLAS (GEMM/GEMV/dot) but not SiLU. Probe will be a standalone mode (`clblast`) like `gather-scale`/`smollm-quant`, returning int.
- **DLL:** not in repo. Probe must fail gracefully with a clear message naming expected `lib/clblast.dll` (and the v1.7.0 release URL), mirroring OpenBLAS/leg-unavailable behavior. No download.
- **No silent fallback:** no CPU fallback for the CLBlast measurement; unavailable/missing DLL => clear failure/UNAVAILABLE.

## Blast radius

- New files only under `tests/Nivara.GpuProbe/` (probe code) + `tests/Nivara.GpuProbe/README.md`/docs note if needed. No `src/` changes. No existing test changes. No package/version changes.
- Touches `tests/Nivara.GpuProbe/Program.cs` (add `clblast` mode + usage line) and adds `OpenCl/ClBlastProbe.cs` (or similar).
- Risk: none to product/runtime; probe-only. Build-gated by normal probe build.

## Proposed changes

1. **`tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`** (new, standalone)
   - Raw P/Invoke to `clblast.dll` (`LibraryImport`/`DllImport`) for the minimal surface: `CLBlastSgemm`, `CLBlastDgemm`, `CLBlastSgemv`, `CLBlastDgemv` (+ status enum/constants needed). LP64, x64 Windows default calling convention (same rationale as OpenBlasInterop).
   - Resolve `clblast.dll` from `lib/clblast.dll` (repo-root canonical, like OpenBLAS) with clear "not found" diagnostic (name v1.7.0 windows-x64 asset URL).
   - Use Silk.NET.OpenCL to pick an OpenCL GPU device + create context/queue (reuse the same selection pattern as `SilkLeg`/`GatherScaleProbe`; assert GPU-only, no CPU fallback).
   - Allocate `cl_mem` buffers, upload float/double inputs, run `sgemm`/`sgemv` (and `dgemm`/`dgemv`) for small deterministic shapes, read back, compare against CPU reference within tolerance (float-ordering differences expected, not bit-exact) and report median/min-max timing over warmup+N passes. Separate cold (first call / possible tuning) from steady-state timing.
   - Clean up all OpenCL/CLBlast resources.

2. **`tests/Nivara.GpuProbe/Program.cs`**
   - Add `"clblast" => OpenCl.ClBlastProbe.Run(...)` mode (and mention in header/usage as appropriate).

3. **`tests/Nivara.GpuProbe/README.md`** (small)
   - Document the `clblast` mode, what it proves, DLL location, and the memory-model note (device-buffer seam != host-span `IGemmProvider`).

4. **No `src/` changes.** No new NuGet packages. No dependency on `Nivara.Silk`.

## Verification

- `dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release` (ask before long-running / confirm). 
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commit.
- Run the probe mode on this machine if `clblast.dll` is available: `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast` (reports UNAVAILABLE clearly if DLL missing). Capture output.
- If DLL missing, confirm the graceful failure path (clear diagnostic) — that is still a valid probe result.
- Review branch diff / docs pins impact (no docs/ gated snippet changes expected; GpuProbe README is under `tests/`, not `docs/`).

## Planned commits

1. `docs: plan CLBlast GpuProbe in TODO.md`
2. `test(probe): add CLBlast OpenCL GEMM/GEMV probe mode` (probe code + Program.cs wiring + README note)
3. (only if needed) fixup from review/verification
4. `docs: remove TODO.md — plan executed` (after G2 reviews clear)

## Notes / follow-ups (create issues immediately if real)

- Real integration would need a device-buffer GEMM/GEMV seam (not host-span `IGemmProvider`) and a decision on ownership (Nivara core seam vs Extensions) — separate from this probe.
- Confirm whether CLBlast can reuse SilkRuntime's context/queue without conflicting with Silk's buffer lifecycle (only relevant if we integrate, not for probe).
- CLBlast tuning/cache first-call cost and per-device kernel cache behavior.
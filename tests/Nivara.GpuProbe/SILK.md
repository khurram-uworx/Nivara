# Silk.NET OpenCL GPU Probe — Lessons from the GpuProbe

> **Series:** [SPIR-V / Level Zero](SPIRV.md) · [SYCL / oneAPI](SYCL.md) · [DX12](DX12.md) · [OpenVINO](OPENVINO.md) · [ILGPU](../../docs/ILGPU.md) · [ComputeSharp](COMPUTESHARP.md) · [Silk.NET OpenCL](SILK.md)
>
> **Production backend:** [docs/SILK.md](../../docs/SILK.md) documents the `--silk` runtime, kernels, runners, and public API guide.
>
> **Parity contract:** [SILK-PARITY.md](../../docs/SILK-PARITY.md) is the single source of truth for CPU/Silk parity claims (axes, status, inference/training matrix).

All findings below were verified on an **Intel Arc 140T** (8086:7DD1, 128 EU; the reported driver **1.15.37858** is the Level Zero `driverVersion`, not a Windows GPU driver) running Windows 10.0.26200 and .NET 11.0. The Silk.NET OpenCL leg of `tests/Nivara.GpuProbe` uses **Silk.NET.OpenCL 2.23.0** (thin .NET Foundation bindings to the OpenCL C API) to discover platforms/devices and to run OpenCL C kernels directly on the in-box OpenCL ICD + Intel driver. The goal is a vendor-neutral baseline (especially Intel/AMD iGPUs) for apples-to-apples comparisons with other backends. Whether this device can do native BF16 or FP16 arithmetic — and whether FP16 is faster — is measured in [Precision on this iGPU](#precision-on-this-igpu-bf16-and-fp16), not inferred from the extension string.

---

This is the probe/spike. The production `--silk` backend is documented in [docs/SILK.md](../../docs/SILK.md).

---

# Part 1 — the spike (GpuProbe, `silk` mode)

## 1. What the leg does (current state)

Everything lives in **`OpenCl/SilkLeg.cs`** (mode `silk`, and a row in `kernels`):

- Enumerates OpenCL platforms and GPU devices via `CL.GetApi()`, logging each platform with its GPU device count and the one selected (`*` marks the pick) — so a machine with no Intel/AMD iGPU still shows what OpenCL exposed.
- Selects an **Intel/AMD OpenCL GPU** preferentially (case-insensitive vendor match), falling back to the first GPU on any platform, then asserts `CL_DEVICE_TYPE_GPU` — a silent CPU fallback is impossible.
- Creates an in-order context and command queue on the selected device.
- Compiles three hand-authored OpenCL C kernels (`dot16`, `silu`, `gemv`) **in-process** via `clCreateProgramWithSource` + `clBuildProgram`. No external toolchain, no subprocess, no compiler binaries.
- Reuses the **byte-identical packed-BF16 transport** (`D3d12.GemvKernels.PackBf16`, 2 elements per uint) that the DX12, ComputeSharp and ILGPU legs upload, widening to f32 in-shader by the same element-parity `as_float` trick — so a widening difference can never masquerade as a kernel difference.
- Splits setup from steady state: program build and each kernel's first dispatch are reported separately; the timed passes are 1 warmup + **best-of-25** synchronized dispatches, matching the ILGPU/OpenVINO/ComputeSharp methodology.
- Prints the driver `CL_PROGRAM_BUILD_LOG` on a build failure (the single most useful Intel/AMD driver diagnostic).

This mirrors the spirit of the existing `LevelZero/OclProbe.cs` (direct P/Invoke) but uses Silk.NET's managed bindings instead of manual delegate loading. The leg is probe-scoped only (no changes to `src/Nivara`).

An earlier revision of this branch had a separate minimal `OpenCl/SilkProbe.cs` discovery-only leg (modes `opencl` / `silk-opencl`). It has been **deleted**: `SilkLeg` subsumes it — it selects the same Intel/AMD-first device, reports more caps, and actually runs kernels — so keeping both meant two device-selection paths that could disagree.

### Measured results (Arc 140T, `kernels` mode)

Ranges across two eight-way runs on the same machine and fixtures; the legs are internally
best-of-25, but single-run figures move (the CPU `gemv` column alone spanned 2785–4158 µs),
so ranges are the honest unit here.

**Two-host supersession (#599):** the repeated five-sweep profiles #552 (Arc 140T) and
#553 (Iris Xe) are the authoritative source for Silk's steady-state orderings — Arc medians
dot16 7.0 · silu 6.7 · gemv 100.6 µs, Iris Xe 71.4 · 69.2 · 486.2 µs, with every leg's bands
in [tests/Nivara.GpuProbe/README.md](README.md) → "Backend comparison — the numbers, side by
side". Where a claim in this section came from the two eight-way runs only, the two-host read
wins.

| kernel | CPU (production Nivara) | Silk.NET OpenCL | next best | gate |
|---|---|---|---|---|
| dot16 | 1.5–1.7 µs | **6.4–6.7 µs** | ILGPU 10.0–11.6 | PASS — bit-exact, 0.0 ULP |
| silu | 31.2–41.6 µs | **6.1–7.1 µs** | ILGPU 7.0 (tie) | PASS — 576/576, worst 4.0 ULP |
| gemv | 2785–4158 µs | 90.1–100.1 µs | **OV bf16 87.9–93.4** (tie on the #552 profile) | PASS — 1536/1536 |

Silk.NET is the fastest **hand-authored-kernel** leg, and the fastest row on the launch-bound
`dot16` (~1.5x faster than ILGPU, the nearest hand-authored competitor). It ties ILGPU on
`silu`. On `gemv` it **ties OpenVINO's tuned bf16 kernel** on the #552 profile (Silk band
90.3–103.7 µs, median 100.6, vs OV bf16 92.8–201.0 µs, median 114.0 — overlapping bands);
the earlier single-run "second, behind OV bf16" reading is retired, and since a naive OpenCL
gemm matches a tuned one there is no binding-overhead question to answer.

Careful with "fastest OpenCL row": `OV (bf16)` and `OV (f32)` are themselves OpenCL rows.
OPENVINO.md records the GPU plugin as OpenCL/IGC-frontened, running on the same Intel ICD,
so counting them as non-OpenCL to flatter this leg would be dishonest. Against every OpenCL
row, Silk.NET leads on `dot16`, ties on `silu`, and ties OV-bf16 on `gemv` on the #552
profile (bands overlap; medians 100.6 vs 114.0).

Why it leads the hand-authored legs: it is the only one that dispatches the compiled binary
directly, with no ILGPU runtime abstraction between the NDRange and the queue. Build cost is
~4.4–5.2 ms (in-process, driver JIT, highly variable); first dispatch adds 66–498 µs.

**Note on the observed ULP figures:** `gemv`'s worst-case 14336 ULP and `silu`'s 4.0 ULP are *not* Silk.NET-specific — the DX12, OV-f32, ILGPU and ComputeSharp legs report identical values, because it is f32 rounding at those magnitudes against a slightly different summation order, not a kernel difference. `|diff|` is ~1.6e-09 for gemv and ~3.7e-09 for silu, both far inside the `1e-6 + 1e-5·|ref|` gate. `OV (bf16 IR)` is the only silu leg outside the f32 gate (402/576) — a real OpenVINO bf16 IR precision issue, filed as issue **#606** and now a *diagnosed* gate row: all 402 failing elements match the F16-elementwise reference within 2 half-ULP, so it contributes 0 to the exit code.

---

## 2. Why Silk.NET.OpenCL (vs direct P/Invoke)

- **Thin and explicit**: Close to the raw OpenCL C API (platform/device query, buffers, programs/kernels, events). Good for seeing launch/transfer overhead without heavy abstraction.
- **Cross-vendor**: Targets Intel/AMD iGPUs well (matches "edge/embedded GPUs that sit unused" goal). Doesn't prioritize discrete NVIDIA.
- **Stable API surface**: Silk.NET 2.23.0 exposes the common 1.2 surface used on most iGPUs; easier to reason about than hand-rolled delegate tables.
- **.NET Foundation blessed**: Actively maintained, minimal deps, probe-scoped.
- **Parity-friendly**: Writing OpenCL C kernels lets us match shapes/sizes with `Nivara.SimdProbe` (transpose/GEMM) for apples-to-apples comparisons later.

---

## 3. Setup & usage

Add dependency (already done in this branch):
```xml
<PackageReference Include="Silk.NET.OpenCL" Version="2.23.0" />
```

Build and run:
```bash
dotnet build tests/Nivara.GpuProbe/Nivara.GpuProbe.csproj -c Release
dotnet run -c Release --project tests/Nivara.GpuProbe -- silk      # the three production kernels, gated vs CPU
dotnet run -c Release --project tests/Nivara.GpuProbe -- kernels   # all legs, Silk.NET included as a row
```

Expected (on Intel Arc 140T) for `silk`:

```
--- Silk.NET OpenCL leg (managed bindings, in-process OpenCL C compile) ---
  platform: Intel(R) OpenCL Graphics | GPU devices 1 | best: * Intel(R) Graphics
  device: Intel(R) Graphics (Intel(R) Corporation) | max WG 1024 | OpenCL OpenCL 3.0 NEO
  program: OpenCL C built in-process | build    4715 µs
  [dot16] first      415 µs | steady      6.8 µs
  ...
  Silk.NET OpenCL              dot16 ... -> PASS (0.0 ULP)
  kernels mode exit: 0 unexpected failed kernel(s), 0 diagnosed honest, 5 sweeps
```

Exit code 0 means all three gates passed. Always build `Release` — in `Debug` the probe
measures an unoptimized host against optimized driver code.

---

## 4. Implementation notes (Silk.NET 2.23.0)

These are the **verified** signatures for 2.23.0 — the bindings expose many generic
overloads per entry point, so picking the wrong shape fails to compile. Verify against
the shipped assembly before assuming:

- **Getting the API**: `CL cl = CL.GetApi();` — instance methods on `CL`, not statics.
- **Program source**: prefer the **managed** overload
  `CreateProgramWithSource(context, count, string[] strings, UIntPtr* lengths, out int err)`
  and pass `null` for `lengths`. The `byte**` overloads require `fixed` pinning and
  several variants differ between `UIntPtr*` and `UIntPtr&`.
- **Build**: `BuildProgram(program, 0, null, (string?)null, null, null)`. `num_devices: 0`
  means "all devices in the context", which is exactly the single device we asked for.
  The `(string?)null` cast is needed to pick the `string` options overload over `byte*`.
- **Kernel**: `CreateKernel(program, "name", out int err)` — again the `string` overload
  disambiguates from the `byte*`/`byte&` ones.
- **Buffers**: `CreateBuffer(context, MemFlags.ReadWrite, (nuint)bytes, null, out int err)`.
  `MemFlags` is `ulong`-backed; `MemFlags.ReadWrite` is the correct member (not a raw
  `(1 << 1)` cast).
- **Scalar args**: `SetKernelArg(kernel, index, sizeof(uint), &value)` — buffer args use
  `(nuint)sizeof(nint)`. **Check the returned status**: an argument-count mismatch fails
  here, and if ignored the kernel reads uninitialized scalars — which surfaces as a
  *fast* wrong answer rather than an error. (This exact failure mode bit the first
  `dot16` run: a stray leading `1` in the scalar list made `k` = 1 instead of 16.)
- **Enqueue**: the method is spelled **`EnqueueNdrangeKernel`** (lowercase `r` in
  `range`), not `EnqueueNDRangeKernel`.
- **Info queries**: `GetDeviceInfo`/`GetPlatformInfo`/`GetProgramBuildInfo` return
  strings as raw NUL-terminated bytes into a buffer sized by a first query with
  `param_value_size = 0`. Trim at the first NUL — do not assume `size - 1`.
  `ProgramBuildInfo` for the log is named **`BuildLog`**, not `Log`.
- **Enums are strongly typed**: `DeviceType.Gpu`, `MemFlags.ReadWrite`,
  `CommandQueueProperties.None`. Passing a bare `uint` will not bind.
- **Device type query**: `GetDeviceInfo(device, DeviceInfo.Type, sizeof(DeviceType), &type, null)`.
- **Resource cleanup**: Release in reverse order (mem objects, kernel, program, queue, context).

---

## 5. OpenCL C notes for iGPUs (Intel/AMD)

- **Target 1.2**: Safe common denominator for Intel/AMD iGPUs. Avoid 2.0/3.0-only features unless gated by device queries.
- **Workgroup size**: Start with power-of-two (e.g. 256). Query `CL_DEVICE_MAX_WORK_GROUP_SIZE` and clamp. Some older drivers behave better with 64/128.
- **Local memory**: Use `__local` sparingly; iGPUs often have small local memory vs discrete. For transpose/GEMM tiles, 16x16 is usually reasonable; measure.
- **Coalescing**: Write kernels with coalesced global accesses where possible (critical for integrated memory bandwidth).
- **Kernel strings**: Keep simple and deterministic. For parity with SimdProbe, match the same reference logic (row-major indexing, same shapes).
- **Build logs**: On build failure, fetch `CL_PROGRAM_BUILD_LOG` via `cl.GetProgramBuildInfo` — invaluable for Intel/AMD driver diagnostics.

## Precision on this iGPU (BF16 and FP16)

This is the section to read before trying a lower-precision path through raw OpenCL on this
device. Both answers were measured on the Arc 140T (8086:7DD1, driver 1.15.37858), not
inferred from the extension string. The leg prints the full `CL_DEVICE_EXTENSIONS` list
(71 entries here) because a count is not enough — see the naming trap below.

| | BF16 | FP16 (`half`) |
|---|---|---|
| Extension | `cl_intel_bfloat16_conversions` | `cl_khr_fp16` |
| Advertised here | yes | yes |
| Type | **no** `bfloat16` type; value rides in a `ushort` | **yes**, `half` / `half2` / `half4` / … |
| Convert | yes, lossless BF16→f32 (`intel_convert_as_bfloat16_float`, plus vector forms) | yes (`half` load, or `vload_half`) |
| Arithmetic | **no** — every function is `float ↔ bfloat16` | **yes** — mul/add/div/`exp` on `half` |
| Proved on this device | extension string + Khronos spec v1.0.0 | program built and ran; see below |
| Faster than the f32 kernels at these shapes | not reachable | **no** — tie, 0.97–1.07× |

### BF16: conversion yes, arithmetic no

```c
float  intel_convert_as_bfloat16_float(ushort source);   // + ushort2/4/8/16
ushort intel_convert_bfloat16_as_ushort(float source);
```

Backed by `OpConvertBF16ToFINTEL` / `OpConvertFToBF16INTEL` and SPIR-V capability
`Bfloat16ConversionINTEL` — the same instruction `SpvKernels.Bf16Native` hand-authors for the
Level Zero leg. Conversions are lossless in the BF16→float direction. There is no BF16
multiply, FMA, or dot product.

Consequences, so they don't get re-derived:

- The `as_float` shift in `Widen` can be swapped for the native convert. It should be
  bit-identical, which makes it a correctness cross-check, not a speed path. **Not done** —
  the production kernels keep the shift so the transport stays byte-identical with DX12,
  ILGPU, and ComputeSharp.
- `dot16` cannot become a packed BF16 dot on this device. The multiply stays f32 whichever
  convert is used. A packed BF16 dot needs a different toolchain (HLSL `__bf16` on DX12, or
  SYCL `bf16`). OpenVINO's GPU plugin does reach Xe2 DPAS BF16 for GEMM; that is a closed
  tuned kernel, not something this leg can author, and the same bf16 IR leg sits outside
  the f32 gate on `silu` (402/576 — all diagnosed-honest within 2 half-ULP of the F16
  mirror, #606).
- The f32 widening in this leg is a property of the platform, not of Silk.NET.

**Naming trap.** A substring search for `bf16` reports this device as having no BF16 support,
because Intel spells it `bfloat16`. The first version of the detector did exactly that and
printed "0 mentioning bf16". The matcher tests both `bf16` and `bfloat`, and the leg prints
the full extension list so a spelling variant cannot hide a capability.

### FP16: arithmetic yes, no speed win at these shapes

`cl_khr_fp16` adds a real `half` type, which the BF16 extension does not. `silk` builds a
**separate** translation unit so the f32 kernels are untouched:

```c
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT off
```

`FP_CONTRACT off` is there so a contraction cannot hide a promotion. This is a diagnostic,
not a gate row: half numerics cannot pass the f32 `1e-6` bound, and a build or dispatch
failure here is printed and swallowed. `silk` still exits 0 if only the f32 gates pass.

The compiler did **not** promote the arithmetic back to f32. `gemv_f16` matched a CPU
`System.Half` accumulator at **0 half-ULP across all 1536 rows**, and sat **32427 half-ULP**
from the same products accumulated in f32 and rounded once. That gap is the accumulator
width, and the GPU is on the half side of it. `silu_f16` is 2 half-ULP from f32 `exp`
rounded to half. The BCL has no `Half` exp, so silu cannot separate promotion from native
half; gemv can, and it says native.

Two runs, each f16 dispatch timed in the same process as the f32 kernel above it:

| kernel | f32 steady | f16 steady | ratio |
|---|---|---|---|
| silu (576) | 6.5 / 7.6 µs | 6.7 / 7.4 µs | 1.03× / 0.97× |
| gemv (1536×576) | 97.8 / 112.9 µs | 104.8 / 109.2 µs | 1.07× / 0.97× |

The ratio flips across the run-to-run band, so this is a tie. silu is launch-bound. gemv is
a one-thread-per-row loop over 576, which is not bandwidth-bound, so halving the traffic
does not show up. Native FP16 is reachable from raw OpenCL. It is not, on this evidence, a
reason to leave f32 for these shapes.

ILGPU 1.5.3 cannot drive this. Its `Half` type is software-emulated, and its OpenCL path
does not enable `cl_khr_fp16`. That is a binding limitation, not a device one — the opposite
of the BF16 situation, where the device itself has no arithmetic to drive.

### Still advertised, not measured

`cl_khr_integer_dot_product` (an int8 route, not BF16) and
`cl_intel_subgroup_matrix_multiply_accumulate` (subgroup MMA, a plausible gemv lever) are
both in the extension list. Neither has a kernel here. Do not treat "advertised" as
"usable" — the BF16 string was advertised and still has no arithmetic, and the FP16 string
was only believed once a program built and matched a half accumulator.

Timings in this section are one host, two runs. They are not the cross-host ordering.
That profile is #552 (this Arc 140T) and #553 (Iris Xe).

## 6. Parity status

**Achieved:** the three production SmolLM kernels (`dot16`, `silu`, `gemv`) run on the
iGPU through Silk.NET and gate clean against the CPU reference, with the same packed-BF16
transport and the same timing discipline as the other legs.

**Still deferred** (not attempted — no existing probe mode covers them, so they would need
a new harness rather than an addition to this leg):

- **Vector add**: 1M elements, correctness vs CPU reference, median timing.
- **Transpose**: row-major in/out, CPU reference bit-exact, shapes matching
  `Nivara.SimdProbe`: (1024,1024), (512,512), (2048,1024), (1024,2048), (129,257).
- **A/B style**: keep the same timing discipline (warmups, best-of-N) so the numbers stay
  comparable with the other backends.

---

## 7. Comparison notes vs other backends

| Aspect | Silk.NET OpenCL | ILGPU (OpenCL) | SYCL/DPC++ | DX12 (hand-rolled) | ComputeSharp (DXIL) |
|---|---|---|---|---|---|
| Abstraction | Thin (raw OpenCL) | High-level C# kernels | Compiler-backed SYCL | Hand-rolled D3D12 | Source-gen HLSL/DXIL |
| Control | High (explicit) | Medium | Medium-High | Very High | Medium |
| Boilerplate | Moderate (C API) | Low | Low (DPC++) | High (P/Invoke) | Low |
| Intel/AMD iGPU focus | Excellent | Good | Excellent (oneAPI) | Excellent (D3D12) | Excellent |
| Subprocess/toolchain | None (in-process) | None | Often run.cmd + icpx | None | None |
| Best for | Overhead visibility, baseline | Quick C# GPU | Production SYCL | Deep plumbing insight | Managed DX12 ease |

Silk.NET gives the "true OpenCL" baseline: launch cost, buffer transfers, and kernel overhead visible with minimal indirection.

---

## 8. Known caveats

- **Silent-wrong-answer hazard**: OpenCL reports a scalar-argument-count mismatch as a
  `clSetKernelArg` status, not as a dispatch error. Ignoring that status produces a
  kernel that reads uninitialized scalars — a *fast* wrong answer rather than a failure.
  Every status in this leg is checked and a bad dispatch aborts the measurement (the leg
  then reports UNBUILT instead of gating a value the driver never produced).
- **One shared `err` slot**: the buffer/kernel creation helpers all write to the same
  status out-param, so checking only after the last of them silently discards an earlier
  failure — the leg would then run on a half-created set of buffers. Each status is
  checked where it is produced. For the same reason statuses are never OR'd together
  (CL codes are not a bitmask; OR'ing two failures yields a number that names neither).
- **Failure paths must not throw**: `KernelGate` does not guard its legs, so an exception
  escaping a leg aborts the whole multi-leg `kernels` run instead of marking one leg
  UNBUILT. Readback failure therefore returns `null` and prints a `[FAIL]` line.
- **Build time is highly variable**: the in-process `clBuildProgram` measured 4.7 ms,
  236 ms and ~500 ms across runs on the same machine and driver — the driver's JIT cache
  state dominates. Steady-state kernel timings are stable (±15%); build time is not, so it
  is reported separately and should not be compared across runs.
- **An advertised extension is not a working kernel**: `cl_intel_bfloat16_conversions` being
  present means the builtins exist, not that a kernel using them compiles and runs. Only a
  real build-and-gate proves it.
- **Global size rounding**: OpenCL requires `global_work_size` to be a multiple of
  `local_work_size`, so `silu` (576 elements) dispatches 768 work-items and the extra
  ones return early. This is inside the kernel, not host-side padding.
- **In-order queue**: chosen for clarity; out-of-order + events would be needed to
  overlap transfers with execution. The timing is therefore a per-kernel synchronized
  dispatch, not a pipelined throughput measure.
- **Driver variance**: Intel vs AMD OpenCL drivers differ in caps, build-log format and
  whether `cl_khr_fp64`/2.0 features are exposed; discovery prefers Intel/AMD explicitly
  and the kernels stay within OpenCL 1.2.
- **Silk.NET API shape**: the bindings' many generic overloads make the *correct* overload
  non-obvious; see §4 for the verified signatures. A Silk.NET upgrade may require
  revisiting them.

---

## 9. Reproducibility

Verified on:
- Host: Intel Core Ultra 7 255H (Arrow Lake-H), Arc 140T iGPU
- OS: Windows 10.0.26300
- .NET: 11.0
- Silk.NET.OpenCL: 2.23.0
- Driver: Intel Graphics driver with in-box OpenCL ICD (`OpenCL OpenCL 3.0 NEO` reported)

Run (Release):

```
dotnet run -c Release --project tests/Nivara.GpuProbe -- silk     # exit 0 = all three gates pass
```

The `kernels` mode includes this leg alongside SYCL/DX12/OpenVINO/ILGPU/ComputeSharp.
Note that its overall exit code is **not** 0 on this machine even when the Silk.NET row is
fully green — SYCL is unavailable (no oneAPI on this box) and the OpenVINO bf16-IR SiLU leg
is outside the f32 gate 402/576, each failure within 2 half-ULP of the F16 mirror (a
diagnosed-honest #606 row, 0 in the exit code) — pre-existing conditions unrelated to
Silk.NET. The #606-gate exit on this machine is 3 = SYCL-unavailable + 0 unexpected. Verify
the Silk.NET row's own PASS lines, not just the process exit code.

## References

- [Silk.NET OpenCL](https://github.com/dotnet/Silk.NET)
- [OpenCL 1.2 Specification](https://registry.khronos.org/OpenCL/specs/opencl-1.2.pdf)
- [Khronos OpenCL](https://www.khronos.org/opencl/)
- Production `--silk` backend: [docs/SILK.md](../../docs/SILK.md)
- Series: [SPIR-V / Level Zero](SPIRV.md) · [SYCL / oneAPI](SYCL.md) · [DX12](DX12.md) · [OpenVINO](OPENVINO.md) · [ILGPU](../../docs/ILGPU.md) · [ComputeSharp](COMPUTESHARP.md) · [Silk.NET OpenCL](SILK.md)
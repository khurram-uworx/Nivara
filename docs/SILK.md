# Silk.NET OpenCL GPU Probe — Lessons from the GpuProbe

> **Series:** [SPIR-V / Level Zero](../tests/Nivara.GpuProbe/SPIRV.md) · [SYCL / oneAPI](../tests/Nivara.GpuProbe/SYCL.md) · [DX12](../tests/Nivara.GpuProbe/DX12.md) · [OpenVINO](../tests/Nivara.GpuProbe/OPENVINO.md) · [ILGPU](ILGPU.md) · [ComputeSharp](../tests/Nivara.GpuProbe/COMPUTESHARP.md) · [Silk.NET OpenCL](SILK.md)
>
> **Parity contract:** [SILK-PARITY.md](SILK-PARITY.md) is the single source of truth for CPU/Silk parity claims (axes, status, inference/training matrix).
>
> **API guide:** [SILK-API-GUIDE.md](SILK-API-GUIDE.md) for recommended public entrypoints, `SilkRuntime` ownership/disposal, error behavior, and unsupported-combination pointers.

All findings below were verified on an **Intel Arc 140T** (8086:7DD1, 128 EU; the reported driver **1.15.37858** is the Level Zero `driverVersion`, not a Windows GPU driver) running Windows 10.0.26200 and .NET 11.0. The Silk.NET OpenCL leg of `tests/Nivara.GpuProbe` uses **Silk.NET.OpenCL 2.23.0** (thin .NET Foundation bindings to the OpenCL C API) to discover platforms/devices and to run OpenCL C kernels directly on the in-box OpenCL ICD + Intel driver. The goal is a vendor-neutral baseline (especially Intel/AMD iGPUs) for apples-to-apples comparisons with other backends. Whether this device can do native BF16 or FP16 arithmetic — and whether FP16 is faster — is measured in [Precision on this iGPU](#precision-on-this-igpu-bf16-and-fp16), not inferred from the extension string.

---

This document has two parts:

- **Part 1 — the spike.** The `tests/Nivara.GpuProbe` Silk.NET leg (`silk` mode): Silk.NET/OpenCL
  setup, the measured results, and the BF16/FP16 answer for this iGPU.
- **Part 2 — the production implementation.** The `--silk` hand-authored OpenCL C backend in
  `src/Nivara.Extensions/Silk/` (`namespace Nivara.Silk`) — every kernel, the runtime, the runners
  and the gate. Written from the source, as the map for adding the next model to this backend.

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
in [tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) → "Backend comparison — the numbers, side by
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

---

# Part 2 — the production `--silk` implementation

Part 1 measured the Silk.NET/OpenCL route on microkernels. Part 2 is the same route on a real model:
the `--silk` backend, OpenCL C written by hand and compiled in-process by the driver. It is written
from `src/Nivara.Extensions/Silk/` (`namespace Nivara.Silk`) — the map for adding the next model to
this backend. ILGPU stays in `samples/Nivara.Samples/Gpu/`.

## 10. What the path is, and what is in it

`--silk` runs encoders, causal decoders, and vision convolution through hand-authored OpenCL C
(`Silk.NET.OpenCL` 2.23.0, the same version pin as the probe leg). It is a vendor-neutral route on
real models. Scope today: **MiniLM, DistilBERT, DistilBERT+SST-2, ModernBERT, Laya, SmolLM,
Qwen, MobileNetV2, and ResNet-18**. F32 is the default for the BERT-family, Laya and the vision
models. SmolLM and Qwen default to BF16 storage / F32 compute on the Silk path (native): BF16
weights stay on device and widen in-register; activations stay f32 (issue #1222 for Qwen). Qwen and
the vision models expose their own mode sets (see §14); the BERT-family models use `default` /
`benchmark`. Narrow precision on the silk path: `--precision bf16` stores selected weights
(tokEmb/tied LM head for SmolLM/Qwen; the QKV, FFN and tokEmb matrices for ModernBERT and Laya) as
BF16 and widens in-register; activations stay f32. On the Silk device path native and explicit
`--precision bf16` are the same run for SmolLM/Qwen. MiniLM/DistilBERT/DistilBERT+SST-2 still widen
BF16 to f32 before upload. On Silk, `--precision fp16` now runs a native fp16 device path for
minilm, distilbert, distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18 (Half storage/compute on device where supported); it
remains rejected for smollm/qwen (Half range). Laya's
default is now native (F16 storage, F32 compute) on CPU and on the Silk device path: `laya --silk`
with default/native precision stores weights as F16 on the device and widens in-register (issue
#1225); an explicit `--precision bf16` keeps the BF16 Silk path, and `--precision f32` runs the
F32 device path. `--silk --precision fp16` is supported for laya (native fp16 device path).

**Bottom line for fine-tuning (issue #1003):** on the integrated Intel Graphics the Silk path is
**6.2-8.6x faster than the CPU reverse-mode path** at B=2/4/8, L=128, even at the
<10% GPU utilization reported in #961, so the "CPU is the better fit at B<=8" fork is **not**
supported and Silk's value starts at B>=2. Optimisation should target the backward chain
(attention backward/DKV ~27% of backward time; LN/fc GEMM backward is even larger), not a CPU
fallback. See §13e "Paired CPU vs Silk baseline".

| file | role |
|---|---|
| `SilkKernels.cs` | the OpenCL C translation unit (`Source`) and all geometry, as pure data so it can be unit-checked without a device; `KernelNames` is the build order. `internal` |
| `SilkRuntime.cs` | `CL.GetApi()`, platform/device select, in-process build with the build log decoded on failure, buffers/sub-buffers, per-argument status checking, blocking dispatch, reverse-order dispose |
| `SilkLauncher.cs` | typed dispatch shared by the three runners: argument order and grid geometry, so a runner cannot drift from the kernel. `internal` |
| `WeightLayout.cs` | `Transposed` / `QkvPacked` / `Req` — the host math both backends share. `GpuBuffers` delegates to it |
| `SilkBertEncoderRunner.cs` | the Silk counterpart of `BertEncoderGpuRunner` — same weight layout, same operation order, same fused epilogues |
| `SilkModernBertGpuRunner.cs` | the Silk counterpart of `ModernBertGpuRunner` — bias-free GEMM, row-interleaved QKV split, CPU-uploaded RoPE, per-layer band |
| `SilkLayaHeadGpuRunner.cs` | the Silk counterpart of `LayaHeadGpuRunner` — biased norms, fused biased QKV, host-side act-head features |
| `SilkSmolLMGpuRunner.cs` | SmolLM causal decode — RMSNorm, SwiGLU, causal GQA attention, cached KV, argmax |
| `SilkQwenGpuRunner.cs` | Qwen causal decode, benchmark, and tool paths |
| `SilkMobileNetV2GpuRunner.cs` | vision inference — grouped conv, batchnorm, pooling |
| `SilkResNet18GpuRunner.cs` | vision inference — grouped conv, batchnorm, pooling |
| `SilkModernBertSession.cs` / `SilkLayaSession.cs` / `SilkSmolLMSession.cs` / `SilkQwenSession.cs` | the Silk session implementations. The CLI sees `Forward` or the session's `Run`, not a device buffer |
| `src/Nivara.Extensions/AI/GpuSeam.cs` | `IBertEncoderRunner`, `IModernBertGpuSession`, `ILayaGpuSession` and the open delegates (`namespace Nivara.AI`). The ILGPU session classes stay in `samples/Nivara.Samples/Gpu/` and implement them |

`Nivara.Extensions.csproj` pins `Silk.NET.OpenCL` 2.23.0. `SilkKernels` and `SilkLauncher` are
`internal`, with `InternalsVisibleTo` to `Nivara.Tests` and `Nivara.PerformanceTests`, so the gate
and the unit checks can reach them. Samples no longer pins Silk.NET; it arrives transitively.

## 11. The translation unit

### 11.1 The kernel set

`KernelNames` (`SilkKernels.cs::SilkKernels`) is the build/creation order:

```csharp
[EmbedSum, GatherRows, LayerNormResidual, LayerNorm, Add, AddBias, SplitColumns, Rotary, GeGlu,
 Gemm, GemmBias, GemmRelu, GemmGelu, GemmSwiGlu, GemmSwiGluBf16, GemmSwiGluBackward, GemmSwiGluBackwardBf16, GemmQkv, GemmReg2x4, GemmReg4x4, Attention, AttentionSliding,
 RmsNorm, RmsNormLmHead, RmsNormGemv, Silu, SwiGlu, CausalGqaAttention, DecodeGqaAttention, ArgMax,
 GemmAdd, GemmGemvAdd, GemmGemvAddBf16, MlpBlock, MlpBlockBf16, RmsNormGemvBf16, RmsNormGemvSwiGlu, RmsNormGemvSwiGluBf16, GemmBf16,
 DecodeGqaAttentionOprojFused,
 Conv2d, BatchNormEval, Relu, Relu6, MaxPool2d, AdaptiveAvgPool2d,
 GroupedHashReducePartial,
 GemmNt, GemmTn, ReluBackward, ColSum, Fill,
 Conv2dBackwardWeight, Conv2dBackwardInput, Conv2dBackwardBias, AdamUpdate,
 AttentionBackwardPrep, AttentionBackwardDq, AttentionBackwardDkv, Gelu,
 EmbeddingBackwardRows, ScatterRows,
FusionForward, FusionWgrad]
```

i.e. the families by origin: the original eight BERT encoder kernels (`embed_sum`, `gather_rows`,
`layer_norm_residual`, the four Row4 epilogues, `batched_attention`); the seven ModernBERT/Laya
ports (`layer_norm`, `add`, `add_bias`, `split_columns`, `rotary`, `geglu`, `gemm_row4`); the
Qwen/SmolLM decode kernels (`rms_norm`, `rms_norm_lm_head`, `rms_norm_gemv`, `silu`, `swiglu`,
`causal_gqa_attention`, `decode_gqa_attention`, `argmax`, `gemm_row4_add`) plus their fused and
measured-candidate derivatives (`gemm_reg2x4`, `gemm_reg4x4`, `batched_attention_sliding`,
`gemm_gemv_add`, `mlp_block`, `decode_gqa_attention_oproj_fused`, `rms_norm_gemv_swiglu`) and the packed-BF16 transport
kernels (`gemm_row4_bf16`, `gemm_gemv_add_bf16`, `rms_norm_gemv_bf16`, `mlp_block_bf16`, `rms_norm_gemv_swiglu_bf16`); the fused prefill/training SwiGLU
kernels (`gemm_row4_swiglu`, `gemm_row4_swiglu_bf16`, `gemm_row4_swiglu_backward`, `gemm_row4_swiglu_backward_bf16`); the
vision kernels (`conv2d`, `batchnorm_eval`, `relu`, `relu6`, `maxpool2d`, `adaptive_avgpool2d`);
the analytics kernel (`grouped_hash_reduce_partial`); and the classifier-backward family (#900):
the transposed-operand GEMMs, the elementwise/reduction backward pieces and the fused Adam step.
The array order is the creation list, not the source order.

Each is a port of the same-shape ILGPU kernel with the operation order preserved — same strictly
ascending K-reduction, same tile geometry where the kernel is tiled, same fused epilogues:

| kernel | signature (abridged) | purpose |
|---|---|---|
| `embed_sum` | `ids, posIds, wordEmb, posEmb, tokenType, y, n, hidden, includeTt` | fused word + position (+ token-type row, gated by `includeTt`) gather/sum for the embedding step |
| `gather_rows` | `table, ids, y, n, hidden` | gather rows — the CLS-row selection in the classifier head |
| `layer_norm_residual` | `a, b, gamma, beta, y, rows, cols, eps` | `LayerNorm(a + b)` in one kernel; a zero `b` reproduces the embedding LayerNorm exactly |
| `gemm_row4_bias` | `a, b, c, bias, aRows, aCols, bCols` | Row4 GEMM + bias epilogue (o-projection, fc2) |
| `gemm_row4_relu` | as above | Row4 GEMM + ReLU epilogue (head `pre_classifier`); clamp written `(r < 0 ? 0 : r)`, not `fmax` |
| `gemm_row4_gelu` | as above | Row4 GEMM + exact-GELU epilogue (fc1) |
| `gemm_row4_qkv` | as above **+ `blockWidth`** | Row4 GEMM writing the block-separable `[q | k | v]` layout via `qkv_dest` |
| `batched_attention` | `q, k, v, mask, attnOut, batch, seqLen, numHeads, headDim, band, scale` | score + scale + mask + row-softmax + weighted-V, three passes, banded |
| `layer_norm` | `x, gamma, beta, y, rows, cols, eps` | `LayerNorm(x)`, not `LayerNorm(a+b)`. ModernBERT pre-norm and the Laya head. A zero partner in `layer_norm_residual` is a different reduction |
| `add` | `a, b, y, n` | residual add; `y` may alias `a` |
| `add_bias` | `x, bias, y, rows, cols` | Laya type-embedding broadcast, in place |
| `gemm_row4` | `a, b, c, aRows, aCols, bCols` | bias-free Row4 store. Not `gemm_row4_bias` with a zero bias: `acc + 0.0f` canonicalizes `-0` |
| `rms_norm` | `x, gamma, y, rows, cols, eps` | `RMSNorm(x)` |
| `rms_norm_lm_head` | `x, gamma, weight, logits, aRows, aCols, bCols, eps` | fused `RMSNorm(x) @ weight` (prefill, including the last-row-only prefill head; the cached decode head uses `rms_norm_gemv`) |
| `rms_norm_gemv` | `x, gamma, w0, bias0, out0, w1, bias1, out1, w2, bias2, out2, aCols, cols0, cols1, cols2, hasBias, eps` | cached-decode projections: one `RMSNorm(x)` feeding up to three GEMMs (Q/K/V, gate/up, tied head). Decode-shaped — single row, so there is no row dimension to leave idle: a flat 1-D launch, one thread per `BLOCK` columns, no shared-memory staging. A slot of zero columns is unreachable, and `hasBias` 0 stores the plain accumulator — a zero bias would be `acc + 0.0f`, the same distinction `gemm_row4` draws. Since #1471, the normalized vector `normed[k] = x[k]*normScale*gamma[k]` is staged in `__local` memory when `aCols <= STAGED_NORM_MAX` (4096), so the 32 lanes share one copy; larger `aCols` fall back to the original non-staged computation |
| `gemm_row4_add` | `a, b, c, residual, aRows, aCols, bCols` | Row4 GEMM plus residual add in the store (O/down projections in cached decode) |
| `split_columns` | `src, dst, rows, blockCols, parts, part` | ModernBERT QKV is row-interleaved; a contiguous sub-view is right for row 0 and wrong after it |
| `rotary` | `x, posIds, cosTab, sinTab, y, rows, numHeads, headDim` | half-split RoPE, in place on q and k. Tables are inputs. The pair width is not named `half`: this driver treats that as a type name and rejects the program |
| `geglu` | `x, y, rows, intermediate` | `gelu(first half) * second half`. Reversing the halves still looks plausible |
| `silu` | `x, y, n` | elementwise SiLU (swish) activation |
| `swiglu` | `gate, up, y, rows, intermediate` | fused SwiGLU: `silu(gate) * up` |
| `gemm_row4_swiglu` | `a, wGate, wUp, c, aRows, aCols, bCols` | fused gate+up GEMM + SwiGLU: `silu(a@wGate) * (a@wUp)`, no gate/up materialization (#1459) |
| `gemm_row4_swiglu_bf16` | as `gemm_row4_swiglu` (BF16 weights) | BF16-weight variant of fused gate+up GEMM + SwiGLU (#1459) |
| `gemm_row4_swiglu_backward` | `dy, a, wGate, wUp, dGate, dUp, aRows, aCols, bCols` | fused SwiGLU backward with gate/up recomputation from inputs (#1459) |
| `gemm_row4_swiglu_backward_bf16` | as `gemm_row4_swiglu_backward` (BF16 weights) | BF16-weight variant of fused SwiGLU backward (#1459) |
| `causal_gqa_attention` | `q, k, v, out, seqLen, numHeads, numKvHeads, headDim, scale` | causal GQA attention for prefill (attends j=0..qPos, KV-repeat) |
| `decode_gqa_attention` | `q, kCache, vCache, out, kvLen, numHeads, numKvHeads, headDim, scale` | single-query decode attention over the KV cache (online softmax; one work-group per head, kvLen split across lanes) |
| `decode_gqa_attention_splitkv_partial` | `q, kCache, vCache, partialMx, partialSum, partialAccv, kvLen, numHeads, numKvHeads, headDim, scale, kvChunkSize, numChunks` | flash-decode partial pass (#1497): one work-group per (head, kv-chunk), emits per-chunk online-softmax partials `(mx, sum, accv[])` |
| `decode_gqa_attention_splitkv_reduce` | `partialMx, partialSum, partialAccv, out, numHeads, headDim, numChunks` | flash-decode reduction (#1497): merges kv-chunk partials per head into normalized context; partial+reduce is tolerance-equivalent to single-pass decode |
| `gemm_gemv_add` | `a, b, c, residual, aCols, bCols` | flat single-row GEMV + residual add for cached-decode O-projection (#672, #681). Silk-only: no ILGPU counterpart; correctness pinned by exact equality to `gemm_row4_add` (aRows=1) and the CPU-reference gate cell, not by the ILGPU byte-identity list. |
| `decode_gqa_attention_oproj_fused` | `q, kCache, vCache, Wo, residual, out, kvLen, numHeads, numKvHeads, headDim, hiddenDim, scale` | true single-work-group fused decode attention + O-projection (#691). Only runs when `MaxWorkGroupSize >= numHeads * AttentionGroupSize`; otherwise `DecodeGqaAttentionOproj` falls back to `decode_gqa_attention` + `gemm_gemv_add`. |
| `mlp_block` | `x, gamma, Wgate, Wup, Wdown, out, residual, hidden, intermediate, eps` | fused single-token MLP block for cached decode: RMSNorm, gate/up, SwiGLU, down-projection, residual (#672) |
| `argmax` | `input, partialIndex, partialValue, n` | device-side partial argmax reduction (256 elements per work-group) |
| `conv2d` | `input, weight, bias, output, N, C, H, W, outC, kH, kW, strideH, strideW, pad*, groups, hasBias, oH, oW` | NCHW convolution (grouped) |
| `batchnorm_eval` | `x, mean, var, gamma, beta, y, N, C, HW, eps, hasAffine` | batch norm in eval mode |
| `relu` | `x, y, n` | elementwise ReLU |
| `relu6` | `x, y, n` | elementwise clamp to [0, 6] |
| `maxpool2d` | `input, output, N, C, H, W, kH, kW, strideH, strideW, pad*, oH, oW` | 2D max pooling |
| `adaptive_avgpool2d` | `input, output, N, C, H, W` | global average pool to 1x1 |
| `gemm_reg2x4` | `a, b, c, aRows, aCols, bCols` | measured 2×4-register-tile GEMM candidate (#784); plain ascending-K, kept for the geometry A/B |
| `gemm_reg4x4` | as above | the 4×4-register-tile candidate from the same A/B |
| `batched_attention_sliding` | same args as `batched_attention` | sliding-window attention the launcher picks when the band is finite and narrow enough for the local cache (`band ≥ 0` and `2·band + 1 ≤ SlidingAttentionCacheSize`) |
| `gemm_row4_bf16` | `a, b, c, aRows, aCols, bCols` (B packed BF16) | Row4 GEMM with B transported as packed BF16 ushort, widened in-shader; same accumulation core |
| `gemm_gemv_add_bf16` | `a, b, c, residual, aCols, bCols` | the decode GEMV + residual add over packed-BF16 B |
| `rms_norm_gemv_bf16` | as `rms_norm_gemv` | the fused decode projections over packed-BF16 weights |
| `rms_norm_gemv_swiglu` | `x, gamma, wGate, wUp, outInter, aCols, interCols, eps` | fused decode MLP dispatch 1 (Option B, #1470): RMSNorm + gate/up + SwiGLU, writes only intermediate; paired with `gemm_gemv_add` for 2-dispatch decode MLP |
| `rms_norm_gemv_swiglu_bf16` | as `rms_norm_gemv_swiglu` | BF16-weight variant of Option B dispatch 1 (#1470) |
| `mlp_block_bf16` | as `mlp_block` | the fused single-token MLP block over packed-BF16 weights |
| `grouped_hash_reduce_partial` | `serviceIds, statusCodes, durations, partialCounts, partialErrors, partialSums, n, groupCount` | incident analytics: per-work-group partial (count, 5xx errors, duration sum) per service group, merged on the host |
| `gemm_row4_nt` | `a, b, c, aRows, aCols, bCols` (B stored `[N,K]`) | backward GEMM `A·Bᵀ` with the transpose in the tile load (`dH = dZ·W2ᵀ`, `dPooled = dH·W1ᵀ`); same accumulation core as the forward Row4 GEMMs, so the host replay stays byte-identical (#900) |
| `gemm_row4_tn` | `a, b, c, aRows, aCols, bCols` (A stored `[K,M]`) | backward GEMM `Aᵀ·B` with the transpose in the tile load (`dW2 = hᵀ·dZ`, `dW1 = pooledᵀ·dH`) (#900) |
| `relu_backward` | `d, act, y, n` | ReLU mask backward: `y = act > 0 ? d : 0`; `act` is the post-activation buffer (ReLU(x) > 0 iff x > 0) |
| `col_sum` | `x, y, rows, cols, scale` | `y[j] = scale·Σ_i x[i·cols + j]` — FC bias gradients; the scale is applied once after the ascending accumulation |
| `fill` | `y, value, n` | constant fill — zeroes the dX workspace before the per-branch `conv2d_backward_input` launches accumulate into it |
| `conv2d_backward_weight` | `dA, input, dW, N, C, H, W, outC, kH, kW, stride*, pad*, groups, oH, oW` | convolution weight gradient; same NCHW/stride/pad/groups geometry and weight layout as `conv2d` (padBottom/padRight do not enter the index math), one work-item per weight element |
| `conv2d_backward_input` | `dA, weight, dX, ...` (same geometry) | convolution input gradient; **accumulates** (`dX +=`) — zero via `fill` first, the text CNN launches it once per branch over the same dX |
| `conv2d_backward_bias` | `dA, db, N, outC, oH, oW` | convolution bias gradient |
| `adam_update` | `w, g, m, v, lr, bc1, bc2, eps, n` | fused Adam step (β1 0.9, β2 0.999, ε 1e-8 — the host `AdamState` constants); `bc1`/`bc2` are the bias corrections precomputed host-side, gradients arrive already batch-averaged |
| `attention_backward_prep` | `qkv, mask, dAttn, probs, delta, batch, seqLen, numHeads, headDim, band, scale` | re-derives the softmax and `delta_i = Σ_j p_ij (dO_i·V_j)`; writes `probs` and `delta`; fully masked query rows write zeros (no 0/0 NaN) |
| `attention_backward_dq` | `qkv, probs, delta, dAttn, dQkv, batch, seqLen, numHeads, headDim, scale` | `dQ_i = scale·Σ_j p_ij (dotV_ij − delta_i) K_j`; writes the q block of the row-major `[rows, 3·hidden]` gradient |
| `attention_backward_dkv` | same args | `dV_j = Σ_i p_ij dO_i`, `dK_j = scale·Σ_i p_ij (dotV_ij − delta_i) Q_i`; writes the k and v blocks |
| `gelu` | `x, y, n` | elementwise `gelu_exact(x)` — the split form of `gemm_row4_gelu`, bit-identical to it, so the training forward can keep the pre-activation for `gelu_backward` |
| `embedding_backward_rows` | `ids, dX, gradEmb, rows, embedDim` | row-major embedding scatter `gradEmb[ids[r]] += dX[r]` for a `[rows, hidden]` activation; accumulates, so the gradient buffer must be zeroed first |
| `scatter_rows` | `dCls, dX, batchSize, seqLen, embedDim` | `gather_rows` backward: writes `dCls[b]` into row `b·seqLen` of a pre-zeroed `[batch·seqLen, hidden]` buffer |

### 11.2 Geometry

`GemmTileSize` 16, `GemmBlockCols` 4, `GemmTileCols` 64, `GemmRowStride` 80, `LinearGroupSize` 256,
`AttentionGroupSize` 64, `MaxHeadDim` 64, `GlobalAttentionBand` −1 — the same numbers the ILGPU
`GpuBuffers` carries. The decode shape adds `GemvGroupSize` 32, `GemvBlockCols` 4 and
`GemvGroupCols` 128: a flat launch, because a one-row problem has no row dimension to fill and the
tile form left 240 of a group's 256 threads discarding results. The helpers are pure functions
(`GemmGlobalRows`, `GemmGlobalCols`, `GemvGlobalCols`, `LinearGlobal`, `AttentionGlobal`, `RoundUp`)
so they unit-check without a device.
`GemmGlobalCols` counts *groups*, not threads: a group is 16 threads wide but covers 64 output
columns, so returning `RoundUp(bCols, GemmTileCols)` would over-launch by `GemmBlockCols`× and the
surplus groups would run the whole K-loop and then discard every result. `GemvGlobalCols` is that
same arithmetic one group wider (`RoundUp(cols, GemvGroupCols) / GemvBlockCols`), and a zero width
returns zero — which is how a trailing output slot is omitted rather than launched and discarded.

### 11.3 Bit-identity: the macro and the pragma

The Row4 GEMM family, including the bias-free `gemm_row4` store and the #900 backward NT/TN
variants, shares **one** accumulation macro, `GEMM_ACCUMULATE_CORE` (`SilkKernels.cs::Source`)
deliberately: the byte-identity claim rests on every variant adding the same f32
values to the same accumulators in the same order, so the text must not be able to drift between
them. The tile loads before it and the store after it are the only per-variant differences. The inner product is a plain `acc += a * b` — **not** `fma()` — and `#pragma OPENCL FP_CONTRACT
OFF` (uppercase; the lowercase spelling the spec also admits is not honoured here) keeps the driver
from fusing it, because that is what ILGPU produces. The gate replays each dot product three ways in
the same ascending-K order and reports the hit counts: ILGPU matches `mul+add` on 100% of elements
and `fma` on ~19%. An explicit `fma()` here would defeat the pragma and diverge from ILGPU on ~81% of
outputs at rounding scale, systematically wrong and invisible to any tolerance.

**A-tile vector loads and alignment (#807).** The A-staging loops load four consecutive f32 values with
load4(0, a + aBase). OpenCL load/store are the designated unaligned access primitives: load4
requires alignment to the *element* type (loat � four bytes), not to loat4. Since  is a
__global const float*,  + aBase is always 4-byte aligned by construction (float index into a float
array), so the base is never misaligned at load time � even when Cols or the row stride is not a
multiple of four. The old (aBase % 4u) == 0u guard was therefore over-conservative (it demanded
16-byte alignment) and denied vectorization on non-multiple-of-four K or hidden dimensions.
It has been dropped; the in-range guards (srcRow < aRows, ColBase + 3 < aCols) and the scalar
tail remain. Partial tiles at the K or batch edge still use the scalar loop, so correctness (including
byte-identity under #pragma OPENCL FP_CONTRACT OFF) is unchanged, and the same treatment is
*not* applied to the ILGPU side: there ArrayView<float>.Cast<Float4>() is an unchecked
alignment assertion with no safe unaligned counterpart.

**B-tile vector loads and alignment (#822).** The B-staging loops load four consecutive values with
vload4(0, b + bBase). The base  is a __global const float* for the gemm_row4* kernels and
a __global const ushort* for gemm_row4_bf16, so  + bBase is always aligned to the element
type by construction (4 bytes and 2 bytes respectively) - even when Cols or the row stride is not
a multiple of four. The old (bBase % 4u) == 0u guard was over-conservative and has been dropped;
the in-range guard Row < aCols && (outCol0 + 3u) < bCols and the scalar tail remain. Partial
tiles at the edge still use the scalar loop, so correctness, accumulation order and byte-identity
(including #pragma OPENCL FP_CONTRACT OFF) are unchanged. The same treatment is *not* applied to
the ILGPU side, as with the A-tile (#807).


**Unroll form (issue #796).** The inner 16-iteration accumulation is now expressed as a single
`_Pragma("unroll 16") for (uint k = 0; k < TILE; ++k)` loop rather than 16 hand-written blocks.
An A/B on the target GPU compiled the pragma form successfully, produced bit-identical output to the
manual form on 100% of elements, and measured ~3.5% faster (manual 128.70 us, pragma 124.15 us,
128x128x128 tile, Release, 2026-10-22). Manual unrolling is therefore not canonical: the pragma
form is shorter, less error-prone to edit, and slightly faster, while preserving the ascending-K
`mul+add` operation order and the `#pragma OPENCL FP_CONTRACT OFF` invariant the parity gate depends on.

Transcendentals (`exp` in the softmax and the GELU erf) are **not** assumed identical to ILGPU's
`XMath.Exp`; those cells gate on the model's numeric bound instead (§14).

`gemm_gemv_add` (#681) is a Silk-only decode shape with no ILGPU counterpart, so it is
deliberately **not** in the ILGPU byte-identity list. Its contraction is the same ascending-K
`mul+add` as `gemm_row4_add` with `aRows == 1`, and that equivalence is pinned by
`SilkGemmGemvAddTests` (bit-identity) plus the `MeasureCpuReference` cell in
`SilkKernelsGate`.

The #900 backward GEMMs (`gemm_row4_nt`, `gemm_row4_tn`) extend the same claim to the transposed
operands: they invoke the same `GEMM_ACCUMULATE_CORE` and transpose only the tile **load** (B
row-major `[N,K]` for NT, A row-major `[K,M]` for TN). The transposed loads are scalar — `vload4`
needs elements contiguous along the load direction, which a transposed operand destroys — but the
load is a small fraction of the MAC loop. No operand copies are made and no transposed weight
buffers exist. Like `gemm_gemv_add` they are Silk-only and deliberately **not** in the ILGPU
byte-identity list; `SilkBackwardKernelTests` pins each bit-for-bit against a CPU replay of the
same ascending order. The Adam step (`adam_update`) is the one backward kernel that cannot claim
byte identity: fp32 divide and sqrt are not guaranteed correctly rounded without the
`-cl-fp32-correctly-rounded-divide-sqrt` build option, and `BuildProgram` passes no options, so
`SilkBackwardKernelTests` pins it by device-vs-device bitwise determinism plus a tolerance
against the host formula instead.

## 12. The runtime (`SilkRuntime`)

- **Acquisition:** `CL.GetApi()` — instance methods on `CL`, not statics.
- **Device select:** two-call platform/device enumeration, `DeviceType.Gpu` only, with Intel/AMD
  vendors preferred and the first candidate kept as a fallback; then a GPU **re-assert** (`IsGpu`),
  because "a driver that answers with something else must fail loudly rather than silently turn this
  into a CPU measurement." Construction throws rather than falling back.
- **Build:** `CreateProgramWithSource` + `BuildProgram` with `num_devices = 0` ("every device in the
  context" — the one device asked for). On failure the driver's build log is decoded
  (first-NUL trim, UTF-8) and thrown — the single most useful diagnostic on Intel/AMD drivers.
- **Buffers:** `CreateBuffer(ReadWrite)`; `Allocate(floatCount)` and `AllocateBytes(bytes)`.
  `Ensure(SilkBuffer, floatCount)` grows a buffer the way `GpuBuffers.Ensure` does: allocate on
  first use, release and replace when the next forward is longer, never shrink. The BERT runner
  does not use it; ModernBERT does, up to `max_position_embeddings`.
- **Sub-buffers:** `CreateSubview(parent, elementOffset, elementCount)` builds a `BufferRegion` and
  `CreateSubBuffer(ReadOnly, …)`. The view shares the parent's storage, so the parent must outlive it
  and the caller releases it.
- **Upload/download:** blocking `EnqueueWriteBuffer` / `EnqueueReadBuffer` of exactly the payload.
- **Argument setting:** `SetBuffer` / `SetUInt32` / `SetInt32` / `SetFloat32`, **each call checked
  individually** and the failure names the kernel and argument index. This is the deliberate
  divergence from the probe's OR-ed status: a mismatched argument count otherwise makes the kernel
  read uninitialized scalars and answer fast and wrong rather than erroring.
- **Dispatch:** `EnqueueNdrangeKernel` only (non-blocking). The command queue is in-order, so
  releases/completion follow enqueue order; consumers synchronize via blocking Upload/Download or
  an explicit `SilkRuntime.Finish()`. The global size must already be a whole multiple of the
  local size (the geometry helpers guarantee it), because OpenCL rejects a non-multiple and the
  in-kernel guard would otherwise be dead.
- **Cleanup:** kernels → program → command queue → context, reverse of construction. A failed
  partial construction disposes what it built (`catch { Dispose(); throw; }`).

### Subgroup capability (#1472, #1484)

- **Detection:** `SilkRuntime` queries `CL_DEVICE_EXTENSIONS` and reports `SupportsSubgroups`
  (true only when `cl_khr_subgroups` or `cl_intel_subgroups` is advertised). The constructor
  accepts `enableSubgroups` (default `true`) and honours `NIVARA_SILK_SUBGROUPS=0` to force the
  fallback path on a capable device for testing/benchmarking.
- **Build gating:** when supported, the program is built with `-D SILK_SUBGROUPS=1` (plus
  `-D SILK_SUBGROUP_INTEL=1` / `-D SILK_SUBGROUP_KHR=1`), which compiles the `*_subgroup`
  kernels in `SilkKernels.Source`. Those kernels are absent from the program otherwise, and
  `SilkRuntime.HasKernel(name)` reports that.
- **Launchers:** `SilkLauncher.*Subgroup*` dispatch the subgroup variant and fall back to the
  base kernel when `SupportsSubgroups` is false, so callers always work on any device.
- **Parity policy (#1486):** base kernels are bit-identical to the prior reference. The subgroup
  `rms_norm_gemv` and `gemm_gemv_add` variants now split the contraction over k across subgroup
  lanes and reduce partial dot products via `sub_group_reduce_add` (in addition to the RMS-norm
  sum-of-squares reduction), which changes accumulation order (strided partial sums), so results
  differ from the base kernel by a few ULP — callers/tests use a `1e-4` relative tolerance with
  that justification. The non-subgroup (fallback) path remains bit-identical.
- **Default policy (decision, 2026-11, #1486 K-split):** measured on Intel(R) Graphics
  (BFloat16, 32 generated tokens, two independent runs per path):
  - SmolLM-135M: base ~21 tok/s vs K-split subgroup ~51-57 tok/s (~2.5x faster).
  - Qwen2.5-0.5B: base ~28-31 tok/s vs K-split subgroup ~55-59 tok/s (~2x faster).
  K-split (splitting the contraction over k across subgroup lanes) turns the previously-slower
  subgroup path into a clear win on both models. Therefore **both SmolLM and Qwen use the subgroup
  (K-split) launchers**, routed through the capability-gated `*Subgroup*` entry points (which fall
  back to base on devices without subgroup support). Only these two models target Silk today;
  per-model selection lives in each runner.
- **Local memory:** the `__local normed[STAGED_NORM_MAX]` staging array must be declared at
  kernel outermost scope (OpenCL rule), so it is allocated for every rms-norm-gemv launch,
  including the `aCols > STAGED_NORM_MAX` fallback path where it is unused (~16 KB/group).
  `SilkRuntime.LocalMemorySize` can be checked against this on smaller iGPUs.

## 13. The runner (`SilkBertEncoderRunner`)

The constructor takes a **`BertGpuNaming`** (`DistilBert` or `Bert`) — the parameter that lets
DistilBERT reuse the MiniLM runner — and resolves embeddings + per-layer q/k/v/o, ffn and LayerNorm
keys through the shared `BertGpuKeys` resolver (`src/Nivara.Extensions/AI/BertEncoderGpuTypes.cs`).

- **Uploads.** Embeddings plain. q/k/v through `WeightLayout.QkvPacked`, one pre-transposed
  `[in × 3·out]` `[Bt_q | Bt_k | Bt_v]` plus a `[3·out]` bias — byte-identical to ILGPU's, produced
  from the same arithmetic rather than a second copy. `O`/`W1`/`W2` transposed; biases and LayerNorms
  plain. Token-type: only row 0 is read (all-zero segment ids), so one row is uploaded rather than the
  checkpoint's two.
- **Head weights** are allocated unconditionally — so `Dispose` is unconditional — and uploaded only
  when the checkpoint ships `pre_classifier`/`classifier`.
- **Workspace** is cap-sized (`batch ≤ 8`, `seqLen ≤ 128`, the scenario's actual maxima) with every
  layer intermediate resident on device. A `zeroResidual` buffer lets `layer_norm_residual` reproduce
  the encoder's one non-residual norm exactly (`a + 0.0f == a`), which is why there is no dedicated
  embedding-norm kernel.
- **Forward.** Upload mask + ids; rebuild posIds only when `seqLen` changes (`row % seqLen`), so the
  repeat-forward benchmark path skips the copy; `embed_sum` then `layer_norm_residual(x, zeroResidual,
  …)`; then per layer fused-QKV → attention → o → LN-residual → fc1 GELU → fc2 → LN-residual. The
  optional SST-2 head runs `gather_rows` (CLS row `b*seqLen`) → `gemm_row4_relu` → `gemm_row4_bias`
  for `[batch, 2]` logits. Only the final hidden state (and logits) are downloaded.
- **q/k/v sub-buffers** are created once per forward from the packed `qkv` result — the three
  contiguous blocks, so the already-gated fused attention kernel is untouched — and released in a
  `finally`, because they share the parent's storage.

`IBertEncoderRunner` is the only thing the CLI's BERT-family entry points see, so the two backends are
the same code with a different `Forward` behind it. The padding contract is stated on the interface:
mask `0` at padding, positional ids `0..seqLen−1` repeated per batch row.

## 13a. ModernBERT and Laya

`SilkModernBertGpuRunner` mirrors `ModernBertGpuRunner`. Prefix `"model"` for the stock checkpoint,
`"encoder"` for Laya. Workspace grows via `SilkRuntime.Ensure` up to `max_position_embeddings`; it
is not the BERT cap of batch ≤ 8, seqLen ≤ 128. RoPE cos/sin are uploaded from the CPU
`RotaryEmbedding<float>` for both thetas. Layer 0 has no `attn_norm` and is an identity, not a zero
gamma. Each layer passes `config.Band(index)` into `batched_attention`; global layers pass `-1`.
QKV is a bias-free `gemm_row4` plus `split_columns`. GeGLU activates the first half.

`SilkLayaHeadGpuRunner` mirrors `LayaHeadGpuRunner` and adds no kernels. Norms are biased, eps is
`1e-5` (not `config.NormEps`), QKV is the existing `gemm_row4_qkv` with its real bias, attention is
the global band, and the four act-head features stay on `LayaHeadScoring`. A checkpoint without
`type_emb.weight` throws at head construction; the session disposes the encoder on that path.

The CLI sees `IModernBertGpuSession` / `ILayaGpuSession`. `HiddenOnDevice` stays backend-private.

## 13b. Causal decoders and vision runners

`SilkSmolLMGpuRunner` and `SilkQwenGpuRunner` run the cached causal-LM decode path rather than an
encoder. They use the same `SilkRuntime`, plus `rms_norm`, `swiglu`, `causal_gqa_attention`,
`decode_gqa_attention`, `decode_gqa_attention_oproj_fused`, `mlp_block`, `gemm_gemv_add`, and `argmax`.
Qwen exposes `benchmark`, plain, tools, and KV-cache modes through `SilkQwenSession`; SmolLM exposes
`benchmark` and `generate`. Both default to BF16 storage / F32 compute on the device (native); an
explicit `--precision f32` keeps the F32 device path, and `distill` stays F32. `NivaraChat --smollm
--silk` and `NivaraChat --qwen --silk` now serve the same decoders as `IChatClient`s.

`SilkMobileNetV2GpuRunner` and `SilkResNet18GpuRunner` run the vision stack: `conv2d`, `batchnorm_eval`,
`relu`, `relu6`, `maxpool2d`, and `adaptive_avgpool2d`. They share the same runtime and host-side
geometry helpers, and are the kernels listed in `KernelNames` under the vision family.

**Entrypoints / ownership (#1567):** `SilkMobileNetV2Session` and `SilkResNet18Session` are the
convenience public entrypoints. They create and own a `SilkRuntime`, expose `Open(...)`,
`DeviceName`/`DeviceDescription`, `Forward(float[] inputNchw)`, and `Dispose()`. The existing
runners remain public lower-level APIs for advanced composition where the caller owns/injects a
`SilkRuntime`; runners do not own the runtime they receive. Vision sessions/runners are
single-forward image classifiers by design — there is no KV cache, decode loop, LoRA adapter
loading, quantized decode, or flash-decode surface.

Vision now has a native narrow-precision device path: `SilkMobileNetV2GpuRunner` and
`SilkResNet18GpuRunner` accept BFloat16/Half (and `ushort`) weight tensors and run `conv2d_bf16` /
`conv2d_f16` (weights widened in-register during the conv), with the remaining ops (batchnorm,
relu6, pooling, add, classifier GEMM) on the existing F32/narrow-GEMM paths. The widening shims
removed in #1282 are not restored; this is a genuine narrow conv lane. `--precision bf16`/`fp16`
is supported for `mobilenet_v2`/`resnet18` on `--silk`. Session wrappers expose float/BF16/Half
constructors/Open overloads for the common paths; the ushort narrow constructor remains
runner-level. Measured on Intel Arc (synthetic 224x224, 10 passes):
mobilenet_v2 f32 69.8 ms / bf16 74.4 ms / fp16 73.8 ms; resnet18 f32 50.0 ms / bf16 48.9 ms / fp16 50.0 ms.
Throughput is comparable to F32 (conv-dominated); narrow precisions primarily reduce weight memory.

### 13d. Decode attention selection rule (#1467, #1497)

`SilkLauncher.DecodeGqaAttentionOproj` selects among decode paths:

- **Fused** (`decode_gqa_attention_oproj_fused`): true single-work-group fused decode attention +
  O-projection. Only available when `SilkRuntime.CanFuseDecodeOproj(numHeads, headDim)` is true,
  i.e. `MaxWorkGroupSize >= numHeads * AttentionGroupSize` and sufficient local memory. Used by
  default when flash-decode is `Off` and the device supports it.
- **Split** (`decode_gqa_attention` + `gemm_gemv_add`): one work-group per query head for attention,
  then a flat GEMV for O-projection. Default when fused is unavailable and flash-decode is `Off`.
- **Flash-decode** (`decode_gqa_attention_splitkv_partial` + `decode_gqa_attention_splitkv_reduce` +
  `gemm_gemv_add`): splits `kvLen` into kv chunks across multiple work-groups per head, emits
  per-head per-chunk online-softmax partials `(mx, sum, accv[])`, then reduces partials before
  O-projection (#1497). Selected only when explicitly requested.

**Selection:** capability-gated fused by default; flash-decode is an explicit knob. There is no
silent kvLen-based auto-switch. `SilkFlashDecodeMode.Off` preserves the existing behavior.
`SilkFlashDecodeMode.On` selects flash-decode and fails loudly on impossible or numerically unsound
configurations (invalid chunk size, kvLen<=0, missing partial buffers, unsupported device local
memory/work-group limits, or incompatible shape). The NivaraInference testbed exposes this as
`--flash-decode on|off` and `--flash-decode-kv-chunk N` for Silk smollm/qwen paths; bad gears knock
(no silent coercion, no invisible fallback, no helpful dtype swap).

**Parity contract:** flash-decode partial+reduce is tolerance-equivalent to the single-pass decode
reference because floating-point reduction order differs across kv-chunk boundaries (same class as
K-split subgroup GEMV reduction).

**Benchmark:** `dotnet run -c Release --project tests\Nivara.PerformanceTests -- --silk-kernels`
includes a `decode attention + O-proj by kvLen` section (#1467) measuring fused vs split at
kvLen = 128/512/2048/8192 for SmolLM and Qwen shapes, reporting ms/op, tok/s, and parity.

`GpuTextConvClassifier` (`src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs`) trains the
`ConvTextClassifierModel` (three Conv1d branches k=3/5/7 → concat → FC1 → ReLU → FC2) end to end
on the device (#900):

- **Forward** is fully on-device: three `Conv2d` (H=1 spelling of conv1d) launches into branch-major subviews of one `convOutBuf`, a single in-place `Relu`, then `GemmEpilogue` (branch 0 seeds FC1 with bias) + two `GemmAdd` (branches 1–2 accumulate into the same `hBuf`) + one `Relu`, and a final `GemmEpilogue` for FC2. No concat copy and no transpose: FC1 is three accumulated GEMMs over branch-major activation blocks.
- **Backward** is device-side too: the host computes the batch-averaged softmax dZ from the
  downloaded logits (`SilkLoss.InputGradient`, the `1/n` of `CrossEntropyLoss`'s mean reduction
  folded in) and uploads it; then per branch `gemm_row4_tn` writes the FC1 weight-block gradient
  into a writable row block of `dFc1`, `gemm_row4_nt` maps dH back onto the branch, `relu_backward`
  masks it, and `conv2d_backward_weight`/`conv2d_backward_bias` close the branch; `fill` +
  three accumulating `conv2d_backward_input` launches produce dX; the device scatter
  (`embedding_backward_input`) reduces dX into `dEmbBuf` deterministically
  (the forward is a plain embedding lookup, so no pooling factor applies).
- **Optimizer** is the fused `adam_update` kernel for every device parameter (per-tensor moment
  buffers), including the device-resident embedding table and its moments. The embedding scatter
  is a deterministic on-device reduction (`embedding_backward_input`/`embedding_backward_pool`),
  not an atomic CAS. Device buffers are authoritative during
  training; host mirrors refresh when `Train` returns, so the trained model still serializes
  through the normal `ModelSerializer`/`ConvTextClassifierModel` path via `ExportCpuLayout`.
  `Dropout` is disabled on the GPU path (`Eval`) to match the deterministic AutoDiff reference
  used for parity.

`GpuTextLinearClassifier` (`src/Nivara.Extensions/Silk/GpuTextLinearClassifier.cs`) is the same
shape without convolutions: gather + mean pool on the host (dX scatter then divides by
`max(1, seqLen)`), `gemm_row4_relu`/`gemm_row4_bias` forward on the device, and the identical
backward chain (`gemm_row4_tn` → `gemm_row4_nt` → `relu_backward` → `col_sum`) with the fused
Adam step.

Parity is pinned in `tests/Nivara.Tests/Gpu/GpuTextConvClassifierTests.cs`,
`tests/Nivara.Tests/Gpu/GpuTextLinearClassifierTests.cs`, and
`tests/Nivara.Tests/Gpu/GpuTokenClassifierTests.cs` (`[Category("Gpu")]`, OpenCL-gated, excluded
from CI/CD/Release Readiness): forward logits within 2e-4 and batch gradients within 5e-4 against
reverse-mode AutoDiff on identical weights (the device GEMMs reassociate, so these are tolerance
bounds, not bit-identity claims), a loss-decreasing smoke run per classifier, and CPU-layout
round-trip/export checks. `GpuTokenClassifier` is per-token (no mean-pool; per-token logits/labels).
This is a best-effort / documented-limits boundary, not a release claim: no device/driver/artifact
evidence bundle, no end-to-end sample/CLI parity gate, and no trainer-workflow release
certification. See [SILK-PARITY.md](SILK-PARITY.md) and [SILK-PARITY-EVIDENCE.md](SILK-PARITY-EVIDENCE.md).

- **Precision: f32 only (decision, #1274).** `GpuTextConvClassifier`, `GpuTextLinearClassifier`
  (and `GpuTokenClassifier`) are deliberately f32-only: no bf16/fp16 partial constructors.
  Rationale: text classifiers in NivaraChat/NivaraClassifier are trained and serialized as f32;
  Silk training is f32-only this release; the CPU reference models (`TextClassifierModel<float>`,
  `ConvTextClassifierModel<float>`) are f32; narrow storage would require new device kernels and
  weight loaders for no benefit at classifier scale and would break the f32 parity gate. The f32
  CPU↔Silk parity tests above are the assurance. Narrow precision remains available only where a
  true runner exists (BERT/MiniLM/Laya/ModernBERT inference).

- **`SilkModes`** is the allow-list: `minilm` (empty, `benchmark`, `similarity`); `distilbert` (empty,
  `benchmark`); `distilbert_sst` (empty, `benchmark`, `predict`); `modernbert` and `laya` (empty,
  `benchmark`); `smollm` (empty, `benchmark`, `generate`); `qwen` (empty, `benchmark`, `tools`,
  `distill`); `mobilenet_v2` and `resnet18` (empty, `benchmark`). `compare`/`compare_diag` are not
  CLI modes: they were removed from the visitor-facing sample in #1051, and the harness route
  (`--inference-compare` / `--inference-compare-diag`, #1097) carries only the CPU variants. SmolLM
  and Qwen are causal decoders (not encoders) and own their runners, as do the MobileNetV2 and
  ResNet-18 vision runners.
- **Mutual exclusion no longer applies**: the old GPU flag was removed in 1.5.0, so `--silk` is now
  the only GPU backend and there is nothing to conflict with.
- **Precision**: `--silk --precision bf16` is supported. Selected weights stay bf16 on device
  (tokEmb/tied LM head for SmolLM and Qwen; QKV/FFN/tokEmb matrices for ModernBERT and Laya) with
  in-register widening and f32 activations; MiniLM/DistilBERT/DistilBERT+SST-2 widen bf16 to f32
  before upload. `--silk --precision fp16` runs a native fp16 device path for minilm, distilbert,
  distilbert_sst, modernbert, laya, mobilenet_v2 and resnet18 (Half storage/compute on device where supported); it is rejected for
  smollm/qwen (Half range). F32 remains the default.
- **`--gpu` / `--ilgpu` are rejected, not aliased** to the removed backend, so an old invocation fails
  loudly: neither is a flag any more, so the token falls through to the positional mode slot and the
  mode allow-list refuses it.
- **`OpenSilkEncoder`** implements the `OpenEncoder` delegate shared by the MiniLM/DistilBERT
  SST-2 entry points, so the CPU and Silk paths stay structurally identical.
- **The gate** is `dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels`
  (`SilkKernelsGate.cs`). It runs the CPU reference and the Silk kernels **in one process** and
  requires **byte-identity** for `gemm_row4`, `gemm_row4_bias`, `gemm_row4_qkv`, `gemm_row4_relu`,
  `gather_rows`, `add`, `add_bias`, `split_columns`, and `rotary` (pure multiply-and-add, so a bit
  difference means the accumulation order or the contraction changed — a design bug, not rounding),
  and the numeric bound `|silk − cpu| ≤ 1e-3·(1 + |cpu|)` for the rest (`gemm_row4_gelu`,
  `geglu`, `layer_norm`, `batched_attention`, and the elementwise cells, whose `exp` or `sqrt` may
  differ by an ulp). One attention cell launches `band = 64`; the BERT cells stay on the global band. Timing is best-of-N after warmups and is
  **explicitly not a verdict** — a ratio outside x0.8..x1.2 is a red flag to report, not a failure to
  encode, and the exit code counts correctness failures only. Shapes: MiniLM (seq 128, hidden 384, 12
  heads, headDim 32) and DistilBERT (seq 128, hidden 768, 12 heads, headDim 64) — DistilBERT drives
  `headDim` to `MaxHeadDim`, the attention kernel's compiled local-memory bound. An unavailable device
  or program exits `UNBUILT` (10). The gate covers the forward kernels shared by the runners; the
  trainer's backward/Adam kernels are exercised by `SilkDistilBertTrainerTests` (gradient parity)
  rather than byte-identity.
- **End-to-end compares are the other half.** `RunMiniLmSilkCompare`, `RunDistilBertSilkCompare` and
  `RunDistilBertSstSilkCompare` each check the GPU against the **same-process CPU** at
  `|gpu−cpu| ≤ 1e-3·(1+|cpu|)` — with pooled-embedding cosine for MiniLM, and the PyTorch 3-way
  (`argmax 8/8`) for SST-2. `InferenceCompare.ModernBertCompareGpu` and `LayaCompareGpu` are the same
  bound against the in-process CPU encoder and head. **Both pass (AC, 2026-10-13):** ModernBERT at
  maxAbs 2.861E-005 / maxRel 5.577E-004 / cosine 1.0000001 — the identical figures to the ILGPU gate —
  and Laya at 1.110E-005 = 1.1% of the 1e-3 bound with act matching to 0.0 and mask clamp PASS on both.
  The `--silk-kernels` cells are what localise a failure; the compares are what say the
  assembled forward is right. None of them is a CLI mode — `--silk compare` left the visitor-facing
  sample in #1051 and the harness `--inference-compare` path carries only the CPU compares (#1097) —
  so re-running one means calling the entry point above from a small caller. **The benchmark A/B has
  been run too** — ModernBERT and Laya timing (back-to-back `--silk` runs vs the historical first
  backend, AC, same session, 1 warmup + 3 timed median): the current acceleration results and
  Silk-only scope are in [docs/ACCELERATION.md](ACCELERATION.md), the cross-backend rows are now
  historical, and earlier backend comparisons remain in [docs/ILGPU.md](ILGPU.md).
  The compare and the benchmark remain separate verdicts.

## 13e. SilkDistilBertTrainer (#956)

`SilkDistilBertTrainer` (`src/Nivara.Extensions/Silk/SilkDistilBertTrainer.cs`) trains a
DistilBERT sequence-classification head end to end on the device:

- **Forward** materialises every layer intermediate (`qkv`, `attn`, pre-norm sums `p1`/`p2`,
  `h1`, `f1pre`, `f1post`) instead of reusing one set of buffers, so the reverse chain has
  something to differentiate. It runs `gemm_row4_bias` + `gelu` (bit-identical to `gemm_row4_gelu`)
  and `layer_norm` over a materialised `add` (bit-identical to `layer_norm_residual` with a zero
  partner), so its logits are byte-identical to `SilkBertEncoderRunner`.
- **Backward** is the composed chain: head (classifier → ReLU → pre_classifier → CLS scatter) →
  per layer (LN2 → FC2 → GELU → FC1 → LN1 → attention → qkv) → embedding LN → word/position
  embedding scatter. Weight gradients are written directly in device layout (`gemm_row4_tn` with
  the same packed q/k/v column blocks), bias and LayerNorm-parameter gradients via `col_sum`
  scaled by 1.0 (the mean loss already scaled dLogits by 1/batch). The attention backward writes
  its gradient row-major `[rows, 3·hidden]` in q|k|v column order even though the forward's packed
  q/k/v output is block-major, so `dW`/`dB`/`dX` reuse the plain GEMM path with no unpack pass.
- **Optimizer** is one `adam_update` per parameter with the caller's weight decay (0.01 by
  default, matching the CPU path's single parameter group); the two moment buffers are zeroed at
  the start of `Train`.
- **Materialization** is `ExportCheckpoint()` (HF-keyed, CPU layout) + `model.LoadWeights(...)` +
  `ModelSerializer.Save` — no device checkpoint format. `ExportGradients()` inverts the same layout
  so the device gradients can be compared key-for-key with a reverse-mode pass.
- Caps come from the constructor (`maxBatch`, `maxSeqLen`); the trainer throws when the
  checkpoint has no `pre_classifier`/`classifier` head.

Parity is pinned in `tests/Nivara.Tests/Gpu/SilkDistilBertTrainerTests.cs`: forward logits within
2e-4 and every parameter gradient within 5e-4 against `DistilBertForSequenceClassification<float>`
driven through `CrossEntropyLoss`, on a 2-layer / hidden-32 / 4-head / vocab-64 / seqLen-8 model.

### Paired CPU vs Silk baseline (#1003)

Paired measurements (same Intel Core Ultra 7 255H laptop, **battery, not AC**;
Release; first batch excluded):

| B | L | CPU (ms/batch) | Silk/OpenCL (ms/batch) | CPU / Silk |
|---|---|---:|---:|---:|
| 2 | 128 | 3140.9 | 365.8 | 8.59x |
| 4 | 128 | 4516.8 | 636.7 | 7.09x |
| 8 | 128 | 7720.4 | 1250.4 | 6.17x |

Conclusion: the CPU reverse-mode path is **not** within ~1.5x of the integrated GPU at
B<=8, so the "CPU is the better fit at B<=8" fork (#961 item 6) is **not** supported; Silk
is 6.2-8.6x faster at these shapes. The heavy backward chain (especially attention
backward / DKV, ~72-80% of Silk batch time) is the remaining optimisation target, not the
CPU fallback. A 48-example run is small, so re-run on AC power before quoting an official
number. See `samples/NivaraFineTuning/README.md` "Paired CPU vs Silk".

### Backward sub-profile (#1001)

The training batch profile (`--silk-distilbert-train-profile`) now splits the device backward
chain into stages, each closed by a `runtime.Finish()` boundary, so the per-kernel cost inside
the 0.4-1.5 s backward pass is visible. Representative medians on `Intel(R) Graphics`,
DistilBERT base (6 layers, hidden 768, 12 heads), L=128, 5 iterations:

| Stage | B=2 (ms) | B=4 (ms) | B=8 (ms) |
|---|---:|---:|---:|
| Classifier head | 0.0 | 0.0 | 0.0 |
| Attention backward — prep | 37.0 | 56.0 | 147.0 |
| Attention backward — Dq | 42.0 | 90.0 | 175.0 |
| Attention backward — Dkv | 109.0 | 190.0 | 424.0 |
| Attention backward (total) | 188.0 | 335.0 | 748.0 |
| LN/fc GEMM backward | 197.0 | 371.0 | 763.0 |
| Embedding scatter | 9.0 | 13.0 | 23.0 |
| Backward chain (total) | 411.2 | 740.4 | 1551.6 |

Reading (B=8): the backward chain is 1551.6 ms (80.4% of a 1930.3 ms batch). `attention_backward_dkv`
is 424 ms (~27% of backward) and confirms the serial `seqLen * headDim` (128 * 64 = 8192) loop
per work item as the leading attention contributor (issue #1002), but LN/fc GEMM backward (763 ms)
and the attention backward as a whole (748 ms) dominate even more. The forward pass (316.6 ms)
and AdamW (60.6 ms) are the next targets; softmax-cross-entropy input gradient on device is ~0.05 ms.

### Partial/frozen training (#1012)

`SilkDistilBertTrainer` supports opt-in partial/frozen training via the canonical
`TrainableLayerCount` property (default `-1` at construction, meaning all layers):

- `0` trains only the classifier/pre-classifier head.
- `N` trains the top `N` transformer layers plus the head.
- values are clamped to `[0, NumHiddenLayers]` (negative values clamp to `0`).

`TrainableLayerCount` is the single public entry point for this: the former aliases
(`NumTrainableLayers`, `TrainableLayers`) and helper methods (`FreezeEncoder`,
`SetTrainableLayers`, `FreezeLayers`, `Freeze`) have been removed; use the property
directly (e.g. `trainer.TrainableLayerCount = 0` to freeze the encoder). The constructor
also accepts `freezeEncoder: true`, equivalent to `trainableLayerCount: 0`. The CLI sample
exposes this as `--trainable-layers`.

Frozen layers (and frozen embeddings in any partial mode) keep their checkpoint value
buffers, but backward accumulation and the AdamW step skip them:
`AdamUpdateAll` and `ZeroMoments` iterate only `SilkParam.Trainable` values. When only
a top-N suffix is trainable, embedding and lower-layer backpropagation are skipped as
well. Head gradients are compared against a CPU reverse-mode pass for head-only and
top-one-layer cases in `SilkDistilBertTrainerTests`.

The rule itself lives in `SilkPartialTrainingPolicy` (`src/Nivara.Extensions/Silk/
SilkPartialTrainingPolicy.cs`): `Normalize`, `EmbeddingsTrainable`, `LayerTrainable`,
`HeadTrainable`. Both `SilkDistilBertTrainer` and `SilkBertWeights` call it, so any
future Silk trainer (Laya/ModernBERT) must call the same helper with its own layer count
and head parameters rather than reimplementing a second freeze policy. The Laya decision
head's own layer count is independent of the encoder's `NumHiddenLayers`.

For Laya, which trains its decision head with AutoDiff on frozen ModernBERT features,
keep encoder-derived features outside the gradient path (`requiresGrad: false` where
applicable). Nivara does not currently ship a Silk Laya trainer; the same top-down
freeze policy is intended to reuse for a future Laya head-training path.

Measured backward chain (DistilBERT base, L=128, AC power not verified; medians of 5
iterations) by number of trainable top layers (`SILK_TRAINABLE_LAYERS`):

| Batch | all (6) | 4 layers | 2 layers | 1 layer | head-only (0) |
|---:|---:|---:|---:|---:|---:|
| 2 | 383.2 | 258.1 | 127.4 | 67.6 | 0.7 |
| 4 | 734.8 | 478.9 | 231.5 | 109.9 | 0.9 |
| 8 | 1495.0 | 984.7 | 461.6 | 214.0 | 0.9 |

Reduction vs all-layers:

| Batch | 4 layers | 2 layers | 1 layer | head-only (0) |
|---:|---:|---:|---:|---:|
| 2 | ~33% | ~67% | ~82% | ~99.8% |
| 4 | ~35% | ~68% | ~85% | ~99.9% |
| 8 | ~34% | ~69% | ~86% | ~99.9% |

Profile command examples (run from the repository root; the env var selects the trainable
layer count, default `-1` = all layers):

```pwsh
$env:SILK_TRAINABLE_LAYERS = "0"   # head only
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-distilbert-train-profile

$env:SILK_TRAINABLE_LAYERS = "1"   # top 1 transformer layer + head
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-distilbert-train-profile

$env:SILK_TRAINABLE_LAYERS = "2"   # top 2 transformer layers + head
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-distilbert-train-profile

$env:SILK_TRAINABLE_LAYERS = "4"   # top 4 transformer layers + head
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-distilbert-train-profile

$env:SILK_TRAINABLE_LAYERS = "-1"  # all layers (default)
dotnet run --project tests/Nivara.PerformanceTests -c Release -- --silk-distilbert-train-profile
```

Each run prints a `Backward chain` median per batch (B=2/4/8); the tables above are those
medians. The CPU counterpart is `--cpu-distilbert-train-profile` (all layers only).

## 13g. TinyShakespeare trainer (`SilkTinyShakespeareTrainer`, #1359)

`SilkTinyShakespeareTrainer` (`src/Nivara.Extensions/Silk/SilkTinyShakespeareTrainer.cs`) trains
the batched causal transformer (`BatchedTransformer<float>`) used by
`NivaraChat --tinyshakespeare` end to end on the device, so `--tinyshakespeare --silk` now
trains on the OpenCL device instead of being inference-only:

**Inference session (#1567):** `SilkTinyShakespeareSession` is the public runtime-owning
entrypoint (`Open`/ctors create and own a `SilkRuntime`; `Dispose()` releases both runner and
runtime). It exposes `ForwardPrefill`, `ForwardCached`, `ResetCache`, `CachedLength`,
`DeviceName`, and `DeviceDescription`. BF16 tensor constructors/Open overloads convert inputs to
float to match the F32-only runner. Intentional exceptions (documented, not implemented):
quantization, flash-decode, queue/decode profiling, LoRA adapter loading, and extra
`Forward*`/`*Argmax*` convenience APIs — TinyShakespeare is a small F32 demo/training checkpoint
surface, not a full causal-LM serving surface.

- **Forward** runs the full causal transformer on device: token + position embeddings, per-layer
  pre-norm (LayerNorm → multi-head causal self-attention → residual, LayerNorm → GELU FC →
  residual), final LayerNorm and the tied LM head, materialising the attention probabilities
  needed for the reverse chain. Causal masking is baked into the attention prep (only positions
  `j <= qPos` contribute), so the device path matches the CPU AutoDiff reference.
- **Backward** is the composed chain: LM head → final norm → per layer (LN2 / FC2 / GELU / FC1 /
  LN1 → attention → QKV) → embedding scatter, writing weight gradients into device buffers in
  the same layout as `ToSilkWeights()` / `ToSilkGradients()`. The causal attention backward
  uses the dedicated `causal_attention_backward_prep` kernel (see below); the shared
  `attention_backward_dq` / `attention_backward_dkv` launches are reused for the gradient GEMMs.
- **Optimizer** is one `adam_update` per parameter (weight decay 0 by default, matching the CPU
  path's single parameter group); the moment buffers are zeroed at the start of `Train`.
- **Materialisation** is `ExportCheckpoint()` (keyed, CPU layout) + `BatchedTransformer.LoadFromSilkWeights(...)`
  + `ModelSerializer.Save` — no device checkpoint format. `ExportGradients()` inverts the same
  layout so device gradients can be compared key-for-key with a reverse-mode pass.
  `--tinyshakespeare --silk` trains on device, then imports weights into the CPU model so
  save/load and inference paths are unchanged.
- Caps come from the constructor (`maxBatch`, `maxSeqLen`); the trainer throws when the input has
  fewer than `blockSize + 1` tokens. F32 only.

Parity is pinned in `tests/Nivara.Tests/Gpu/SilkTinyShakespeareTrainerTests.cs`: forward logits
within 1e-4, parameter gradients within 1e-3, one-step weights within 1e-2, and a loss/logits
round-trip after save/load, against `BatchedTransformer<float>` driven through `CrossEntropyLoss`
and `Adam<float>` on a 1-layer / hidden-16 / 2-head / vocab-32 / seqLen-8 model.

### Causal attention-backward kernel (`causal_attention_backward_prep`)

The existing attention-backward prep kernel is non-causal (it attends over the full sequence), so
a causal transformer's gradient needs a masked variant. `causal_attention_backward_prep`
computes the softmax probabilities only over `j <= qPos` (positions `j > qPos` are set to
`-INFINITY` then zeroed in the probs buffer) and the `delta = Σ_j p_j · (dAttn · V_j)`
reduction over the same causal window, so the subsequent `attention_backward_dq` /
`attention_backward_dkv` launches (which consume `probs` and `delta`) produce gradients
consistent with causal masking. Launched via `SilkLauncher.CausalAttentionBackwardPrep(...)` with
the same buffer/argument order as the non-causal prep. F32 only.

## 13j. Non-LoRA head/trainer parity decisions (#1568)

#1568 records explicit training parity decisions for Silk trainers outside the Qwen/SmolLM LoRA
path (#1566). The source-of-truth matrix is [`docs/SILK-PARITY.md`](SILK-PARITY.md); this section
summarizes the current decisions and evidence boundaries.

| Trainer | CPU workflow | Silk path | Evidence | Status / limits |
|---|---|---|---|---|
| `SilkDistilBertTrainer` | `samples/NivaraFineTuning` CPU `train/eval/predict`; CPU AutoDiff/module paths per repo history | `src/Nivara.Extensions/Silk/SilkDistilBertTrainer*.cs` | `SilkDistilBertTrainerTests`, Bf16/Bf16True parity+smoke tests; `docs/SILK.md` §13e | Supported (best-effort / documented limits). GPU-gated; device/driver/precision evidence is bounded; not blanket release certification. |
| `SilkLayaHeadTrainer` | `samples/NivaraInference/Laya.Train.cs` (`RunTrain`, CPU AutoDiff counterpart) | `src/Nivara.Extensions/Silk/SilkLayaHeadTrainer*.cs` | `SilkLayaHeadTrainerTests`, Bf16 parity/smoke tests; sample CPU/Silk train paths; `NivaraChat` `RagAdaptiveEvalMode.SilkUpdate` | Supported (best-effort / documented limits). Head-only workflow; GPU-gated evidence; not blanket release certification. |
| `SilkModernBertHeadTrainer` | `samples/NivaraInference/ModernBert.TrainHead.cs` (`RunTrainHead`) | `src/Nivara.Extensions/Silk/SilkModernBertHeadTrainer.cs` | Sample CPU/Silk head-training paths; `docs/MODERNBERT.md` fine-tuning section. No dedicated `SilkModernBertHeadTrainer*Tests.cs` found in #1568 audit (grep-based) | Supported (best-effort / documented limits). Evidence is currently sample/doc-level; dedicated parity/smoke tests tracked by #1581; gate enumeration by #1569. |
| `SilkTinyShakespeareTrainer` | `samples/NivaraChat/Transformer/BatchedTransformer.cs` / `TransformerMode` CPU training path | `src/Nivara.Extensions/Silk/SilkTinyShakespeareTrainer.cs` | `SilkTinyShakespeareTrainerTests` (forward/grad/step/save-load parity vs CPU); `docs/SILK.md` §13g | Supported (best-effort / documented limits). Small F32 demo scope; GPU-gated evidence; not blanket release certification. |

Non-*Trainer training-adjacent surfaces (e.g. GPU text classifier train/predict seams) are tracked
separately in the matrix and are not implicitly covered by the trainer decisions above.

## 13f. Retrieval fusion (`RagLearnMode`, #915)

`SilkRetrievalTrainer` (`samples/NivaraChat/Helpers/SilkRetrievalTrainer.cs`) trains the
#915 late-fusion weights (and the stats/embed query gate) on the device when `--rag-learn --silk`
is requested, reusing the existing kernels rather than a new model runner:

- **Forward** launches `fusion_forward` over the per-query candidate pool (`[rows, 4]` scores
  plus presence mask, weights `w`): `f[i] = (Σ_k p[i,k] s[i,k] w[k]) / (Σ_k p[i,k] w[k])`.
  The denominator is never substituted; a zero divisor throws, preserving the CPU path's parity.
- **Gradient** runs `fusion_wgrad` to reduce `dθ[k] = Σ_i g[i]·p[i,k]·(s[i,k] − f[i]) / d[i]`
  and then reweights by `w[k]·(contrib − Σ_v w[v]·contrib)` to match `ReverseGradOperations`'s
  softmax Jacobian (the weights are `w = softmax(theta)`).
- **Optimizer** is the fused `adam_update` kernel over the 4 (global) / 4 (gate bias) plus gate
  weights, with the host bias corrections precomputed. Momentum/v buffers are zeroed per run.
- **Gate** combines a CPU feature vector (8 stats features or the 384-dim MiniLM embedding) with
  a hand-written GEMM and reuses the same fusion path.
- **Parity** is the mode's printed `Init parity: max |learned − fixed|` (target ~1e-7) and the
  held-out comparison; both `--loss listwise` and `--loss pairwise` run fully on the device via
  `SilkRetrievalTrainer` (pairwise accumulates grade-ordered pair gradients).

## 13h. Chunked LoRA LM-head CE (#1457)

`SilkLlamaLoRATrainer` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs`) trains LoRA
adapters on Llama-family causal models (SmolLM/Qwen shapes) with prompt-masked cross-entropy.
For large vocabularies (Qwen ~152k), full `[seq, vocab]` logits and dLogits buffers are too
large, so the training path chunks the LM head over vocabulary:

- **No persistent full device logits tensor.** The trainer allocates `logitsChunkBuf/dLogitsChunkBuf`
  sized by `MaxSeqLen * min(ChunkVocab, VocabSize)` plus small per-row CE accumulators, instead of
  full `MaxSeqLen * VocabSize` logits buffers.
- **Chunked forward projection.** `Forward()`/`ForwardLastLogits()` project `normedBuf` to host
  logits by iterating vocab chunks via `GemmNt` against `tokEmb` row-slice sub-buffers; the public
  API still returns full host logits.
- **Two-pass chunked CE backward.** `BackwardPromptMaskedCrossEntropy` runs pass 1 (global max/sumexp
  merge across vocab chunks) and pass 2 (recompute logits chunk, emit dLogits chunk and per-row loss,
  accumulate `dNormed += dLogitsChunk @ tokEmbChunk` via `Gemm`/`GemmAdd`). This trades 2x LM-head
  GEMM per training step for bounded device memory.
- **Configurable chunk size.** `SilkLlamaLoRATrainer.Options.ChunkVocab` defaults to 8192
  (source-compatible record parameter).
- **Parity.** Synthetic and real-checkpoint parity tests remain green, including chunk-boundary
  coverage with small non-aligned `ChunkVocab`.

## 13d. Wiring coverage (user-facing entry points)

Silk (`--silk`) is honoured by the following user-facing entry points as of this release:

- **NivaraChat**
  - `--embed --silk` — embedding search (MiniLM CLS vectors; `SilkEmbeddingGenerator` wrapper).
  - `--intent --silk` — intent router's factual-retrieval MiniLM generator.
  - `--rag* --silk`, `--rag-multiview --silk` — RAG ingestion/search embeddings
    (already wired via `MiniLMEmbedder.Create`).
  - `--rag-learn --silk` — differentiable retrieval fusion training via
    `SilkRetrievalTrainer` (listwise and pairwise loss, both on device).
  - `--smollm --silk` (and `--smollm --precision bf16 --silk`) — SmolLM chat/plain
    generation on `SilkSmolLMChatClient`.
  - `--qwen --silk …` — tools/plain/benchmark/distill through `SilkQwenSession`.
   - `--tinyshakespeare --silk` — trains the causal transformer on device (f32 only) via
     `SilkTinyShakespeareTrainer`, then imports weights for generation.
- **NivaraInference**
  - `minilm {default, benchmark, similarity}`; `distilbert …`; `distilbert_sst
    {default, benchmark, predict}`; `modernbert`, `laya {default, benchmark}`; `smollm {default,
    benchmark, generate}`; `qwen …`; `mobilenet_v2`, `resnet18 {default, benchmark}`.
- **NivaraClassifier** — `train/predict/benchmark` for the conv and linear text classifiers
  (`GpuTextConvClassifier` / `GpuTextLinearClassifier`).
- **NivaraIncident** — `--silk` grouped-aggregation path (`grouped_hash_reduce_partial`).
- **NivaraFineTuning** — `--mode {train,eval,predict} --silk`: training (forward, backward, AdamW)
  runs on the device via `SilkDistilBertTrainer`; eval and predict use `SilkBertEncoderRunner`.
  F32-only; exits 1 when OpenCL is unavailable (no CPU fallback).

Deliberately out of scope (no Silk seam exists yet):
- `NivaraChat --embed`/`--intent` without a model directory present (CPU fallback only).

## 15. Adding a model to the Silk path

1. The runtime is model-agnostic. A BERT-shaped model changes `SilkKernels.Source` and
   `SilkBertEncoderRunner`. A model that is not BERT-shaped adds a runner, the way ModernBERT and
   Laya did. Do not fold those into the BERT runner.
2. Add a kernel only if the operation is not already in `KernelNames`; reuse
   `GEMM_ACCUMULATE_CORE` for any new f32 GEMM — through the forward macro, or through the
   NT/TN backward variants when an operand is stored transposed — so the byte-identity claim
   keeps holding.
3. Keep the accumulation order identical to the CPU reference of the same shape — the gate compares
   them directly.
4. Keep `KernelNames` in sync with the translation unit (add the name constant).
5. Take `Transposed`, `QkvPacked` and `Req` from `WeightLayout`, and dispatch from `SilkLauncher`.
   The CPU reference assumed by the gate consumes the same host layout, so these come from
   `WeightLayout` rather than a per-backend re-derivation: the drift would be a silently wrong
   attention rather than a crash.
6. Register every buffer so `Dispose` is unconditional; release sub-buffers in a `finally`.
7. Add the model to `SilkModes` and the CLI dispatch, and extend `InferenceCliArgumentTests` for each
   new rejection.
8. Add the shape to `SilkKernelsGate.Shapes`; mark any pure multiply-and-add cell `requireBytes:
   true`.
9. Watch `headDim`: `MaxHeadDim` is a compile-time bound, so a model above 64 needs the constant
   raised — `EnsureAttentionLocalMemory` rejects it at construction and says so.

---

### Fused Adam launch (#1004)

An attempt was made to fuse the ~70 per-parameter `adam_update` launches into one
launch by copying every trained parameter into four contiguous arenas and running a
single `adam_update` kernel over the total (~66M) element count. Measured
`AdamUpdateAll` stayed ~62 ms on both B=4 and B=8 (within run-to-run noise), so
the Adam step is memory-bandwidth bound rather than launch-overhead bound. The
per-parameter dispatch is therefore retained; a single launch does not reach the
20% target and would add arena/subview allocation complexity with no benefit.

### LN/fc GEMM backward fusion probe (#1010)

A residual-fused backward GEMM (`gemm_row4_nt_residual`) was added: the NT backward GEMM now
adds its residual gradient into the destination as an epilogue, replacing the two
`Add` launches in `SilkDistilBertTrainer.BackwardChain` (FC1 and QKV residual paths) with
one launch and removing one read/write pass over the residual buffer. On `Intel(R) Graphics`,
DistilBERT base (6 layers, hidden 768), L=128, the `LnFcGemmBackward` sub-stage stayed in the
~200 ms (B=4) / ~843 ms (B=8) range, i.e. no measurable >=20% reduction versus the ~371 ms /
~763 ms baseline recorded in #1001 — the residual `Add` passes are too small relative to the
MAC-bound forward/backward kernels, and the version of the change left on the branch is kept
only because it is parity-neutral (exact bit-identity against unfused NT + add) and removes
launch overhead, not because of a bandwidth win. Bias-gradient fusion was investigated and
declined: fusing `col_sum` into the transposed GEMM would require either atomic accumulation
across tile output rows (breaks the ascending-row byte-identity contract) or a second reduction
launch (no bandwidth benefit).

## 14. Follow-up issues (Silk fine-tuning)

Open follow-ups from the #956 implementation, in priority order. All are tracked as GitHub
issues; status and discussion live there.

| # | Priority | Title | Notes |
|---|----------|-------|-------|
| [#1004](https://github.com/khurram-uworx/Nivara/issues/1004) | High | perf(silk): fuse Adam per-parameter launches in SilkDistilBertTrainer | **Closed — documented conclusion.** A fused contiguous launch was attempted (70 params copied into four contiguous arenas and one `adam_update` launch): measured `AdamUpdateAll` stayed ~62 ms (B=4/B=8), no gain within run-to-run noise. The Adam step is memory-bandwidth bound, not launch-overhead bound; per-parameter dispatch is retained. |
| [#1010](https://github.com/khurram-uworx/Nivara/issues/1010) | High | perf(silk): probe LN/fc GEMM backward fusion (bias+residual epilogues) for BERT/Laya | **Closed — documented conclusion.** A parity-neutral residual-fused NT GEMM (`gemm_row4_nt_residual`) replaced the two residual `Add` passes in the DistilBERT backward chain; `LnFcGemmBackward` stayed ~200 ms (B=4) / ~843 ms (B=8), below the 20% target, so the MAC-bound backward GEMMs remain the dominant cost. Bias-gradient fusion was declined on byte-identity grounds. |

All earlier fine-tuning follow-ups (#960-#966, #1001-#1004, #1010) are closed; see their linked PRs for landed changes. The remaining headroom lives in reducing MAC work in the backward GEMMs themselves; the CPU-vs-Silk question is settled (Silk is 6.2-8.6x faster at B=2/4/8, L=128 even below 10% GPU util).

---

## 14. SmolLM/Qwen cached-decode profiling and fusion (#1453)

`SilkSmolLMGpuRunner` and `SilkQwenGpuRunner` expose opt-in cached-decode profiling for
root-cause analysis of dispatch/occupancy-bound decode on small Llama-family shapes.

- **Dispatch counters:** `SilkRuntime.KernelDispatchCount` counts kernel enqueues through
  `SilkRuntime.Run`; `SilkRuntime.QueueCopyCount` counts `CopyBuffer` enqueues. Both reset via
  `ResetProfilingCounters()`. Uploads/downloads are not included.
- **Decode profile:** set `ProfilingEnabled = true` on the runner/session, run cached decode, then
  read `GetDecodeProfile()` (`SilkDecodeProfile`). Phase timings use `Stopwatch` +
  `SilkRuntime.Finish()` boundaries only when profiling is enabled: embed, QKV norm+proj, rotary,
  cache copy, attention+O proj, MLP, final norm+LM head, argmax. Normal decode path is unchanged.
- **Steady-state decode sync contract (#1468):** with `ProfilingEnabled == false`,
  `ForwardCachedArgmax` issues **no** `SilkRuntime.Finish()`. The remaining host sync points per
  token are deliberate and are kept minimal:
  - two blocking uploads (`idsBuf`, `posIdsBuf`) for the token id and position; host buffers are
    reused to avoid per-token allocation;
  - two blocking downloads in `ArgMaxDevice` (partial argmax indices/values, `argmaxGroups`
    elements) to reduce device results on the host;
  - all kernel dispatches (`Run`) and KV-cache appends (`CopyBuffer`) are non-blocking enqueues;
  - RoPE tables are pre-sized to `seqCap` on first growth so decode no longer reallocates or
    re-uploads one row per token;
  - the logits buffer is reused across tokens instead of Allocate/Release per token.
  Optional device-side timing is available via the opt-in `SilkRuntime(enableQueueProfiling: true)`
  diagnostic mode (queue created with `CL_QUEUE_PROFILING_ENABLE`); it is diagnostic-only and adds
  overhead, so it is never enabled in the steady-state path.
- **Synthetic diagnostic commands (human-run, GPU required for Silk):**

```bat
dotnet run -c Release --project samples/NivaraInference -- smollm --synthetic-weights profile
dotnet run -c Release --project samples/NivaraInference -- smollm --synthetic-weights --silk profile
dotnet run -c Release --project samples/NivaraInference -- qwen --synthetic-weights profile
dotnet run -c Release --project samples/NivaraInference -- qwen --synthetic-weights --silk profile
```

- **#1453 fusion experiment:** Q+K rotary fused into one `rotary_qk` dispatch
  (`SilkKernels.RotaryQk`, `SilkLauncher.RotaryQk`), replacing two `rotary` dispatches per layer
  per token in SmolLM/Qwen prefill and cached decode. Expected dispatch reduction: one kernel per
  layer per token (SmolLM 30/token, Qwen 0.5B 24/token) with parity preserved by existing
  CPU/Silk synthetic parity tests. Before/after benchmark numbers should be captured with the
  commands above and recorded in the #1453 PR/issue.
- **#1461 RoPE-in-QKV-path fusion:** decode Q/K/V projection now uses fused
  `rms_norm_gemv_*_rope` kernels/launchers (f32, bf16, int8, and subgroup variants) in SmolLM/Qwen
  cached decode, applying half-split RoPE to Q/K inside the RMSNorm+GEMV dispatch and removing the
  separate `RotaryQk` dispatch and Q/K read-write pass when no LoRA fallback is active. Prefill/full
  forward fuses Q/K bias + RoPE into one `rotary_qk_bias` dispatch, keeping V bias separate. GQA
  head layout parity is covered by `SilkRmsNormGemvRopeTests`.
- **#1463 Prefill matmul epilogue fusion:** SmolLM/Qwen prefill/full-forward down projection fuses
  no-LoRA `Gemm+Add` into `GemmAdd`/`GemmAddBf16` (`gemm_row4_add*`), writing residual in place.
  V projection fuses no-LoRA bias-present `Gemm+AddBias` into `GemmBias`/`GemmBiasBf16` via
  `SilkLauncher.GemmEpilogue`. LoRA and no-bias fallbacks remain unfused. Gate/up SwiGLU and decode
  no-LoRA residual/bias paths were already fused; activation epilogue scope is therefore already
  covered for SmolLM/Qwen.
- **#1542 Prefill Q/K GEMM RoPE epilogue fusion:** SmolLM/Qwen prefill/full-forward Q/K projections
  use `gemm_row4_bias_rope`/`gemm_row4_bias_rope_bf16` when no Q/K LoRA is active and
  `headDim==TILECOLS==64` with head-aligned columns. The epilogue adds bias, stages the 16x64 output
  tile in local memory, barriers, then low-half threads apply half-split RoPE and write both pair
  halves, removing the post-GEMM Q/K materialization and separate `rotary_qk_bias` dispatch. V bias
  remains separate; Q/K LoRA or unaligned shapes fall back to `GemmWithLora + AddBias(V) + RotaryQkBias`.

## 13i. LoRA-aware decode composition capability matrix (#1553)

SmolLM/Qwen decode LoRA composition is shared through `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs::DecodeOproj`, `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs::MlpBlock`, and `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs::RmsNormGemvWithLora`. Base projections use the format-aware `SilkBaseGemm` delegate (`src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs::GemmWithLora`): f32/bf16 weights use existing GEMM/GEMV kernels, INT8 block-32 weights use `gemm_gemv_int8`/`gemm_int8` base projections. LoRA A/B remain fp32 and delta is applied as `output += scale * (input * A) * B` in fp32 activation/output space. No silent wrong math: unsupported combinations must throw or be explicitly documented.

| Fusion | f32 + LoRA | bf16 + LoRA | int8 + LoRA | Notes |
|---|---|---|---|---|
| DecodeOproj (SmolLM/Qwen) | Composed: 2-step attention + base oproj+residual + fp32 delta | Composed: 2-step attention + `GemmGemvAddSubgroupBf16` + fp32 delta | Composed: 2-step attention + `GemmGemvAddSubgroupInt8` + fp32 delta | LoRA-active always uses 2-step attention because fused `DecodeGqaAttentionOproj` does not write `contextScratch` needed for delta. |
| DecodeOproj + `flashDecodeMode == On` | Composed: flash-decode 2-step partial+reduce attention, then base oproj+residual + fp32 delta | Same as f32 | Same as f32 | Flash-decode is preserved; composition remains 2-step so `contextScratch` is available for LoRA delta. |
| MLP (no gate/up LoRA, down LoRA only) | Fused base gate/up+SwiGLU, fused down+residual, then fp32 down delta | Same composition with bf16 base kernels | Same composition with int8 base kernels (`RmsNormGemvSwiGluSubgroupInt8` + `GemmGemvAddSubgroupInt8` + fp32 delta) | SmolLM uses non-subgroup SwiGLU path; Qwen uses subgroup SwiGLU path (`useSubgroupSwiGlu`). |
| MLP (gate/up LoRA active) | RmsNorm, base+fp32 LoRA for gate/up, SwiGLU, base down+residual, fp32 down delta | Same, bf16 base GEMM for gate/up/down | Same, int8 base GEMM for gate/up and int8 down+residual | Gate/up deltas are pre-SwiGLU by design: `silu(gate+Δgate)*(up+Δup)`. |
| QKV+RoPE (SmolLM/Qwen decode) | Composed when LoRA active: RmsNorm once, base+fp32 LoRA Q/K/V, RoPE applied to Q/K after delta | Same composition, bf16/int8 base GEMM as selected | Same composition, int8 base GEMM + fp32 LoRA delta + RoPE on Q/K | RoPE is linear on Q/K, so `RoPE(base+delta)=RoPE(base)+RoPE(delta)`. No-LoRA path keeps fused `rms_norm_gemv_*_rope` kernels. |

Profiling note: capture LoRA-enabled SmolLM/Qwen decode dispatch/profile before/after through existing Silk profiling hooks before adding specialized LoRA-aware int8/bf16 kernels. No extra specialized int8/bf16 LoRA kernels were added in this change beyond generic `gemm_int8`/`gemm_gemv_int8` base projections required for correctness.

## 14a. Decode GEMV GB/s measurement (#1473)

Follow-up to #1466. The decode GEMV efficiency pass needs a reproducible way to measure achieved
GB/s versus a device copy/bandwidth probe. The `--silk-kernels` perf gate
(`tests/Nivara.PerformanceTests/SilkKernelsGate.cs`) now prints both, using the methodology below so
before/after numbers stay comparable.

### Command

```bat
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels
```

(Human-run, GPU required; see `tests/Nivara.PerformanceTests/README.md` for the full gate protocol.)

### Decode GEMV shapes measured

Reproducible SmolLM/Qwen decode GEMV shapes `(hidden, width)` exercised by `MeasureDecodeShapeAb`:

| Model | (hidden, width) | Meaning |
|---|---:|---|
| Qwen2.5-0.5B | (896, 151936) | LM head / vocab projection |
| Qwen2.5-0.5B | (896, 1152) | QKV out (14 heads, 2 kv heads, headDim 64) |
| Qwen2.5-0.5B | (896, 4864) | gate/up intermediate projection |
| Qwen2.5-0.5B | (896, 896) | O / down hidden projection |
| SmolLM-135M | (576, 49152) | LM head / vocab projection |
| SmolLM-135M | (576, 960) | QKV out (9 heads, 3 kv heads, headDim 64) |
| SmolLM-135M | (576, 1536) | gate/up intermediate projection |
| SmolLM-135M | (576, 576) | O / down hidden projection |
| Qwen2.5-0.5B | (896, 96) | small projection |
| Qwen2.5-0.5B | (896, 24) | tiny projection |

Config sources: `SmolLMConfig` (`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs`),
`QwenSilkConfig` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`), `docs/QWEN.md`.

### Bytes-moved model (logical)

For the one-slot, no-bias `rms_norm_gemv` A/B (the gate uses `hasBias: false`):

```
bytes = x_bytes + gamma_bytes + weight_bytes + output_bytes
      = (hidden + hidden + hidden*width + width) * sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

Caveats (keep these in mind when comparing numbers):

- **Logical lower-bound model for comparability**, not a measurement of actual DRAM traffic.
- `rms_norm_gemv` reads `x` **twice** internally (sum-of-squares pass, then compute pass) and `gamma` once in the compute pass; the formula above counts `x` and `gamma` once. Cache effects can reduce actual traffic.
- Optional bias read/write is excluded in this A/B (no bias); include `bias_bytes` when measuring biased paths (`hasBias: true`).
- BF16 weight paths (`rms_norm_gemv_bf16`, `gemm_gemv_add_bf16`) halve weight bytes; report them separately with the same formula applied to the packed-BF16 transport.
- Keep the formula stable across before/after runs; changing it invalidates the comparison.

### BF16 decode GEMV GB/s measurement (#1479)

Follow-up to #1473. The `--silk-kernels` gate now also reports achieved GB/s for the BF16
decode weight-transport path that SmolLM and Qwen default to (`rms_norm_gemv_bf16`,
`gemm_gemv_add_bf16`, and, optionally, the single-WG fused `mlp_block_bf16`), using the same
logical bytes-moved model but with BF16 weight bytes (`sizeof(ushort)` = 2).

Command (same as #1473):

```bat
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels
```

#### Kernels measured

| Kernel | Launch shape | Weight element size |
|---|---|---:|
| `rms_norm_gemv_bf16` | single slot, `hasBias=false`, `aRows=1` | `ushort` (BF16) |
| `gemm_gemv_add_bf16` | `aCols x bCols` + residual add | `ushort` (BF16) |
| `mlp_block_bf16` (optional) | single-WG fused, hidden x intermediate | `ushort` (BF16) |

Shapes are the same SmolLM/Qwen table above (LM-head/vocab, QKV, gate/up, O/down, plus the
small/tiny projections). `mlp_block_bf16` is measured on the two gate/up shapes only.

#### Bytes-moved model (logical, BF16)

For `rms_norm_gemv_bf16` (one slot, no bias):

```
bytes = x_bytes(F32) + gamma_bytes(F32) + weight_bytes(BF16) + output_bytes(F32)
      = hidden*sizeof(float) + hidden*sizeof(float) + hidden*width*sizeof(ushort) + width*sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

For `gemm_gemv_add_bf16`:

```
bytes = a_bytes(F32) + weight_bytes(BF16) + output_bytes(F32) + residual_bytes(F32)
      = aCols*sizeof(float) + aCols*bCols*sizeof(ushort) + bCols*sizeof(float) + bCols*sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

For `mlp_block_bf16` (fused, 3 weight matrices):

```
bytes = x(F32) + gamma(F32) + 3*hidden*intermediate*sizeof(ushort) + out(F32) + residual(F32)
```

Caveats (in addition to the #1473 caveats):

- `rms_norm_gemv_bf16` reads `x` **twice** internally (sum-of-squares + compute pass); the
  formula counts `x` once, same as the F32 case.
- `mlp_block_bf16` is a **single-work-group fused** launch (`SilkLauncher.MlpBlockBf16`,
  256/256). It is reported separately and with a `[single-WG fused]` tag because the
  decomposed path (`RmsNormGemvBf16` + `SwiGlu` + `GemmGemvAddBf16`) replaced it on iGPUs
  (P1, #1453) to avoid serialization. Its GB/s is **not** a promotion criterion on its own;
  promoting it back into the inference runners requires same-device iGPU decode evidence
  showing no end-to-end regression.
- The Qwen runner uses the **subgroup-gated** variants (`RmsNormGemvSubgroupBf16`,
  `GemmGemvAddSubgroupBf16`); the gate measures the base (non-subgroup) variants for a
  stable reference. Subgroup variants are expected to be within the timing band.
- Optional bias is excluded in the gate's no-bias A/B (the runners use `hasBias: false` on
  these decode paths); include `bias_bytes` when measuring biased paths.
- BF16 weight bytes are `sizeof(ushort)` (2), not `sizeof(BFloat16)`/`sizeof(Half)` (also 2
  here, but the convention is the packed transport width).

### F32 gemm_gemv_add decode GB/s measurement (#1480)

Follow-up to #1473/#1479. The `--silk-kernels` gate now also reports achieved GB/s for the
F32 cached-decode O-projection GEMV (`gemm_gemv_add`, `SilkLauncher.GemmGemvAdd`), using the
same logical bytes-moved model with F32 weight bytes. The base (non-subgroup) variant is
measured for a stable reference; subgroup variants are expected to be within the timing band.

Kernels measured: `gemm_gemv_add` (aCols x bCols + residual add), base variant.

Shapes are the same SmolLM/Qwen decode table above (LM-head/vocab, QKV, gate/up, O/down, plus
the small/tiny projections). The requested O/down shapes are `(896, 896)` (Qwen) and
`(576, 576)` (SmolLM).

#### Bytes-moved model (logical, F32)

```
bytes = a_bytes(F32) + weight_bytes(F32) + output_bytes(F32) + residual_bytes(F32)
      = aCols*sizeof(float) + aCols*bCols*sizeof(float) + bCols*sizeof(float) + bCols*sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

Caveats (in addition to the #1473/#1479 caveats): `gemm_gemv_add` reads `a` once and `b`
once per output column; the formula counts each once. Keep the formula stable across
before/after runs; changing it invalidates the comparison.

### F32 rms_norm_gemv multi-slot decode GB/s measurement (#1481)

Follow-up to #1473/#1479/#1480. Real cached decode uses the fused multi-slot
`rms_norm_gemv` (2 or 3 slots, `hasBias`), not the single-slot no-bias shape measured above.
The `--silk-kernels` gate now also reports achieved GB/s for the real multi-slot biased and
bias-free decode projection shapes:

| Label | hidden | slots (cols) | hasBias | Source |
|---|---:|---|---:|---|
| qwen qkv (biased) | 896 | 896 / 128 / 128 | true | Qwen decode QKV (`SilkQwenGpuRunner`), `QwenSilkConfig` (heads 14, kvHeads 2, headDim 64) |
| smollm qkv (bias-free) | 576 | 576 / 192 / 192 | false | SmolLM decode QKV (`SilkSmolLMGpuRunner`), `SmolLMConfig.AttentionBias=false` |
| smollm gate/up (bias-free) | 576 | 1536 / 1536 | false | SmolLM decode MLP decomposition (gate+up), `SmolLMConfig` (intermediate 1536) |

Command (same as #1473):

```bat
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels
```

#### Bytes-moved model (logical, F32, multi-slot)

```
bytes = x_bytes + gamma_bytes + sum over slots (weight_bytes + output_bytes + bias_bytes if hasBias)
      = hidden*sizeof(float)
      + hidden*sizeof(float)
      + sum_i(hidden*cols_i*sizeof(float))
      + sum_i(cols_i*sizeof(float))
      + (hasBias ? sum_i(cols_i*sizeof(float)) : 0)
GB/s  = bytes / elapsed_seconds / 1e9
```

Caveats (in addition to the #1473/#1479 caveats):

- `rms_norm_gemv` reads `x` **twice** internally (sum-of-squares + compute pass) and `gamma` once;
  the formula counts `x` and `gamma` once, same as the single-slot case.
- `hasBias` is a **single flag for all slots** in `SilkLauncher.RmsNormGemv` — biased and
  bias-free slots cannot be mixed in one launch. The biased QKV case therefore counts bias bytes
  for every slot.
- Optional bias is included only when `hasBias: true`; bias-free slots pass a zero bias handle and
  contribute no bias bytes.
- Keep the formula stable across before/after runs; changing it invalidates the comparison.

### Device copy-bandwidth probe

`MeasureCopyBandwidth` allocates two 64 MiB device buffers and times `clEnqueueCopyBuffer`
(device-to-device) + `Finish()` over 5 warmups and 10 interleaved rounds, reporting median/min/max
GB/s. This is a **proxy upper bound**, not kernel-achieved DRAM bandwidth: the driver may optimize
the copy path differently from a compute kernel's access pattern. Use it as a reference ceiling when
judging whether a decode GEMV is bandwidth-saturated.

### Fused MLP block decode GB/s measurement (#1483)

Follow-up to #1473/#1479. The fused single-token MLP block (`mlp_block` / `mlp_block_bf16`) is a
cached-decode hot path (RMSNorm + gate/up + SwiGLU + down-projection + residual) but had no F32 GB/s
measurement; the BF16 one previously lived as an optional subsection of `MeasureDecodeShapeAbBf16`.
The `--silk-kernels` gate now reports both variants in a single dedicated section
(`MeasureDecodeShapeMlpBlock`), using the model below so before/after numbers stay comparable.

Command (same as #1473):

```bat
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels
```

#### Kernels measured

| Kernel | Launch shape | Weight element size |
|---|---|---:|
| `mlp_block` | single-WG fused, hidden x intermediate | `float` (F32) |
| `mlp_block_bf16` | single-WG fused, hidden x intermediate | `ushort` (BF16 packed) |

Shapes (real cached-decode gate/up projections):

| Model | (hidden, intermediate) | Meaning |
|---|---:|---|
| Qwen2.5-0.5B | (896, 4864) | gate/up intermediate projection |
| SmolLM-135M | (576, 1536) | gate/up intermediate projection |

#### Bytes-moved model (logical)

For `mlp_block` (F32, 3 weight matrices):

```
bytes = x(F32) + gamma(F32) + Wgate(F32) + Wup(F32) + Wdown(F32) + out(F32) + residual(F32)
      = hidden*sizeof(float) + hidden*sizeof(float)
        + hidden*intermediate*sizeof(float) + hidden*intermediate*sizeof(float)
        + intermediate*hidden*sizeof(float)
        + hidden*sizeof(float) + hidden*sizeof(float)
      = (4*hidden + 3*hidden*intermediate) * sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

For `mlp_block_bf16` (BF16 packed weights):

```
bytes = x(F32) + gamma(F32) + 3*hidden*intermediate*sizeof(ushort) + out(F32) + residual(F32)
      = hidden*sizeof(float) + hidden*sizeof(float)
        + 3*hidden*intermediate*sizeof(ushort)
        + hidden*sizeof(float) + hidden*sizeof(float)
GB/s  = bytes / elapsed_seconds / 1e9
```

#### Assumptions and caveats

- **Logical lower-bound model for comparability**, not a measurement of actual DRAM traffic.
- **`x` is read twice internally** (sum-of-squares pass for the norm scale, then the phase-1
  gate/up compute pass re-reads `x[k]`); `gamma` is read once in the formula but accessed repeatedly
  across intermediate iterations. The formula counts `x` and `gamma` once, matching the `rms_norm_gemv`
  convention (#1473/#1479). Cache effects may reduce actual traffic; the redundant read may increase it.
- **`swiglu[intermediate]` is `__local` shared memory** (`MLP_MAX_INTERMEDIATE = 5120`); not counted
  as DRAM traffic. The model assumes the intermediate stays on-chip.
- **`residual` is read, `out` is written** (separate buffers; `out[j] = acc + residual[j]`). The issue
  text's "residual read+write" is equivalent in total byte count (2 * hidden * 4).
- **Single-work-group fused launch** (`SilkLauncher.MlpBlock` / `MlpBlockBf16`, 256/256). This is the
  serialization-sensitive fused shape on iGPUs (P1, #1453); its GB/s is **not** a promotion criterion
  on its own. Promoting it back into the inference runners requires same-device iGPU decode evidence
  showing no end-to-end regression. Output is tagged `[single-WG fused]`.
- No bias term in this kernel.
- Keep the formula stable across before/after runs; changing it invalidates the comparison.

This supersedes the optional `mlp_block_bf16` subsection previously reported inside
`MeasureDecodeShapeAbBf16` (#1479); both variants are now reported in `MeasureDecodeShapeMlpBlock`.

### Comparability rules

- Same device, same driver, same power state (`GemmBenchmark.PrintPowerState()` is printed by the gate).
- Release build only (`dotnet run -c Release`); Debug compares an unoptimized host against optimized driver code.
- Median of N rounds with warmups; interleaved A/B ordering so load drift does not systematically penalize one route.
- Record the exact command, device, and driver alongside any published number.

### Prefill GEMM GB/s and GFLOP/s reporting (#1482)

Follow-up to #1473/#1479/#1480/#1481. The `--silk-kernels` gate's Leg table (the byte-identity / timing table covering the prefill GEMM family) now also reports achieved GB/s and GFLOP/s, so bandwidth- vs compute-bound classification is falsifiable instead of assumed.

Command (same as #1473):

```bat
dotnet run -c Release --project tests/Nivara.PerformanceTests -- --silk-kernels
```

#### Prefill GEMM kernels measured

| Kernel | Epilogue | Source |
|---|---|---|
| `gemm_row4_bias` | `+ bias[j]` | `MeasureGemms` (MiniLM / DistilBERT prefill shapes) |
| `gemm_row4_relu` | `+ bias[j]` then ReLU | `MeasureGemms` |
| `gemm_row4_gelu` | `+ bias[j]` then GELU | `MeasureGemms` (exp ulp diverger; numeric bound, not byte-identity) |
| `gemm_row4_qkv` | `+ bias[j]` with QKV scatter | `MeasureGemms` |
| `gemm_row4` | none (bias-free store) | `MeasurePlainGemm` (ModernBERT prefill shapes) |

Shapes: MiniLM and DistilBERT `(seq, hidden, intermediate)` from `ModelShape.Gemms` (e.g. `qkv`, `o/fc2`, `fc1`), and ModernBERT `qkv/o/wi/wo` (`seq x hidden x (3*hidden/hidden/2*intermediate/hidden)`).

The Leg table columns are `kernel, shape, bytes, %bound, cpu us, silk us, GB/s, GF/s, x`. The `bytes` column retains its byte-identity status (`IDENTICAL` / `identical` / `N diff`); `GB/s` and `GF/s` are additive throughput reporting. Correctness criteria, pass/fail, and exit code are unchanged.

#### Bytes-moved model (logical)

For the biased prefill GEMMs (`gemm_row4_bias`, `gemm_row4_relu`, `gemm_row4_gelu`, `gemm_row4_qkv`), with `M=aRows`, `K=aCols`, `N=bCols`:

```
bytes = A_read + B_read + C_write + bias_read
      = (M*K + K*N + M*N + N) * sizeof(float)
GFLOP/s = 2 * M * N * K / elapsed_seconds / 1e9
GB/s    = bytes / elapsed_seconds / 1e9
```

For the bias-free prefill GEMM (`gemm_row4`):

```
bytes = A_read + B_read + C_write
      = (M*K + K*N + M*N) * sizeof(float)
GFLOP/s = 2 * M * N * K / elapsed_seconds / 1e9
GB/s    = bytes / elapsed_seconds / 1e9
```

#### Timing basis

Throughput is computed from the same `SilkUs` value already stored on the `Leg` (best-of-`Rounds` after `Warmups` warmups, via `GemmBenchmark.TimeBest`), so the GB/s/GFLOP/s columns stay consistent with the `cpu us` / `silk us` / `x` columns in the same row. Decode GB/s sections (see above) use the median of rounds; this is a deliberate divergence kept additive and internally consistent within the prefill Leg table.

#### Caveats

- **Logical bytes-moved model for comparability**, not a measurement of actual DRAM traffic. The device copy-bandwidth probe (`MeasureCopyBandwidth`) remains the reference ceiling.
- `gemm_row4_qkv` has the same memory footprint and bias read as `gemm_row4_bias`; the FLOP count uses the same `2*M*N*K` (the QKV scatter is an index remap, not additional arithmetic).
- `gemm_row4_gelu` is a numeric-bound cell (exp ulp diverger), not byte-identity; its GB/s/GFLOP/s are still reported.
- Keep the formula stable across before/after runs; changing it invalidates the comparison.
- Same comparability rules as the decode GB/s sections (same device, Release build, record command/device/driver).

## References

- [Silk.NET OpenCL](https://github.com/dotnet/Silk.NET)
- [OpenCL 1.2 Specification](https://registry.khronos.org/OpenCL/specs/opencl-1.2.pdf)
- [Khronos OpenCL](https://www.khronos.org/opencl/)
- Series: [SPIR-V / Level Zero](../tests/Nivara.GpuProbe/SPIRV.md) · [SYCL / oneAPI](../tests/Nivara.GpuProbe/SYCL.md) · [DX12](../tests/Nivara.GpuProbe/DX12.md) · [OpenVINO](../tests/Nivara.GpuProbe/OPENVINO.md) · [ILGPU](ILGPU.md) · [ComputeSharp](../tests/Nivara.GpuProbe/COMPUTESHARP.md) · [Silk.NET OpenCL](SILK.md)

## Running device-dependent tests locally

Device-dependent (OpenCL/Silk) tests are categorized [Category("Gpu")] and are excluded from the main CI filter.

- With an OpenCL GPU available:
  ``powershell
  dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "Category=Gpu"
  ``n- On CI (no GPU) these tests are excluded by Category!=Gpu and skip via Assert.Ignore when run manually.

## Narrow-precision BF16 inference lane (issue #1013, Phase 1)

Silk BERT-family inference is opt-in narrow precision, never the default:

- ModernBERT: SilkModernBertSession.Open(config, bf16Tensors) (and the F16 overload) runs on-device;
  --precision bf16 wires it up in NivaraInference.
- Laya: SilkLayaSession.Open(config, bf16Tensors, headLayerCount) runs the encoder and the head
  on-device. Matmul weights stay in BF16/Half; LayerNorm weights, biases and token embeddings are
  materialized in F32 (existing elementwise kernels are F32), and activations remain F32.
- Parity against the F32 runner on synthetic fixtures: SilkBertNarrowParityTests,
  SilkModernBertNarrowParityTests, SilkLayaNarrowParityTests. Documented tolerance follows
  the BERT encoder's maxAbs <= 1e-2 * (1+|reference|).
- Training: the true BF16 DistilBERT trainer is available via `SilkDistilBertTrainer.CreateTrueBf16`
  (matmul weights stay BF16 on device, activations and AdamW moments stay F32). It is gated by
  `SilkDistilBertTrainerBf16ParityTests` (forward logits and parameter gradients agree with the
  F32 trainer within `maxAbs <= 1e-2 * (1+|reference|)`) and by
  `SilkDistilBertTrainerTrueBf16SmokeTests` (loss decreases on the smoke fixture, with F32
  checkpoint export). Issue #1103 (training moments) is satisfied by this path.
- BERT/MiniLM checkpoints train through the same trainer with `BertGpuNaming.Bert`, held to the
  same bound by `SilkBertBf16ParityTests` / `SilkBertBf16SmokeTests`. Two limits on that claim:
  the fixture is BERT-shaped and synthetic, not a real MiniLM checkpoint, and the classification
  head is the DistilBERT layout `[CLS] -> pre_classifier -> ReLU -> classifier`, which both
  namings share because the repo's `BertModel` has no pooler. The Laya decision head still trains
  on CPU via AutoDiff; a Silk trainer for it is #1148, designed in
  `docs/plan/LAYA-HEAD-TRAINING.md`.
- Activation-level BF16 in the Laya head (#1102) is available as an opt-in for inference; full
  activation-traffic halving in training is not yet wired.
- BF16-storage (activation-level) variants of the three backward kernels are now available as an
  opt-in (#1149): `gelu_backward_bf16_act`, `layer_norm_backward_bf16_act`, `col_sum_bf16_act`.
  Storage is BF16 (`ushort`); accumulation stays F32. They are **not** the default: the DistilBERT
  / BERT narrow trainer keeps activations and gradients in F32 and uses the F32 kernels. Opt in by
  allocating BF16 activation buffers and calling the new launchers. Parity against the F32 kernels
  holds within `maxAbs <= 1e-2 * (1+|reference|)` on seeded fixtures (`SilkBackwardBf16ActKernelTests`,
  `Category=Gpu`). Measured on Intel Arc 140T (Release, 20 runs, median):
  - `gelu_backward`: 1.05 M elems - 0.451 ms (F32) vs 0.238 ms (BF16), 1.89x (bandwidth-bound).
  - `col_sum`: 1024x768 - 1.078 ms (F32) vs 0.841 ms (BF16), 1.28x.
  - `layer_norm_backward`: 1024x768 - 22.63 ms (F32) vs 26.50 ms (BF16), 0.85x (compute-bound;
    the BF16 variant is slower here because the reduction dominates and the in-register widen adds
    overhead, so it is not a win for this kernel).


## INT8 block-quantized decode weights (issue #1469)

Format: `SilkInt8Block32 v1`. Symmetric per-block quantization, no zero point.

- Weight storage: `sbyte` (INT8), block size 32 along the reduction (input) dimension.
- Scale: one `float` per 32-element block per output column. Storage layout: scales `[outCols, numBlocks]`
  so a fixed output column has contiguous scales.
- Weights stay in the existing device layout `[inCols, outCols]` (transposed from checkpoint `[out, in]`).
- Activations: F32. Accumulation: F32. Dequantization is fused in-kernel: `(float)weight * scale`,
  never materializing a full F32 weight tensor.
- Selection: opt-in via `SilkWeightQuantization.Int8Block32` passed to the runner/session constructors.
  Default remains F32/BF16 storage.
- Scope: decode weights only (QKV, O-proj, gate/up/down, LM head). Embeddings, norms, biases and KV
  cache stay F32. INT4 is deferred to a follow-up.
- CPU parity: the same `SilkInt8Block32 v1` format is now consumable by the managed CPU decode path
  (`LlamaForCausalLM` / `LlamaDecoderBlock` fused decode) via `Int8Block32Weight` + `Int8Block32Kernels`
  (core, `src/Nivara/AutoDiff/Nn/`). Opt-in via the `NIVARA_QUANT_INT8` environment variable (replaces
  the former `NIVARA_SILK_INT8`), which enables INT8 on both CPU and Silk paths; `--silk` selects the backend.

# Nivara.GpuProbe

Probe: can .NET access Intel GPU compute? Pure P/Invoke — **no packages, no
bindings, no CUDA, no toolchain** — with two deliberate exceptions: the phase-4a
ILGPU leg (issue #431) and the phase-4b ComputeSharp leg (issue #432) are among
the probe's only NuGet references, because there the package *is* the toolchain
(pure-managed C#→OpenCL and C#→HLSL→DXIL JIT runtimes); the Silk.NET OpenCL leg
adds `Silk.NET.OpenCL 2.23.0`, which is a thin managed binding over the in-box
ICD rather than a toolchain. The probe
drives the same SmolLM-shaped BF16 kernels (dot16 · silu · gemv) through **eight
independent GPU paths**, each gated against the production Nivara CPU kernels:

| path | route | verdict (Arc 140T) |
|---|---|---|
| **Level Zero** | hand-authored SPIR-V 1.0 on inbox `ze_loader.dll` | runtime harness proven, but this driver's IGC miscompiles FP multiply/divide in the OpenCL kernel model — **dead end for real math** (see [SPIRV.md](SPIRV.md)) |
| **SYCL/oneAPI** | `icpx`-compiled DPC++ (SPIR-V over L0) | **proven PASS** (compiler-produced bytecode is handled correctly by IGC); toolchain no longer installed on this machine → row UNBUILT |
| **DX12** | hand-rolled HLSL `cs_5_1` via inbox `d3dcompiler_47.dll` | **proven PASS** — FL 12_2 / SM 6.8, no external tooling |
| **OpenVINO** | pip-installed `openvino_c.dll` + tuned GPU plugin, IR v11 models | **proven PASS** — first-party, zero compiler, ~14–21× CPU on gemv (Arc 140T host only — no OV runtime on the Iris Xe leg); BF16 silu honestly F16-tier |
| **ILGPU (phase 4a)** | NuGet `ILGPU 1.5.3` — pure-managed JIT of C# kernels to OpenCL C (in-box ICD + Intel driver) | **proven PASS** — all three gates on the real iGPU, no CPU fallback; fastest GPU leg on silu at the time it was measured, now tied there by Silk.NET on both hosts (see [ILGPU.md](ILGPU.md)) |
| **ComputeSharp (phase 4b)** | NuGet `ComputeSharp 3.2.0` + `ComputeSharp.Dxc 3.2.0` — pure-managed C# structs → source-gen HLSL → DXIL via bundled DXC → D3D12 | **proven PASS** — all three gates on the real iGPU, no CPU fallback; the first managed-D3D12 path (see [COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md)) |
| **Silk.NET OpenCL** | NuGet `Silk.NET.OpenCL 2.23.0` — hand-authored OpenCL C, compiled **in-process** by the driver (`clCreateProgramWithSource` + `clBuildProgram`), no toolchain | **proven PASS** — all three gates on the real iGPU, `dot16` bit-exact (0.0 ULP), no CPU fallback; fastest hand-authored leg and fastest GPU row on `dot16`; ties OpenVINO's tuned bf16 kernel on `gemv` on the Arc (see [SILK.md](SILK.md)) |

The Level Zero leg got this series started by proving the harness end-to-end
(module load, launch, readback, verifiable results) and then isolating a
**driver-bug class** (IGC OpenCL frontend: `OpFMul`→`OpFSub`, `OpFDiv`→`OpFMul`,
access-chain ICE) that only affects hand-authored bytecode — the reason real
math pivoted to the compiler-backed and driver-backed paths above. Full write-ups
in [SPIRV.md](SPIRV.md) · [SYCL.md](SYCL.md) · [DX12.md](DX12.md) · [OPENVINO.md](OPENVINO.md) ·
[ILGPU.md](ILGPU.md) · [COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md).

Hosts: **Intel Core Ultra 7 255H (Arrow Lake-H)** with the **Arc 140T iGPU**
(128 EU, PCI 8086:7DD1) and an on-package **Intel AI Boost NPU** (8086:7D1D) —
the probe's original host — plus the #553 validation host, an **11th Gen Intel
Core i5-1135G7** with the **Iris Xe iGPU** (96 EU Tiger Lake, PCI 8086:9A49).
Legs that do not run on a host are marked unavailable in the tables below,
never backfilled from the other host.

## References

The probe consumes existing Nivara kernels **read-only** for its CPU verification
leg (no code changes to the referenced projects; the GPU legs keep the host side
pure P/Invoke — no GPU bindings/packages, except the phase-4a ILGPU and phase-4b
ComputeSharp legs whose NuGet packages *are* the toolchain). The kernel *source* is hand-authored
SPIR-V for the now-blocked L0 leg, compiler-produced SYCL/DPC++ SPIR-V for the
oneAPI leg, HLSL for the DX12 leg, hand-emitted OpenVINO IR v11 XML for the
OpenVINO leg, C# device methods for the ILGPU leg, and C# shader structs
(source-gen HLSL) for the ComputeSharp leg, per the case-study docs [SPIRV.md](SPIRV.md)
(L0), [SYCL.md](SYCL.md) (oneAPI/SYCL), [DX12.md](DX12.md) (DX12),
[OPENVINO.md](OPENVINO.md) (OpenVINO), [ILGPU.md](ILGPU.md) (ILGPU phase 4a), and
[COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md) (ComputeSharp phase 4b):

- `src/Nivara` — `LlamaFusedKernels.MatMulTransposedB<T>` (the production SmolLM
  GEMV kernel — dot and GEMV both run through it, in the exact fused-head call
  shape) and `ReverseGradTensor<T>.FromArray` + `Activation.Silu<T>` (the
  production sigmoid-then-multiply SiLU kernel) for the CPU reference.
- `samples/Nivara.Samples` — `SafeTensorsLoader.WidenBf16ToF32` (SIMD BF16→f32
  widen at load, once-only).

## Kernel phase fixtures & gold target

The many-way (CPU gold · L0 hand-authored · SYCL/oneAPI · DX12 · OpenVINO-bf16 ·
OpenVINO-f32 · ILGPU/OpenCL · ComputeSharp/DXIL) BF16 dot/GEMV + SiLU probe compares every GPU leg against the **CPU leg, which is the production Nivara kernels exactly as
`NivaraInference` calls them for SmolLM** (consumed read-only through public API)
on the same byte-identical inputs. No hand-rolled or double-precision oracle is
maintained — the production kernels are the gold target:

- `Kernels/KernelFixtures.cs` — deterministic SmolLM-135M-shaped BF16 fixtures
  (hidden 576, heads 9, kv 3, intermediate 1536, silu, vocab 49152 — embedded,
  `config.json` is an optional override only). One xorshift RNG stream (seed
  `0x9E3779B9`, Qwen mirror), values `(rng/uint.Max − 0.5f)·0.1f` narrowed via
  `BFloat16.CreateChecked`; buffers are `System.Numerics.BFloat16` end-to-end (raw
  16-bit patterns on the wire, GPU widens in-register). Also hosts the native
  write-BF16 / read-f32 helpers.
- `Kernels/CpuLeg.cs` — **the CPU leg = the production kernels**, read-only via
  public API: dot/GEMV via `LlamaFusedKernels.MatMulTransposedB<float>` (aRows=1
  → the allocation-free BLAS2 GEMV path the fused Llama head runs; bCols=1 pure
  dot), SiLU via `Activation.Silu` (`GradKernels.Silu`, sigmoid-then-multiply).
  Gate for every kernel/leg: `|leg − cpuNivara| ≤ 1e-6 + 1e-5·|cpuNivara|`;
  per-leg worst ULP vs the CPU output reported as a diagnostic.

## Backend comparison — the numbers, side by side

The single place all measured figures live (µs per invocation, kernel-only —
process/device setup excluded). Two hosts were profiled with one full `kernels`
run each: #552 on the **Arc 140T** and #553 on the **Iris Xe**. Every number
below is re-derived from the raw logs, `results/552-arc-140t.raw.txt` and
`results/553-iris-xe.raw.txt`; the older mixed-host, cross-series ranges that
used to sit here are superseded by these per-host profiles and are not carried
forward.

**`dot16` (K=16)** — µs per invocation, kernel-only; median [min–max], n=5:

| leg | Arc 140T | Iris Xe |
|---|---|---|
| CPU (production Nivara) | 4.1 [2.1–18.4] | 7.1 [4.6–11.5] |
| SYCL (oneAPI) | unavailable | unavailable |
| DX12 (hand-rolled) | 99.5 [89.4–171.1] | 219.5 [140.9–249.0] |
| OpenVINO bf16 | 44.4 [39.6–162.3] | unavailable |
| OpenVINO f32 | 39.8 [30.3–58.4] | unavailable |
| ILGPU (OpenCL) | 11.4 [8.7–17.4] | 78.8 [70.9–106.3] |
| Silk.NET (OpenCL) | 7.0 [6.5–16.4] | 71.4 [66.8–77.4] |
| ComputeSharp (DXIL) | 65.9 [62.7–82.3] | 146.1 [128.3–152.0] |

**`silu` (576)** — µs per invocation, kernel-only; median [min–max], n=5:

| leg | Arc 140T | Iris Xe |
|---|---|---|
| CPU (production Nivara) | 28.1 [16.1–50.2] | 45.7 [27.7–3233.7] |
| SYCL (oneAPI) | unavailable | unavailable |
| DX12 (hand-rolled) | 129.5 [88.6–193.9] | 182.7 [121.3–208.7] |
| OpenVINO bf16 | 28.3 [27.0–46.3] | unavailable |
| OpenVINO f32 | 33.8 [21.6–38.4] | unavailable |
| ILGPU (OpenCL) | 8.6 [7.0–18.1] | 72.9 [70.8–76.5] |
| Silk.NET (OpenCL) | 6.7 [6.2–15.3] | 69.2 [66.2–94.3] |
| ComputeSharp (DXIL) | 68.0 [60.8–80.7] | 134.6 [122.4–164.6] |

**`gemv` (1536×576)** — µs per invocation, kernel-only; median [min–max], n=5:

| leg | Arc 140T | Iris Xe |
|---|---|---|
| CPU (production Nivara) | 2348.9 [817.1–2961.5] | 2203.2 [1127.7–11229.6] |
| SYCL (oneAPI) | unavailable | unavailable |
| DX12 (hand-rolled) | 250.4 [178.6–342.4] | 705.8 [633.5–751.9] |
| OpenVINO bf16 | 114.0 [92.8–201.0] | unavailable |
| OpenVINO f32 | 164.2 [147.9–183.0] | unavailable |
| ILGPU (OpenCL) | 144.2 [135.8–167.4] | 859.7 [845.5–1212.0] |
| Silk.NET (OpenCL) | 100.6 [90.3–103.7] | 486.2 [469.4–583.9] |
| ComputeSharp (DXIL) | 157.5 [136.7–174.5] | 574.0 [536.3–628.2] |

### Method & provenance

- One `kernels` run per host, Release (`net11.0`), AC power, all legs
  in-process. Each leg runs its own steady state (1 warmup + best-of-25
  synchronized dispatches); the leg set is then swept **5 times** (the `--rounds`
  default) with a rotating leg order so no leg is systematically first or last. Per cell:
  **median [min–max]** across the 5 sweeps, n=5.
- Host records: [results/552-arc-140t.md](results/552-arc-140t.md) (Arc 140T,
  `kernels` exit 405 under the pre-#606 gate; **3** under the #606 diagnosis
  gate — see below) and [results/553-iris-xe.md](results/553-iris-xe.md)
  (Iris Xe, `kernels` exit 9, unchanged), each with its `.raw.txt` harness
  stdout.
- **Band-overlap rule:** two legs are *ordered* only when their min–max bands
  are **disjoint**; any overlap is a **tie** (a single draw cannot separate
  them). An ordering is claimed as a kernel property only when it holds on
  **both hosts**; host-only orderings are labelled as such in the reading
  below. The exhaustive pairwise matrix for the shared legs is the appendix in
  [results/552-arc-140t.md](results/552-arc-140t.md).
- Legs that did not run on a host are **unavailable** — never backfilled from
  the other host: SYCL is unbuilt on both hosts (the oneAPI toolchain is no
  longer installed on the Arc host, and the Iris Xe had no SYCL runner built),
  and OpenVINO has no runtime on the Iris Xe (`openvino_c.dll` not installed).

Correctness (same gate as above, vs the production CPU kernels; L0 cannot
express the kernels at all):

| leg | `dot16` | `silu` (576) | `gemv` (1536×576) |
|---|---|---|---|
| L0 hand-authored SPIR-V | — (IGC `OpFMul`→`FSub`/`OpFDiv`→`FMul` miscompile, [SPIRV.md](SPIRV.md)) | same | same |
| SYCL/oneAPI | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |
| DX12 | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |
| OpenVINO bf16 | PASS (0.0 ULP) | **honest FAIL, diagnosed** — F16 silu 402/576, all ≤ 2 half-ULP of the F16 mirror → **0 unexpected** ([OPENVINO.md](OPENVINO.md) §3) | PASS |
| OpenVINO f32 | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |
| ILGPU (OpenCL) | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |
| Silk.NET (OpenCL) | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |
| ComputeSharp (DXIL) | PASS (0.0 ULP) | PASS (4.0 ULP) | PASS |

### Reading the tables

The **gemv is the deliverable** — every SmolLM decode token is dominated by
`[1536×576]·[576]` GEMVs, and every live GPU leg beats the CPU on both hosts
(the fastest GPU gemv is ~23× the CPU on the Arc, ~4.5× on the Iris Xe — the
old single-table "~10–34×" / "~30×" figures cannot be read from one host).
Under the band-overlap rule above, the two-host tables read:

- **Holds on both hosts:** on `dot16` and `silu`, `Silk.NET < ComputeSharp`,
  `Silk.NET < DX12`, `ILGPU < ComputeSharp`, `ILGPU < DX12`; on `dot16` also
  `CPU < ComputeSharp` and `CPU < DX12`. On `gemv`, `Silk.NET < ILGPU`,
  `Silk.NET < DX12` and `ComputeSharp < DX12`, and **Silk.NET, DX12 and
  ComputeSharp are all `< CPU`** — the gemv GPU win is a property of both
  hosts.
- **One strict flip (device-dependent, not a property):** `gemv` **ILGPU vs
  DX12** — Arc ILGPU (144.2) < DX12 (250.4); Iris Xe DX12 (705.8) < ILGPU
  (859.7). The same pair reverses between the two devices; neither direction
  may be stated without the host.
- **Ties on both hosts:** `dot16` `Silk.NET ≈ ILGPU`; `silu` `Silk.NET ≈ ILGPU`
  and `CPU ≈ ILGPU` (the Iris Xe CPU silu band is a single-observation outlier —
  one sweep at 3233.7 µs — that swallows the CPU/GPU comparison there).
- **Host-dependent orderings** (disjoint on one host, tie on the other — never
  stated without the host): `dot16` CPU vs Silk.NET / vs ILGPU (the CPU wins on
  the Iris Xe only — 7.1 vs 71.4 — and ties on the Arc) and ComputeSharp vs
  DX12 (ComputeSharp wins on the Arc only); `silu` CPU vs DX12 / vs ComputeSharp
  (the CPU wins on the Arc only; on the Iris Xe the CPU is faster than *every*
  GPU leg on `silu`, so there is no GPU silu win on that host) and
  `Silk.NET < CPU` (Arc only); `gemv` CPU vs ILGPU (Arc only), ILGPU vs
  ComputeSharp (ComputeSharp wins on the Iris Xe only) and Silk.NET vs
  ComputeSharp (Arc only).
- **Arc-only:** every OpenVINO pair (no runtime on the Iris Xe host). On the
  Arc, OV bf16 `gemv` (114.0 [92.8–201.0]) **ties every GPU leg** — its band
  overlaps each — and OV f32 (164.2) is disjointly beaten by Silk.NET (100.6)
  and tied with the rest. OpenVINO's tuned gemm is a win over the CPU, not a
  win over the other GPU legs.
- **What the old table's headline claims become:** `dot16` "CPU wins" holds
  only on the Iris Xe (a tie on the Arc — Silk.NET 7.0 vs CPU 4.1 overlap);
  `silu` "~5–14× CPU" is ~4× on the Arc (Silk.NET 6.7 vs CPU 28.1) and **not a
  GPU win** on the Iris Xe (median Silk.NET 69.2 vs CPU 45.7); `gemv` "~30×" is
  ~23× on the Arc (Silk.NET 100.6 vs CPU 2348.9) and ~4.5× on the Iris Xe
  (486.2 vs 2203.2).

## Build & Run

```bash
dotnet run -c Release --project tests/Nivara.GpuProbe -- list    # enumerate L0 drivers/devices/extensions
dotnet run -c Release --project tests/Nivara.GpuProbe -- spv     # dump hand-authored SPIR-V to %TEMP%\opencode\spv
dotnet run -c Release --project tests/Nivara.GpuProbe -- run     # build + launch kernels, verify results (exit 0 = no unexpected failures; diagnosed driver bugs reported separately)
dotnet run -c Release --project tests/Nivara.GpuProbe -- l0      # list + run
dotnet run -c Release --project tests/Nivara.GpuProbe -- ocl     # OpenCL diagnostic (loader only — dead end, see below)
dotnet run -c Release --project tests/Nivara.GpuProbe -- dx12    # D3D12 availability check + the full DX12 compute leg gates (in-process HLSL→DXBC cs_5_1→PSO→dispatch, no toolchain)
dotnet run -c Release --project tests/Nivara.GpuProbe -- sycl    # SYCL leg gates (needs Sycl/build.cmd first, see below)
dotnet run -c Release --project tests/Nivara.GpuProbe -- ov      # OpenVINO availability (runtime + GPU readback) + both precision configs' gates
dotnet run -c Release --project tests/Nivara.GpuProbe -- ilgpu  # ILGPU availability (OpenCL devices + accelerator) + gates (phase 4a)
dotnet run -c Release --project tests/Nivara.GpuProbe -- computesharp # ComputeSharp availability (default D3D12 device) + gates (phase 4b; Windows build only — see below)
dotnet run -c Release --project tests/Nivara.GpuProbe -- kernels # eight-way gate harness: CPU gold + SYCL + DX12 + OV-bf16 + OV-f32 + ILGPU + Silk.NET + ComputeSharp (exit = unexpected cells; diagnosed-honest rows reported, not counted; each leg swept 5× → median [min–max], see --rounds below)
dotnet run -c Release --project tests/Nivara.GpuProbe -- silk    # Silk.NET OpenCL leg alone (exit 0 = all three gates pass)
dotnet run -c Release --project tests/Nivara.GpuProbe -- smollm-quant --rounds 3  # end-to-end SmolLM synthetic-weights decode A/B: F32(None) vs INT8 vs INT4 (Silk/OpenCL)
dotnet run -c Release --project tests/Nivara.GpuProbe -- qwen-quant --rounds 3    # end-to-end Qwen 0.5B-shape synthetic-weights decode A/B: F32(None) vs INT8 vs INT4 (Silk/OpenCL)
dotnet run -c Release --project tests/Nivara.GpuProbe # default: l0 + run + dx12 + openvino + computesharp
```

Every `KernelGate` mode — `kernels`, `all`, the default chain, and the single-leg
`sycl` / `ov` / `ilgpu` / `computesharp` / `silk` / `dx12` modes — sweeps its legs
**5 times** with a rotating leg order and reports each timing cell as a
**median [min–max]** band, not a single sample (the repeated same-host profile of
#552/#553). Pass **`--rounds N`** to override the sweep count; the flag may appear
before or after the mode, so `-- kernels --rounds 1` takes one diagnostic sweep and
`-- --rounds 1 silk` is equivalent. A non-positive, non-numeric, or missing value
prints a usage line on stderr and exits **64** — a code kept distinct from a gate
run's exit code, which is the count of unexpected failed kernels. `l0` / `run` do
not route through `KernelGate` and ignore `--rounds`.

The ComputeSharp leg is **compile-gated to Windows hosts** (`WINDOWS`
symbol + conditioned package refs in the csproj): its source generator cannot
run on a non-Windows SDK (see [COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md) §1). On a
Linux/macOS build of the probe the `computesharp` mode, its `kernels` row, and
its default-mode chain are omitted (eight-way → seven-way) so the rest of the
probe still compiles there. The Silk.NET OpenCL leg is **not** gated this way —
`Silk.NET.OpenCL` is a managed binding with a loader for every RID, so it builds
and runs on Linux/macOS too where an OpenCL ICD is installed.

`kernels` (and `sycl`/`ov`/`ilgpu`/`computesharp`, which route through the same
harness) is the
**correctness gate**: the CPU leg (production Nivara kernels, see
`Kernels/CpuLeg.cs`) is the gold target, and each wired GPU leg's `dot16` /
`silu` / `gemv` output is gated against it with
`|leg − cpuNivara| ≤ 1e-6 + 1e-5·|cpuNivara|`. A leg may additionally declare a
**diagnosis** (`KernelDiagnosis`) for one of its kernels: every failing element
is then matched, in the half lattice, against a reference derived from the same
fixtures as the gold (never from the leg's own output — a leg cannot
self-certify). Elements within the diagnosis's half-ULP tolerance are
**diagnosed-honest**: reported in the row (`402 failed, 402 diagnosed-honest`),
not counted. Exit code = number of **unexpected** failed cells (never a miscode
— every cell is explicitly flagged). Measured on the Arc 140T the gate exits
**3** = 3 (SYCL UNBUILT baseline) + **0** unexpected: all 402 OV-bf16 silu
failures match the F16-elementwise reference within **2 half-ULP** — the
BF16-declared model is executed in F16 by the GPU plugin (the first diagnosed
row, [OPENVINO.md](OPENVINO.md) §3, #606). The pre-#606 host records: **Arc
140T = 405** = that 402 + 3, **Iris Xe = 9** = 3 (SYCL runner not built) + 3
(OV bf16: `openvino_c.dll` not installed) + 3 (OV f32: same) — the Iris Xe
exit is unchanged under the gate because its OV legs are unavailable, and a
diagnosis only applies to a leg that runs. The ILGPU (phase 4a) and ComputeSharp
(phase 4b) rows pass all three each on every host they ran on.

`run` is the real probe: it builds modules with `zeModuleCreate` (logs any
`zeModuleBuildLogGetString` output), launches kernels on a compute queue, and
**verifies results on the host**. Exit code is the number of *unexpected*
failures; expected driver-bug diagnostics are reported separately and do not
fail the run. After the five availability tests it runs the **kernel phase**: the
BF16 dot K=16 kernels (native + emul widen) and 576 per-element SiLU launches,
each gated against the production CPU kernels (`CpuLeg`).

**Kernel-phase verdict (this machine):** the L0 leg cannot pass these gates —
this driver's IGC miscompiles `OpFMul`(131) as `OpFSub`(130) and `OpFDiv`(132) as
`OpFMul`(131) in the OpenCL kernel model (proven exactly by the three single-op
evidence probes), so dot16 computes Σ(a−b) and silu computes x·(1+exp(−x)), both
**confirmed to the mirror formula** and counted as expected diagnostics, not
failures. The kernels are structurally valid; proof of correctness pivots to the
**oneAPI SYCL/DPC++ toolchain path** (kernels authored in SYCL and compiled by
`icpx`, so IGC consumes compiler-produced SPIR-V) — **proven** — and then to the
DX12 ([DX12.md](DX12.md)) and OpenVINO ([OPENVINO.md](OPENVINO.md)) legs, all gated below.

This mirrors the `tests/Nivara.SimdProbe` convention — a standalone,
run-manually console app, **not** part of the NUnit suite.

## What the probe proves (this machine, driver L0 API 1.15, SPIR-V max 1.0)

| gate | kernel | result |
|------|--------|--------|
| test 1 `add_parallel` | 256 work items (1-lane workgroups), each `OpAtomicIAdd`s its global id into a shared counter | **PASS** — counter = 32640 = Σ(0..255), verified exactly |
| test 2 `add_loop` | 1 work item, 1,000,000 serial fp32 adds in an OpPhi loop, `*c = acc` | **PASS** — c[0] = 1,000,000.0, min ≈ 5.03 ms → ≈ **0.20 GFADD/s** |
| test 3 `bf16_native` | BF16 → F32 via `OpConvertBF16ToFINTEL` (native, SPV_INTEL_bfloat16_conversion), 4 patterns × test values | **PASS** — widened f32 correct, **reloaded as BF16** equals the original `BFloat16` (exact, zero host widening) |
| test 4 `bf16_emul` | BF16 → F32 widen via `OpUConvert` + `<<16` (safe subset, no extension), same 4 patterns | **PASS** — same exact results + BF16 reload |
| test 5 `bf16_native_acc` | 1M-iteration `acc += widen(BF16)` loop in `OpPhi`, `OpConvertBF16ToFINTEL` inside the loop, L0→F32 accumulate | **PASS** — c[0] = 1,000,000.0, **exact** (f32 accumulation gate) |
| `dx12` | D3D12CreateDevice at FL 11_0→12_2, shader model via CheckFeatureSupport | **PASS** — Arc 140T reaches **FL 12_2 / SM 6.8** |
| **kernel phase** `bf16_fmul_probe` | single-op probe, exact inputs 1 OP 2, `OpFMul`(131) | **DIAG** — reads −1 (runs as OpFSub 130); miscompiled (expected driver bug) |
| **kernel phase** `bf16_fadd_probe` | single-op probe, `OpFAdd`(129), 1 OP 2 | **PASS** — reads 3, correct |
| **kernel phase** `bf16_fdiv_probe` | single-op probe, `OpFDiv`(132), 1 OP 2 | **DIAG** — reads 2 (runs as OpFMul 131); miscompiled (expected driver bug) |
| **kernel phase** `bf16_dot_k16_native`/`_emul` | straight-line K=16 BF16 dot, gated vs production CPU dot (gold target) | **DIAG** — reads 0.0380020142 = Σ(a−b) exactly (FMul→FSub miscode confirmed by mirror); gate FAILs as expected |
| **kernel phase** `bf16_silu` | 576 single-element BF16 SiLU, gated vs production sigmoid-multiply kernel | **DIAG** — all 576 read `x·(1+exp(−x))` (FDiv→FMul miscode confirmed by mirror), 0 unexpected → gate FAILs as expected |

All kernels round-trip host↔device memory through `zeMemAllocShared`, launch via
`zeCommandListAppendLaunchKernel + zeCommandQueueExecuteCommandLists +
zeCommandQueueSynchronize`, and results are marshaled back and compared with
exact expectations. This is real iGPU compute verified on the host.

## Verified driver findings

### Working constructs (SPIR-V 1.0, OpenCL kernel model)

- Kernel params of `ptr<CrossWorkgroup, T>` (both raw pointer and scalar args).
- Direct `OpLoad`/`OpStore` **through kernel-argument pointers** (`*c = *a + *b`).
- Constants, `OpFAdd`/`OpIAdd`/`OpULessThan`, compare-and-branch control flow.
- `BuiltIn.GlobalInvocationId` (Input storage-class variable + load + extract).
- **OpPhi value-flow loops** (header phis for counter + accumulator, `OpLoopMerge`
  + `OpBranchConditional`, continue block with `OpIAdd`) — the basis of `add_loop`.
- `OpAtomicIAdd` on a kernel-argument pointer when each work item is its **own
  1-lane workgroup** (compile the atomic as simd1 and every lane lands).
- **`BFloat16` ↔ `f32` round-trip** via `OpConvertBF16ToFINTEL` (capability 6115):
  IGC honors the extension; BF16 passes through to `f32` losslessly, the widened
  `f32`'s upper half maps back to the original `BFloat16` exactly — proven native
  via `.NET 11 BFloat16` in/out, zero host widening.

### Broken constructs on this driver build (IGC OpenCL frontend) — `[FAIL]` diagnostics

These are **driver bugs at the IGC level**, reproducible with minimal hand-authored
SPIR-V and confirmed via a step-by-step bisection (`run` prints all 17 variants):

1. **Any access-chain opcode** (`OpAccessChain` 65, `OpInBoundsAccessChain` 66,
   `OpPtrAccessChain` 67) → `IGC: Internal Compiler Error: Access violation`,
   regardless of index type (u32/i32/u64), base pointer (param/global), or
   `Restrict`/`NoAlias` decorations. This is the same Intel IGC bug class as
   IGCIT #1144 (Blender AV on Arc B580), so it cannot be fixed from the SPIR-V
   side — only a driver update changes this. It rules out indexed memory access
   (`c[i] = a[i] + b[i]`) entirely on this build.
2. **Private storage-class `OpVariable`s** → linker error
   `undefined reference to `gVar``. Worked around with OpPhi value flow (no
   variables at all).
3. **Generic-pointer kernel args** (`ptr<Generic,...>`) → clean validation
   error (`GenericPointers are not allowed as kernel argument storage class!`);
   rejected, not a crash.
4. **Fat `LocalSize` (8/16-vectorized) atomics drop the upper half of each
   SIMD vector.** With `LocalSize ≥ 8` the driver's atomic codegen only lands
   the low half of the vectorized `OpAtomicIAdd`, deterministically
   (`LocalSize 256` gives 15808 instead of 32640; the missing amount is exactly
   `Σ lanes with (lane % 16) ≥ 8`). One-lane workgroups avoid the
   vectorization and pass exactly.
5. **`OpFMul`(131) executes as `OpFSub`(130) and `OpFDiv`(132) executes as
   `OpFMul`(131)** — a deterministic, opcode-specific IGC miscompile in the
   OpenCL kernel model for hand-authored SPIR-V. Proven by exact-input single-op
   binop probes: BF16 1.0 and 2.0 widened, `OpFMul` reads −1 (i.e. 1−2),
   `OpFDiv` reads 2 (i.e. 1×2); `OpFAdd` and `OpenCL.std exp` both correct.
   All 576 SiLU elements read `x·(1+exp(−x))` (the FDiv→FMul mapped form),
   and the dot16 kernels read Σ(a−b) instead of the dot — both confirmed
   numerically against in-place CPU mirrors. Dot16/SiLU kernels are structurally
   valid; the failure is fully on the driver side. Does not affect the
   SYCL/oneAPI toolchain path (llama.cpp SYCL backend runs on Arrow Lake Arc
   iGPUs via the same IGC, confirming toolchain-produced SPIR-V mul/div works).

The probe's `[test 1]` sweep documents bug #4 (localSize × groups matrix, all
`simd8`/`simd16` shapes fail); the (1, 256) config is the pass gate.
Bisection variants documenting #1/#2/#3 are reported as **expected
driver-bug diagnostics** (15 on this machine) and do not fail the run.
Bug #5 is proven by the kernel-phase binop evidence probes; the dot16/SiLU gate
failures it causes are likewise expected diagnostics (mirror-confirmed).

### SPIR-V language ceiling

The driver reports **SPIR-V max 1.0**; loading a 1.2 header hangs `zeModuleCreate`
(observed). All kernels are emitted as 1.0. The NPU (`Intel(R) AI Boost`,
DDI driver[1], API 1.14) exposes **no SPIR-V support at all** (`spirvVersionSupported
= 0`) and cannot run these kernels.

### DX12 — the IGC-bypass side-path (now compute-proven, not just enumerated)

The Arc 140T iGPU creates a D3D12 device at **feature level 12_2** with **shader
model 6.8** (`D3d12Check.cs`, pure P/Invoke against inbox `dxgi.dll`/`d3d12.dll`).
The DX12 **compute** leg (`D3d12/D3d12Compute.cs` + `D3d12/GemvKernels.cs`) is a
hand-rolled HLSL→DXBC `cs_5_1` path: P/Invoke + vtable dispatch (no D3D12.NET /
ComputeSharp / TerraFX), compiling in-process with `d3dcompiler_47.dll`, root
signature with two descriptor tables (SRV t0 / UAV u0), SHADER_VISIBLE
CBV_SRV_UAV heap, UPLOAD→DEFAULT(→COPY_SOURCE)→READBACK buffers, fence+event
wait per iteration, 1 warmup + 3 timed best-of-3 — the same methodology as the
SYCL leg. This bypasses the buggy IGC OpenCL/SPIR-V frontend entirely (HLSL →
DXBC/DXIL → the driver's compute pipeline), so real GEMM/attention kernels are
expressible while the Level Zero access-chain ICE (bug #1 above) remains
unfixed on this driver. The `kernels` mode runs the **eight-way** CPU·SYCL·DX12·
OV·ILGPU·Silk.NET·ComputeSharp gate table with a per-GPU-leg timing column; full workflow notes in
[DX12.md](DX12.md).

### Kernel binary export (follow-up)

The iGPU driver advertises `ZE_extension_kernel_binary_exp` (export the compiled
native binary), `ZE_extension_float_atomics`, `ZE_extension_bfloat16_conversions`
(BF16 → the BF16 inference story), `ZE_extension_kernel_max_group_size_properties`,
and `ZEX_intel_experimental_queue_copy_operations_offload_hint`. None are used by
this probe — the hand-authored SPIR-V is the source of truth.

## Why hand-authored SPIR-V?

No compiler toolchain was available on this machine at probe start (no `clang`,
no SPIR-V tools), so every kernel is written word-by-word by `SpvKernels.cs`
against the `spirv.core.grammar.json` opcode tables. Correctness was validated by
a local Python disassembler (`spvdis.py`) — the key SPIR-V encoding lesson:
results are emitted **result-first** by intuition but the format is
`(opcode) (word-count) (result-type) (result-id) <operands>`, i.e. the result
type precedes the result id (this was the first bug found). The dump loop (`spv`
mode) writes `.spv` files for external validation.

That hand-authoring exercise is what isolated **bug #5** (FMul/FDiv miscompile):
a compiler could never be blamed for such a finding, and no hand-written bytecode
could have "worked" around it. The probe's conclusion is therefore to *stop*
hand-authoring kernels and use the oneAPI toolchain — the hand-written path
served its purpose (proving the runtime harness + documenting the driver
landmines) and now steps aside.

## oneAPI SYCL/DPC++ leg (commit 5 — the pivot, proven)

`Sycl/sycl_runner.cpp` is a DPC++ runner with the three production-shape kernels
(bf16→f32 emul-widen `uint16 << 16` on device, exactly like the L0 leg):
`dot16` (single task, serial K=16 f32 accumulate), `gemv` (one work-item per
output row, serial K=576 — real indexed memory, which L0 couldn't do), `silu`
(per-element, `x / (1 + exp(−x))`). Raw BF16 fixture bytes in → raw f32
results out; builds with `icpx -fsycl -O2` (`Sycl/build.cmd` sources VS 2022
Build Tools `VsDevCmd` for the MSVC host tools, then oneAPI `setvars`).

The kernel is the production toolchain shape llama.cpp's SYCL backend uses
(SYCL runtime on Level Zero underneath), so this answers the decisive question
commit 4 left open: **does IGC execute BF16 FP mul/div correctly on
toolchain-produced bytecode? — Yes.**

| kernel | gate vs CpuLeg (production Nivara) | worst | result |
|---|---|---|---|
| `dot16` (K=16) | `\|leg − cpu\| ≤ 1e-6 + 1e-5·\|cpu\|` | **0.0 ULP** (bit-exact) | PASS |
| `silu` (576) | tolerance gate per element | 4.0 ULP | PASS (576/576) |
| `gemv` (1536×576) | tolerance gate per row | 14 336 ULP @ row 1508 (`\|diff\| = 1.6e-9`, near-zero ref row) | PASS (1536/1536) |

Note on the gemv "worst ULP" figure: it is the *worst relative* row — after
cancellation some rows land near zero where an f32 ULP is ~1.9e-9, so a perfectly
good row reads thousands of ULP while sitting far inside the `1e-6` absolute
gate bound (`\|diff\| = 1.63e-9` on the worst row). The threshold row used for
diagnostics, not pass/fail.

Load path decision (recorded): commit 5 ships the **SYCL-runtime shim** path —
`SyclLeg.cs` spawns `run.cmd` (sources `setvars` so `sycl8.dll`/`ur_loader.dll`
resolve; a direct spawn fails `STATUS_DLL_NOT_FOUND`), gates all three kernels
against `CpuLeg`, and exits nonzero on any real failure. The alternative
(extract compiler-produced SPIR-V and load through the probe's `zeModuleCreate`
harness) is a follow-up for the `kernels` gate mode; the SPIR-V 1.0 ceiling
noted below may force native-image loading — the runtime shim is the safe
default because it also exercises the production UR adapter path end-to-end.

### Performance (commit 7 — kernel-only, steady-state)

The `kernels` mode now prints a per-kernel timing table: CPU times come from
`CpuLeg.ComputeLeg` (warmed once to pay JIT, then timed via `Stopwatch`);
SYCL times come from the runner's own `std::chrono` best-of-3 `submit→wait`
(`TIME` lines in `sycl_runner`), excluding process/queue setup. Measured on
the Arc 140T (driver 1.15.37858). **The figures live in the consolidated
side-by-side table above** — the reading: `dot16` is launch-bound, `silu` and
`gemv` are the real SmolLM decode shapes and both are decisive GPU wins (gemv
~23× on this leg). The ~50 ms subprocess launch per kernel is not included — a
production native `.dll` with a long-lived queue eliminates it entirely. Full
notes in [SYCL.md](SYCL.md); the DX12 workflow lives in [DX12.md](DX12.md);
the L0/hand-authored-SPIR-V verdict and safe subset live in [SPIRV.md](SPIRV.md).
Together these seven case-study docs — [SPIRV.md](SPIRV.md) · [SYCL.md](SYCL.md) ·
[DX12.md](DX12.md) · [OPENVINO.md](OPENVINO.md) · [ILGPU.md](ILGPU.md) · [COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md) — are Nivara's GPU-backend
decision records.

## DX12 compute leg (commit 8 — hand-rolled, proven)

`D3d12/D3d12Compute.cs` is a standalone hand-rolled DX12 compute path — no
bindings, no ComputeSharp/TerraFX, no `#if WINDOWS` — just `DllImport` +
vtable dispatch against inbox `d3d12.dll`/`dxgi.dll`/`d3dcompiler_47.dll`
(all struct layouts, GUIDs, enum values and vtable slots taken from the SDK
header `10.0.26100.0\um\d3d12.h`; `ValidateLayouts()` asserts `Marshal.SizeOf`
== C sizes before running). BF16 fixtures are packed 2-per-`uint` (even
element in the HIGH half, odd in the LOW) and widened in-shader by
`Widen(packed, element)`; each kernel gets its inputs concatenated into one
`StructuredBuffer<uint>` SRV and writes a `RWStructuredBuffer<uint>` UAV. The
leg runs `dx12` CLI mode through the same `KernelGate` harness (CPU gold
first, then the DX12 leg, timing table).

| kernel | gate vs CpuLeg (production Nivara) | worst | result |
|---|---|---|---|
| `dot16` (K=16) | `\|leg − cpu\| ≤ 1e-6 + 1e-5·\|cpu\|` | **0.0 ULP** (bit-exact) | PASS |
| `silu` (576) | tolerance gate per element | 4.0 ULP | PASS (576/576) |
| `gemv` (1536×576) | tolerance gate per row | 14 336 ULP @ row 1508 (`\|diff\| = 1.6e-9`, near-zero ref row) | PASS (1536/1536) |

Same gemv worst-ULP caveat as SYCL: the diagnostic row lands near zero where an
f32 ULP is tiny, far inside the `1e-6` absolute gate.

### Performance (Arc 140T, driver 1.15.37858; best-of-3 per run, best observed across runs)

**The figures live in the consolidated side-by-side table above.**

Reading: same profile as SYCL — tiny kernels drown in per-dispatch overhead
(PSO+wall clock), while the real SmolLM decode shape (`gemv`) is a decisive
GPU win approaching the SYCL figure (the gap is the per-iteration
copy/transition overhead of the probe's one-shot-transient-buffer design;
a production `src/Nivara.Gpu` would keep persistent buffers). Descriptor-handle
structs return through a **hidden pointer**, not RAX — `GetCpu/GpuDescriptorHandleForHeapStart`
take an `out` slot (the first ABI bug this leg hit, fixed after a heap-vtable crash).

## OpenVINO leg (phase 3 — first-party, proven)

`OpenVino/` is a pure P/Invoke leg against the pip-installed `openvino_c.dll`
(the official Intel wheel `pip install openvino==2026.2.1`; no NuGet — no
official runtime package exists, only rejected third-party repacks). The runtime
dir is discovered at runtime (`NIVARA_OPENVINO_DIR` env > python-package probe >
documented `site-packages\openvino\libs` default) and loaded with
`LOAD_WITH_ALTERED_SEARCH_PATH` so `openvino.dll` + plugins + TBB resolve. All
C-API entry points are `GetProcAddress`-by-name `Cdecl` delegates; struct/enum
constants come from the pinned release's `openvino.h` (the DX12 lesson — never
from memory).

`OvIrModels.cs` hand-emits the three kernels as dependency-free IR v11 XML +
raw-BF16 `.bin` (dot16 = `MatMul[1,16]·[16,1]`, silu = `Sigmoid` then `Multiply`
over 576, gemv = `MatMul[1536,576]·[576]`), each with a `ConvertToF32` + `Result`
tail so the plugin hands back F32 tensors for exact gating. The leg compiles on
explicit device `"GPU"` (never `AUTO`), **asserts the read-back
`EXECUTION_DEVICES` contains `GPU`** (observed `GPU.0`), and runs two precision
configs: the **bf16 row** (BF16-declared IR, compiled with *no*
`INFERENCE_PRECISION_HINT` — `=BF16` is a CPU-only token the GPU plugin rejects;
it resolves internally to F16) and the **f32 row** (F32-declared IR + mandatory
`INFERENCE_PRECISION_HINT=f32`, else the plugin silently FXs to F16). A fresh
temp `CACHE_DIR` is used per (config, run) — a reused one across configs crashed
the process (0xC0000005).

Gates vs the production Nivara CPU kernels:

| config | kernel | gate | result |
|---|---|---|---|
| `bf16` | `dot16` | `\|leg − cpu\| ≤ 1e-6 + 1e-5·\|cpu\|` | **PASS — 0.0 ULP (bit-exact)** |
| `bf16` | `silu` (576) | tolerance gate per element + F16 diagnosis | **honest FAIL, diagnosed** — 402/576, 402/402 within **2 half-ULP** of the F16 mirror → **0 unexpected**; F16-elementwise sigmoid/multiply on a BF16-declared model (~1.25e-5 @ 0.014 vs the f32 gold). Precision finding, not a miscode ([OPENVINO.md](OPENVINO.md) §3) |
| `bf16` | `gemv` (1536×576) | tolerance gate per row | **PASS** — 1536/1536 (F32-accumulated) |
| `f32` | `dot16` | tolerance | **PASS — 0.0 ULP (bit-exact)** |
| `f32` | `silu` (576) | tolerance | **PASS** — 576/576, worst 4.0 ULP |
| `f32` | `gemv` (1536×576) | tolerance | **PASS** — 1536/1536 |

Readings: the tuned GPU plugin does **not** carry the hand-authored SPIR-V bug
class (no FMul/FDiv miscompile, no access-chain ICE); the f32 config is the
direct-IGC-class correctness proof and passes everything. The bf16 row keeps
the F32-tier matmul win (reductions accumulate in F32) while honestly surfacing
the F16-tier elementwise silu rounding. Timings live in the consolidated
side-by-side table above.

gemv — the dominating SmolLM decode shape — runs ~14–21× the CPU on the OV
plugin on the Arc host (bf16 114.0 µs vs CPU 2348.9; f32 164.2) with zero
compiler and zero packages; OpenVINO does not run on the Iris Xe leg, so these
figures are Arc-only. Full notes in [OPENVINO.md](OPENVINO.md).

## ILGPU leg (phase 4a — pure-managed C#→OpenCL JIT, proven)

`Ilgpu/` is the probe's **first NuGet-based backend** (issue #431): `ILGPU 1.5.3`
+ `ILGPU.Algorithms 1.5.3` (NCSA, pure managed) JIT-compile ordinary C# static
methods to OpenCL C, executed on the Arc 140T iGPU through the in-box
`OpenCL.dll` ICD + Intel driver — no SDK, no toolchain, no native install. Kernels
are implicitly-grouped `Index1D` methods over the same packed-2-per-uint BF16
transport as DX12 (in-shader widen via `Interop.IntAsFloat`, silu via
`XMath.Exp` — the OpenCL `exp` intrinsic; core ILGPU has no exp, hence the
Algorithms package). The context is OpenCL-only (`builder.OpenCL()`), the device
is selected by `CL_DEVICE_TYPE_GPU` + Intel vendor, and the leg **asserts the GPU
type — a CPU fallback is impossible** (unreachable ⇒ UNBUILT row, never a run on
CPU). Setup (accelerator creation + first sync ~9 ms; per-kernel JIT ~1.3–3.8 ms) is timed
separately from steady state (1 warmup + best-of-25 synchronized dispatches,
persistent buffers — the OpenVINO methodology).

Gates vs the production Nivara CPU kernels:

| kernel | gate vs CpuLeg (production Nivara) | worst | result |
|---|---|---|---|
| `dot16` (K=16) | `\|leg − cpu\| ≤ 1e-6 + 1e-5·\|cpu\|` | **0.0 ULP** (bit-exact) | PASS — 11.4 µs (Arc median) |
| `silu` (576) | tolerance gate per element | 4.0 ULP | PASS (576/576) — 8.6 µs (Arc median); ties Silk.NET on both hosts (two-host table above) |
| `gemv` (1536×576) | tolerance gate per row | 14 336 ULP @ row 1508 (`\|diff\| = 1.6e-9`, near-zero ref row) | PASS (1536/1536) — 144.2 µs (Arc median) |

Same gemv worst-ULP caveat as the other legs (diagnostic row near zero, far
inside the `1e-6` absolute gate). **IGC verdict: PASS** — ILGPU-generated OpenCL
C is handled correctly by the same frontend that mangles hand-authored SPIR-V
([SPIRV.md](SPIRV.md) §3), matching the SYCL finding: *compiler*-produced code is what
IGC runs right. Orderings live in the two-host tables above — the Arc medians
are repeated in this section's gate rows. On both hosts ILGPU ties Silk.NET at
the top of the small kernels (`dot16` / `silu`) and is disjointly slower than it
on `gemv` (`Silk.NET < ILGPU` holds on both), while its `gemv` rank against DX12
flips between hosts — device-dependent. The old single-session figures are
superseded by the #552/#553 profiles. Native BF16 kernel types don't exist in
ILGPU 1.5.3 (upstream PR #1221 open), so the packed-widen path is the primary
one — byte-identical to DX12. Full notes in [ILGPU.md](ILGPU.md).

## ComputeSharp leg (phase 4b — managed C#→HLSL→DXIL/D3D12 JIT, proven)

`ComputeSharp/` is the probe's **second NuGet-based backend** (issue #432):
`ComputeSharp 3.2.0` + `ComputeSharp.Dxc 3.2.0` (MIT, pure managed) where the
kernel *source* is ordinary C# — `readonly partial struct`s implementing
`IComputeShader` with `[ThreadGroupSize]`/`[GeneratedComputeShaderDescriptor]`,
lowered to HLSL (SM 6.x) by a source generator, compiled in-process to **DXIL**
via the **DXC binaries bundled inside `ComputeSharp.Dxc`** (no external compiler
or toolchain), and dispatched on the Arc 140T iGPU through D3D12 — the managed
story the hand-rolled DX12 leg predicted. The leg selects
`GraphicsDevice.GetDefault()` (hardware first, WARP last), **asserts
`IsHardwareAccelerated`** — WARP would mean an honest UNBUILT row, never a CPU
run — and reuses persistent packed-BF16 buffers across all timing passes.
`device.For(...)` is one full submit+wait round-trip (the compute context
executes the command list and waits), matching the ILGPU `Synchronize` idiom;
per-kernel first-dispatch DXC compile cost is split from steady state (1 warmup
+ best-of-25).

Gates vs the production Nivara CPU kernels:

| kernel | gate vs CpuLeg (production Nivara) | worst | result |
|---|---|---|---|
| `dot16` (K=16) | `\|leg − cpu\| ≤ 1e-6 + 1e-5·\|cpu\|` | **0.0 ULP** (bit-exact) | PASS |
| `silu` (576) | tolerance gate per element | 4.0 ULP | PASS (576/576) |
| `gemv` (1536×576) | tolerance gate per row | 14 336 ULP @ row 1508 (`\|diff\| = 1.6e-9`, near-zero ref row; Iris Xe 12 288 ULP, `\|diff\| = 1.4e-9`) | PASS (1536/1536) |

Same gemv worst-ULP caveat as the other legs (diagnostic row near zero, far
inside the `1e-6` absolute gate). **D3D12 verdict: PASS** — ComputeSharp's
source-generated HLSL, compiled to DXIL by its bundled DXC, is handled correctly
by the Arc 140T's D3D12 driver (FL 12_2 / SM 6.8) for all three production
shapes, matching the hand-rolled `cs_5_1` DXBC leg. Another evidence point that
*compiler-produced bytecode* — SYCL SPIR-V, ILGPU OpenCL C, or ComputeSharp
DXIL — is what the driver runs right, in contrast to hand-authored SPIR-V.
BF16 rides the same packed-2-per-uint transport as DX12/ILGPU (in-shader expand
via `Hlsl.AsFloat`, the managed `asfloat`). The leg is validated on **two
machines** — this doc's Arc 140T host and an Intel Iris Xe iGPU (D3D12): 3/3
gates PASS on each, no CPU fallback. The steady-state figures live in the
two-host tables (Arc medians 65.9 / 68.0 / 157.5; Iris Xe 146.1 / 134.6 /
574.0), replacing this section's earlier non-Arc-140T single measurement. On
both hosts ComputeSharp is disjointly slower than Silk.NET and ILGPU on the
small kernels and slower than Silk.NET on `gemv`; its small-kernel rank against
DX12 is host-dependent (ComputeSharp < DX12 on the Arc, a tie on the Iris Xe),
while `ComputeSharp < DX12` on `gemv` holds on both. Full notes in
[COMPUTESHARP.md](COMPUTESHARP.md) · [SILK.md](SILK.md).

## Level Zero P/Invoke surface

Structs, constants, and proc addresses are taken only from the official
`ze_api_v1282.h` (API target 1.28 layout) — see `LevelZero/L0Native.cs` for the
hand-verified constant/layout values (`ST_MODULE_DESC = 0x1b`,
`MODULE_FORMAT_IL_SPIRV = 0`, `ZeModuleDesc` layout, etc.). The loader resolves
entry points by name from `ze_loader.dll`.

## Files

- `Program.cs` — CLI dispatch (`list` / `run` / `spv` / `ocl` / `l0` / `dx12` /
  `sycl` / `ov` / `ilgpu` / `computesharp` / `kernels` / `all`) and the
  `--rounds N` sweep-count flag (default 5; any position; usage error = exit 64).
- `Kernels/KernelFixtures.cs` — SmolLM-shaped BF16 fixtures + shared native
  write-BF16 / read-f32 helpers.
- `Kernels/LegResults.cs` — one leg's results over the fixture set
  (`dot16` / `silu` / `gemv`), produced by every leg for the gate, plus
  per-kernel wall time in µs for the timing table.
- `Kernels/KernelGate.cs` — the multi-leg correctness gate harness: CPU gold +
  every wired GPU leg, per-kernel gate rows with worst-ULP diagnostics, and a
  CPU-vs-GPU timing table (µs); exit code = failed cells. `kernels` CLI mode
  runs it eight-way (SYCL + DX12 + OV-bf16 + OV-f32 + ILGPU + Silk.NET +
  ComputeSharp; SYCL row prints UNBUILT on this machine).
- `Kernels/CpuLeg.cs` — **the production-kernel CPU leg (gold target)** for the
  gate: dot/GEMV via `LlamaFusedKernels.MatMulTransposedB<float>`
  (aRows=1 → the allocation-free BLAS2 GEMV path the fused Llama head runs),
  SiLU via `Activation.Silu` (`GradKernels.Silu`, sigmoid-then-multiply), all
  consumed read-only through public API, plus `ComputeLeg` over the full
  fixtures (per-kernel `Stopwatch` timings). Carries the gate helpers
  (`WithinTolerance`, `UlpDistance`, `GateAbs`/`GateRel`). Replaces the deleted
  double-precision `GoldenReferences.cs` — no hand-rolled or double oracle exists.
- `LevelZero/L0Probe.cs` — enumeration: drivers, API versions, extensions, devices
  (type, PCI id, EU topology, clocks), module caps (SPIR-V version, fp16/fp32/fp64
  flags, DP4A), queue groups.
- `LevelZero/L0Run.cs` — the execution probe: module build, kernel create, shared
  memory buffers, launch, sync, **host verification**, timing loop, and the
  failure/diagnostic accounting. Runs tests 1–5, the IGC bisection, the
  kernel-phase evidence probes (binop FP-op mappings), and the dot16/SiLU gates
  vs `CpuLeg`.
- `LevelZero/SpvKernels.cs` — the hand-authored SPIR-V writer plus all kernels
  (`add_parallel`, `add_loop`, `bf16_native`, `bf16_emul`, `bf16_native_acc`,
  `bf16_dot_k16_native`/`_emul`, `bf16_silu`, `bf16_fmul/fadd/fdiv_probe`
  evidence) and the 17-variant IGC bisection set.
- `LevelZero/SpvDump.cs` — dumps modules to `%TEMP%\opencode\spv`.
- `D3d12Check.cs` — D3D12 availability probe: DXGI adapter enumeration,
  `D3D12CreateDevice` at FL 11_0..12_2, shader model via `CheckFeatureSupport`
  (feature-validated: a bogus feature value is rejected with E_INVALIDARG to
  prove the call is live). Shared P/Invoke helpers: `Vtable<T>` (vtable-slot
  dispatch), `Release`, `CreateFactory`, `TryCreateDevice`.
- `D3d12/D3d12Compute.cs` — the hand-rolled DX12 compute leg: full pipeline
  (layout validation → device → queue/allocator/list/fence/root-signature/heap
  → per-kernel D3DCompile + PSO + UPLOAD/DEFAULT/READBACK buffers + SRV/UAV
  views → 1 warmup + 3 timed dispatch passes → readback f32 → `LegResults`).
  All vtable slots/GUIDs/structs taken from the SDK header, with runtime
  identity self-checks on the descriptor heap.
- `D3d12/GemvKernels.cs` — HLSL `cs_5_1` source builders for the three kernels
  (`dot16`, `silu` = `x/(1+exp(−x))`, `gemv`), the in-shader `Widen(packed,
  element)` BF16→f32 unpack, and the host-side `PackBf16` 2-per-uint packing.
- `LevelZero/OclProbe.cs` — OpenCL loader diagnostic (dead end: an OpenCL ICD
  dispatch path is not pursued; kept only for the Intel-export function discovery).
- `Sycl/sycl_runner.cpp` — DPC++ runner: `dot16`/`gemv`/`silu` kernels
  (`sycl::queue` + USM, device-side `uint16 << 16` BF16→f32 emul-widen), raw
  BF16 in → raw f32 out; prints `TIME <mode> = X us` (best-of-3 `submit→wait`,
  post-JIT steady state). Built by `Sycl/build.cmd` (`icpx -fsycl -O2`, sources
  VsDevCmd + oneAPI setvars).
- `Sycl/build.cmd` / `Sycl/run.cmd` — build entry point; launcher that sources
  oneAPI `setvars` so the child process resolves `sycl8.dll`/`ur_loader.dll`
  (a direct spawn dies with `STATUS_DLL_NOT_FOUND`).
- `Sycl/SyclLeg.cs` — the .NET SYCL leg (transport only): writes the fixtures,
  spawns `run.cmd`, reads the f32 outputs + `TIME` lines, returns a `LegResults`
  with per-kernel timings. Gating lives in `KernelGate`, not here.
- `Sycl/.gitignore` — keeps `sycl_runner.exe` / LLVM objects out of git.
- `OpenVino/OpenVinoRunner.cs` — runtime-dir discovery (env > python probe >
  pip default) + `LoadLibraryEx` altered-search-path load + `GetProc<T>`.
- `OpenVino/OpenVinoNative.cs` — the `openvino_c.dll` C-API surface: core
  create/properties/read/compile, compiled-model property read-back, infer
  request + tensor lifecycle, element-type/shape helpers, `ov_get_last_err_msg`
  wired into every status check.
- `OpenVino/OvIrModels.cs` — dependency-free IR v11 XML + raw-BF16 `.bin`
  writers for `dot16` / `silu` / `gemv`, `bool bf16` flavor param (BF16-declared
  vs F32-declared), fixed `ConvertToF32`+`Result` tails.
- `OpenVino/OpenVinoLeg.cs` — the dual-config leg: `RunBf16` (no precision hint;
  plugin resolves F16) and `RunF32` (mandatory `INFERENCE_PRECISION_HINT=f32`),
  each compiling on `"GPU"`, asserting `EXECUTION_DEVICES` contains `GPU`, fresh
  `CACHE_DIR` per (config, run), 1 warmup + best-of-25 timed infers.
- `OpenVino/Availability.cs` — `ov` mode banner: runtime version +
  `FULL_DEVICE_NAME` read-back.
- `Ilgpu/IlgpuKernels.cs` — the three production kernels as ILGPU device methods
  (implicitly-grouped `Index1D`, bounds-checked for padded grids), in-shader
  `Widen` via `Interop.IntAsFloat`, silu via `XMath.Exp` (ILGPU.Algorithms).
- `Ilgpu/IlgpuLeg.cs` — the phase-4a leg runner: OpenCL-only O2 context,
  Intel-GPU `CL_DEVICE_TYPE_GPU` device select + assert (no CPU fallback),
  persistent packed-BF16 buffers, `LoadAutoGroupedKernel` launchers, setup/JIT vs
  best-of-25 steady-state split, `LegResults`.
- `Ilgpu/Availability.cs` — `ilgpu` mode banner: OpenCL devices + chosen
  accelerator.
- `ComputeSharp/ComputeSharpKernels.cs` — the three production kernels as
  ComputeSharp shaders (readonly `partial struct`s implementing
  `IComputeShader`, `[ThreadGroupSize]` + `[GeneratedComputeShaderDescriptor]`,
  source-gen HLSL → DXIL): dot16 1×1×1, silu/gemv 256×1×1, in-shader `Widen`
  via `Hlsl.AsFloat`, silu via `Hlsl.Exp`.
- `ComputeSharp/ComputeSharpLeg.cs` — the phase-4b leg runner:
  `GraphicsDevice.GetDefault()` (hardware device asserted — WARP = honest
  UNBUILT row, never CPU), persistent packed-BF16 `ReadOnlyBuffer<uint>` +
  `ReadWriteBuffer<float>`, `device.For(...)` synchronous dispatches, DXC-first
  dispatch vs best-of-25 steady-state split, `LegResults`.
- `ComputeSharp/Availability.cs` — `computesharp` mode banner: default D3D12
  device + hardware-acceleration status.

## Recommendations

- **BF16 compute model is proven end-to-end on the SYCL leg**: `.NET 11 BFloat16`
  in/out, GPU in the middle, `f32` accumulation (the hardware's native model — Xe2
  DPAS also accumulates BF16 products in `f32`), zero host widening. `dot16` is
  bit-exact against the production CPU kernel and the full 1536×576 GEMV and 576
  SiLU gates pass inside the tolerance bound.
- **OpenVINO is the lowest-infrastructure proven path (phase 3)**: pip install +
  pure P/Invoke, no compiler, no subprocess, no packages. dot16 bit-exact, gemv
  ~14–21× CPU on the Arc (bf16 114.0 vs CPU 2348.9; f32 164.2 — no OV runtime on
  the Iris Xe leg, so Arc-only); the bf16 row's silu honestly reports
  F16-elementwise rounding (precision, not correctness — the f32 row passes all
  gates). Live candidate for a managed `src/Nivara.Gpu`.
- **ILGPU is the managed-JIT proven path (phase 4a)**: NuGet-only install,
  kernels in plain C#, in-box OpenCL ICD. All three gates PASS on the real iGPU
  (no CPU fallback). It ties Silk.NET at the top of the GPU legs on the small
  kernels on both hosts (silu ~4× CPU on the Arc; on the Iris Xe the CPU is
  faster than every GPU leg on silu — not a GPU win there), and Silk.NET is
  disjointly faster on `gemv` on both hosts. The IGC question is answered —
  ILGPU-generated OpenCL C runs correctly. A naive one-thread-per-row gemv is
  still a decisive GPU win over the CPU on both hosts; on the Arc it ties
  OpenVINO's tuned gemm (band overlap) rather than trailing it. A tiled gemv is
  the next lever for a `src/Nivara.Gpu` promotion decision.
- **ComputeSharp is the managed-D3D12 proven path (phase 4b)**: NuGet-only
  install with the DXIL compiler bundled (`ComputeSharp.Dxc`), kernels written
  as ordinary C# structs, all three gates PASS on the real iGPU (no CPU
  fallback; WARP rejected). It is the natural ergonomic backbone for a managed
  `src/Nivara.Gpu`: the same `d3d12.dll`/`dxgi.dll` surface the hand-rolled DX12
  leg proved, without the vtable/descriptor/heap plumbing — and it sidesteps the
  IGC OpenCL/SPIR-V frontend entirely (DXIL path).
- **Hand-authored SPIR-V on this driver is a dead end for real math** (bug #5):
  the L0 leg cannot perform FP multiply or divide at all, so no dot/GEMV/SiLU is
  expressible through hand-written bytecode. Documented as the authoritative
  verdict of this probe phase; **kernel authoring has pivoted to the oneAPI
  SYCL/DPC++ toolchain and is proven correct** — `icpx`-compiled DPC++ kernels
  (the same stack llama.cpp's SYCL backend uses on Arrow Lake Arc iGPUs) gate
  PASS against the production Nivara kernels while running through the real SYCL
  runtime on Level Zero. Whether a real `src/Nivara.Gpu` should ride the SYCL
  runtime or load compiler-produced native images through the probe's L0 harness
  is a promotion decision for later; both paths are now live options.
- **DX12 is a proven second compiler-backed path (commit 8)**: the Arc 140T
  reaches FL 12_2 + SM 6.8, and the hand-rolled HLSL→DXIL→PSO pipeline gates all
  three kernels PASS against the production Nivara kernels with zero external
  tooling (in-process `d3dcompiler_47`). Readies the option of a managed-native
  GPU backend (HLSL kernels + P/Invoke bindings) without the oneAPI subprocess.
- **Level Zero working subset** (for reference probes only): no access chains (no
  scatter/gather), no private variables, direct loads/stores through args only,
  OpPhi loops for iteration, 1-lane workgroup atomics for aggregation.
- Re-test these kernel shapes after any Intel driver update: both the GEP
  access-chain ICE (bug #1) and the FP-opcode miscompile (bug #5) are
  version-fixed upstream (IGCIT). `run` bisects the whole surface in seconds, so
  a driver bump can be revalidated cheaply.
- The NPU (second L0 driver) is out of scope for SPIR-V compute — it exposes no
  SPIR-V; the graph-based NPU extensions (`ZE_extension_graph*`) would be the
  only path there, if pursued at all.

## CLBlast probe (`clblast` mode)

Standalone probe (no `Nivara.Silk`, no `Silk.NET.OpenCL` types): raw P/Invoke to the system OpenCL ICD loader (`OpenCL.dll`) for device/context/queue/buffer discovery, and raw P/Invoke to `clblast.dll` for BLAS calls. It runs S/D GEMM and S/D GEMV, including transposed-B GEMM (`B` stored `[n,k]`, `ldb=k`) and the single-row GEMV orientation (`n` = outputs, `k` = inputs). A result that matches the non-transposed reference is a layout-mismatch failure. It also times one-thread OpenBLAS on those shapes. Correctness is a full max-abs versus a CPU reference, including the large shapes. Cold and steady timings are printed separately. One extra sgemm is timed after `CLBlastClearCache` so the in-process kernel cache is not confused with the OpenCL driver disk cache.

After the raw cases, the same command prints four lines per float probe GEMM and GEMV shape from `NivaraBlas.UseClBlast`: resident (`Gemm`/`Gemv` plus `Queue.Finish`, upload excluded), round-trip (that call plus `CopyToDevice` and `CopyToHost`), host-span OpenBLAS (`threadCount=1`, `openBlasThreads=1`), and the managed path after `UseManaged`. Cold and steady are separate. The 2026-12-25 record does not show a resident benefit over both host-span and managed. Double stays a `-2044` skip in the raw section, not a float conversion.

- **Run:** `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast [--rounds N]`
- **Process-first cold:** `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-cold`. A separate process. No smoke cases and no raw section, so its cold is the first CLBlast and OpenBLAS use. GEMV shapes also time transposed-B GEMM with `m=1` (`resident-gemm`). That line is not a `Gemv` replacement.
- **Same-host comparison:** `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20`. Interleaves managed, OpenBLAS hybrid, OpenBLAS 1-thread, CLBlast resident, and CLBlast round-trip. The usage table omits the 1-thread column.
- **DLL:** expects `lib/clblast.dll` (repo root, gitignored) — same convention as `lib/libopenblas.dll`. Official Windows x64 asset: `CLBlast-1.7.0-windows-x64.7z` from https://github.com/CNugteren/CLBlast/releases/tag/1.7.0.
- **No silent fallback:** missing DLL / no OpenCL GPU => clear UNAVAILABLE message and non-zero exit (2).
- **Memory-model note:** CLBlast is a device-buffer API (`cl_mem` + `cl_command_queue`), not the host-span `IGemmProvider`/`IGemvProvider` seam used by OpenBLAS. The product session does not register those providers. The four-line comparison is not a speed claim.
- **Probe record:** [CLBLAST.md](CLBLAST.md) (how to run it, the comparison, and the earlier captures).
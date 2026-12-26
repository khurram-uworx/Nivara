# BLAS (opt-in)

Two seams, chosen by the caller. Nothing is registered by default. For the acceleration overview, see [ACCELERATION.md](ACCELERATION.md). The cross-backend comparison is below. The historical CPU-only A/B stays in [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md). The harness and earlier captures stay in [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md).

## Measured comparison

One Release process, 2026-12-26, after AC was connected. Windows 10.0.26300, .NET 11.0.1, x64. Device `Intel(R) Graphics`. OpenBLAS 0.3.34 `DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64`, loaded from `lib/libopenblas.dll`. CLBlast loaded from `lib/clblast.dll` (repo convention: 1.7.0). 16 logical processors. AC online, charging (`batteryFlag=8`), battery 59%. `Stopwatch` high-resolution, frequency 10,000,000. 20 interleaved rounds after one excluded cold call per leg. Each cell is the steady median, then `(min, max)`, in microseconds. Every check passed `maxAbs <= 1e-3`. Largest max-abs was hidden-4096 GEMV (`9.18e-6`). The earlier battery capture is in the probe record and is not this table.

OpenBLAS in this table is the recommended CPU config: `threadCount = 16`, `openBlasThreads = 1`. The 1-thread column is in the probe record, not here. Resident is `Gemm`/`Gemv` plus `Queue.Finish` after a one-time upload that is not in the sample. Round-trip is upload, that call, `Finish`, and download. Managed is `GradKernels.MatMulTransposedB` after `UseManaged`. `FillCache` was not called.

| Shape | Managed | OpenBLAS hybrid | CLBlast resident | CLBlast round-trip |
|---|---:|---:|---:|---:|
| square-256 | 5601.6 (4314.6, 8475.4) | 478.4 (249.1, 952.0) | 200.2 (108.5, 1353.8) | 309.0 (232.2, 812.6) |
| square-512 | 26940.6 (22813.5, 31014.7) | 1115.8 (797.7, 1621.2) | 1704.3 (905.0, 2228.5) | 1557.0 (1276.4, 2925.8) |
| tall-1024x64 | 11181.0 (2347.6, 14327.9) | 769.0 (556.7, 1115.9) | 1501.2 (907.7, 2192.2) | 1685.3 (1418.9, 2765.0) |
| batched-8x768 | 1447.8 (521.5, 1843.2) | 1397.0 (856.7, 1815.5) | 229.2 (175.4, 343.5) | 630.6 (398.2, 733.7) |
| hidden-768 | 140.7 (138.4, 158.1) | 64.3 (63.7, 69.2) | 116.3 (115.0, 286.5) | 517.8 (503.5, 1092.9) |
| hidden-4096 | 5520.8 (2523.0, 13380.5) | 4838.2 (2081.2, 8250.9) | 2065.9 (1808.0, 3047.3) | 11990.1 (9608.7, 14703.7) |
| vocab-30522x768 | 6968.4 (3806.0, 9056.2) | 7023.1 (3943.8, 9102.2) | 13826.9 (12910.4, 15085.2) | 28986.5 (25484.5, 31516.6) |

Median ratios against hybrid OpenBLAS. Below 1 means that CLBlast median was faster. A ratio is not a win when the ranges overlap.

| Shape | Resident / hybrid | Round-trip / hybrid |
|---|---:|---:|
| square-256 | 0.42 | 0.65 |
| square-512 | 1.53 | 1.40 |
| tall-1024x64 | 1.95 | 2.19 |
| batched-8x768 | 0.16 | 0.45 |
| hidden-768 | 1.81 | 8.05 |
| hidden-4096 | 0.43 | 2.48 |
| vocab-30522x768 | 1.97 | 4.13 |

Ranges that do not overlap: resident is faster than hybrid only on batched-8x768, and slower on hidden-768 and vocab-30522x768. Round-trip is faster than hybrid only on batched-8x768, and slower on tall-1024x64, hidden-768, hidden-4096, and vocab. Square-256 round-trip's median is below resident's, and below hybrid's, but both CLBlast ranges overlap hybrid there, so that row is not a ranking. A caller who uploads every call does not get the resident column. No speed claim follows beyond this table.

## Which call do I make?

There is no preference switch and no combined "best BLAS" object. `UseClBlast` does not fall through to OpenBLAS, and `UseOpenBlas` does not upload to a device. ADR-013 forbids a host-span adapter that would hide that copy. Pick the seam that matches where the operands already live, then read the counters so a flag is not mistaken for a dispatch.

| The work | Call | What actually runs | If it returns null |
|---|---|---|---|
| Float/double spans you already have on the CPU, and you will call `Gemm` / `Gemv` yourself | `UseOpenBlas` → `OpenBlasHostBlas.Gemm` / `Gemv` | Those calls. Dimension order matches the CLBlast short calls. | Managed Nivara `MatMul`. There is no third public span GEMM. |
| An existing Nivara `MatMul`, `Linear.Forward`, or SpaceOps Gram | `UseOpenBlas`, then keep calling Nivara. Read `BlasDispatch.Snapshot` afterwards. | Dense float/double host GEMM (`aRows > 1`) and single-row GEMV (`bTransposed && aRows == 1`) inside `MultiplyCore`, while that registration is current. A 1-row multiply does not increment `GemmCalls`. | Managed path. `UseClBlast` does not take this slot. |
| Buffers that can stay on an OpenCL device | `UseClBlast` → `ClBlastDeviceBlas.Gemm` / `Gemv` | Only the submits you make on device buffers. Upload once; do not upload on every call and call that resident. | The device loop must not run. The host registration is unchanged. |
| One float linear layer, bias off, weights that should stay on the device | `UseClBlast` → `ClBlastLinearStep` | Forward is `input · weightᵀ`. Backward is the two GEMMs `Linear<float>` runs. Each mini-batch input is an explicit upload. `SubmitCount` counts those GEMMs. | Do not construct the step. Host `Linear` remains available. |
| Filter, sort, rolling window, rank, or hash-group | Neither seam | These are not GEMM. Registering a provider or opening a session does not change them. `BlasDispatch` stays at zero unless some other call dispatched. | n/a |

`OpenBlasHostBlas.Gemm` uses the provider that session registered, not whichever host registration is current. Nivara's own `MatMul` uses the process-wide slot. A nested `UseOpenBlas` overwrites that slot and the OpenBLAS thread count; it does not redirect `cpu.Gemm`.

`LastDiagnostic` is one string. Read it before the next `Use*` call. The text starts with `OpenBLAS:` or `CLBlast:`. `UseManaged` clears the host slot and `BlasDispatch`. Read `BlasDispatch.Snapshot` before that call if the counts are needed. It does not dispose a CLBlast session.

`samples/NivaraIncident` is the worked example: `streamix --openblas` is the host-registration row, `streamix --clblast` is the linear-step row, and `--compare` prints the submit counts for all three plus Silk. A zero count on the analytical queries is the result.

## Using the seams together

Open both when one part of the program is host `MatMul` and another part owns device buffers. Dispose each scope independently. Do not nest them as a fallback inside one multiply: that is the preference switch this library does not have.

```csharp
using Nivara;
using Nivara.Extensions.Blas;

float[] a = new float[64 * 128];
float[] b = new float[96 * 128]; // stored [n, k]
float[] c = new float[64 * 96];

BlasDispatch.Reset();
using OpenBlasHostBlas? cpu = NivaraBlas.UseOpenBlas(threadCount: 16, openBlasThreads: 1);
if (cpu is not null)
    cpu.Gemm(a, b, c, 64, 96, 128, bTransposed: true);
BlasDispatchStats host = BlasDispatch.Snapshot(); // GemmCalls is 1 when the call above ran

using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
if (gpu is not null)
{
    using var step = ClBlastLinearStep.Create(gpu, inFeatures: 64, outFeatures: 64, maxBatch: 128, weights);
    float[] batch = new float[128 * 64];
    float[] predictions = new float[128 * 64];
    DeviceBlasStatus forward = step.Forward(batch, 128, predictions);
    // step.SubmitCount is the device GEMMs. It does not increment BlasDispatch.
}
```

A per-call upload / `Gemm` / download is not the resident column in the table above. `ClBlastLinearStep` keeps the weight buffer on the device across batches. `AdamStep` updates that buffer from the gradient `Backward` left on the device. Moments stay there. Predictions are still downloaded when the loss is computed on the host. Those copies are explicit. They are not hidden inside `MatMul`.

Host-only registration, when the multiply is Nivara's:

```csharp
using Nivara.Extensions.Blas;

using OpenBlasHostBlas? blas = NivaraBlas.UseOpenBlas();
if (blas is null)
    Console.WriteLine(NivaraBlas.LastDiagnostic);
```

Options form:

```csharp
using Nivara.Extensions.Blas;

using OpenBlasHostBlas? configured = NivaraBlas.UseOpenBlas(o =>
{
    o.DllPath = null;      // auto-discover
    o.ThreadCount = 1;     // Nivara row chunks
    o.OpenBlasThreads = 1; // OpenBLAS pool
});
```

## Public API

| API | Purpose |
|---|---|
| `NivaraBlas.UseOpenBlas(...)` | Register OpenBLAS and return `OpenBlasHostBlas`, or `null`. Dispose restores the previous host-span registration and OpenBLAS thread count. Holding the scope leaves the registration active. |
| `OpenBlasHostBlas.Gemm` / `Gemv` | Host-span multiply. `Gemm` is `(m, n, k, bTransposed)`. `Gemv` is `(a, x, y, outputs, inputs)`. Alpha is 1, beta is 0. No offsets: slice first. Non-positive dimensions throw `ArgumentOutOfRangeException`. A short span throws `ArgumentException`. A call after dispose throws `ObjectDisposedException`. |
| `NivaraBlas.UseClBlast(...)` | Open a CLBlast device session. Returns `ClBlastDeviceBlas` or `null`. Does not register `IGemmProvider` / `IGemvProvider`. |
| `ClBlastDeviceBlas.Gemm` / `Gemv` | Device buffers. Short calls use the same dimension order. Offsets are 0. The request overloads remain for non-zero offsets. Submit only; they do not finish the queue. |
| `NivaraBlas.UseManaged()` | Unregister host-span providers, restore the saved OpenBLAS thread count, and reset `BlasDispatch`. Does not dispose a CLBlast session. Read the snapshot first. |
| `NivaraBlas.LastDiagnostic` | Last choice attempt. One slot, overwritten by the next attempt. |
| `BlasDispatch.Snapshot` / `Reset` | Host-span GEMM and GEMV counts, plus the last `(M, N, K)`. Incremented only when a provider ran. CLBlast does not increment it. |
| `ClBlastLinearStep` | Float linear multiply on a `ClBlastDeviceBlas` session. Bias off. Weights and Adam moments stay resident. `SubmitCount` is the GEMM submits. `AdamStep` is the device update and does not download weights. |
| `ClBlastDeviceBlas.FillCache()` | Opt-in. Not called by `UseClBlast`. There is no cache directory. |

**Threading knobs** (OpenBLAS only; the count is process-wide):

- `ThreadCount` (default `1`) = Nivara row-block count for GEMM. Not the OpenBLAS pool size.
- `OpenBlasThreads` (default `1`) sets `openblas_set_num_threads(...)` once at registration. Do not combine a high `ThreadCount` and a high `OpenBlasThreads` unless measured.

## What each seam covers

- **Host registration.** While an OpenBLAS scope is current, dense float/double GEMM (`aRows > 1`) and single-row GEMV (`bTransposed && aRows == 1`) inside `MultiplyCore` use it. Half, BFloat16, null-masked multiply, and integer types stay on the managed path.
- **SpaceOps Gram (#1906).** When a GEMM provider is registered, `KnnOutlierScores`, `MembershipByKnnDistance`, and `PopulationShiftRbfMmd` compute a double Gram matrix (`G = X * X^T`). The scalar `TensorPrimitives.Dot` path is unchanged when no provider is registered. `KnnOutlierScores` keeps the `n <= 4096` matrix threshold. Accumulation order differs, so results may differ within the bound the parity tests state.
- **Device session.** Steady-state `Gemm` and `Gemv` take device buffers only. `CopyToDevice` and `CopyToHost` are the only host transfers. `CopyToHost` waits for the read. `Queue.Finish` is the explicit fence. `ClBlastLinearStep` is the linear-layer composition of those calls: the weight buffer stays on the device, and `SubmitCount` is how many GEMMs that step submitted. It does not increment `BlasDispatch`.

## Why OpenBLAS (and why MKL is not shipped)

OpenBLAS was chosen as the lean native candidate (single `libopenblas.dll`, CBLAS ABI). oneMKL was not prioritized for shipping because of redistributable size, packaging/acquisition friction, and the fact that the probe already answered the key question (whether a tuned native BLAS beats the managed path on evaluated shapes). Core remains dependency-free; native BLAS stays in `Nivara.Extensions`, opt-in, off by default.

## OpenBLAS reference

`libopenblas.dll` is resolved in this order:

1. Explicit path passed to `UseOpenBlas` (honored on first load; a different later explicit path is rejected with a diagnostic).
2. Candidate files:
   - `<appbase>/../../../../lib/libopenblas.dll` (typical dev layout)
   - `<cwd>/lib/libopenblas.dll`
   - `<appbase>/libopenblas.dll`

**Canonical dev location:** `lib/libopenblas.dll` at repo root (gitignored). Recommended test artifact: OpenBLAS 0.3.34 (x64), `OpenBLAS-0.3.34-x64.zip` from the official OpenBLAS v0.3.34 release.

If not found, initialization fails with a diagnostic naming the expected path and download URL. Set `OpenBlasOptions.ThrowOnFailure` to throw `InvalidOperationException` instead of returning null.

- **LP64 only.** ILP64 builds are rejected (`USE64BITINT` check).
- **x64 Windows focus.** `LibraryImport` uses the platform-default calling convention.
- **Row-major.** `bTransposed: true` means B is stored `[n, k]`.
- **No silent host fallback inside `Gemm`.** Unavailable is the null return from `UseOpenBlas`, not a numeric miss.

## CLBlast reference

`UseClBlast` is not an `IGemmProvider` or an `IGemvProvider`. The two calls do not share a registration slot. Disposing the session, or failing to open one, does not change a host-span registration.

Transposed-B GEMM stores B as `[n, k]` with `LeadingDimensionB = k`. GEMV is `y[outputs] = A[outputs, inputs] * x[inputs]`, A row-major, leading dimension `inputs`. Alpha is 1 and beta is 0.

Double precision is a capability. When the device has no fp64, a double submit returns `UnsupportedCapability` with backend status `-2044` (`CLBlastNoDoublePrecision`). It does not convert the buffer to float and it does not run the float kernel. A device that advertises fp64 and then returns `-2044` is the same result. OpenBLAS double does not have this skip: if the DLL loaded, double `Gemm` runs.

Cache default is none. `UseClBlast` does not call `CLBlastFillCache`. `FillCache` is opt-in and pre-initializes every kernel. There is no cache directory. `CLBlastClearCache` only drops in-process compiled kernels.

Missing DLL, a bad image, and no OpenCL GPU are `UNAVAILABLE` on `NivaraBlas.LastDiagnostic`, prefixed `CLBlast:`. They are not a numeric GEMM miss and not a silent host GEMM. `ClBlastOptions.ThrowOnFailure` throws `InvalidOperationException` with that diagnostic.

DLL search order, first hit that loads:

1. Explicit path passed to `UseClBlast`.
2. `lib/clblast.dll` relative to the executable (typical dev layout: five levels above the test output).
3. `lib/clblast.dll` relative to the working directory.
4. `clblast.dll` or `CLBlast.dll` beside the executable.

Canonical dev location: `lib/clblast.dll` (gitignored). Official asset: CLBlast 1.7.0 windows-x64, `CLBlast-1.7.0-windows-x64.7z`, file `bin/clblast.dll`.

```csharp
using Nivara;
using Nivara.Extensions.Blas;

using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
if (gpu is null)
{
    Console.WriteLine(NivaraBlas.LastDiagnostic);
    return;
}

using (gpu)
{
    IDeviceBuffer a = gpu.CreateBuffer(DeviceBlasPrecision.Single, 64 * 128);
    IDeviceBuffer b = gpu.CreateBuffer(DeviceBlasPrecision.Single, 96 * 128);
    IDeviceBuffer c = gpu.CreateBuffer(DeviceBlasPrecision.Single, 64 * 96);
    gpu.CopyToDevice(hostA, a, 0);
    gpu.CopyToDevice(hostB, b, 0);
    DeviceBlasStatus submitted = gpu.Gemm(a, b, c, 64, 96, 128, bTransposed: true);
    gpu.Queue.Finish();
    gpu.CopyToHost(c, hostC, 0);
}
```

The comparison command is `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast-compare --rounds 20`. `clblast` and `clblast-cold` remain the historical assessment and the process-first cold run. They are not this table.

## Where to look

- `src/Nivara/BlasDispatch.cs` — host-span dispatch record. Not a device counter.
- `src/Nivara.Extensions/Blas/NivaraBlas.cs` — `UseOpenBlas`, `UseClBlast`, `UseManaged`.
- `src/Nivara.Extensions/Blas/ClBlastLinearStep.cs` — resident float linear step.
- `src/Nivara.Extensions/Blas/OpenBlasHostBlas.cs` — host-span `Gemm` / `Gemv`.
- `src/Nivara.Extensions/Blas/OpenBlasGemmProvider.cs`, `OpenBlasGemvProvider.cs` — internal providers. Argument order is not the public order.
- `src/Nivara.Extensions/Blas/OpenBlasInterop.cs` — OpenBLAS P/Invoke and DLL resolution.
- `src/Nivara.Extensions/Blas/ClBlastDeviceBlas.cs`, `ClBlastInterop.cs` — device session and CLBlast P/Invoke.
- `src/Nivara/Device/DeviceBlasContracts.cs` — core-neutral device contracts. No OpenCL or CLBlast types.
- `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs` — host-span seam. Unchanged by `UseClBlast`.

## Related docs

- [ACCELERATION.md](ACCELERATION.md) — acceleration overview.
- [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md) — historical CPU OpenBLAS A/B. Not a column in the comparison above.
- [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md) — `clblast-compare` harness, the 1-thread column, and earlier captures.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — GPU probe modes.
- [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) — accepted design for a separate CLBlast/device-buffer GEMM/GEMV seam.

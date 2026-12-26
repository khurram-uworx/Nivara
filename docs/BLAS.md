# BLAS (opt-in)

Two seams, chosen by the caller. Nothing is registered by default. For the acceleration overview, see [ACCELERATION.md](ACCELERATION.md). The cross-backend comparison is below. The historical CPU-only A/B stays in [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md). The harness and earlier captures stay in [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md).

## Measured comparison

One Release process, 2026-12-26. Windows 10.0.26300, .NET 11.0.1, x64. Device `Intel(R) Graphics`. OpenBLAS 0.3.34 `DYNAMIC_ARCH NO_AFFINITY Haswell MAX_THREADS=64`, loaded from `lib/libopenblas.dll`. CLBlast loaded from `lib/clblast.dll` (repo convention: 1.7.0). 16 logical processors. AC offline, battery 59% (`batteryFlag=0`). `Stopwatch` high-resolution, frequency 10,000,000. 20 interleaved rounds after one excluded cold call per leg. Steady median, microseconds. Every check passed `maxAbs <= 1e-3`. Largest max-abs was hidden-4096 GEMV (`9.18e-6`).

OpenBLAS in this table is the recommended CPU config: `threadCount = 16`, `openBlasThreads = 1`. The 1-thread column is in the probe record, not here. Resident is `Gemm`/`Gemv` plus `Queue.Finish` after a one-time upload that is not in the sample. Round-trip is upload, that call, `Finish`, and download. Managed is `GradKernels.MatMulTransposedB` after `UseManaged`. `FillCache` was not called.

| Shape | Managed | OpenBLAS hybrid | CLBlast resident | CLBlast round-trip |
|---|---:|---:|---:|---:|
| square-256 | 13450.0 | 843.5 | 989.0 | 723.7 |
| square-512 | 5582.7 | 3103.3 | 2027.1 | 2839.2 |
| tall-1024x64 | 4248.0 | 1630.5 | 2059.4 | 3008.7 |
| batched-8x768 | 1747.9 | 1487.7 | 281.6 | 844.4 |
| hidden-768 | 154.9 | 73.9 | 148.0 | 613.2 |
| hidden-4096 | 4987.6 | 4354.2 | 2281.4 | 12635.5 |
| vocab-30522x768 | 8040.8 | 7254.4 | 5270.3 | 18023.3 |

Ratios against hybrid OpenBLAS. Below 1 means that CLBlast column was faster in this run. This is one battery observation, not a ranking.

| Shape | Resident / hybrid | Round-trip / hybrid |
|---|---:|---:|
| square-256 | 1.17 | 0.86 |
| square-512 | 0.65 | 0.91 |
| tall-1024x64 | 1.26 | 1.85 |
| batched-8x768 | 0.19 | 0.57 |
| hidden-768 | 2.00 | 8.29 |
| hidden-4096 | 0.52 | 2.90 |
| vocab-30522x768 | 0.73 | 2.48 |

Resident beat both hybrid OpenBLAS and managed on square-512, batched-8x768, hidden-4096, and vocab-30522x768. It did not beat hybrid on square-256, tall-1024x64, or hidden-768. Round-trip beat hybrid on square-256, square-512, and batched-8x768, and lost on the other four. A caller who uploads every call does not get the resident column. No speed claim follows beyond this table.

## Which call do I make?

There is no preference switch. `UseClBlast` does not fall through to OpenBLAS, and `UseOpenBlas` does not upload to a device. ADR-013 forbids a host-span adapter that would hide that copy.

| You want | Call | What gets faster | If it returns null |
|---|---|---|---|
| Your own float/double spans, on the CPU | `UseOpenBlas` → `OpenBlasHostBlas.Gemm` / `Gemv` | Those calls. Dimension order matches the CLBlast short calls. | Managed Nivara `MatMul`. There is no third public span GEMM. |
| Operands that can stay on an OpenCL device | `UseClBlast` → `ClBlastDeviceBlas.Gemm` / `Gemv` | Only the calls you submit on device buffers | The device loop must not run. The host registration is unchanged. |
| Existing Nivara `MatMul` / SpaceOps Gram | `UseOpenBlas`, then keep calling Nivara | Dense float/double host GEMM/GEMV inside `MultiplyCore`, while that registration is current | Managed path. `UseClBlast` does not take this slot. |

`cpu.Gemm` uses the provider that session registered. Nivara's own `MatMul` uses whichever host registration is current. A nested `UseOpenBlas` overwrites the process-wide slot and the OpenBLAS thread count; it does not redirect `cpu.Gemm`.

`LastDiagnostic` is one string. Read it before the next `Use*` call. The text starts with `OpenBLAS:` or `CLBlast:`.

## Prefer CLBlast, otherwise OpenBLAS

Prefer the device only when the operands can stay there. A per-call upload / `Gemm` / download is the adapter ADR-013 refused, and it is not what "preferably CLBlast" means.

```csharp
using Nivara.Extensions.Blas;

float[] a = new float[64 * 128];
float[] b = new float[96 * 128]; // stored [n, k]
float[] c = new float[64 * 96];

ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
if (gpu is not null)
{
    using (gpu)
    {
        // Resident path. Upload once, then Gemm/Gemv. Finish or CopyToHost
        // when a result must return. This does not accelerate Nivara MatMul.
    }
}
else
{
    string? whyGpu = NivaraBlas.LastDiagnostic; // the next Use* overwrites this
    using OpenBlasHostBlas? cpu = NivaraBlas.UseOpenBlas();
    if (cpu is null)
    {
        Console.WriteLine(whyGpu);
        Console.WriteLine(NivaraBlas.LastDiagnostic);
    }
    else
    {
        cpu.Gemm(a, b, c, 64, 96, 128, bTransposed: true);
    }
}
```

Opening both is allowed when some work is host `MatMul` and some is resident device GEMM. Dispose each independently. `UseManaged` clears only the host slot.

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
| `NivaraBlas.UseManaged()` | Unregister host-span providers and restore the saved OpenBLAS thread count. Does not dispose a CLBlast session. |
| `NivaraBlas.LastDiagnostic` | Last choice attempt. One slot, overwritten by the next attempt. |
| `ClBlastDeviceBlas.FillCache()` | Opt-in. Not called by `UseClBlast`. There is no cache directory. |

**Threading knobs** (OpenBLAS only; the count is process-wide):

- `ThreadCount` (default `1`) = Nivara row-block count for GEMM. Not the OpenBLAS pool size.
- `OpenBlasThreads` (default `1`) sets `openblas_set_num_threads(...)` once at registration. Do not combine a high `ThreadCount` and a high `OpenBlasThreads` unless measured.

## What each seam covers

- **Host registration.** While an OpenBLAS scope is current, dense float/double GEMM (`aRows > 1`) and single-row GEMV (`bTransposed && aRows == 1`) inside `MultiplyCore` use it. Half, BFloat16, null-masked multiply, and integer types stay on the managed path.
- **SpaceOps Gram (#1906).** When a GEMM provider is registered, `KnnOutlierScores`, `MembershipByKnnDistance`, and `PopulationShiftRbfMmd` compute a double Gram matrix (`G = X * X^T`). The scalar `TensorPrimitives.Dot` path is unchanged when no provider is registered. `KnnOutlierScores` keeps the `n <= 4096` matrix threshold. Accumulation order differs, so results may differ within the bound the parity tests state.
- **Device session.** Steady-state `Gemm` and `Gemv` take device buffers only. `CopyToDevice` and `CopyToHost` are the only host transfers. `CopyToHost` waits for the read. `Queue.Finish` is the explicit fence.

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

- `src/Nivara.Extensions/Blas/NivaraBlas.cs` — `UseOpenBlas`, `UseClBlast`, `UseManaged`.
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

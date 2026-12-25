# BLAS (opt-in)

Two seams, chosen by the caller. Nothing is registered by default. For the acceleration overview, see [ACCELERATION.md](ACCELERATION.md). Probe measurements stay in [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md).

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

The standalone probe remains `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast`. `clblast-cold` is a separate process-first cold run. The 2026-12-25 product comparison does not show a resident-buffer benefit over both host-span and managed. Round-trip is a separate line. Transposed-B GEMM with `m=1` does not beat one-thread OpenBLAS on the probe GEMV shapes, and it is not a `Gemv` replacement. The older ratios exclude upload and are not that comparison.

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
- [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md) — probe and measurements.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — GPU probe modes, including the standalone CLBlast assessment.
- [research/CLBLAST.md](research/CLBLAST.md) — CLBlast probe findings and memory-model mismatch.
- [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) — accepted design for a separate CLBlast/device-buffer GEMM/GEMV seam.

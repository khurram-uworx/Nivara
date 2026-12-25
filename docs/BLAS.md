# OpenBLAS / CPU BLAS backend (opt-in)

Detailed reference for Nivara's opt-in native CPU BLAS path. For the acceleration overview (TensorPrimitives/runtime SIMD + BLAS + Silk GPU), see [ACCELERATION.md](ACCELERATION.md). For probe measurements and decision record, see [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md).

## Status

- **Opt-in only:** `Nivara.Extensions.Blas` (`NivaraBlas`).
- **Default:** managed CPU path (no native BLAS).
- **No silent fallback:** if no provider is registered or initialization fails, BLAS is not used (set `OpenBlasOptions.ThrowOnFailure` / pass `throwOnFailure: true` to fail loudly instead).
- **Scope:** dense float/double GEMM via `IGemmProvider` and single-row GEMV via `IGemvProvider`.
- **SpaceOps Gram path (#1906):** when a GEMM provider is registered, `SpaceOps` quadratic ops (`KnnOutlierScores`, `MembershipByKnnDistance`, `PopulationShiftRbfMmd`) compute a double Gram matrix (`G = X * X^T` via `MatMul(..., bTransposed: true)`) for pairwise dot products. The default scalar `TensorPrimitives.Dot` path is unchanged when no provider is registered; `KnnOutlierScores` keeps the existing `n <= 4096` matrix threshold (on-the-fly above it). Double precision is preserved; BLAS accumulation order differs, so results may differ within floating-point tolerance from the scalar path (parity tests assert a stated bound).

## Why OpenBLAS (and why MKL is not shipped)

OpenBLAS was chosen as the lean native candidate (single `libopenblas.dll`, CBLAS ABI). oneMKL was not prioritized for shipping because of redistributable size, packaging/acquisition friction, and the fact that the probe already answered the key question (whether a tuned native BLAS beats the managed path on evaluated shapes). Core remains dependency-free; native BLAS stays in `Nivara.Extensions`, opt-in, off by default.

## What ships

- **Assembly:** `Nivara.Extensions` (`Nivara.Extensions.Blas`).
- **Providers:** `OpenBlasGemmProvider` (GEMM) and `OpenBlasGemvProvider` (GEMV), registered together.
- **Registration scope:** process-wide (no execution context flows through `MultiplyCore`/GEMV). Prefer scoped registration.

### Public API

| API | Purpose |
|---|---|
| `NivaraBlas.UseOpenBlas(...)` | Register OpenBLAS providers process-wide (auto-discovery, explicit DLL path, or `OpenBlasOptions`). Returns `bool`. |
| `NivaraBlas.UseOpenBlas(Action<OpenBlasOptions>)` | Same with options (`DllPath`, `ThreadCount`, `OpenBlasThreads`, `ThrowOnFailure`). |
| `NivaraBlas.EnterOpenBlas(...)` | Scoped registration (`IDisposable` restores previous registration and OpenBLAS thread count). Returns `null` on failure. |
| `NivaraBlas.UseManaged()` | Unregister host-span providers and restore saved OpenBLAS thread count. Does not dispose a CLBlast session. |
| `NivaraBlas.LastDiagnostic` | Last OpenBLAS registration/initialization message. |
| `NivaraBlas.UseClBlast(...)` | Open a CLBlast device session. Returns `ClBlastDeviceBlas` or `null`. Does not register `IGemmProvider` / `IGemvProvider`. |
| `ClBlastDeviceBlas.LastDiagnostic` | Last CLBlast open diagnostic (`UNAVAILABLE` names the missing DLL, bad image, or missing GPU). |
| `ClBlastDeviceBlas.FillCache()` | Opt-in. Not called by `UseClBlast`. There is no cache directory. |

**Threading knobs:**

- `ThreadCount` (default `1`) = Nivara row-block count for GEMM (not OpenBLAS internal threads).
- `OpenBlasThreads` (default `1`) sets `openblas_set_num_threads(...)` once at registration to avoid oversubscription.

### Usage

```csharp
using Nivara.Extensions.Blas;

// Auto-discover libopenblas.dll.
if (NivaraBlas.UseOpenBlas())
{
    // Dense float/double MatMul/GEMV route through OpenBLAS when providers apply.
}
else
{
    Console.WriteLine(NivaraBlas.LastDiagnostic);
}
```

Scoped registration (recommended in libraries/tests):

```csharp
using Nivara.Extensions.Blas;

using (NivaraBlas.EnterOpenBlas(path: null, threadCount: 1, openBlasThreads: 1))
{
    // BLAS active here; restored on dispose.
}
```

Options form:

```csharp
NivaraBlas.UseOpenBlas(o =>
{
    o.DllPath = null;      // auto-discover
    o.ThreadCount = 1;     // Nivara row chunks
    o.OpenBlasThreads = 1; // OpenBLAS pool
});
```

## DLL acquisition and search order

`libopenblas.dll` is resolved in this order:

1. Explicit path passed to `UseOpenBlas`/`EnterOpenBlas` (honored on first load; a different later explicit path is rejected with a diagnostic).
2. Candidate files:
   - `<appbase>/../../../../lib/libopenblas.dll` (typical dev layout)
   - `<cwd>/lib/libopenblas.dll`
   - `<appbase>/libopenblas.dll`

**Canonical dev location:** `lib/libopenblas.dll` at repo root (gitignored). Recommended test artifact: OpenBLAS 0.3.34 (x64), `OpenBLAS-0.3.34-x64.zip` from the official OpenBLAS v0.3.34 release.

If not found, initialization fails with a diagnostic naming the expected path/download URL.

## Constraints

- **LP64 only.** ILP64 builds are rejected (`USE64BITINT` check).
- **x64 Windows focus.** `LibraryImport` uses platform-default calling convention.
- **Row-major mapping.** Providers call CBLAS in row-major form matching Nivara layouts (see probe doc for details).
- **Managed path remains for non-covered cases.** Non-dense/non-float-double cases and behavior outside `IGemmProvider`/`IGemvProvider` stay on core managed kernels.
- **Avoid oversubscription.** Do not combine high `ThreadCount` and high `OpenBlasThreads` unless measured.

## Where to look

- `src/Nivara.Extensions/Blas/NivaraBlas.cs` — `UseOpenBlas`, `UseClBlast`, `UseManaged`.
- `src/Nivara.Extensions/Blas/OpenBlasGemmProvider.cs`, `OpenBlasGemvProvider.cs` — host-span providers.
- `src/Nivara.Extensions/Blas/OpenBlasInterop.cs` — OpenBLAS P/Invoke and DLL resolution.
- `src/Nivara.Extensions/Blas/ClBlastDeviceBlas.cs`, `ClBlastInterop.cs` — device session and CLBlast P/Invoke.
- `src/Nivara/Device/DeviceBlasContracts.cs` — core-neutral device contracts. No OpenCL or CLBlast types.
- `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs` — host-span seam. Unchanged by `UseClBlast`.

## Device-buffer BLAS (CLBlast)

`UseClBlast` is the device choice. It is not an `IGemmProvider` or `IGemvProvider`. A host-span adapter would upload and download on every call, so CLBlast is not registered behind those interfaces. `UseOpenBlas` and `UseClBlast` do not share a registration slot. Disposing the session, or failing to open one, does not change a host-span registration. `UseManaged` does not dispose a session the caller still holds.

Steady-state `Gemm` and `Gemv` take device buffers only. They submit and return. They do not finish the queue. `CopyToDevice` and `CopyToHost` are the only host transfers. `CopyToHost` waits for the read. `Queue.Finish` is the explicit fence.

Transposed-B GEMM stores B as `[n, k]` with `LeadingDimensionB = k` and `BTranspose = Transpose`. GEMV uses `Outputs` as `n` and `Inputs` as `k` (`y = A * x`, A row-major `[n, k]`, `LeadingDimensionA = k`). Alpha is 1 and beta is 0.

Double precision is a capability. When the device has no fp64, a double submit returns `UnsupportedCapability` with backend status `-2044` (`CLBlastNoDoublePrecision`). It does not convert the buffer to float and it does not run the float kernel. A device that advertises fp64 and then returns `-2044` is the same result.

Cache default is none. `UseClBlast` does not call `CLBlastFillCache`. `FillCache` is opt-in and pre-initializes every kernel. There is no cache directory. `CLBlastClearCache` only drops in-process compiled kernels.

Missing DLL, a bad image, and no OpenCL GPU are `UNAVAILABLE` on `ClBlastDeviceBlas.LastDiagnostic`. They are not a numeric GEMM miss and not a silent host GEMM. `ClBlastOptions.ThrowOnFailure` throws `InvalidOperationException` with that diagnostic.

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
    Console.WriteLine(ClBlastDeviceBlas.LastDiagnostic);
    return;
}

using (gpu)
{
    IDeviceBuffer a = gpu.CreateBuffer(DeviceBlasPrecision.Single, 64 * 128);
    IDeviceBuffer b = gpu.CreateBuffer(DeviceBlasPrecision.Single, 96 * 128);
    IDeviceBuffer c = gpu.CreateBuffer(DeviceBlasPrecision.Single, 64 * 96);
    gpu.CopyToDevice(hostA, a, 0);
    gpu.CopyToDevice(hostB, b, 0);
    DeviceBlasStatus submitted = gpu.Gemm(a, b, c, new DeviceGemmRequest(
        64, 96, 128,
        DeviceBlasTranspose.None, DeviceBlasTranspose.Transpose,
        128, 128, 96,
        0, 0, 0));
    gpu.Queue.Finish();
    gpu.CopyToHost(c, hostC, 0);
}
```

The standalone probe remains `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast`. Its ratios exclude upload and are not a claim that the resident path beats CPU-span or managed.

## Related docs

- [ACCELERATION.md](ACCELERATION.md) — acceleration overview.
- [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md) — probe and measurements.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — GPU probe modes, including the standalone CLBlast assessment.
- [research/CLBLAST.md](research/CLBLAST.md) — CLBlast probe findings and memory-model mismatch.
- [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) — accepted design for a separate CLBlast/device-buffer GEMM/GEMV seam.

# BLAS (opt-in)

Two seams, chosen by the caller. Nothing is registered by default. For the acceleration overview, see [ACCELERATION.md](ACCELERATION.md). The cross-backend comparison is below. The historical CPU-only A/B stays in [../tests/Nivara.SimdProbe/OPENBLAS.md](../tests/Nivara.SimdProbe/OPENBLAS.md). The harness and earlier captures stay in [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md).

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

## Which path

Managed is the default, and it is what runs when a native call returns null. Opt in only when the operation is a GEMM or GEMV and the operands are already in the memory that path uses. There is no preference switch: `UseClBlast` does not fall through to OpenBLAS, and `UseOpenBlas` does not upload to a device. ADR-013 forbids a host-span adapter that would hide that copy. The library does not reject a slower choice. The table above is the bound for the shapes it measured.

Two libraries expose `Gemm`, with the same `(m, n, k, bTransposed)` and different memory. The program below takes the device arm when that session opens, otherwise the host arm, otherwise managed. That order is the caller's, not a ranking. A caller who needs the product on the host for this call, and does not want the round-trip column, opens OpenBLAS and skips `UseClBlast`. Repeating `gpu.Gemm` on the same buffers, without another upload, is the resident column. `CopyToHost` is the read that fills `c`; it waits. `UseOpenBlas(threadCount: 1, openBlasThreads: 1)` is the default. The table used `threadCount: 16` and `openBlasThreads: 1` on a 16-processor machine. Managed has no `Gemm`.

```csharp
using Nivara;
using Nivara.Extensions.Blas;

const int m = 64, n = 96, k = 128;
float[] a = new float[m * k];
float[] b = new float[n * k]; // stored [n, k]
float[] c = new float[m * n];

using ClBlastDeviceBlas? gpu = NivaraBlas.UseClBlast();
if (gpu is not null)
{
    // Round-trip, not resident: one upload, one submit, one blocking read.
    // Gemm does not take these arrays, does not finish, and does not run Nivara MatMul.
    // The session owns the buffers. A failed status is not a cue to call OpenBLAS.
    IDeviceBuffer da = gpu.CreateBuffer(DeviceBlasPrecision.Single, a.Length);
    IDeviceBuffer db = gpu.CreateBuffer(DeviceBlasPrecision.Single, b.Length);
    IDeviceBuffer dc = gpu.CreateBuffer(DeviceBlasPrecision.Single, c.Length);
    DeviceBlasStatus upA = gpu.CopyToDevice(a, da, 0);
    DeviceBlasStatus upB = gpu.CopyToDevice(b, db, 0);
    DeviceBlasStatus submitted = gpu.Gemm(da, db, dc, m, n, k, bTransposed: true);
    DeviceBlasStatus down = gpu.CopyToHost(dc, c, 0);
    if (!upA.IsSuccess || !upB.IsSuccess || !submitted.IsSuccess || !down.IsSuccess)
        Console.WriteLine($"{submitted.Operation} {submitted.Code} {submitted.Detail}");
}
else
{
    string? whyGpu = NivaraBlas.LastDiagnostic; // the next Use* overwrites this
    using OpenBlasHostBlas? cpu = NivaraBlas.UseOpenBlas(threadCount: 1, openBlasThreads: 1);
    if (cpu is null)
    {
        Console.WriteLine(whyGpu);
        Console.WriteLine(NivaraBlas.LastDiagnostic);
        // No Gemm here. Nivara MatMul stays managed.
    }
    else
    {
        cpu.Gemm(a, b, c, m, n, k, bTransposed: true); // c is filled before this returns
    }
}
```

Use the host path when the result has to come back, or the work is short:

- The operands are host spans and this call needs the product on the host. That is `UseOpenBlas`, then `OpenBlasHostBlas.Gemm` / `Gemv`, or leave Nivara `MatMul` / `Linear.Forward` / SpaceOps Gram on the registered host provider.
- The multiply is one row (`bTransposed && aRows == 1`). That is GEMV, not GEMM. `GemmCalls` does not move.
- You would upload, multiply, and download on every call. That is the round-trip column. On this machine it beat hybrid OpenBLAS only for batched-8x768, and it was slower on the tall, hidden, and vocab rows. A caller who copies every call does not get the resident column.
- The operation is a filter, sort, rolling window, rank, or hash-group. Neither seam applies. Registering a provider does not change it.

Use the resident device path when the same buffers stay on the device across many submits:

- Weights, or the other operand, are already in a `ClBlastDeviceBlas` buffer and the next call does not need them back. `ClBlastDeviceBlas.Gemm` / `Gemv` submit only. `Queue.Finish` or `CopyToHost` is the fence, and you pay it when a result must return, not on every submit.
- The operation is one float linear layer with bias off and the weights should survive the step. `ClBlastLinearStep` keeps the weight buffer, and `AdamStep` updates it in place. The batch input is still an upload. Predictions come back only because the loss in that sample is computed on the host.
- On the table above, resident beat hybrid OpenBLAS with non-overlapping ranges only on batched-8x768. It was slower on hidden-768 and vocab-30522x768. Do not treat a resident call as the default because a device is present.

The measured CPU configuration, when the host path is the one you want, is `threadCount = 16` and `openBlasThreads = 1`. One OpenBLAS thread per call, Nivara owning the row blocks. Two pools both above 1 oversubscribe. The 1-thread column is in the probe record, not a recommendation.

| The work | Path | Call |
|---|---|---|
| Host spans, product needed on the host | Host | `UseOpenBlas` → `Gemm` / `Gemv`, or keep calling Nivara `MatMul` |
| Existing `Linear.Forward` / SpaceOps Gram on the CPU | Host | `UseOpenBlas`, then the same call. Read `BlasDispatch.Snapshot`. |
| Buffers that stay on the device | Resident device | `UseClBlast` → `Gemm` / `Gemv`. Upload once. |
| Float linear layer, bias off, weights stay | Resident device | `ClBlastLinearStep`, then `AdamStep` |
| Not a multiply | Managed | Neither. |

`OpenBlasHostBlas.Gemm` uses the provider that session registered. Nivara's own `MatMul` uses the process-wide slot. A nested `UseOpenBlas` overwrites that slot and the thread count. It does not redirect `cpu.Gemm`. `LastDiagnostic` is one string, overwritten by the next `Use*`. `UseManaged` clears the host slot and `BlasDispatch`. Read the snapshot first. It does not dispose a CLBlast session.

## Samples expose the knobs

A sample such as `samples/NivaraIncident` exposes every accelerator and does not select one for you. `--openblas`, `--clblast`, and `--silk` run that path even when the managed path is faster, and even when the path does not touch the query. `--compare` prints the submit counts so you can see whether the path ran. A zero count on a rolling mean or a hash-group is the finding, not a failed run. Follow the path section above when you are building a product. Use the sample when you are measuring a path on purpose.

## Calling the path you chose

The snippet below is not a recommendation to open both. It shows the two calls after you have already decided that one multiply is a host product and another is a resident linear step. Dispose each scope independently.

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

The device arm under [Which path](#which-path) is this call. `CopyToHost` waits for the read, so that example does not also call `Queue.Finish`. `Finish` is the fence when the bytes stay on the device.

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
- [../tests/Nivara.SimdProbe/OPENBLAS.md](../tests/Nivara.SimdProbe/OPENBLAS.md) — historical CPU OpenBLAS A/B. Not a column in the comparison above.
- [../tests/Nivara.GpuProbe/CLBLAST.md](../tests/Nivara.GpuProbe/CLBLAST.md) — `clblast-compare` harness, the 1-thread column, and earlier captures.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — GPU probe modes.
- [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) — accepted design for a separate CLBlast/device-buffer GEMM/GEMV seam.

# Implement the CLBlast device-buffer GEMM/GEMV backend (#2056)

Issue: https://github.com/khurram-uworx/Nivara/issues/2056
Branch: `copilot/2056`
Design: [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) (accepted, #2020)
Probe: `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs` (`ClBlastProbe`)
Research record: [research/CLBLAST.md](research/CLBLAST.md)

## GitHub issues log

- [ ] #2056 — implement the CLBlast device-buffer GEMM/GEMV backend (this plan). Do not reopen #2022 (cache default none) or #2023 (DLL discovery and fp64).

As each task executes, if deferred work or a concern appears outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here. Do not hold it in memory.

## Problem

CLBlast is probe-only. Callers cannot keep operands resident on an OpenCL device and submit row-major GEMM/GEMV without a per-call host upload and download. Plugging CLBlast behind `IGemmProvider` / `IGemvProvider` would hide that copy and violate ADR-013.

`IGemmProvider` and `IGemvProvider` stay host-span and unchanged. There is no device-buffer type in `src/` today (code-memory: only `Nivara.IGemmProvider`, `Nivara.IGemvProvider`, and `ClBlastProbe`).

## Closed decisions (do not reopen)

- Cache default is none. Do not invent a cache directory. `CLBlastClearCache` is in-process only. `CLBlastFillCache` is opt-in and is not called from the default open/registration path (#2022).
- Discover `lib/clblast.dll` like `lib/libopenblas.dll`: executable-relative `lib/clblast.dll`, then working-directory `lib/clblast.dll`, then beside the executable. The probe also tries `CLBlast.dll` beside the executable; keep that last candidate so product and probe agree (`ClBlastProbe.ClBlastCandidatePaths`).
- Missing DLL, bad image, or no GPU is an unavailable diagnostic, not a numeric GEMM miss and not a silent host fallback.
- fp64 status `-2044` (`CLBlastNoDoublePrecision`) is a capability result, not a silent float conversion.
- Placement is Extensions on this seam, not `Nivara.Silk`, and not `IGemmProvider` / `IGemvProvider`.
- No public type name was reserved in the issue. The name is chosen when the type is added (proposed below; confirm at G1).

## Open decisions (G1 — do not implement until cleared)

1. **Stage 6 shipping gate.** Proposed work item 6 says ship the backend only if resident-buffer GEMM/GEMV has a defensible benefit over the CPU-span and managed paths. Probe ratios exclude upload and are not that evidence. Benchmarks are human-run. Recommended reading: land the opt-in backend (off by default, same posture as OpenBLAS) and extend the existing `clblast` probe with a product-API leg that times cold and steady separately, with upload/download on their own line. Do not write a speed claim in `docs/BLAS.md` until that leg has been run. Do not block the API on a number this session cannot produce. Confirm or amend.
2. **Public names.** Proposed below. Public surface is a breaking-change-sensitive additive API (PublicAPI unshipped entries). Confirm the names before they land.
3. **Live proof needs `lib/clblast.dll`.** Cleared: official `CLBlast-1.7.0-windows-x64.7z` downloaded from the 1.7.0 release. SHA256 `fd41418c7689dcf1d2a52f2b3b2394772aac0a864ee613cabe881151eec7c61b` matches the release digest. Extracted `CLBlast-1.7.0-windows-x64/bin/clblast.dll` to `lib/clblast.dll` (6,020,096 bytes). `.gitignore` `/lib/` ignores it. Do not commit the DLL.

## Proposed public API

Core contracts live in `Nivara` and contain no OpenCL, CLBlast, or Silk types. Extensions owns the concrete backend.

```csharp
namespace Nivara;

public enum DeviceBlasPrecision { Single, Double }

public enum DeviceBlasTranspose { None, Transpose }

public enum DeviceBlasStatusCode
{
    Success = 0,
    Unavailable = 1,
    UnsupportedCapability = 2,
    BackendError = 3,
    InvalidArgument = 4,
}

public readonly record struct DeviceBlasStatus(
    DeviceBlasStatusCode Code,
    int BackendStatus,
    string Operation,
    string Detail)
{
    public bool IsSuccess => Code == DeviceBlasStatusCode.Success;
}

public readonly record struct DeviceGemmRequest(
    int M, int N, int K,
    DeviceBlasTranspose ATranspose,
    DeviceBlasTranspose BTranspose,
    int LeadingDimensionA,
    int LeadingDimensionB,
    int LeadingDimensionC,
    long OffsetA, long OffsetB, long OffsetC);

public readonly record struct DeviceGemvRequest(
    int Outputs, int Inputs,
    DeviceBlasTranspose ATranspose,
    int LeadingDimensionA,
    long OffsetA, long OffsetX, long OffsetY,
    int IncrementX, int IncrementY);

public interface IDeviceBuffer : IDisposable
{
    DeviceBlasPrecision Precision { get; }
    int ElementCount { get; }
}

public interface IDeviceQueue
{
    DeviceBlasStatus Finish();
    DeviceBlasStatus Flush();
}

public interface IDeviceBlasContext : IDisposable
{
    IDeviceQueue Queue { get; }
    bool SupportsDouble { get; }
    string DeviceName { get; }

    IDeviceBuffer CreateBuffer(DeviceBlasPrecision precision, int elementCount);

    DeviceBlasStatus CopyToDevice(ReadOnlySpan<float> source, IDeviceBuffer destination, long elementOffset);
    DeviceBlasStatus CopyToDevice(ReadOnlySpan<double> source, IDeviceBuffer destination, long elementOffset);
    DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<float> destination, long elementOffset);
    DeviceBlasStatus CopyToHost(IDeviceBuffer source, Span<double> destination, long elementOffset);

    DeviceBlasStatus Gemm(IDeviceBuffer a, IDeviceBuffer b, IDeviceBuffer c, in DeviceGemmRequest request);
    DeviceBlasStatus Gemv(IDeviceBuffer a, IDeviceBuffer x, IDeviceBuffer y, in DeviceGemvRequest request);
}
```

Extensions public type, named at the point it is added:

```csharp
namespace Nivara.Extensions.Blas;

public sealed class ClBlastDeviceBlasOptions
{
    public string? DllPath { get; set; }
    public bool ThrowOnFailure { get; set; }
}

public static class ClBlastDeviceBlas
{
    public static string LastDiagnostic { get; }

    public static bool TryOpen(out IDeviceBlasContext? context);
    public static bool TryOpen(string? dllPath, out IDeviceBlasContext? context);
    public static bool TryOpen(Action<ClBlastDeviceBlasOptions> configure, out IDeviceBlasContext? context);

    // Device-only scope. Never writes ProviderRegistry / IGemmProvider / IGemvProvider.
    public static IDisposable? Enter(string? dllPath = null);

    public static IDeviceBlasContext? Current { get; }

    // Opt-in. Not called by TryOpen or Enter.
    public static DeviceBlasStatus FillCache();
}
```

Execution contract:

- `Gemm` / `Gemv` submit and return. They do not call `clFinish`. An eager finish on every call is an ADR-013 risk and is out.
- `Finish` is the explicit fence. `CopyToHost` is the host-read completion point: it enqueues a blocking read (or finishes, then reads) and does not run from `Gemm`.
- Steady-state `Gemm` / `Gemv` take `IDeviceBuffer` only. There is no span overload on the submit methods, so a steady-state call cannot upload.
- Alpha is 1 and beta is 0 for the first contract, matching the probe. Do not add a general BLAS alpha/beta surface in this issue.
- Layout is explicit in the request. Do not infer transpose from buffer length.
- Transposed-B GEMM: `B` stored `[n, k]`, `BTranspose = Transpose`, `LeadingDimensionB = k`, `LeadingDimensionA = k`, `LeadingDimensionC = n`. This is the probe's `bTransposed: true` call (`ClBlastProbe.RunGemmCase`).
- GEMV: `Outputs` is `n`, `Inputs` is `k`, `A` is row-major `[n, k]`, `LeadingDimensionA = k`, increments 1. This matches `IGemvProvider.Gemv` and `CLBlastSgemv(RowMajor, NoTrans, n, k, ..., lda=k)`.
- Double submit when `SupportsDouble` is false returns `UnsupportedCapability` with `BackendStatus = -2044` and does not convert the buffer to float and does not call the float kernel.
- Dispose buffers before the context, and make context dispose release any buffers it still tracks. A disposed context or buffer fails the next call with `InvalidArgument` or `ObjectDisposedException`, not a silent host GEMM.

Registration:

- `Enter` swaps a device-only slot (`ClBlastDeviceBlas.Current`) and restores the previous value on dispose.
- It does not read or write `ProviderRegistry`. Host-span `TensorsHelper.MultiplyCore` keeps reading only `GemmProviders` / `GemvProviders`.
- A failed open leaves both slots unchanged.

## Implementation sketch

### Core

`src/Nivara/Device/DeviceBlasContracts.cs` — the types above. No methods that mention `cl_mem`, `nint` handles, OpenCL, or CLBlast. Add the public symbols to `src/Nivara/PublicAPI.Unshipped.txt`.

### Extensions

`src/Nivara.Extensions/Blas/ClBlastInterop.cs` (internal static partial class):

- Do **not** call `NativeLibrary.SetDllImportResolver`. `OpenBlasInterop`'s static constructor already registered the one resolver allowed for `Nivara.Extensions`. A second registration fails (`SetDllImportResolver` remarks: `InvalidOperationException`; the exceptions list also names `ArgumentException`). Learn: [native library loading](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/native-library-loading), [SetDllImportResolver](https://learn.microsoft.com/en-us/dotnet/api/system.runtime.interopservices.nativelibrary.setdllimportresolver).
- Resolve the file, then `NativeLibrary.Load(fullPath)` before the first P/Invoke. That is the probe's proven path (`ClBlastProbe.TryResolveClBlast`). On Windows a later `LibraryImport("clblast")` binds the already-loaded module. Catch `DllNotFoundException` and `BadImageFormatException` and return an unavailable diagnostic. Do not fall through to a host GEMM.
- Candidates, in order, matching `ClBlastProbe.ClBlastCandidatePaths`:
  1. `AppContext.BaseDirectory/../../../../../lib/clblast.dll`
  2. `cwd/lib/clblast.dll`
  3. `AppContext.BaseDirectory/clblast.dll`
  4. `AppContext.BaseDirectory/CLBlast.dll`
- Explicit path wins on first load. A later different explicit path is rejected with a diagnostic, same as OpenBLAS (`LoadedPath` is process-cached).
- P/Invoke via `LibraryImport` on `static partial` methods, matching `OpenBlasInterop` and the source generator ([source-generated P/Invoke](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/pinvoke-source-generation)). Extensions already sets `AllowUnsafeBlocks`. If the generator rejects `ref nint` for the queue pointer, use `DllImport` for that signature only — the probe already proved `ref nint`.
- Declare `CLBlastSgemm`, `CLBlastDgemm`, `CLBlastSgemv`, `CLBlastDgemv`, `CLBlastClearCache`. `CLBlastFillCache` is declared but called only from `ClBlastDeviceBlas.FillCache`.
- OpenCL ICD loader (`OpenCL.dll`) stays on the default system search, same as the probe: platform/device/context/queue/buffer/read/write/finish/release and `CL_DEVICE_DOUBLE_FP_CONFIG`. No Silk.NET package. No new `PackageReference`. No change to `OpenBlasInterop`.

`src/Nivara.Extensions/Blas/ClBlastDeviceContext.cs` (internal sealed):

- Owns context, queue, and a list of buffers it created.
- `CreateBuffer` allocates `cl_mem` with no host pointer.
- `CopyToDevice` / `CopyToHost` are the only host transfers.
- `Gemm` / `Gemv` map the request onto the probe's CLBlast arguments and return `DeviceBlasStatus` from the integer status. Map `-2044` to `UnsupportedCapability`. Do not throw for a capability skip. Throw only for programmer errors (disposed, wrong precision, null buffer from another context) — or return `InvalidArgument`. Prefer status returns for backend failures so the call is not a numeric miss disguised as an exception. Programmer misuse (`null`, disposed, foreign context) may throw `ArgumentException` / `ObjectDisposedException`; backend and capability failures return status. Document that split.
- `SupportsDouble` comes from `CL_DEVICE_DOUBLE_FP_CONFIG != 0` at open. A later `-2044` still maps to the capability status.

`src/Nivara.Extensions/Blas/ClBlastDeviceBlas.cs` — the public factory. `TryOpen` failure sets `LastDiagnostic` and returns false. `ThrowOnFailure` throws `InvalidOperationException` whose message contains `UNAVAILABLE` and the reason (missing DLL, bad image, or no GPU). No host GEMM on that path.

Add the public symbols to `src/Nivara.Extensions/PublicAPI.Unshipped.txt`.

### Tests

Non-GPU, in the filtered suite (`tests/Nivara.Tests/Blas/ClBlastDeviceBlasTests.cs`):

- Explicit missing path: `TryOpen` returns false, `LastDiagnostic` names the path, `GemmProviders.Current` is unchanged, a small host `MatMul` result is unchanged.
- Bad image: a temp text file passed as `DllPath` yields a diagnostic containing `BadImageFormatException` (or the type name), not a GEMM result.
- `Enter` on a missing path returns null and does not change `ProviderRegistry.Current`.
- A source-level or reflection assertion is not required. The isolation assertion is the unchanged host-span provider slot and the unchanged `MatMul` bytes.

GPU, `[Category("Gpu")]` (`tests/Nivara.Tests/Blas/ClBlastDeviceBlasGpuTests.cs`):

- Skip with an explicit reason when `TryOpen` returns false. Do not fail the filtered CI suite; this category is excluded by `Category!=Gpu`.
- Transposed-B GEMM on a probe shape small enough to also reject the wrong layout (`64x128x96`, and the synthetic `4x6x5` guard). Float tolerance `1e-3`. The result must fail the non-transposed reference (max-abs above `1e-3`, or the probe's `LAYOUT MISMATCH` rule). A pass that matches the non-transposed reading is a test failure.
- GEMV `n=768`, `k=768` (outputs, inputs). Float tolerance `1e-3`.
- One larger probe shape (`8x768` or `square-256`) so the seam is not only the toy guard. Full right-layout max-abs. Wrong-layout full reference only when `m*k*n <= 8_000_000`, matching the probe.
- After `CopyToDevice`, mutate the host arrays, submit, `Finish`, `CopyToHost`. The device result must match the pre-mutation reference. That is the no-hidden-upload assertion.
- Double GEMM `32x64x48`: either max-abs `<= 1e-9`, or `UnsupportedCapability` with `BackendStatus == -2044`. Never a float-sized result presented as double.
- `Enter` then a host `MatMul`: `GemmProviders.Current` and the host result are unchanged across the scope. Dispose restores `ClBlastDeviceBlas.Current`.

### Probe (existing mode, no temp harness)

`tests/Nivara.GpuProbe` already has `clblast`. Do not add a project and do not start a temp harness. Extend that mode with a product-API leg:

- open via `ClBlastDeviceBlas.TryOpen`
- time one cold resident GEMM and a steady median, without a per-round upload
- print upload+download as a separate line
- print managed and OpenBLAS host-span on the same shape when OpenBLAS is available
- do not treat the existing upload-excluded ratio as the stage-6 benefit

Record this in the probe lifecycle note below. Document the new lines in `tests/Nivara.GpuProbe/README.md` only if that README already describes `clblast` output; do not invent a second doc.

### Docs

Update the "Device-buffer BLAS" section of `docs/BLAS.md`:

- the public type name, `TryOpen` / `Enter` / `FillCache`
- DLL search order and the canonical `lib/clblast.dll` location (CLBlast 1.7.0 windows-x64)
- fp64 skip (`-2044`, no silent conversion)
- cache default none; `FillCache` is opt-in and is not called by `TryOpen` or `Enter`
- host-span providers are unchanged
- no speed claim

`docs/BLAS.md` is already in `DocSnippetExtractor.UngatedDocuments`, so a new csharp fence does not need a new classification and is not compiled by the snippet gate. Keep any new fence consistent with the existing BLAS examples. Do not add a fenced block to a gated document.

`docs/research/CLBLAST.md` currently says product integration is not done. Update that status line in the docs commit so the research record does not contradict the code. Do not rewrite the measured tables.

Pin arithmetic, only if this change adds citations or doc references:

- A new `docs/*.md` file is not planned. `ExpectedDocumentCount` stays 62.
- A new `File.cs::Symbol` citation in `docs/BLAS.md` (not currently a cited document, confirm at implementation) moves `ExpectedCitationCount` 112 + N, `ExpectedCodeCitationCount` 59 + N, and `ExpectedCitedDocumentCount` 18 + 1. Extend the pin comment arithmetic; do not bump a bare number.
- A new `docs/` cross-link moves `ExpectedDocumentReferenceCount` (829 + N). Recount rather than guess. If no new citation or link is added, leave the pins alone.

No new ADR. Do not edit the ADR index in `AGENTS.md`.

## Blast radius

- New public types in `Nivara` and `Nivara.Extensions`. Additive. `PublicAPI.Unshipped.txt` for both packages. No `CompatibilitySuppressions.xml` change expected. No `PackageValidationBaselineVersion` bump.
- `IGemmProvider`, `IGemvProvider`, `ProviderRegistry`, `GemmProviders`, `GemvProviders`, `TensorsHelper.MultiplyCore` are not modified. Downstream host-span callers (`NivaraBlas`, `SpaceOps`, MatMul) are unaffected if that holds. The isolation tests pin it.
- New files under `src/Nivara/Device/` and `src/Nivara.Extensions/Blas/`. No Silk files. No new package reference.
- `ClBlastProbe` gains a product-API timing leg. Existing probe cases stay. A wrong edit there can change the research record's reproduction command; keep the current cases and add a labeled section.
- Docs: `docs/BLAS.md`, a status line in `docs/research/CLBLAST.md`, and `DocsCoveragePins` only if citations or references move.
- Tests: new fixtures in `tests/Nivara.Tests`. GPU fixture is `Category("Gpu")` so `Category!=Gpu` CI does not run it. A test over 2 seconds must carry that category or `Performance`. The snippet gate is untouched if no gated fence changes.

## Verification

Ask before any full-suite `dotnet test`. Targeted runs are in scope once the plan is cleared:

- `dotnet build Nivara.slnx -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~ClBlastDeviceBlas"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the PR
- If `docs/` changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- GPU leg, only with `lib/clblast.dll` present: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~ClBlastDeviceBlasGpu"`
- Product-API timing leg is human-run (or run only after explicit approval), sequentially, Release: `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast`

Do not claim a benefit from a run that was not executed.

## Planned commits

1. `docs: plan CLBlast device-buffer backend in TODO.md` (this file)
2. `Add core-neutral device BLAS contracts` — interfaces, status, requests, unshipped public API. No vendor types.
3. `Add the CLBlast device-buffer backend` — interop, context, buffers, `ClBlastDeviceBlas`, unshipped Extensions API. No `FillCache` call on the open path.
4. `Test CLBlast device-buffer isolation and resident GEMM/GEMV` — non-GPU diagnostics plus `Category("Gpu")` correctness, including the wrong-transpose failure and the mutated-host no-upload check.
5. `Report cold and steady CLBlast product-API time separately` — extend the existing `clblast` probe. No speed claim.
6. `Document the CLBlast device-buffer API and DLL setup` — `docs/BLAS.md`, research status line, pin arithmetic only if the counts move.

## Probe lifecycle

Step 0: `tests/Nivara.GpuProbe` already has `clblast` (`ClBlastProbe.Run`). It answers call shape, tolerances, fp64 skip, and upload-excluded timing. It does not answer stage 6, because those ratios exclude upload and do not go through the product API. No temp harness. Extend that mode in commit 5. No `tests/` project to create. Nothing to delete from temp.

## Grounding (G1)

Done after commit `480c34fe`. Implementation waits on clearance of decisions 1 and 2, and of the resolver amendment below.

Official docs:

- [Native library loading](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/native-library-loading): one `SetDllImportResolver` per assembly. Returning `IntPtr.Zero` falls back to the default search. Absolute paths are not varied.
- [SetDllImportResolver](https://learn.microsoft.com/en-us/dotnet/api/system.runtime.interopservices.nativelibrary.setdllimportresolver): a second resolver for the same assembly fails. The exceptions list says `ArgumentException`; the remarks say `InvalidOperationException`. Either way, do not call it from the CLBlast type.
- [Source-generated P/Invoke](https://learn.microsoft.com/en-us/dotnet/standard/native-interop/pinvoke-source-generation): `LibraryImport` on `static partial` methods. No `CallingConvention` property; x64 Windows has one convention, which is what `OpenBlasInterop` already relies on. The project must allow unsafe blocks. Extensions already does.

Code-memory / source:

- Host-span dispatch is only `TensorsHelper.MultiplyCore` (`src/Nivara/Tensors/TensorsHelper.cs::MultiplyCore`). It reads `GemvProviders.Current` when `bTransposed && aRows == 1`, else `GemmProviders.Current` when `aRows > 1` and `T` is float or double. Both currents read `ProviderRegistry.Current`. Nothing else in core reads those slots.
- `OpenBlasInterop` (line 70) already owns the Extensions assembly resolver and returns `IntPtr.Zero` for any library name other than `libopenblas`. A CLBlast resolver cannot be added beside it.
- No `IDeviceBuffer`, `IDeviceBlasContext`, or `ClBlastDeviceBlas` symbol exists. The probe preload path is `ClBlastProbe.TryResolveClBlast`.

Amendment: preload `clblast.dll` with `NativeLibrary.Load`. Do not register a second resolver. Do not edit `OpenBlasInterop` unless a later compile shows the already-loaded module is not visible to `LibraryImport` — that would be a new decision, not a silent resolver merge.

Blast radius still holds: no change to `IGemmProvider`, `IGemvProvider`, `ProviderRegistry`, or `MultiplyCore`. The new risk is process-global native load order (first successful `Load` wins), which the OpenBLAS path already has. The explicit-path rejection covers it.

`lib/clblast.dll` is present (decision 3). It is gitignored. Do not commit it.

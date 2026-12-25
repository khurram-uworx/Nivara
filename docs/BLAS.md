# OpenBLAS / CPU BLAS backend (opt-in)

Detailed reference for Nivara's opt-in native CPU BLAS path. For the acceleration overview (TensorPrimitives/runtime SIMD + BLAS + Silk GPU), see [ACCELERATION.md](ACCELERATION.md). For probe measurements and decision record, see [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md).

## Status

- **Opt-in only:** `Nivara.Extensions.Blas` (`NivaraBlas`).
- **Default:** managed CPU path (no native BLAS).
- **No silent fallback:** if no provider is registered or initialization fails, BLAS is not used (set `BlasOptions.ThrowOnFailure` / pass `throwOnFailure: true` to fail loudly instead).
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
| `NivaraBlas.UseBlas(...)` | Register OpenBLAS providers process-wide (auto-discovery, explicit DLL path, or `BlasOptions`). Returns `bool`. |
| `NivaraBlas.UseBlas(Action<BlasOptions>)` | Same with options (`DllPath`, `ThreadCount`, `OpenBlasThreads`, `ThrowOnFailure`). |
| `NivaraBlas.EnterBlas(...)` | Scoped registration (`IDisposable` restores previous registration and OpenBLAS thread count). Returns `null` on failure. |
| `NivaraBlas.UseManaged()` | Unregister providers and restore saved OpenBLAS thread count. |
| `NivaraBlas.LastDiagnostic` | Last registration/initialization message. |

**Threading knobs:**

- `ThreadCount` (default `1`) = Nivara row-block count for GEMM (not OpenBLAS internal threads).
- `OpenBlasThreads` (default `1`) sets `openblas_set_num_threads(...)` once at registration to avoid oversubscription.

### Usage

```csharp
using Nivara.Extensions.Blas;

// Auto-discover libopenblas.dll.
if (NivaraBlas.UseBlas())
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

using (NivaraBlas.EnterBlas(path: null, threadCount: 1, openBlasThreads: 1))
{
    // BLAS active here; restored on dispose.
}
```

Options form:

```csharp
NivaraBlas.UseBlas(o =>
{
    o.DllPath = null;      // auto-discover
    o.ThreadCount = 1;     // Nivara row chunks
    o.OpenBlasThreads = 1; // OpenBLAS pool
});
```

## DLL acquisition and search order

`libopenblas.dll` is resolved in this order:

1. Explicit path passed to `UseBlas`/`EnterBlas` (honored on first load; a different later explicit path is rejected with a diagnostic).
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

- `src/Nivara.Extensions/Blas/NivaraBlas.cs` — public API / `BlasOptions`.
- `src/Nivara.Extensions/Blas/OpenBlasGemmProvider.cs`, `OpenBlasGemvProvider.cs` — providers.
- `src/Nivara.Extensions/Blas/OpenBlasInterop.cs` — P/Invoke, DLL resolution, ABI/config checks.
- `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs` — core seam.

## Device-buffer BLAS (separate seam)

CLBlast is a device-buffer API (`cl_mem` + command queue), not a host-span `IGemmProvider`/`IGemvProvider` backend. A host-span adapter would upload and download on every call, so it is not a valid OpenBLAS-style provider. ADR-013 keeps these CPU providers unchanged and requires a separate core-neutral device-buffer GEMM/GEMV seam, implemented in Extensions, with explicit buffer ownership and queue synchronization. No product backend ships yet. The standalone probe remains `dotnet run -c Release --project tests/Nivara.GpuProbe -- clblast`.

## Related docs

- [ACCELERATION.md](ACCELERATION.md) — acceleration overview.
- [../tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md) — probe and measurements.
- [../tests/Nivara.GpuProbe/README.md](../tests/Nivara.GpuProbe/README.md) — GPU probe modes, including the standalone CLBlast assessment.
- [research/CLBLAST.md](research/CLBLAST.md) — CLBlast probe findings and memory-model mismatch.
- [adr/013-device-buffer-blas-seam.md](adr/013-device-buffer-blas-seam.md) — accepted design for a separate CLBlast/device-buffer GEMM/GEMV seam.

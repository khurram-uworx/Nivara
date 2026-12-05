# OpenBLAS / CPU BLAS backend (opt-in)

> **Probe/spike & measurements:** [tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md) — A/B probes (`blas` mode, `--cpu-gemm`/`--cpu-gemv`), measured results, and the decision record.
>
> **Status (summary):** Opt-in native BLAS via `Nivara.Extensions.Blas` (`NivaraBlas`). Default is the managed path; there is no silent fallback to native BLAS. GEMM is routed through `IGemmProvider`; single-row GEMV through `IGemvProvider`. See the probe doc for measured shape-dependent gains and the recorded decision to keep BLAS opt-in.

This page is the CPU BLAS counterpart of the GPU story in [ACCELERATION.md](ACCELERATION.md). It documents the shipped, opt-in OpenBLAS integration in `Nivara.Extensions`. For the historical probe record (including the 2026-11-10 measurements and the MKL/OpenBLAS comparison rationale), see the probe doc above.

## Why MKL was never prioritized (short overview)

Intel oneMKL was considered early as the obvious “MKL-class” CPU matmul option, but it was never prioritized for shipping in Nivara:

- **Size and deployment.** The oneMKL redistributable is large (hundreds of MB on disk in practice) compared to a single OpenBLAS DLL (~49 MB for the tested release). Shipping or even requiring it raises packaging and download cost for a library that stays dependency-free in core.
- **Acquisition and friction.** There is no official NuGet package path comparable to the lean, single-DLL story used in our probe; MKL is typically installed separately or bundled in larger stacks (e.g. Torch ships its own copy). That complicates a small, opt-in “drop a DLL next to the app” story.
- **Licensing/redistribution posture.** oneMKL is redistributable under Intel’s terms, but the operational burden (size, support matrix) outweighed the benefit once we had a measured alternative.
- **What we measured.** The probe used **OpenBLAS 0.3.34** (single `libopenblas.dll`, CBLAS ABI) as the lean candidate and measured it on real shapes; see [tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md). MKL was not re-measured on this box because the decision hinged on “does any tuned native BLAS beat the managed path enough to justify native opt-in?” and OpenBLAS answered that question for the evaluated shapes.
- **Product stance unchanged.** Core remains dependency-free. Any native BLAS stays in `Nivara.Extensions`, opt-in, off by default. The managed path is the fallback and remains bit-identical in behavior when no provider is registered.

If you need MKL specifically (e.g. to match a particular vendor wheel), the CBLAS ABI surface is similar; this repo does not ship an MKL binding or package today.

## What ships (today)

- **Assembly:** `Nivara.Extensions` (`Nivara.Extensions.Blas` namespace).
- **Providers:** `OpenBlasGemmProvider` (dense GEMM) and `OpenBlasGemvProvider` (single-row GEMV). Both are registered together by the public entry points below.
- **Registration is process-wide** (no execution context flows through `MultiplyCore`/GEMV today). Use scoped registration to restore state.
- **Default behavior:** No provider registered → managed kernels in core (`TensorsHelper`/`GradKernels` paths). Enabling BLAS does not change the public math API; it changes the dense float/double matmul/GEMV backend when registered.

### Public API (quick reference)

| API | Purpose |
|---|---|
| `NivaraBlas.UseBlas(...)` | Register OpenBLAS providers (process-wide) using auto-discovery or an explicit DLL path, or via `BlasOptions`. Returns `bool` (success). |
| `NivaraBlas.UseBlas(Action<BlasOptions>)` | Same with options object (`DllPath`, `ThreadCount`, `OpenBlasThreads`). |
| `NivaraBlas.EnterBlas(...)` | Register scoped to an `IDisposable`; dispose restores previous registration and previous OpenBLAS thread count. Returns `null` on failure. |
| `NivaraBlas.UseManaged()` | Unregister providers and restore the OpenBLAS thread count saved at registration time. |
| `NivaraBlas.LastDiagnostic` | Last registration/initialization message (path, config, or failure detail). |

**Threading knobs (read carefully):**

- `ThreadCount` (default `1`) is the **Nivara row-block count** for GEMM: the provider splits rows across tasks and calls OpenBLAS single-threaded per chunk in the hybrid shape. It is **not** the OpenBLAS internal thread pool size.
- `OpenBlasThreads` (default `1`) sets `openblas_set_num_threads(...)` once at registration (process-wide). This avoids oversubscription when Nivara already parallelizes across rows.

### Minimal usage

```csharp
using Nivara.Extensions.Blas;

// Auto-discover libopenblas.dll from the standard locations (see below).
if (NivaraBlas.UseBlas())
{
    // Dense float/double MatMul and GEMV now route through OpenBLAS when providers apply.
}
else
{
    // Inspect NivaraBlas.LastDiagnostic for the reason.
}
```

Scoped registration (recommended in libraries/tests that must not leak global state):

```csharp
using Nivara.Extensions.Blas;

using (NivaraBlas.EnterBlas(path: null, threadCount: 1, openBlasThreads: 1))
{
    // BLAS active here; restored on dispose.
}
```

Or via options:

```csharp
NivaraBlas.UseBlas(o =>
{
    o.DllPath = null;           // auto-discover
    o.ThreadCount = 1;          // Nivara row chunks
    o.OpenBlasThreads = 1;      // OpenBLAS pool
});
```

### DLL acquisition and search order

The interop resolves `libopenblas.dll` (via a custom `DllImportResolver`) in this order:

1. **Explicit path** supplied to `UseBlas(path, ...)` / `EnterBlas(path, ...)` (honoured on the process’s first OpenBLAS load; if a different file was already loaded, a later different explicit path is rejected with a diagnostic).
2. Candidate files checked in order:
   - `<appbase>/../../../../lib/libopenblas.dll` (walking up from `bin/.../net*/` to repo root in typical dev layouts)
   - `<cwd>/lib/libopenblas.dll`
   - `<appbase>/libopenblas.dll`

**Canonical dev location:** `lib/libopenblas.dll` at the repository root (gitignored). The recommended test artifact is **OpenBLAS 0.3.34 (x64)** from the official release:  
`https://github.com/xianyi/OpenBLAS/releases/tag/v0.3.34` (asset `OpenBLAS-0.3.34-x64.zip`). Extract `libopenblas.dll` into `lib/`.

If nothing is found, `TryInitialize` returns `false` with a message naming the expected path and download URL; `NivaraBlas.UseBlas` returns `false` and sets `LastDiagnostic`.

### ABI and platform notes

- **LP64 only.** The binding asserts the OpenBLAS build is not ILP64 (`USE64BITINT` in `openblas_get_config()`). ILP64 would misread dimensions; initialization fails loudly instead.
- **x64 Windows focus.** The `LibraryImport` declarations use the platform default calling convention (correct on x64). This binding is not written for x86 Cdecl/StdCall differences.
- **Row-major mapping.** The providers call CBLAS in row-major form matching Nivara’s row-major layouts (`MatMulTransposedB` / transposed-B paths as implemented in `OpenBlasGemmProvider`). Details and the historical “swapped vs plan” note live in the probe doc.

### What stays on the managed path

Even with BLAS registered, the following are **not** replaced by this integration:

- Non-dense-float/double cases handled by core generic paths (e.g. other numeric types, null-masked semantics, transposes materialized in managed code where applicable).
- Any behavior outside `IGemmProvider` / `IGemvProvider` contracts. The provider is consulted only for supported dense float/double matmul/GEMV shapes as implemented in core.

### Constraints and gotchas

- **Two pools risk.** If you set `OpenBlasThreads > 1` while also using Nivara’s row parallelism (`ThreadCount > 1`) you can oversubscribe. The default hybrid is `ThreadCount` set by the caller policy and `OpenBlasThreads = 1` (see probe recommendations).
- **Process-wide state.** Registration affects the whole process. Prefer `EnterBlas` / `UseManaged` in scoped flows.
- **No silent fallback.** If registration fails, BLAS is not used; callers fall back to managed only because no provider is registered. There is no “try BLAS then silently ignore errors mid-compute” behavior in the registration path.

## Where to look in the repo

- `src/Nivara.Extensions/Blas/NivaraBlas.cs` — public entry points and `BlasOptions`.
- `src/Nivara.Extensions/Blas/OpenBlasGemmProvider.cs`, `OpenBlasGemvProvider.cs` — provider implementations.
- `src/Nivara.Extensions/Blas/OpenBlasInterop.cs` — P/Invoke, DLL resolution, ABI/config checks.
- Core seam: `src/Nivara/GemmProvider.cs`, `src/Nivara/GemvProvider.cs`, `src/Nivara/ProviderRegistration.cs` (internal registration holder).

## Related docs

- [ACCELERATION.md](ACCELERATION.md) — acceleration overview (GPU + CPU context).
- [ROADMAP-SUGGESTION.md](ROADMAP-SUGGESTION.md) — earlier options discussion (historical).
- Probe and measurements: [tests/Nivara.SimdProbe/BLAS.md](../tests/Nivara.SimdProbe/BLAS.md).

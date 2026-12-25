# Host BLAS session and a consumer-facing BLAS doc

`docs/BLAS.md` reads as one BLAS switch. It is two call shapes. A library user who wants CLBlast when OpenCL is available, and OpenBLAS otherwise, cannot multiply their own spans on the CPU side: `UseOpenBlas` returns `IDisposable?` and only registers an internal provider. `UseClBlast` is the only public multiply, and it takes device buffers.

## GitHub issues log

- No issues yet. Create one at discovery time (`gh issue create --repo khurram-uworx/Nivara`) and record the number here. Do not hold deferred work in memory.

## Problem

1. There is no public host-span GEMM/GEMV. After `UseOpenBlas`, Nivara's own dense float/double `MatMul` (`TensorsHelper.MultiplyCore`, SpaceOps Gram, AutoDiff `MatMul` that reaches it) uses OpenBLAS. A caller with their own spans has nothing to call.
2. The two seams are not substitutes. `UseClBlast` does not register `IGemmProvider` / `IGemvProvider`. A host-span adapter that uploads and downloads per call is the design ADR-013 refused.
3. `docs/BLAS.md` leads with DLL search, threading, and LP64. The title is "OpenBLAS / CPU BLAS backend". `docs/ACCELERATION.md` still describes native BLAS as OpenBLAS-only. `tests/Nivara.SimdProbe/BLAS.md` links to `#why-mkl-was-never-prioritized-short-overview`, which is not a heading.

## Decision already made

Docs plus a callable host session. No `UsePreferred`. No CLBlast registration behind `IGemmProvider`. No public managed span GEMM. No host request/offset type.

`UseOpenBlas` is unshipped relative to package baseline 1.5.8 (`PublicAPI.Shipped.txt` has `NivaraBlas`, `LastDiagnostic`, and `UseManaged` only). Changing its return type is an unshipped edit. Do not add a `CompatibilitySuppressions.xml` entry unless pack validation against 1.5.8 actually fails.

## Proposed changes

### 1. `OpenBlasHostBlas`

New sealed public type in `Nivara.Extensions.Blas`. Implements `IDisposable`. Constructor is internal. `NivaraBlas.UseOpenBlas` (all four overloads) returns `OpenBlasHostBlas?` instead of `IDisposable?`. Existing `using` / `IDisposable?` call sites still compile.

The session holds the `OpenBlasGemmProvider` and `OpenBlasGemvProvider` created at registration and calls those. It does not read `ProviderRegistry.Current`. Dispose moves the current private `RegistrationScope` logic: restore the previous host registration and the saved OpenBLAS thread count. Registration for Nivara `MatMul` is unchanged.

Public methods match the CLBlast short calls, not the internal provider argument order:

- `Gemm(ReadOnlySpan<float|double> a, b, Span<T> c, int m, int n, int k, bool bTransposed)` forwards to `MatMul(..., m, k, n, bTransposed)`.
- `Gemv(ReadOnlySpan<T> a, ReadOnlySpan<T> x, Span<T> y, int outputs, int inputs)` forwards to `Gemv(x, a, y, outputs, inputs)`.

`m` is rows of A and C, `n` is columns of C, `k` is the shared dimension. `bTransposed: true` means B is stored `[n, k]`. Alpha is 1, beta is 0. No offsets: the caller slices.

Validation is on the session. The internal provider's early return on non-positive dimensions stays, because `MultiplyCore` already guards that path.

- Non-positive `m` / `n` / `k` / `outputs` / `inputs` throw `ArgumentOutOfRangeException`.
- A span shorter than `m*k`, `k*n`, or `m*n` (GEMV: `outputs*inputs`, `inputs`, `outputs`) throws `ArgumentException`.
- A call after dispose throws `ObjectDisposedException`. The DLL stays loaded.

No `DeviceBlasStatus`. Failure to load the DLL remains the `null` return from `UseOpenBlas`.

XML docs on every new public member (`GenerateDocumentationFile` is on). Update `src/Nivara.Extensions/PublicAPI.Unshipped.txt` for the four return types plus the new type and its members. Let the public-API analyzer name any missed line; do not guess an explicit interface-map entry if `Dispose` is implicit.

Amend the unreleased changelog breaking bullet so it names `OpenBlasHostBlas` and the host `Gemm` / `Gemv`. This is not a new break against 1.5.8.

### 2. Tests

Add cases beside `BlasSmokeTests`. Same `Assert.Ignore` when `libopenblas.dll` is absent. Fixture stays `[NonParallelizable]`.

- Transposed-B `Gemm` matches a small reference and does not match the non-transposed reading.
- `Gemv` matches `y = A * x`.
- A small double `Gemm`.
- Non-positive dimension, short span, and disposed session throw.
- Outer `Gemm` still matches after an inner `UseOpenBlas` has replaced the process-wide slot (captured provider, not the registry).

### 3. Docs

Rewrite `docs/BLAS.md`. Title is no longer "OpenBLAS / CPU BLAS backend". Lead with a choice table and the consumer branch: try `UseClBlast` for a resident loop; on null, read `LastDiagnostic`, then `UseOpenBlas` and call `Gemm` / `Gemv`; if that is also null, Nivara `MatMul` stays managed. There is no third public span GEMM.

State what the branch does not do:

- Opening CLBlast does not make host `MatMul` use the GPU.
- Opening OpenBLAS does not upload.
- A per-call upload / `Gemm` / download wrapper is the adapter ADR-013 refused.
- `LastDiagnostic` is one string. Read it before the next `Use*` call.
- `cpu.Gemm` uses that session's provider. Nivara `MatMul` uses whichever host registration is current.
- The OpenBLAS thread count is process-wide. A nested `UseOpenBlas` overwrites it.

Demote DLL search, LP64, threading knobs, and the cache note to reference sections. Keep the facts.

Same change, one-line corrections only:

- `docs/ACCELERATION.md` native-BLAS bullet points at the choice and names both seams.
- `tests/Nivara.SimdProbe/BLAS.md` anchor becomes the real heading slug. Do not rewrite the probe record.
- Leave the inference CLI note ("OpenBLAS is opt-in for this sample"). Do not teach the sample to call `Gemm`.

No new `File.cs::Symbol` citations. `docs/BLAS.md` stays ungated. After the rewrite, extend the arithmetic in `DocumentationSnippetTests` for the net `csharp` fence delta (ungated 148, total 267). A new fence is unverified, and the comment has to say so.

## Blast radius

- `NivaraBlas.UseOpenBlas` return type: callers are samples (`NivaraInference`, `NivaraIncident`), `BlasSmokeTests`, `SpaceOpsBlasParityTests`, `BlasProbe`, `ClBlastProbe`, and the docs. All use `using`, `is not null`, or `IDisposable?`. Source-compatible if the new type implements `IDisposable`.
- `ProviderRegistry` / `MultiplyCore` / SpaceOps Gram: unchanged. The session does not replace that slot's contract.
- `OpenBlasGemmProvider` / `OpenBlasGemvProvider`: stay internal. New caller is the session only.
- `UseClBlast` / `ClBlastDeviceBlas`: unchanged.
- Public surface: `Nivara.Extensions` unshipped API only. Core public API does not move.
- Docs pins: snippet-count assertion only if the fence count moves. Citation pins do not move if no new symbol citations are added. `docs/TODO.md` is excluded from the doc scan.

## Verification

- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` and fix public-API analyzer lines.
- Targeted Release tests: `FullyQualifiedName~BlasSmokeTests` plus any new fixture in that file. Ask before a suite wider than that. The human already asked to test the branch / PR test plan after the PR exists; that is the post-PR run, not a license to start the full suite during implementation.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before the docs commit and again before calling the branch done.
- Docs-namespace tests if `docs/` changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- Pack validation (`dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`) only if the unshipped edit is rejected. Expect no suppression.

## Planned commits

1. `docs: plan host BLAS session and consumer docs in TODO.md` (this file).
2. Return `OpenBlasHostBlas` from `UseOpenBlas`, with host `Gemm` / `Gemv`, public-API lines, and the unreleased changelog amendment.
3. Test the host session multiply, argument contract, and captured-provider behavior.
4. Rewrite `docs/BLAS.md` around the consumer choice, fix the one-line pointers, and update the snippet-count pin if the fence count moves.

Grounding (G1) runs after commit 1 and before commit 2. Implementation starts only after that pass is clear, or after the human resolves anything it surfaces.

## Out of scope

- `UsePreferred` or any selector that hides the branch.
- Registering CLBlast behind `IGemmProvider` / `IGemvProvider`.
- A public managed span GEMM for the both-null case.
- Host offsets, leading-dimension overrides, or alpha/beta.
- Teaching `samples/NivaraInference` to call `Gemm`.
- Silk. CLBlast is not a Silk replacement.

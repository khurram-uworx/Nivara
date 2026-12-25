# ADR-013: Device-buffer GEMM/GEMV seam

**Status:** Accepted
**Date:** 2026-12-25
**Issue:** #2020

## Context

PR #2019 added a standalone CLBlast probe that drives S/D GEMM and GEMV through raw OpenCL P/Invoke. The probe proves the CLBlast call shape works from .NET and no Silk.NET/OpenCL dependency is required.

CLBlast operates on device memory:

- operands are `cl_mem` buffers;
- calls are submitted to a `cl_command_queue`;
- compute is queued rather than returned as a synchronous host-span result; and
- outputs remain on the device until explicitly read back.

Nivara already has host-span BLAS seams:

- `IGemmProvider.MatMul(ReadOnlySpan<float>, ReadOnlySpan<float>, Span<float>, ...)`
- `IGemmProvider.MatMul(ReadOnlySpan<double>, ReadOnlySpan<double>, Span<double>, ...)`
- `IGemvProvider.Gemv(ReadOnlySpan<float>, ReadOnlySpan<float>, Span<float>, ...)`
- `IGemvProvider.Gemv(ReadOnlySpan<double>, ReadOnlySpan<double>, Span<double>, ...)`

Those contracts are intentionally small and fit host-call native libraries. Adapting CLBlast to upload A/B, download C/Y, and repeat the host round trip for every call would discard the reason to use a device backend and would make it misleading to present CLBlast as a provider behind `IGemmProvider` or `IGemvProvider`.

## Decision

### 1. Separate host-span and device-buffer seams

Keep `IGemmProvider` and `IGemvProvider` unchanged. They remain process-wide opt-in host-span contracts for dense CPU float/double kernels. In particular:

- do not add `cl_mem`, queue handles, or OpenCL concepts to them;
- do not implement CLBlast as a host-span adapter;
- do not change the managed fallback rules or provider registration behavior described by the CPU BLAS seam.

Add a separate device-buffer BLAS seam for backend-owned buffers and command queues. Its host-facing shape is an extension seam, not a replacement for the CPU provider interfaces.

The device seam has these responsibilities:

- allocate and own backend-specific device buffers;
- expose opaque or backend-neutral buffer and queue handles;
- submit row-major float/double GEMM and GEMV operations;
- let callers keep operands resident across repeated calls; and
- return queued or synchronized status according to the chosen execution contract.

### 2. Abstraction ownership

The backend-neutral abstraction belongs in **Nivara core**, but backend-specific objects belong in **Nivara.Extensions**.

Core defines the contracts and only backend-neutral concepts: device context, buffer lifetime, command queue, matrix/vector operation descriptors, layout/transpose metadata, and capability/error results. Core does not reference OpenCL, CLBlast, Silk.NET, or vendor binaries.

Nivara.Extensions provides concrete backend implementations. The CLBlast implementation owns the OpenCL/CLBlast P/Invoke details and maps the core-neutral contracts to `cl_mem` and `cl_command_queue`.

The probe remains a separate implementation first. A production implementation may reuse CLBlast P/Invoke patterns from `tests/Nivara.GpuProbe/OpenCl/ClBlastProbe.cs`, but only after the public/core contracts and ownership rules are added and reviewed.

### 3. Coexistence and selection

CPU-span and device-buffer backends are distinct routes:

- `IGemmProvider` / `IGemvProvider` cover existing managed tensor operations that explicitly fit the host-span provider contract.
- the device-buffer seam covers callers that already have or can allocate backend device buffers and queues.
- core tensor-to-device orchestration is a separate follow-up decision; it is not implicit in this ADR.

Backend selection must be explicit. A caller chooses CPU-span `NivaraBlas` registration or a device context/backend registration; registration must not silently switch between memory domains. Managed or CPU fallback is allowed only at an explicit host-span API boundary, never by inserting hidden upload/download calls into `IGemmProvider` or `IGemvProvider`.

A later tensor integration may select a device route when both operands, output, context, and backend registration are compatible. Otherwise it must remain on the managed/CPU path or require an explicit host/device copy.

### 4. Ownership and synchronization

Buffers and queues are resource objects, not raw `nint` values exposed as the primary API.

- a device buffer is scoped to a device/context and has a single documented ownership/lifetime rule;
- a context/queue is acquired explicitly or supplied by the caller;
- GEMM/GEMV calls do not take ownership of caller-owned buffers;
- allocations owned by Nivara are disposable and cannot outlive their context;
- host reads/writes require an explicit copy operation and completion/fence policy;
- call status records which operation and backend state failed, rather than being reduced to a generic provider boolean.

CLBlast submissions are asynchronous relative to host completion. The API should represent that by allowing queue submission to return without host synchronization and by providing an explicit flush/finish/barrier operation. Correctness probes should finish the queue before reading buffers.

### 5. Float/double and layout contract

The first promoted contract must cover the same shapes as the probe:

- float row-major GEMM: `C = A * B` and `C = A * Bᵀ`;
- double row-major GEMM under the same layout/transpose rules;
- float row-major GEMV: `y = A * x`;
- double row-major GEMV under the same layout/transpose rules.

The contract must preserve dimensions and leading dimensions explicitly. It must not infer layout by tensor shape alone.

Double precision is capability-gated. The implementation reports/throws `CLBlastNoDoublePrecision`-class or backend capability failures for unsupported devices; it must not silently convert double buffers to float or return incorrect results.

### 6. Error, capability, and fallback policy

The device provider:

- reports unavailable native libraries and unsupported device capabilities explicitly;
- does not silently fall back to host copies;
- does not register itself when required device capabilities cannot be established;
- preserves backend status and queue/context errors in diagnostics;
- keeps cold kernel tuning/compilation behavior out of normal host timing and records its first-call cost separately.

CLBlast is not a replacement for hand-authored Silk kernels. Silk remains the seam for fused, quantized, shape-specialized, or model-specific kernels. CLBlast is a candidate generic GEMM/GEMV backend when keeping data on an OpenCL device is the goal.

## Follow-up implementation plan

A small implementation should proceed in these stages:

1. Add core-neutral device buffer/context/queue interfaces and public API baseline entries. Keep the interfaces free of vendor/native types.
2. Add an Extensions-only CLBlast provider and scoped registration API, with explicit context/queue/buffer wrappers.
3. Port the probe's four basic cases — S/D GEMM and S/D GEMV — to the new seam without host upload/download on steady-state calls.
4. Use the probe shapes for correctness tests, with float and double tolerances defined separately and double skipped only through an explicit capability result.
5. Add scoped and process-wide selection tests that prove host-span, managed, and device routes never share hidden state or silently copy across memory domains.
6. Measure cold and steady-state calls separately. Promote the backend only if resident-buffer GEMM/GEMV has a defensible benefit over the CPU-span and managed paths.
7. Document the public API and acquire DLL/setup instructions in `docs/BLAS.md`.

The issue is complete when this ADR and the existing probe together define the contract; a later issue may implement stages 1-7.

## Consequences

### Positive

- CLBlast can keep operands resident on an OpenCL device and avoid per-call host copies.
- The existing CPU and managed APIs remain backward-compatible.
- Core stays independent of OpenCL and CLBlast native dependencies.
- Selection, ownership, synchronization, and capability behavior are explicit.

### Negative / costs

- The public API becomes larger and must distinguish host-span and device-buffer memory domains.
- Buffer/context lifetimes and queued execution require more careful disposal and synchronization tests.
- Core tensor integration may require host/device copy APIs that do not exist yet.
- First-call tuning/compilation can be expensive and backend-dependent.

### Risks / red flags

- A hidden upload/download adapter behind `IGemmProvider` or `IGemvProvider` would hide device latency and violate this ADR.
- Exposing raw handles without context ownership rules would make lifetime and use-after-free bugs easy.
- An eager `Finish()` after every call would preserve correctness but remove the residency benefit.
- Registering a device backend globally could change otherwise independent tensor work; selection and scope need explicit tests.

# TODO: Fuse RMSNorm+residual forward+backward for SmolLM/Qwen (#1460)

## Problem

Issue [#1460](https://github.com/khurram-uworx/Nivara/issues/1460) (milestone 1.5.5, deferred from #1453) asks to fuse RMSNorm (with residual add where applicable) forward and backward on Silk for SmolLM/Qwen. RMSNorm/residual are memory-bandwidth bound; fusion reduces reads/writes and dispatches. Scope covers forward and backward, includes residual-add fusion variant, and requires parity tests against unfused/reference path.

## Grounding (G1) — required before implementation

- [x] Ground via microsoft-learn MCP: searched OpenCL/kernel fusion and interop; results were DirectML/WDDM/WinRT interop/general GPU memory docs, not OpenCL-kernel-specific. No contradictory .NET/OpenCL API guidance found; fusion rationale is standard memory-bandwidth reduction (consistent with general GPU fusion guidance). No .NET Tensor/OpenCL API assumptions invented.
- [x] Navigate codebase with code-memory MCP + grep: confirmed RMSNorm/Add/RmsNormBackward sites in SmolLM runner, Qwen runner, LlamaLoRATrainer. `RmsNormBackward` callers are only `SilkLlamaLoRATrainer.cs:667,752,780` (+ Kernel/Launcher defs). No existing `rms_norm_residual`/fused backward kernel in `src/Nivara.Extensions/Silk/`.
- [x] Blast radius stated below. Decisions/red flags surfaced for human confirmation before implementation.

### Grounding notes

- microsoft-learn: OpenCL-specific kernel-fusion docs not available; general GPU fusion/memory-bandwidth rationale confirmed. No applicable .NET Tensors/Vectors API in scope (Silk OpenCL kernels).
- code-memory: mapped `SilkKernels.RmsNorm`/`RmsNormBackward`, `LayerNormResidual` reference, `GemmGemvAdd*` residual patterns, SmolLM/Qwen runner Add+RmsNorm pairs, LlamaLoRATrainer forward Add+RmsNorm and backward RmsNormBackward+Add sites.
- Blast radius: `SilkKernels.cs` (new kernels + KernelNames catalog), `SilkLauncher.cs`, `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs`, `SilkLlamaLoRATrainer.cs`, GPU tests. Internal Silk only; no public API change expected.

### Decisions / red flags for human (G1 gate)

1. **Forward kernel semantics (pre-norm):** fused op needs two outputs: `residualOut = residual + delta` (written back, may alias residual input) and `normedOut = rmsnorm(residualOut)*gamma`. This differs from `LayerNormResidual` (normed-only output) but matches pre-norm `Add; RmsNorm` pattern. Proposed name: `rms_norm_residual`.
2. **Backward fusion:** fuse `RmsNormBackward` + residual-gradient `Add(dx, dResidualIn, dx)` into `rms_norm_backward_residual` (or equivalent) taking `dResidualIn` and writing `dx += rmsnorm_backward_dx`. Keep unfused `RmsNormBackward` for final norm / non-residual cases.
3. **"Where applicable" scope:** fuse only actual `Add(..., x, x, n); RmsNorm(x, ...)` / `RmsNormBackward(...); Add(..., dx, dx, n)` pairs. Decode paths where residual is already fused into `GemmGemvAdd`/`MlpBlock`/`DecodeOproj` remain unchanged. First input norm with no preceding Add remains unfused.
4. **Training scope:** issue names SmolLM/Qwen; backward path is `SilkLlamaLoRATrainer` (Llama-family, already used by SmolLM LoRA parity tests). I plan to cover this trainer. Please confirm if any Qwen-specific trainer path is also in scope.

## Current pattern (code-memory/source)

### Forward (prefill / non-decode fused paths)

Pre-norm pattern in `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs`, `SilkLlamaLoRATrainer.cs`:

```csharp
Gemv/GemmWithLora(..., projected.Handle, ...);
SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, n); // residual
SilkLauncher.RmsNorm(runtime, x.Handle, w.PostNormW, normed.Handle, rows, hiddenDim, eps);
```

Also final norm after last MLP residual. First input norm of a forward pass has no preceding residual add (embedding output) — "where applicable" excludes it.

### Forward (decode)

Decode uses `RmsNormGemv*` (norm fused into projection) and `GemmGemvAdd*` / `MlpBlock` / `DecodeOproj` (residual fused into projection/down). Standalone `Add+RmsNorm` pairs are generally absent in decode; fusion opportunity is mainly prefill/training-forward paths and any remaining unfused add+norm pairs.

### Backward (training, `SilkLlamaLoRATrainer.cs`)

```csharp
SilkLauncher.RmsNormBackward(runtime, dNormed, x, gamma, dx, dgammaAcc, rows, cols, eps);
SilkLauncher.Add(runtime, dx, dResidualIn, dx, rows * cols); // residual grad accumulation, where applicable
```

Sites: post-attn norm backward + Add (`:745,:747`), input norm backward + Add (`:773,:775`), final norm backward no Add (`:667`).

## Proposed changes

### 1. New Silk kernels (`SilkKernels.cs`)

Add RMSNorm+residual forward kernel(s) and backward residual-fusion variant. Reference: `layer_norm_residual` (`:424`) for forward add+norm shape; `rms_norm_backward` (`:2778`) for backward.

Forward sketch (name TBD, follow existing naming; candidate `rms_norm_residual` / `rms_norm_add_residual`):

```c
__kernel void rms_norm_residual(
    __global const float* residual,   // a
    __global const float* delta,      // b (sublayer output)
    __global const float* gamma,
    __global float* residualOut,      // a+b (may alias residual)
    __global float* normedOut,
    const uint rows, const uint cols, const float eps)
{
    uint r = get_global_id(0); if (r >= rows) return;
    uint off = r * cols;
    float sumSq = 0.0f;
    for (uint c = 0; c < cols; ++c) { float s = residual[off+c] + delta[off+c]; residualOut[off+c] = s; sumSq += s*s; }
    float invRms = rsqrt(sumSq / (float)cols + eps);
    for (uint c = 0; c < cols; ++c) normedOut[off+c] = residualOut[off+c] * invRms * gamma[c];
}
```

Decision point: confirm whether writing `residualOut` in first pass and reading it in second is acceptable (it is, same row/WG) vs recomputing sum. Also confirm aliasing contract (`residualOut` may alias `residual`).

Backward sketch (candidate `rms_norm_backward_residual` / addend form): compute standard RMSNorm backward dx and add `dResidualIn`:

```c
// dx[idx] = dResidualIn[idx] + rmsnorm_backward_dx(...)
```

Decision point: signature shape and whether to keep separate `RmsNormBackward` for non-residual cases or add optional residual buffer. Prefer explicit kernel/launcher for clarity, matching existing `*Residual` naming.

Register new kernel names in `SilkKernels.All` / any catalog as required.

### 2. Launcher (`SilkLauncher.cs`)

Add `RmsNormResidual(...)` and backward residual launcher. Mirror existing `LayerNormResidual` / `RmsNormBackward` argument ordering conventions.

### 3. SmolLM/Qwen runners forward (`SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs`)

Replace applicable `Add(x, projected, x, n); RmsNorm(x, gamma, normed, rows, cols, eps);` pairs with fused launcher call. Cover all prefill/forward methods where pair exists. Keep decode paths unchanged where residual is already fused into GemmGemvAdd/MlpBlock/DecodeOproj.

Audit all `SilkLauncher.RmsNorm` call sites in both runners; fuse only where immediately preceded by residual Add into same buffer.

### 4. LlamaLoRATrainer forward+backward (`SilkLlamaLoRATrainer.cs`)

- Forward: fuse Add+RmsNorm at post-attn (`:896,:900`) and post-MLP/next-norm (`:907,:911`) as applicable. First input norm `:878` has no preceding Add - keep unfused.
- Backward: fuse `RmsNormBackward + Add residual grad` at `:745,:747` and `:773,:775`. Final norm backward `:667` has no residual add - keep unfused.

### 5. Tests (parity against unfused/reference path)

Add GPU tests (guarded by Silk availability like existing GPU tests):

- Kernel-level parity: `rms_norm_residual` vs reference `Add + RmsNorm` on CPU/reference values; include aliasing case (`residualOut == residual`), various rows/cols, eps, non-zero residuals.
- Kernel-level backward parity: fused backward vs `RmsNormBackward + Add` reference.
- Runner/trainer parity: existing SmolLM/Qwen parity tests should remain green; add/extend targeted parity if needed. `SilkLlamaLoRATrainerParityTests` (SmolLM shape) is a key backward/grad parity gate.
- Consider adding a small focused test in `tests/Nivara.Tests/Gpu/` for the new kernel, following `SilkElementaryTorchParityTests`/`SilkBackwardKernelTests` patterns.

## Verification

- `dotnet build Nivara.slnx -c Release` (ask before long test runs).
- Targeted GPU tests for new kernel + affected SmolLM/Qwen/LoRA parity tests (ask before running).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before committing/pushing.
- G2: branch review as a whole + against this TODO before deleting this file.

## Planned commits

1. `docs: plan RMSNorm+residual fusion for #1460`
2. `feat(silk): add rms_norm_residual forward/backward kernels and launchers`
3. `perf(silk): fuse Add+RmsNorm in SmolLM/Qwen prefill and LoRA trainer forward`
4. `perf(silk): fuse RmsNormBackward+residual add in LoRA trainer backward`
5. `test(gpu): add parity coverage for RMSNorm residual fusion`
6. (if needed) fix/docs/coverage pin updates
7. `docs: remove TODO.md — plan executed` (only after G2 clear)

## GitHub issues log

- [ ] #1460 — Silk: fuse RMSNorm+residual forward+backward for SmolLM/Qwen (this plan)

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — new kernel string constants + OpenCL kernel bodies; kernel catalog/all list update.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — new launcher methods.
- `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` — forward Add+RmsNorm pairs rewired.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — forward Add+RmsNorm pairs rewired.
- `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` — forward Add+RmsNorm and backward RmsNormBackward+Add rewired.
- `tests/Nivara.Tests/Gpu/*` — new parity tests; existing Silk/SmolLM/Qwen/LoRA tests must remain green.
- Docs: `docs/SILK.md` may need a note if it documents kernel inventory/fusion patterns; check during G2.
- `docs/TODO.md` removed after G2.

No public API/contract change expected. Internal Silk implementation only.

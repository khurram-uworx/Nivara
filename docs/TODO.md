# TODO — #1702 EmbeddingGemma2: move remaining CPU glue to Silk device kernels

## Problem

Issue: https://github.com/khurram-uworx/Nivara/issues/1702

`SilkEmbeddingGemma2TextRunner` (`src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`) is a hybrid Silk/OpenCL path for EmbeddingGemma-2-270m. Heavy ops already run on device kernels (GEMM, row-wise RMSNorm, RoPE, batched GQA attention, GELU-tanh). Remaining glue is CPU-side with download/upload round-trips per forward:

- per-head RMSNorm (`ApplyPerHeadRmsNorm`, `:220-240`) — download/normalize/upload, called 3x per layer (Q,K with scale; V no-scale). 72 round-trips for 24 layers.
- elementwise multiply (`MultiplyInPlaceDevice`, `:242-249`) — download/multiply/upload, 2x per layer (MLP gate*up, PLE gate*perLayerInput). 48 round-trips.
- elementwise scale (`ScaleInPlaceDevice`, `:251-256`) — download/scale/upload, 1x per layer (layer scalar). 24 round-trips.
- embedding lookup+scale (`ForwardPooledDevice :78-87`) — CPU copy from CPU `EmbedTokens` then upload `X`.
- PLE per-layer slice+norm extraction (`:89-114`) — downloads full `PleBuf` (rows*numLayers*pleDim), CPU RMSNorm per (row,layer) slice, uploads each `PerLayerInputs[layer]`.
- masked mean-pool (`:127-139`) — downloads `rows*hidden` final hidden, CPU masked mean.
- L2-norm (`:141-146`) — CPU over 768-d projected vector.

CPU reference/parity target: `Nivara.AI.EmbeddingGemma2CpuTextEncoder` (`src/Nivara.Extensions/AI/EmbeddingGemma2CpuTextEncoder.cs`).
Existing parity gate: `Nivara.Tests.Gpu.SilkEmbeddingGemma2ParityTests.ForwardPooled_MatchesCpuReference` (synthetic, `[Category("Gpu")]`, tol 1e-3f).

Perf baseline (issue, 2026-06-12, Intel iGPU, 4 short sentences / 3 iters): CPU ref ~6291 ms/sentence, Silk hybrid ~1129 ms/sentence, Torch float32 CPU ~46 ms/sentence. Goal: remove avoidable CPU round-trips where it pays off; no perf overclaim without evidence.

## Grounding (G1) — to confirm before implementation

- Microsoft-learn MCP: confirm OpenCL/C# kernel dispatch patterns are not applicable (Silk.NET/OpenCL is used directly here, not ONNX/.NET ML APIs); ground only if any .NET/BCL API assumption is needed. (No new .NET preview types.)
- Code-memory MCP: used to locate symbols/relationships (`SilkEmbeddingGemma2TextRunner`, `EmbeddingGemma2CpuTextEncoder`, `SilkLauncher`, `SilkKernels`, `SilkRuntime`, parity test).
- Key facts verified in code:
  - `SilkLauncher.RmsNorm(src,gamma,y,rows,cols,eps)` exists (`SilkLauncher.cs:502-511`) and kernel `rms_norm` (`SilkKernels.cs:2456+`) reads src fully then writes y => in-place (src==y) is safe.
  - `SilkLauncher.Scale(x,y,s,n)` exists (`SilkLauncher.cs:944-951`, `SilkKernels.cs:3932`) => in-place safe.
  - `SilkLauncher.EmbeddingGatherTokens(ids,table,output,batchSize,seqLen,embedDim)` exists (`SilkLauncher.cs:2543-2553`).
  - No elementwise multiply kernel exists. No masked-mean-pool / L2-norm kernel exists.
  - `LayerDevice` already uploads `QNorm`/`KNorm` device buffers and keeps CPU copies (`SilkEmbeddingGemma2TextRunner.cs:429-432`). `V` norm uses null gamma (ones) today.
  - `PleBuf` layout is contiguous `(row, layer, pleDim)` (`:95-99` source index). Per-layer inputs consumed as contiguous `(row, pleDim)` per layer (`:207-209`).

## Proposed changes (ordered by payoff / risk)

### 1. Wire existing `Scale` kernel (trivial)
- Replace `ScaleInPlaceDevice` body with `SilkLauncher.Scale(rt, x, x, scalar, n)` (or delete helper and inline). Removes 24 round-trips / 24-layer forward.
- Files: `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs`

### 2. Per-head RMSNorm on device via existing `RmsNorm` kernel
- Replace `ApplyPerHeadRmsNorm` CPU download/upload with device `SilkLauncher.RmsNorm`.
- Q: `RmsNorm(rt, d.Q, w.QNorm, d.Q, rows*qHeads, headDim, eps)`.
- K: `RmsNorm(rt, d.K, w.KNorm, d.K, rows*kvHeads, headDim, eps)`.
- V (no scale): use a device ones-gamma buffer (length = max headDim / per headDim) uploaded once in `DeviceWeights` (or filled via `SilkLauncher.Fill`+upload); call `RmsNorm` with ones gamma.
- Keep gamma semantics identical to CPU reference (`RmsNormPerHead` in `EmbeddingGemma2CpuTextEncoder.cs:183-201`).
- Files: `SilkEmbeddingGemma2TextRunner.cs` (DeviceWeights gets ones buffer; LayerDevice already has QNorm/KNorm).

### 3. Add elementwise multiply kernel + wire
- Add `mul` kernel in `SilkKernels.cs` (`__kernel void mul(__global const float* a,__global const float* b,__global float* y,const uint n)`; `y[i]=a[i]*b[i]`, in-place safe on dst) and `SilkLauncher.Mul(...)`.
- Replace `MultiplyInPlaceDevice` with `SilkLauncher.Mul(rt, a, b, dst, n)`. Removes 48 round-trips.
- Files: `src/Nivara.Extensions/Silk/SilkKernels.cs`, `src/Nivara.Extensions/Silk/SilkLauncher.cs`, `SilkEmbeddingGemma2TextRunner.cs`.

### 4. Embedding gather+scale on device (optional but cheap)
- Upload embedding table to device buffer in `DeviceWeights` (or keep CPU copy too only if needed). Upload `inputIds` to an int device buffer (reuse/allocate `Ids` buffer sized maxSeqLen).
- Replace CPU embedding loop with `SilkLauncher.EmbeddingGatherTokens(...)` then `SilkLauncher.Scale(rt, d.X, d.X, embedScale, rows*hidden)`.
- Files: `SilkEmbeddingGemma2TextRunner.cs`.

### 5. PLE slice+norm extraction on device (optional, higher complexity)
- Normalize on device: after PLE GEMM, run `RmsNorm` over `(rows*numLayers, pleDim)` with `PerLayerProjectionNorm` gamma. Requires `PerLayerProjectionNorm` as device buffer (currently CPU float[] only).
- Extract per-layer contiguous buffers: add a small strided-copy kernel (`ple_extract` / generic strided gather) or loop `CopyBuffer` per row per layer? (per-row copy would be many calls; kernel is better). Kernel: for each element in (rows*pleDim) output, `dst[r*pleDim+d] = src[r*numLayers*pleDim + layer*pleDim + d]`.
- This removes the large PleBuf download + N per-layer uploads.
- Files: `SilkKernels.cs`, `SilkLauncher.cs`, `SilkEmbeddingGemma2TextRunner.cs`.

### 6. Masked mean-pool on device (optional, small payoff)
- Add a small masked mean-pool kernel: one work-item per hidden dim, loops rows accumulating `hidden[r*hidden+d] * mask[r]`; write `out[d]=sum/denom` (denom guarded >=1). Inputs: hidden buffer, mask buffer, rows, hiddenDim. Mask already uploaded (`d.Mask`).
- Replaces download of `rows*hidden` final hidden. Payoff small for short seqs but removes a round-trip.
- Files: `SilkKernels.cs`, `SilkLauncher.cs`, `SilkEmbeddingGemma2TextRunner.cs`.

### 7. L2-norm (keep CPU unless profiling shows value)
- Projected output is 768 floats (downloaded once). Moving to device would need a reduction kernel + divide kernel; unlikely to pay off. Keep CPU, document reason (matches issue "where it pays off").

### 8. Doc/comment cleanup
- Update `SilkEmbeddingGemma2Session.cs` stale "correctness-first CPU math / device-kernel acceleration is a follow-up (TODO #1696)" comment to reflect hybrid device path.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2TextRunner.cs` — main change (CPU glue -> device kernel calls; DeviceWeights buffers).
- `src/Nivara.Extensions/Silk/SilkKernels.cs` — new kernel(s) (`mul`, and optionally `ple_extract` / `masked_mean_pool`).
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — launcher(s) for new kernel(s).
- `src/Nivara.Extensions/Silk/SilkEmbeddingGemma2Session.cs` — comment only.
- Tests: existing `tests/Nivara.Tests/Gpu/SilkEmbeddingGemma2ParityTests.cs` (must remain green; may extend with a case that exercises layer scalar != 1 / V-norm path explicitly if needed).
- No public API shape change; no core `Nivara` changes; no `docs/` gated snippets affected. `DocsCoveragePins` unchanged (no new/removed docs/citations).

## Verification

- Build: `dotnet build Nivara.slnx -c Release` (ask-before-test rule applies to test runs).
- Formatting (before PR): `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`.
- Targeted GPU parity test (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkEmbeddingGemma2ParityTests"`.
- If GPU unavailable, note skip; do not claim parity run.
- Real checkpoint smoke / perf: human-run only (per issue/AGENTS); do not run benchmarks myself.

## Planned commits

1. `docs: plan #1702 EmbeddingGemma2 Silk CPU-glue removal`
2. `perf(silk): use device scale kernel for EmbeddingGemma2 layer scalar`
3. `perf(silk): run EmbeddingGemma2 per-head RMSNorm on device`
4. `perf(silk): add device mul kernel for EmbeddingGemma2 elementwise products`
5. `perf(silk): move EmbeddingGemma2 embedding gather to device` (if included)
6. `perf(silk): move EmbeddingGemma2 PLE slice/norm to device` (if included)
7. `perf(silk): move EmbeddingGemma2 masked mean-pool to device` (if included)
8. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Commits 5-7 may be merged/split based on what pays off / complexity; each remains one logical unit.)

## GitHub issues log

- [ ] (none yet) — create issues immediately if deferred work/concerns discovered during execution.

## Reminder

As each task executes, if you find deferred work or a concern (known limitations, follow-ups, refactors) that is outside the current plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number in the GitHub issues log above. Don't rely on memory or wait until the plan finishes — compaction can lose it.
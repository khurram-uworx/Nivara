# 1973 — GPU text classifiers: INT8 compute kernels + evidence/docs follow-up

## GitHub issues log

- [ ] #1973 — this plan (GPU text classifier INT8 compute runtime + bf16/fp16 evidence/docs follow-up after #1859/#1866)

## Problem

Issue #1973 tracks what remains after #1859 / PR #1972 (and later #1866 updates): the classifier GPU path has F32/BF16/FP16 runtime and a numeric CPU↔Silk parity oracle, and `.ntcw` supports INT8 block-32 *weight-bundle storage* (dequantized on load). But true INT8 *compute* is not wired: `GpuTextLinearClassifier`/`GpuTextConvClassifier`/`GpuTokenClassifier` throw `NotSupportedException` when `GpuTextClassifierQuantization.Int8Block32` is selected at runtime. BF16/FP16 evidence rerun/promotion and a docs/contract refresh are also pending.

## Decisions / red flags (G1 — requires human confirmation before implementation)

- **INT8 semantics (proposed):** weight-only INT8 block-32, dequantize-on-kernel (same block layout as `GpuTextClassifierWeightFormat.QuantizeInt8Block32` / existing `GemmInt8` + `GemmNtInt8` kernels: `char*` weights + per-block `float*` scales + `numBlocks`). Activations, gradients, logits, and Adam moments remain F32. F32 master weights remain the host/source-of-truth (as today); device holds int8+scale buffers for weight-read kernels. After Adam updates F32 master weights, re-quantize and re-upload int8+scale buffers.
- **Scope (proposed, explicitly subset):** wire INT8 compute for the heavy weight-read ops — FC/GEMM forward and backward weight-read paths (`gemm_row4`/epilogue weight-read, `gemm_tn` weight-read where applicable, `gemm_nt` weight-read) and Conv2d forward + backward-input weight-read paths for conv. Keep embedding table, biases, activations, reductions, and Adam updates as F32 (embedding is an index gather; biases/moments are small). This is "true INT8 weight-only compute runtime" with an explicit subset, not packed INT8 matmul and not INT8 optimizer math.
- **Training:** supported by retaining F32 master + re-quantize-after-step (same training API), so GPU-gated training smoke can run under INT8 runtime.
- **Evidence:** real OpenCL device/driver capture cannot be fabricated in-session; plan is to add/refresh staging manifest + deterministic capture commands under `release/vCurrent/silk-parity-evidences/gpu-text-classifiers/` and record "not captured in this session / promote only with artifacts". If the human wants a live capture now, they must run it on an OpenCL machine.

If any of the above is not the intended contract, stop here and confirm before implementation.

## Proposed changes (code)

- `src/Nivara.Extensions/Silk/SilkKernels.cs`
  - Add INT8 weight-only classifier kernels (block32, dequant-on-kernel) following existing `GemmInt8`/`GemmNtInt8` macro style: at minimum `gemm_row4_int8`/epilogue-capable int8 GEMM for FC forward, `gemm_row4_nt_int8` already exists (reuse) / add if missing variant needed, and conv2d int8 forward + conv2d backward-input int8 (weight-read int8+scale). Register names in `KernelNames`.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs`
  - Add dispatch methods for the new int8 kernels (parallel to existing GemmInt8/GemmNtInt8 signatures: weight pointer + scale pointer + numBlocks).
- `src/Nivara.Extensions/Silk/GpuTextLinearClassifier.cs`
  - Accept `GpuTextClassifierQuantization.Int8Block32` runtime (remove ctor throw). Store per-weight int8+scale device buffers + block counts; upload quantized buffers on Set/Load/Init and after Adam step (re-quantize F32 master). Dispatch forward/backward weight-read GEMMs to int8 kernels when quantization is Int8Block32. Keep embedding/bias/Adam F32.
- `src/Nivara.Extensions/Silk/GpuTextConvClassifier.cs`
  - Same runtime wiring for conv/fc paths; int8 conv forward/backward-input dispatch; re-quantize after Adam step.
- `src/Nivara.Extensions/Silk/GpuTokenClassifier.cs`
  - Same runtime wiring for linear/token path.
- `src/Nivara.Extensions/Silk/GpuTextClassifierWeightFormat.cs`
  - Reuse existing `QuantizeInt8Block32`/`DequantizeInt8Block32` (no format change). Add small helper only if needed for device upload (scale/value split) without changing on-disk format.
- `samples/NivaraClassifier/Program.cs`
  - Keep loud-fail behavior for unsupported combos, but allow INT8 runtime parity path (remove "INT8 runtime not wired" messaging / stale rejection path once wired). Update parity report text to state actual semantics.
- `tests/Nivara.Tests/Gpu/GpuTextLinearClassifierTests.cs`, `GpuTextConvClassifierTests.cs`, `GpuTokenClassifierTests.cs`, `GpuClassifierCliParityTests.cs`
  - Add GPU-gated INT8 runtime parity/training smoke tests (small shapes, deterministic, assert logits/argmax within defined tolerance vs F32 CPU reference; training smoke = loss decreases / no throw / finite). Keep existing bf16/fp16 cases.
- `tests/Nivara.Tests/Inference/SilkParityContractGateTests.cs`, `tests/Nivara.Tests/Samples/ClassifierCliArgumentTests.cs`
  - Update contract tokens/expectations for INT8 runtime support (and keep loud-fail assertions for truly unsupported combos).
- Docs/evidence:
  - `docs/SILK-PARITY.md` — refresh GPU text classifier row/gaps to reflect conv BF16/F16 already wired and INT8 compute status accurately.
  - `docs/SILK-PARITY-EVIDENCE.md` — fix stale row 124 (currently contradicts reality: says BF16/FP16 kernels not implemented / quant N/A) and record INT8 semantics + evidence gap.
  - `samples/NivaraClassifier/README.md` — reflect INT8 runtime (supported/semantics) vs bundle storage; keep loud-fail rules explicit.
  - `release/vCurrent/silk-parity-evidences/gpu-text-classifiers.md` — refresh manifest/commands for bf16/fp16/int8 capture metadata (no fake capture).

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/push).
- Targeted tests (ask before running): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GpuTextLinearClassifierTests|FullyQualifiedName~GpuTextConvClassifierTests|FullyQualifiedName~GpuTokenClassifierTests|FullyQualifiedName~GpuClassifierCliParityTests|FullyQualifiedName~SilkParityContractGateTests|FullyQualifiedName~ClassifierCliArgumentTests"`
- Docs gate when docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- GPU tests may skip when OpenCL unavailable; report skip/pass honestly.

## Blast radius

- Silk classifier runtime only (`Nivara.Extensions/Silk` classifier types + SilkKernels/SilkLauncher additions). No core Nivara storage/expression/query changes.
- Public/sample surface: `NivaraClassifier` CLI parity behavior/messages for INT8; classifier constructors now accept Int8Block32 runtime (behavior change from throwing to running) — intentional, issue-directed.
- Tests/docs/release manifest updated in lockstep. Risk: kernel correctness (block32 layout/numBlocks), training re-quantize path, and OpenCL-driver sensitivity (must keep errors explicit).

## Planned commits (logical units)

- `docs: plan GPU text classifier INT8 runtime follow-up in TODO.md`
- `feat: add INT8 block32 classifier GEMM/conv kernels and launcher dispatch` (if split needed)
- `feat: wire INT8 block32 runtime for GPU text classifiers`
- `test: add GPU-gated INT8 classifier parity/training smoke coverage`
- `docs: refresh classifier parity docs and evidence manifest for INT8 runtime`
- `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

# Plan: #1349 — native narrow-precision (bf16/fp16) vision path on Silk

## Problem

Conv-based vision models (`mobilenet_v2`, `resnet18`) on Silk have no native narrow-precision device path.
The runners (`SilkMobileNetV2GpuRunner`, `SilkResNet18GpuRunner`) are F32-only, the vision kernel
family (`conv2d`, `batchnorm_eval`, `relu6`, `maxpool2d`, `adaptive_avgpool2d`) has no bf16/fp16
variants, and `--silk --precision bf16/fp16` is rejected for these models. The #1282 BF16 widening
shims have been removed, so no shim remains. Goal: implement a real native narrow path so precision
works through and through, not just document F32-only.

## Proposed changes (work packages)

### A. Native narrow vision kernels + launcher (`src/Nivara.Extensions/Silk/`)

1. Add narrow (bf16 and fp16) variants of the vision op set in `SilkKernels.cs`:
   - `conv2d_bf16` / `conv2d_f16` (or generic narrow) handling `ushort`/Half storage with
     widen-on-load compute, exact F32-indexing parity (NCHW, groups, stride/pad, weight layout).
   - `batchnorm_eval_bf16` / `_f16`, `relu6_bf16` / `_f16` (and reuse narrow `relu`/`maxpool`/
     `adaptive_avgpool`/`add`/`add_bias`/`gemm` where available or add minimal variants).
2. Expose launcher methods in `SilkLauncher.cs` mirroring F32 call sites with narrow buffer types.
3. Verify `SilkRuntime` upload/allocate supports narrow spans (already has ushort/BFloat16; verify Half).

### B. Narrow vision runners

4. Extend `SilkMobileNetV2GpuRunner` and `SilkResNet18GpuRunner` with native narrow paths:
   - Accept narrow tensor dictionaries + `isBf16`/`isFp16` (or typed constructors) consistent with
     existing Silk narrow runners (BERT/Laya style), no widening-shim constructors.
   - Upload narrow weights, dispatch narrow kernels, keep F32 path intact.
   - `Dispose` releases all narrow buffers; weight layout identical to F32.

### C. NivaraInference CLI/sample wiring (`samples/NivaraInference/Program.cs`)

5. Add vision to narrow-capable Silk model set where implemented.
6. Update precision guards: allow `--silk --precision bf16/fp16` for mobilenet_v2/resnet18 only
   where narrow path exists; keep clear rejects for unsupported combos.
7. Add narrow tensor loading/dispatch for vision Silk inference/benchmark/compare paths.
8. Update help text to reflect vision narrow support.

### D. Tests

9. Update `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs` narrow-precision pins
   (remove/replace vision rejection pins with supported or newly-rejected combos).
10. Add GPU parity/smoke tests for narrow vision runners (F32 vs bf16/fp16 logits tolerance,
    argmax/top-k stability), gated `[Category("Gpu")]`.
11. Add kernel-level parity tests if feasible.

### E. Docs

12. `docs/SILK.md`: update vision section (currently "Vision is F32-only...") to native narrow support.
13. `docs/ACCELERATION.md` / help text consistency.

## Verification steps

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Build solution: `dotnet build Nivara.slnx`
- Targeted tests: InferenceCliArgumentTests + new vision narrow tests.
- GPU tests on machine with Silk/OpenCL available.

## Planned commits (iterative)

1. docs: plan #1349 native narrow vision Silk path in TODO.md
2. feat(silk): add native bf16/fp16 vision kernels + launcher
3. feat(silk): add native narrow paths to vision runners
4. feat(sample): wire vision narrow precision into NivaraInference
5. test: update CLI precision pins + add narrow vision parity/smoke tests
6. docs: update SILK/ACCELERATION for native vision narrow support
7. (G2 fixes as needed)
8. docs: remove TODO.md — plan executed

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (new kernel strings + source)
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` (new launcher methods)
- `src/Nivara.Extensions/Silk/SilkMobileNetV2GpuRunner.cs` (+ partial narrow files)
- `src/Nivara.Extensions/Silk/SilkResNet18GpuRunner.cs` (+ partial narrow files)
- `samples/NivaraInference/Program.cs` (precision guards/dispatch/help)
- `tests/Nivara.Tests/Inference/InferenceCliArgumentTests.cs`
- `tests/Nivara.Tests/Gpu/*` (new tests)
- `docs/SILK.md`, `docs/ACCELERATION.md`

Downstream: any consumer of vision runner constructors (samples/tests). Tests pinned to F32-only
rejection messages will need updating.

## GitHub issues log

- (none yet; create issues for deferred work as discovered)

## Notes

- Issue body is slightly stale: #1282 removed BF16 widening shims. Do not restore shim semantics.
- #1281 closed (FP16 story decided). This plan implements native narrow path per user direction.
- Avoid claiming perf speedup without measurement; capture evidence in PR notes.
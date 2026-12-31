# Plan: Re-run real F16 and Q4_0 GGUF Silk smokes on native path (#2146)

## GitHub issues log

- [ ] #2146 — Re-run real F16 and Q4_0 GGUF Silk smokes on the native path (this task)

## Problem

PR #2145 / #2140 switched Silk GGUF raw execution for F16, BF16, and Q4_0 off the dequantized-F32 path:

- F16/BF16 projections + LM head: transposed 16-bit buffers on existing narrow GEMMs.
- Q4_0: raw GGUF bytes, scalar `gemm_q4_0` (`SilkLauncher.GemmQ4_0` / `SilkKernels.GemmQ4_0`).
- Decode is unfused: RMSNorm, GEMM, then existing RoPE/SwiGLU/add kernels.
- Embedding gather for those types remains F32.

Proof on #2145/#2140 was CPU-reference GEMM + a tiny one-layer prefill+decode per type, and header-only classification of local F16/Q4_0 files. The existing real-file Silk smokes were not re-run after the execution change. A tiny model does not catch layout/shape bugs that only show up at Qwen2.5-0.5B dimensions.

## Proposed changes

1. **No speculative code changes.** Run the two existing real smokes locally against the current native path (artifacts present locally; OpenCL required).
2. **If a smoke fails:** diagnose and fix the native path with the real file as witness. Do not weaken the test, do not add silent fallback to dequantized F32, do not skip a present artifact.
   - Likely touch points (only if failure): `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (GGUF raw load / `UploadTransposedNarrow` / `LayerWeights` GGUF ctor / native dispatch), `src/Nivara.Extensions/Silk/GgufRawWeightPolicy.cs`, `src/Nivara.Extensions/Silk/SilkLauncher.cs`, `src/Nivara.Extensions/Silk/SilkKernels.cs`.
3. **Record result on #2146** (pass or exact failure) and include evidence in PR.
4. **Docs/coverage pins:** no docs surface change expected. `docs/QWEN.md` already documents these witnesses. Review `DocsCoveragePins` only if a gated doc/count changes (expected: no).

## Verification steps

- [ ] Confirm artifacts present (`qwen2.5-0.5b-instruct-fp16.gguf`, `qwen2.5-0.5b-instruct-q4_0.gguf`).
- [ ] Run (human-approved, GPU, heavy):  
  `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~OpenGguf_RealQwen25F16_PrefillAndDecode|FullyQualifiedName~OpenGguf_RealQwen25Q4_0_PrefillAndDecode"`
- [ ] If fix required: run targeted related tests (ask before running) — at minimum `GgufRawWeightPolicyTests`, `SilkQwenGgufQ4KPlumbingTests` (if touched), and the two real smokes.
- [ ] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- [ ] If docs changed: run Docs namespace tests and review `DocsCoveragePins`.

## Blast radius

- **Tests/witnesses:** `tests/Nivara.Tests/AutoDiff/SilkQwenGgufRealSmokeTests.cs` (existing; not modified unless a real defect forces a change — and weakening is forbidden).
- **Execution path under test (read-only unless failure):**
  - `SilkQwenSession.OpenGguf` (`src/Nivara.Extensions/Silk/SilkQwenSession.cs`) → `SilkQwenGpuRunner.FromGguf` / GGUF raw ctor.
  - `GgufRawWeightPolicy` (F16/BF16 narrow, Q4_0 raw-buffer classification).
  - `SilkQwenGpuRunner` GGUF raw load: `UploadTransposedNarrow` (F16/BF16 transposed 16-bit), raw-byte upload for Q4_0; `LayerWeights` GGUF ctor `UploadQuantizedProjection` (Q4_0 => raw bytes, no F32 prefill; F16/BF16 => narrow transposed, no F32 prefill; embeddings keep F32 gather + native LM head buffer).
  - Native dispatch: `ProjectNativeGemm`/`ProjectNativeGemmSlots` + `RmsNormGemvQuant`/`GemmGemvAddQuant`/`RmsNormGemvSwiGluQuant`/`RmsNormLmHeadQuant` (F16/BF16/Q4_0 unfused paths).
  - Kernels/launchers: `SilkLauncher.GemmQ4_0` / `SilkKernels.GemmQ4_0`; `GemmF16`/`GemmBf16`/`RmsNormLmHeadF16`/`RmsNormLmHeadBf16`.
- **Risk:** low if smokes pass (no code change). If fix needed, confined to Silk GGUF raw execution path; no public API change expected. Must not introduce silent F32 fallback.

## Planned commits

1. `docs: plan #2146 real GGUF F16/Q4_0 Silk smoke rerun`
2. (only if needed) `fix(silk): <root-cause fix for real GGUF F16/Q4_0 smoke>`
3. (only if needed) docs/pin updates
4. `docs: remove TODO.md — plan executed`

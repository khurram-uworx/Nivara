# Issue 2039 — INT8 block-32 prefill logit drift (CPU vs Silk GEMM)

## GitHub issues log

- [ ] #2039 — Investigate/fix INT8 block-32 prefill logit drift (CPU vs Silk GEMM) (this plan)

Deferred/follow-up items discovered during execution will be logged here immediately (with `gh issue create --repo khurram-uworx/Nivara`) — not held in memory.

## Problem

Real-checkpoint INT8 (block-32) prefill-logit parity between CPU and Silk is argmax/greedy-correct but shows ~1-3% max-abs logit drift on Intel Ultra 2 / OpenCL 3.0 NEO (32.0.101.8991), while F32 and INT4 prefill pass the tight `2e-3*scale` bound. BF16+INT8 shows the same drift as F32+INT8, so the drift is INT8 block-32 prefill accumulation/device numerics, not BF16-source-specific.

Evidence (issue #2039): SmolLM F32+INT8 prefill maxAbs=0.308 scale=27.4 (~1.1%); Qwen F32+INT8 maxAbs=0.623 scale=18.3 (~3.4%). Greedy/argmax matched in all cases.

## Root cause (grounded)

Code navigation (code-memory MCP SymbolRecord/sql_query) confirmed the two paths:

- **CPU** (`src/Nivara/AutoDiff/Nn/Int8Block32Kernels.cs:10-75`, `MatMulTransposedB`): per row, per 32-element K block — dequant block to float buffer (`sbyte*scale`), run `TensorsHelper.MultiplyCore<float>(aBlock[1,bs], dequant[bs,bCols], blockResult, 1, bs, bCols, bTransposed:false)`, then `outRow[c] += blockResult[c]`. `MultiplyCore` (aRows==1, bTransposed=false) takes the `MultiplyCoreFloat` path (`src/Nivara/Tensors/TensorsHelper.cs:216+`): transposes the dequant buffer and computes per-output dots via `TensorPrimitives.Dot`. This creates a **per-block intermediate result + block-boundary sum** and uses TensorPrimitives.Dot's SIMD reduction.
- **GPU** (`src/Nivara.Extensions/Silk/SilkKernels.cs`, `gemm_int8` / `GEMM_ROW4_ACCUMULATE_INT8` + shared `GEMM_ACCUMULATE_CORE`): tiled GEMM, dequant inline (`(float)char * bscale[outCol*numBlocks + (bRow>>5)]`), accumulates across the **full K** in one scalar `mul+add` accumulator per output (ascending k, no FMA, `FP_CONTRACT OFF`). Dispatched by `SilkSmolLMGpuRunner.GemmBase` / `SilkQwenGpuRunner.GemmBase` (`aRows==1 -> GemmGemvInt8`, else `GemmInt8`).

The structural difference is the block-boundary summation / different reduction strategy (CPU: per-32-block Dot + sum of block results; GPU: flat full-K scalar accumulation). F32 prefill passes tight (different CPU path: one full-K `MixedMatMulTransposedB`); INT4 has the same block structure but passed tight on the reported machine (magnitude/distribution difference; not proof of no drift).

## Blast radius

- `src/Nivara/AutoDiff/Nn/Int8Block32Kernels.cs` — INT8 CPU kernel only (internal). No API/shape change.
- `tests/Nivara.Tests/AutoDiff/Int8Block32KernelsTests.cs` — extend with evidence/regression coverage.
- `tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs` / `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs` — comment/contract clarification only if needed (GPU-gated real-checkpoint tests; cannot run here without models/GPU).
- No shared GPU kernel/macro changes (`GEMM_ACCUMULATE_CORE` untouched). No INT4/F32 path changes.

## Proposed changes

1. **Evidence test (CPU-only, deterministic):** add a test that quantifies drift between the current block-structured accumulation and a flat full-K scalar accumulation reference for the same INT8-quantized weights at representative shapes (small + SmolLM/Qwen-like dims, aRows>1 prefill). Also compare INT4-structured equivalent to show INT8 sensitivity/structure. This bounds the root cause with evidence.
2. **Fix CPU INT8 accumulation (INT8-only):** change `Int8Block32Kernels.MatMulTransposedB` to accumulate flat across full K directly into `outRow` (scalar fused dequant+mul+add in ascending k order, no per-block `blockResult` / no `MultiplyCore` / no per-block boundary sum). This matches the GPU kernel's accumulation structure while preserving the existing format/layout/quantization semantics. Keep INT4 unchanged.
3. **Document contract in tests/comments:** update INT8 real-checkpoint tolerance comments to reference the root cause and that CPU accumulation was aligned; keep the measured bound unless/until real-GPU evidence supports tightening (cannot be captured in this environment).

## Verification

- `dotnet build Nivara.slnx -c Release` (after change).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Int8Block32KernelsTests|FullyQualifiedName~Int8Block32QuantizerTests"` (ask before running).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMRealCheckpointParityTests|FullyQualifiedName~SilkQwenRealCheckpointParityTests"` will only run if GPU/models present; otherwise GPU-gated skips are expected.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before push.
- Snippet gate / docs not touched (no docs/ changes planned).

## Planned commits

1. `docs: plan issue 2039 INT8 prefill drift investigation`
2. `test: add INT8 block-32 accumulation drift evidence`
3. `fix: flatten INT8 CPU matmul accumulation to match GPU structure` (code + test updates as needed)
4. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Notes / constraints

- Do NOT touch `GEMM_ACCUMULATE_CORE` or FP_CONTRACT/shared GEMM variants.
- No whole `dotnet test` suite run without explicit confirmation; use filtered targeted runs.
- Real GPU/model parity tests may skip in this environment; report honestly.
- If real-run evidence is unavailable, satisfy acceptance by root-cause evidence + documented contract (per issue).

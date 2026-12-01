# Plan: true single-kernel base+LoRA fusion across weight modes (#1546)

## Problem

Follow-up from #1462 / PR #1544. PR #1544 fused the LoRA epilogue for SmolLM/Qwen/LoRA trainer forward: `AddScaled` replaced separate Scale+Add, and `GemmGemvScaledAdd` (decode, rows==1) / `GemmScaledAdd` (prefill/training, rows>1) fused LoRA B GEMM + scaled accumulate. LoRA A and the base projection remain separate dispatches.

Current LoRA-active path per projection (`SilkLoraDecodeOps.GemmWithLora`, `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs:20-47`):
1. `gemm(input, baseWeight, ..., output, rows, in, out, numBlocks)` — base projection (writes output)
2. `Gemm(input, loraA, loraTmpBuf, rows, in, rank)` — LoRA A
3. `GemmGemvScaledAdd` / `GemmScaledAdd` — LoRA B + scale + accumulate into output

So decode does 3 dispatches and reads/writes `loraTmpBuf`; it also reads/writes `output` twice (base write, then LoRA read-modify-write). True single-kernel `base(x) + (x*A)*B*scale` fusion can reduce dispatch and memory traffic.

## Scope

In scope (this issue / AC):
- Identify supported shapes/modes and explicit fallbacks.
- Implement at least one true base+LoRA fused kernel path with measurable dispatch/memory-traffic benefit.
- Add parity tests against unfused path (prefill+decode, relevant weight modes).
- Confirm training forward/backward behavior where applicable, or explicitly scope out with rationale.

Out of scope (explicitly deferred / separate issues unless trivial):
- LoRA-aware decode-fusion re-enablement for QKV-RoPE / MlpBlock / DecodeOproj fused paths disabled when LoRA present (PR #1544 note) — only touch where needed for correctness of the chosen fusion path.
- Changing LoRA A/B storage format away from F32.
- Full kernel explosion for every specialized GEMM variant; unsupported shapes/modes must fall back to unfused path.

## Grounding / constraints (G1 input)

- LoRA A/B are F32 (`LoraPair.A/B` in runners; `SilkLlamaLoRATrainer.LoraPair`).
- Base weight modes: F32 (`Gemm` / `GemmGemvAdd` / subgroup GEMV), BF16 (`GemmBf16` / `GemmGemvAddSubgroupBf16`), INT8 block-quant (`GemmInt8` / `GemmGemvInt8` / `GemmGemvAddSubgroupInt8`, with `bScale/numBlocks`).
- Decode rows==1 GEMV geometry is flat: `GemvGlobalCols(bCols)` threads, `GemvGroupSize` local size, `BLOCK` cols/thread (`SilkKernels.GemmGemvScaledAdd` body at `src/Nivara.Extensions/Silk/SilkKernels.cs:5432`). No shared memory / no barrier today.
- Prefill/training rows>1 uses Row4 GEMM tile geometry (`GemmGlobalRows/GemmGlobalCols`, 16x16 local).
- Trainer forward is F32-only (`SilkLlamaLoRATrainer.GemmWithLora`, `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:922-932`); backward is unfused explicit dB/dA/dX (`BackwardLinearWithLora`, L782-813) and consumes `loraTmpBuf/loraOutBuf/loraGrad*` semantics.
- `SilkLoraDecodeOps` already centralizes runner LoRA composition (`GemmWithLora`, `AddLoraDelta`, `RmsNormGemvWithLora`, `DecodeOproj`, `MlpBlock`).

## Proposed changes

### 1) Investigate and document support matrix

- Confirm GemvGroupSize/BLOCK/GemvGlobalCols values and existing GEMV kernel structure (`SilkKernels.cs` constants + gemv kernel bodies).
- Confirm INT8/BF16 GEMV add/scaled-add families and their launcher arg layouts (`SilkLauncher.cs`).
- Record supported/fallback matrix in this plan and in code comments near new kernels.

Planned support matrix (target, to be validated during implementation):

| Path | Base mode | rows | LoRA | Plan |
|------|-----------|------|------|------|
| Decode GEMV | F32 | 1 | F32 A/B | True single-kernel base+LoRA GEMV (new kernel) |
| Decode GEMV | BF16 | 1 | F32 A/B | True single-kernel base+LoRA GEMV BF16 variant or explicit fallback; evaluate subgroup variant |
| Decode GEMV | INT8 block32 | 1 | F32 A/B | True single-kernel base+LoRA GEMV INT8 variant or explicit fallback; evaluate subgroup variant |
| Prefill GEMM | F32 | >1 | F32 A/B | Evaluate Row4 single-kernel epilogue fusion (base + loraB using precomputed loraTmp?) or two-stage; implement if practical, else explicit fallback + rationale |
| Trainer forward | F32 | >=1 | F32 A/B | Reuse fused path where semantics identical; keep backward unfused. |
| Any unsupported | * | * | * | Fall back to existing `GemmWithLora`/AddLoraDelta split path. |

### 2) Decode GEMV true single-kernel fusion (primary AC target)

Add a GEMV kernel family that computes, in one launch:

```
output[col] = base(input, baseW[,baseScale,numBlocks], col) + scale * dot(loraTmp, loraB[:,col])
loraTmp[r] = dot(input, loraA[:,r])   // rank small, computed inside kernel
```

Design options (decide at implementation, document rationale):
- **A. Cooperative tmp in local memory**: workgroup cooperatively computes `loraTmp[rank]` into `__local float tmp[MAX_RANK]`, barrier, then each thread computes base+LoRA-B for its output columns. Requires barrier + local mem; fits decode single-row case. Need to respect GemvGroupSize and max rank.
- **B. Per-thread redundant tmp**: compute `loraTmp[rank]` per thread privately (registers/private array) - only viable if rank*inFeatures overhead acceptable; likely not.
- **C. Two-stage but fuse base+B in one kernel**: separate tiny A GEMV kernel produces loraTmp, then fused base+B kernel. Fewer dispatches than today (2 vs 3) and fuses big output passes, but not literally "single-kernel base+LoRA" including A. **Does not satisfy issue's stated preferred direction**; only use if A cannot prove infeasible with measured rationale.

Preferred: **A**, with `MAX_RANK` guard (e.g. 64/128) and fallback to unfused path for larger rank or unsupported geometry.

Kernel/launcher naming (proposed):
- `gemm_gemv_lora` / `GemmGemvLora` - F32 base, no residual, output = base + loraDelta
- `gemm_gemv_add_lora` / `GemmGemvAddLora` - F32 base, residual, output = base + residual + loraDelta (needed for DecodeOproj/MlpBlock down)
- BF16/INT8/base-subgroup variants as needed by supported matrix.

Files:
- `src/Nivara.Extensions/Silk/SilkKernels.cs` - kernel constants, KernelNames/SubgroupKernelNames, OpenCL bodies.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` - typed launchers, arg validation, capability gating/fallback.
- `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` - dispatch through new fused path when supported; keep unfused fallback.

### 3) Wire decode call sites

- `SilkLoraDecodeOps.GemmWithLora` rows==1: use true fused GEMV base+LoRA kernel when supported.
- `SilkLoraDecodeOps.AddLoraDelta` rows==1: remains LoRA-only (no base) unless a caller needs base+residual+LoRA; do not regress.
- `SilkLoraDecodeOps.DecodeOproj` LoRA-active path: where base gemv+residual + AddLoraDelta are separate, fuse into base+residual+LoRA GEMV if supported; keep 2-step attention requirement (contextScratch must be preserved).
- `SilkLoraDecodeOps.MlpBlock` LoRA-active down path: fuse down base+residual+LoRA if supported.
- `SilkQwenGpuRunner.GemmBase/GemmWithLora/RmsNormGemv*` and `SilkSmolLMGpuRunner` equivalents: no semantic change; they delegate through SilkLoraDecodeOps.

### 4) Prefill GEMM (rows>1) evaluation / implementation

- Evaluate Row4 GEMM epilogue fusion: compute `loraTmp = input*A` (GEMM rows x rank) once, then a fused `gemm_row4_scaled_add_lora` that does base GEMM accumulation plus scaled loraTmp*B accumulation in the same kernel pass, writing final output once. This is a true single-kernel for base+B if loraTmp precomputed; alternatively compute loraTmp in-kernel is not practical for tiled GEMM. Be explicit about whether it satisfies "true single-kernel base(x)+LoRA(x)".
- If not practical/safe, keep unfused rows>1 path and document rationale in plan/PR (AC allows investigation; AC requires at least one true fused path - decode satisfies).
- Do not regress trainer forward/backward.

### 5) Trainer forward/backward

- `SilkLlamaLoRATrainer.GemmWithLora` (F32, rows>=1): can use fused decode GEMV kernel when rows==1 and supported; for rows>1 use prefill decision. Forward result must be bit-identical/within parity contract to unfused.
- `BackwardLinearWithLora` remains unfused (AC allows explicit scope-out with rationale). Rationale: backward needs dB from `loraTmp=x*A` and dLoraTmp/dA/dX from LoRA chain; fusing forward does not remove those needs. Changing backward would be higher risk and is not required by AC.
- Confirm existing trainer parity tests pass.

### 6) Tests

Add parity tests against unfused reference (new `Silk*` GPU tests, `[Category("Gpu")]`):
- Decode rows==1 GEMV base+LoRA fused vs unfused reference, F32 base, multiple widths/ranks/scales, including non-multiple-of-BLOCK widths.
- If BF16/INT8 variants implemented: parity vs unfused reference for those modes (follow `SilkLoraDecodeFusionParityTests` pattern).
- Prefill rows>1 parity if prefill fusion implemented.
- Residual variant parity (`output = residual + base + loraDelta`) if fused residual kernel added.
- Reuse existing tests: `SilkGemmScaledAddTests`, `SilkLoraDecodeFusionParityTests`, `SilkLlamaLoRATrainerParityTests`, `SilkGemmGemvAddTests` must remain green.

Parity contract: bit-for-bit where kernel arithmetic/order is identical; otherwise document and use tight tolerance with justification (prefer bitwise for same-op-order paths).

### 7) Measurable dispatch/memory-traffic benefit

- Capture dispatch counts / buffer traffic argument from code structure (3 dispatches + loraTmpBuf write/read + output RMW -> 1 dispatch, no loraTmpBuf traffic for fused path). If a simple microbench/probe is cheap, add a temp probe and follow probe lifecycle rules; do not make CI depend on timing.
- Report before/after in PR description.

## Blast radius

- **High**: `src/Nivara.Extensions/Silk/SilkKernels.cs` (new kernels, KernelNames), `SilkLauncher.cs` (new launchers), `SilkLoraDecodeOps.cs` (dispatch change - affects all LoRA-active decode/projection composition in Qwen/SmolLM runners).
- **Medium**: `SilkQwenGpuRunner.cs`, `SilkSmolLMGpuRunner.cs` (delegate through ops; wrappers unlikely to change signature, but behavior changes on LoRA path), `SilkLlamaLoRATrainer.cs` (GemmWithLora forward path).
- **Low/none**: core `src/Nivara/*` (no change expected), AutoDiff LoRALinear CPU path, adapter serialization.
- **Tests**: new GPU parity tests; existing GPU LoRA/parity tests must stay green. Docs tests unaffected unless docs touched.

## Verification

- `dotnet build Nivara.slnx -c Release`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Ask before running tests (AGENTS.md). Targeted: new fused-kernel parity tests; `SilkGemmScaledAddTests`; `SilkGemmGemvAddTests`; `SilkLoraDecodeFusionParityTests`; `SilkLlamaLoRATrainerParityTests`; broader `FullyQualifiedName~Lora|LoRA` sweep as appropriate.
- Docs namespace tests if docs changed: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"` (ask before running).
- G2 review before deleting TODO: branch as a whole + against TODO.

## Planned commits

1. `docs: plan true single-kernel base+LoRA fusion in TODO.md (#1546)`
2. `feat(silk): add decode GEMV base+LoRA fused kernels and launchers`
3. `perf(silk): route LoRA decode projections through fused base+LoRA GEMV`
4. `test(gpu): add parity coverage for fused base+LoRA GEMV paths`
5. (optional) `perf(silk): fuse prefill/training base+LoRA GEMM path` or document explicit scope-out
6. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1546 — Silk: investigate true single-kernel base+LoRA fusion across weight modes (this work)

## Execution notes

- As each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record it here.
- Ask before running `dotnet test` or other long-running verification commands.
- Do not push; push/PR only after explicit human confirmation (user already requested push+PR at end of this task flow).

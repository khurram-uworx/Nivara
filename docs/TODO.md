# Plan: Silk SmolLM/Qwen matmul epilogue fusion (#1463)

## Context

- Issue: [#1463 Silk: fuse bias/activation/residual matmul epilogues for SmolLM/Qwen](https://github.com/khurram-uworx/Nivara/issues/1463) (OPEN).
- Deferred from #1453 decode-fusion work (Silk focus). Related: #1453 (CLOSED).
- Request: fuse **bias, activation, and residual** operations as matmul epilogues on Silk for SmolLM/Qwen where profitable. Evaluate per-op profitability; keep unfused fallback where needed. Parity tests required.

## Grounding (G1)

- Codebase navigation: `code-memory` SQL over `SymbolRecord`/`RelationshipRecord` for Silk kernels/launchers/runners; confirmed with direct reads.
- Existing fused primitives already in tree:
  - Tiled GEMM epilogues: `GemmBias/GemmRelu/GemmGelu` (+ Bf16/F16/Bf16Act), `GemmQkv*`, `GemmAdd` (`gemm_row4_add`, F32 only), `GemmScaledAdd` (F32 only), `GemmSwiGlu*` (`src/Nivara.Extensions/Silk/SilkKernels.cs`).
  - Decode GEMV epilogues: `GemmGemvAdd*` F32/Bf16/Int8 + subgroup (`SilkKernels.cs`, `SilkLauncher.cs`).
  - Fused decode blocks: `DecodeGqaAttentionOproj*`, `MlpBlock/MlpBlockBf16`, `RmsNormGemv*`, `RmsNormGemvSwiGlu*`, `RmsNormGemv*Rope*`, `RmsNormLmHead*`.
  - BERT/Laya/classifiers already use `SilkLauncher.GemmEpilogue` with BF16/FP16 kernel selection (`SilkBertEncoderRunner.cs`, `SilkDistilBertTrainer.cs`).
- SmolLM/Qwen decode cached paths already fuse most no-LoRA hot epilogues: QKV via `TryRmsNormGemvQkvRope`/`RmsNormGemv` (bias in slot), O proj+residual via `DecodeGqaAttentionOproj` or decode-attn + `GemmGemvAddSubgroup*`, MLP via `RmsNormGemvSwiGlu*` + `GemmGemvAddSubgroup*` (Option B, #1470). LoRA/exception paths keep unfused fallbacks.
- SmolLM/Qwen prefill has clear unfused epilogues when no LoRA:
  - Down projection: `GemmWithLora(..., projected)` + `SilkLauncher.Add(x, projected, x, seqLen*hiddenDim)` (`SilkSmolLMGpuRunner.cs:738-739`, `SilkQwenGpuRunner.cs:725-726`). Residual matmul epilogue candidate.
  - V projection bias: `GemmWithLora(..., v)` + `SilkLauncher.AddBias(v, VBias, v, seqLen, kvDim)` (`SilkSmolLMGpuRunner.cs:713-714` conditional `qkvBias`, `SilkQwenGpuRunner.cs:701` unconditional). QK bias already fused through `RotaryQkBias`. Bias matmul epilogue candidate.
- Activation: SmolLM/Qwen prefill no-LoRA gate/up already uses `GemmSwiGlu/GemmSwiGluBf16` (`SilkSmolLMGpuRunner.cs:727-730`, `SilkQwenGpuRunner.cs:714-717`). No missing SwiGLU activation epilogue identified.

## Blast radius

| Area | Files/symbols | Risk | Notes |
|---|---|---|---|
| Silk kernels | `SilkKernels.cs` (add `GemmAddBf16` const, kernel source, KernelNames registration) | Medium | New kernel only; no existing kernel behavior change. Must follow GEMM_ROW4_ACCUMULATE_BF16 pattern. |
| Silk launcher | `SilkLauncher.cs` (add `GemmAddBf16`, optionally `GemmAdd` dispatch helper) | Low | New public/internal launcher method; mirrors `GemmGemvAddBf16`/`GemmBf16` style. |
| SmolLM runner | `SilkSmolLMGpuRunner.cs` (`ForwardPrefill`, `ForwardPrefillArgmax` down-proj residual; V bias; helper method) | Medium | Prefill hot path; no-LoRA only. LoRA fallback preserved. Decode path untouched except no change expected. |
| Qwen runner | `SilkQwenGpuRunner.cs` (same prefill sites) | Medium | Same as SmolLM. |
| Tests | `tests/Nivara.Tests/Gpu/*` new/extended parity tests | Low | Additive tests. |
| Docs | `docs/SILK.md` fusion inventory note if needed; `docs/TODO.md` lifecycle | Low | Doc-only. |

Downstream impact: prefill no-LoRA SmolLM/Qwen paths only. Decode, LoRA, Int8, BERT/Laya/classifier paths unaffected. Existing parity tests for SmolLM/Qwen/Silk should remain green.

## Proposed changes

### 1) Add BF16 tiled residual GEMM epilogue

- `SilkKernels.cs`: add `public const string GemmAddBf16 = "gemm_row4_add_bf16";`; register in `KernelNames`.
- `SilkKernels.cs` source: add `gemm_row4_add_bf16` kernel using `GEMM_ROW4_ACCUMULATE_BF16`, same epilogue as F32 `gemm_row4_add`: `c[row]=acc+residual[row]`. Confirm in-place `c==residual` element-wise safety (each thread owns unique row/col block; reads residual element before writing same c element).
- `SilkLauncher.cs`: add `GemmAddBf16(runtime, a, b, c, residual, aRows, aCols, bCols)` mirroring `GemmAdd` with `GemmAddBf16` kernel.

Code sketch:

```csharp
// SilkLauncher.cs
public static void GemmAddBf16(SilkRuntime runtime, nint a, nint b, nint c, nint residual,
    int aRows, int aCols, int bCols)
{
    if (aRows < 0) throw new ArgumentOutOfRangeException(nameof(aRows));
    if (aCols <= 0) throw new ArgumentOutOfRangeException(nameof(aCols));
    if (bCols <= 0) throw new ArgumentOutOfRangeException(nameof(bCols));
    runtime.SetBuffer(SilkKernels.GemmAddBf16, 0, a);
    runtime.SetBuffer(SilkKernels.GemmAddBf16, 1, b);
    runtime.SetBuffer(SilkKernels.GemmAddBf16, 2, c);
    runtime.SetBuffer(SilkKernels.GemmAddBf16, 3, residual);
    runtime.SetUInt32(SilkKernels.GemmAddBf16, 4, (uint)aRows);
    runtime.SetUInt32(SilkKernels.GemmAddBf16, 5, (uint)aCols);
    runtime.SetUInt32(SilkKernels.GemmAddBf16, 6, (uint)bCols);
    runtime.Run(SilkKernels.GemmAddBf16,
        [(nuint)SilkKernels.GemmGlobalRows(aRows), (nuint)SilkKernels.GemmGlobalCols(bCols)],
        [(nuint)SilkKernels.GemmTileSize, (nuint)SilkKernels.GemmTileSize]);
}
```

### 2) Fuse prefill down-proj + residual add (residual epilogue)

In SmolLM and Qwen prefill (and prefill-argmax where applicable), when `DownLora is null`:

```csharp
// before:
GemmWithLora(mlp.Handle, w.WdownPrefill, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);

// after (no LoRA):
if (w.DownLora is null)
{
    if (bf16Weights) SilkLauncher.GemmAddBf16(runtime, mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
    else SilkLauncher.GemmAdd(runtime, mlp.Handle, w.WdownPrefill, x.Handle, x.Handle, seqLen, intermediateDim, hiddenDim);
}
else
{
    GemmWithLora(mlp.Handle, w.WdownPrefill, w.DownLora, projected.Handle, seqLen, intermediateDim, hiddenDim);
    SilkLauncher.Add(runtime, x.Handle, projected.Handle, x.Handle, seqLen * hiddenDim);
}
```

Apply to both `ForwardPrefill` and `ForwardPrefillArgmax` (if present / same shape) in SmolLM and Qwen runners. Keep LoRA fallback.

### 3) Fuse prefill V-proj + bias (bias epilogue, where profitable)

When `VLora is null` and bias applies, fuse Gemm+AddBias into GemmBias/GemmBiasBf16. QK bias remains fused by `RotaryQkBias`.

SmolLM: `qkvBias` controls V bias; Qwen: V bias is always present. Sketch:

```csharp
if (w.VLora is null && qkvBias)
{
    GemmBias(runtime, normed.Handle, w.WvPrefill, v.Handle, w.VBias, seqLen, hiddenDim, kvDim); // dispatches bf16/f32
}
else
{
    GemmWithLora(normed.Handle, w.WvPrefill, w.VLora, v.Handle, seqLen, hiddenDim, kvDim);
    if (qkvBias)
        SilkLauncher.AddBias(runtime, v.Handle, w.VBias, v.Handle, seqLen, kvDim);
}
```

Use `SilkLauncher.GemmEpilogue` with `SilkKernels.GemmBias`/`GemmBiasBf16` selected by `bf16Weights`, matching existing BERT/DistilBert pattern. Do not change QK path (RotaryQkBias already handles).

### 4) Activation epilogue assessment

No new activation epilogue needed for SmolLM/Qwen: prefill gate/up already uses `GemmSwiGlu/GemmSwiGluBf16`; decode uses `RmsNormGemvSwiGlu*`. Record as "already fused / not profitable to change" in PR.

## Verification

- Build: `dotnet build Nivara.slnx -c Release`.
- Targeted tests (ask before running):
  - New GemmAddBf16/GemmAdd parity test (F32 + BF16, in-place residual `c==residual`, random shapes, compare against CPU reference `c=a*b+residual`).
  - Existing Silk GEMM/epilogue parity: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGemmGemvAdd|FullyQualifiedName~SilkGemmSwiGluParity|FullyQualifiedName~SilkMlpBlockOptionB|FullyQualifiedName~SilkDecodeOprojFused"`.
  - SmolLM/Qwen Silk parity smoke: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMParity|FullyQualifiedName~SilkQwenParity|FullyQualifiedName~SilkSmolLMBf16Parity|FullyQualifiedName~SilkQwenBf16Parity"`.
  - If needed, `SilkKernelsCatalogTests` / kernel registration tests.
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` before commit.
- Full suite: ask before running; run with `Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu` filter per AGENTS.

## Planned commits

1. `docs: plan Silk matmul epilogue fusion in TODO.md (#1463)` (this file)
2. `feat(silk): add BF16 tiled GemmAdd residual epilogue kernel`
3. `perf(silk): fuse SmolLM/Qwen prefill down-proj residual epilogue`
4. `perf(silk): fuse SmolLM/Qwen prefill V bias matmul epilogue` (if profitable/clean; can be folded if small)
5. `test(gpu): add Silk GemmAdd epilogue parity coverage (#1463)`
6. `docs: update SILK fusion notes for #1463` (if needed)
7. `docs: remove TODO.md — plan executed (#1463)`

## GitHub issues log

- [ ] #1463 — Silk: fuse bias/activation/residual matmul epilogues for SmolLM/Qwen (this plan)

## Notes / decisions needed (G1)

- **BF16 GemmAdd kernel missing today**: F32 `gemm_row4_add` exists; no Bf16 variant. Adding `gemm_row4_add_bf16` is required for BF16 prefill residual fusion. Low risk, follows existing GEMM_ROW4_ACCUMULATE_BF16 pattern.
- **In-place residual (`c==residual`)**: kernel reads residual element and writes c element at same index; row4 block ownership makes it element-independent. I need to confirm with kernel review before landing; parity tests will cover in-place case.
- **Profitability evidence**: AGENTS says benchmarks are human-run/too slow for agents. I will not run benchmarks unprompted. I can add the fusion where it's clearly a dispatch/memory round-trip reduction (Gemm+Add -> GemmAdd) with parity proof; if you want measured before/after numbers, please run the SmolLM/Qwen synthetic CPU/Silk benchmark commands from `docs/QWEN.md` and point me at outputs (or grant explicit approval to run them in `release/vCurrent/` outside the foreground harness).
- **Scope**: I am proposing prefill no-LoRA residual and V-bias epilogues as the first profitable/clear candidates. Decode no-LoRA paths are already largely fused; LoRA fallbacks remain unfused by design. If you want broader scope (LoRA epilogues, more activation forms, decode bias fallbacks), call it out before I implement.

# TODO: Silk LoRA epilogue fusion (#1462)

## Problem

Issue [#1462](https://github.com/khurram-uworx/Nivara/issues/1462) (milestone 1.5.5, deferred from #1453): fuse the LoRA epilogue on Silk for SmolLM/Qwen. Current LoRA path computes `base(x) + (x*A)*B*scale` as separate dispatches, adding launch/memory traffic. LoRA also disables several decode fusions.

### Current behavior (confirmed in source)

`SilkQwenGpuRunner.GemmWithLora` (`src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs:896-907`) and `SilkSmolLMGpuRunner.GemmWithLora` (`src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs:868-879`) are identical:

```csharp
Gemm(input, baseWeight, output, rows, inFeatures, outFeatures);
if (lora is null) return;
SilkLauncher.Gemm(runtime, input, lora.A, loraTmpBuf, rows, inFeatures, loraRank);
SilkLauncher.Gemm(runtime, loraTmpBuf, lora.B, loraOutBuf, rows, loraRank, outFeatures);
SilkLauncher.Scale(runtime, loraOutBuf, loraOutBuf, loraScale, rows * outFeatures);
SilkLauncher.Add(runtime, output, loraOutBuf, output, rows * outFeatures);
```

When LoRA is active this is **5 dispatches total** (base GEMM + A GEMM + B GEMM + Scale + Add) with two scratch buffers (`loraTmpBuf [rows,rank]`, `loraOutBuf [rows,out]`).

`SilkLlamaLoRATrainer.GemmWithLora` (`src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs:922-932`) has the same forward shape. Its backward computes dB/dA/dX through separate GEMM/Add/GemmNtResidual dispatches (`:800-814` area).

### LoRA disables decode fusions today

- `TryRmsNormGemvQkvRope` returns `false` if any LoRA present (`SilkQwenGpuRunner.cs:971-974`, `SilkSmolLMGpuRunner.cs:940-943`) — RMSNorm+QKV GEMV+RoPE fusion skipped.
- `MlpBlock` takes fused decode path only when gate/up/down LoRA are null (`Qwen :1010-1025`, `SmolLM :979-994`); LoRA path falls back to RmsNorm + 2x GemmWithLora + SwiGlu + GemmWithLora + Add.
- `DecodeOproj` takes fused path only when `oLora is null` (`Qwen :1043-1055`, `SmolLM :1012-1024`); LoRA path does DecodeGqaAttention + GemmWithLora + Add.

## Proposed changes

### Step 1 — Fuse Scale+Add epilogue (minimum, issue floor)

Add a fused elementwise kernel that computes `y[i] = y[i] + scale * x[i]` (scaled accumulate/add). This replaces the two-dispatch `Scale(loraOutBuf, loraOutBuf, scale, n); Add(output, loraOutBuf, output, n)` with one dispatch.

Sketch:

```csharp
// SilkKernels.cs
public const string AddScaled = "add_scaled";

__kernel void add_scaled(
    __global const float* x,
    __global float* y,
    const float s,
    const uint n)
{
    uint idx = get_global_id(0);
    if (idx >= n) return;
    y[idx] += x[idx] * s;
}

// SilkLauncher.cs
public static void AddScaled(SilkRuntime runtime, nint x, nint y, float scale, int n) { ... Linear ... }
```

Replace in:
- `SilkQwenGpuRunner.GemmWithLora` (`:896-907`)
- `SilkSmolLMGpuRunner.GemmWithLora` (`:868-879`)
- `SilkLlamaLoRATrainer.GemmWithLora` (`:922-932`)

Result: LoRA-active path becomes **4 dispatches** (base GEMM + A GEMM + B GEMM + AddScaled). No scratch-buffer shape change.

### Step 2 — Fuse GEMM B + scaled accumulate into output (preferred if clean)

Fold B GEMM, scale, and accumulate into output into one dispatch: `output += scale * (tmp * B)`. This removes `loraOutBuf` as a required intermediate for the epilogue and saves another dispatch.

Sketch options (pick during implementation based on existing kernel patterns):

1. **Generic GEMM scaled-accumulate kernel** (`gemm_row4_scaled_add` / `gemm_scaled_add`): `C[i,j] += scale * (A*B)[i,j]`. Works for prefill rows>1 and decode rows==1. Needs F32 path; LoRA A/B are F32 buffers today.
2. **Decode GEMV variant** (`gemm_gemv_scaled_add`): for rows==1 decode, fuse `output[col] += scale * dot(a, b[:,col])`. Mirrors `GemmGemvAdd` pattern (`SilkKernels.cs:4827-4875`) but scaled accumulate into existing output (no residual buffer; or residual==output semantics). BF16/INT8 base-weight variants not needed because LoRA A/B are F32.

Preferred cut: implement F32 GEMV scaled-add for decode and F32 GEMM scaled-add (or reuse GEMM kernel with epilogue) for prefill/training, if it fits existing Row4/GEMV patterns. If GEMM scaled-add is invasive, keep prefill on Step 1 + separate B GEMM and only fuse decode GEMV.

Result target: decode LoRA GEMM-with-lora becomes **3 dispatches** (base GEMV/GEMM + A GEMM + fused B-scaled-add), no `loraOutBuf` for that path.

### Step 3 — Parity tests

Add unfused-vs-fused parity tests for LoRA epilogue:

- Qwen/SmolLM runner GemmWithLora path (decode rows==1, prefill rows>1) with synthetic weights, comparing logits/argmax against unfused reference or CPU reference.
- SilkLlamaLoRATrainer forward parity with LoRA active (existing parity test style in `tests/Nivara.Tests/Gpu/SilkLlamaLoRATrainerParityTests.cs`).
- Kernel-level test for new AddScaled / GemmScaledAdd kernel: bit-exact or tight tolerance vs reference, following existing `SilkGemmGemvAddTests` style.

### Step 4 — Docs / cleanup

- Update `docs/SILK.md` LoRA/fusion notes if it documents dispatch behavior.
- Update `docs/QWEN.md` / `docs/SMOLLM.md` only if user-facing behavior/perf claims change (unlikely for this issue).
- Record any deferred follow-up in GitHub issues log.

## Non-goals / deferrals (confirm at G1)

- **Do not** attempt to re-enable QKV-RoPE / MlpBlock / DecodeOproj decode fusions for LoRA-active cases in this issue unless a small, safe hook falls out naturally. That is a larger design (LoRA-aware fused kernels) and should be tracked separately if not done.
- **Do not** change LoRA semantics, weight formats, adapter format, or public API.
- **Do not** fuse training backward LoRA grad path unless profiling/structure makes it trivial; forward is the issue focus.
- **INT8/BF16 LoRA weights**: LoRA A/B are currently F32. Fused kernels should target F32 LoRA buffers; base-weight BF16/INT8 paths remain as-is.

## Verification

- Build: `dotnet build Nivara.slnx -c Release`
- Format: `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (ask before running): Silk LoRA / GemmGemvAdd / Qwen/SmolLM GPU tests as applicable.
- Full suite (ask before running): `dotnet test Nivara.slnx -c Release --filter "Category!=Performance&Category!=ReleaseReadiness&Category!=Gpu"` plus targeted GPU tests if environment allows.
- Snippet gate if docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.

## Planned commits

1. `docs: plan Silk LoRA epilogue fusion (#1462)`
2. `perf(silk): fuse LoRA scale+add epilogue` — AddScaled kernel/launcher + GemmWithLora replacements in Qwen/SmolLM/Trainer.
3. `perf(silk): fuse LoRA GEMM B scaled accumulate` (if Step 2 lands) — GemmScaledAdd/GemvScaledAdd kernel + decode/prefill wiring.
4. `test(silk): add LoRA epilogue fusion parity coverage`
5. `docs: update Silk fusion notes for LoRA epilogue` (if needed)
6. `docs: remove TODO.md — plan executed`

## Blast radius

| Area | Files | Risk | Notes |
|------|-------|------|-------|
| Silk kernel registry | `src/Nivara.Extensions/Silk/SilkKernels.cs` | Low | Add new kernel name(s) and OpenCL source; no existing kernel behavior changed. |
| Silk launcher | `src/Nivara.Extensions/Silk/SilkLauncher.cs` | Low | Add new launcher method(s); existing methods unchanged. |
| Qwen runner | `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` | Med | `GemmWithLora` used in prefill and decode LoRA paths; decode fusions already gated by LoRA presence. |
| SmolLM runner | `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` | Med | Same as Qwen. |
| LoRA trainer | `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` | Med | Forward GemmWithLora only; backward grad path unchanged. |
| GPU tests | `tests/Nivara.Tests/Gpu/*LoRA*`, `*GemmGemvAdd*`, possibly new test file | Low-Med | Add parity coverage; existing tests must stay green. |
| Docs | `docs/SILK.md`, maybe `docs/QWEN.md`/`SMOLLM.md` | Low | Only if dispatch behavior is documented. |

Downstream: LoRA adapter loading/inference/training callers depend on runner/trainer behavior, not GemmWithLora internals. No public API signature change planned.

## GitHub issues log

- [ ] #1462 — Silk: fuse LoRA epilogue base(x)+(x*A)*B*scale for SmolLM/Qwen (this plan)

## G1 grounding (cleared)

- [x] Grounded OpenCL/kernel fusion patterns and .NET/Silk conventions via code-memory and source reads. microsoft-learn not applicable to OpenCL kernel work.
- [x] Scope confirmed by human: Step 1 + Step 2 for F32 LoRA path where clean; defer true base+LoRA single-kernel fusion and LoRA-aware decode-fusion re-enablement as follow-ups.
- [x] BF16/INT8: LoRA A/B are F32 today; fused epilogue targets F32 LoRA buffers.
- [x] Training-forward scope included in same PR; backward untouched.
- [x] Human clearance received ("go ahead").

## Decisions / red flags

1. **Scope cut**: Implemented Step 1 + Step 2 (AddScaled + GemmGemvScaledAdd/GemmScaledAdd). True single-kernel `base(x)+LoRA(x)` fusion and LoRA-aware decode-fusion re-enablement deferred as follow-up if needed.
2. **Decode fusion re-enablement**: LoRA still disables QKV-RoPE / MlpBlock / DecodeOproj decode fusions; this PR reduces epilogue dispatches inside the LoRA fallback path but does not re-enable those fusions. Track separately if profiling shows need.
3. **Training backward**: forward-only fusion; backward grad path unchanged.

## Execution status

- [x] Step 1: `perf(silk): fuse LoRA scale+add epilogue (#1462)` — 196ded14
- [x] Step 2: `perf(silk): fuse LoRA B GEMM scaled accumulate (#1462)` — d7a940fa
- [x] Step 3: `test(silk): add LoRA scaled-add kernel parity coverage (#1462)` — bc025cf9
- [x] Step 4: docs review — no SILK/QWEN/SMOLLM dispatch-behavior text required update; DocsCoveragePins unchanged (no doc/citation/reference count change).
- [ ] G2 review, TODO removal, push, PR, PR test plan.

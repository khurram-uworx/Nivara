# TODO: #1459 — Fuse SwiGLU forward+backward for SmolLM/Qwen

## Problem

Issue [#1459](https://github.com/khurram-uworx/Nivara/issues/1459) (milestone 1.5.5, deferred from #1453 decode-fusion work): fuse SwiGLU forward (`silu(gate) * up`) and its backward on Silk for SmolLM/Qwen to reduce kernel launches and memory traffic in MLP blocks. Cover forward and backward. Parity tests against unfused/reference path.

Current state (grounded in code):

- **Elementwise fused kernels already exist**: `SilkKernels.SwiGlu` / `SwiGluBackward` (`src/Nivara.Extensions/Silk/SilkKernels.cs:139-141,1731-1764`) with launchers (`SilkLauncher.cs:443-463`). Used by SmolLM/Qwen runners and `SilkLlamaLoRATrainer` (`:738`).
- **Decode no-LoRA already fused**: Option B (#1470, `a12d8b0f`) fuses RMSNorm+gate+up+SwiGLU into `RmsNormGemvSwiGlu*` (F32/BF16/Int8, subgroup variants) for decode in SmolLM (`SilkSmolLMGpuRunner.cs:897-916,528,801`) and Qwen (`SilkQwenGpuRunner.cs:925-944,514,782`).
- **Prefill forward unfused**: SmolLM and Qwen prefill do gate GEMM, up GEMM, `SwiGlu`, down GEMM, residual add — 3 dispatches and two materialized `gate`/`up` buffers (`seqLen*intermediate`) before SwiGLU. Repeats across prefill/chunked variants (`SilkSmolLMGpuRunner.cs:261-273,364-370,435-441,717-723`; `SilkQwenGpuRunner.cs:262-274,356-362,423-429,701-707`).
- **LoRA/fallback decode MLP unfused**: when LoRA is present, `MlpBlock` falls back to RMSNorm, gate GEMM+LoRA, up GEMM+LoRA, `SwiGlu`, down GEMM+LoRA, add (`SilkSmolLMGpuRunner.cs:918-924`; `SilkQwenGpuRunner.cs:946-952`).
- **Training forward/backward materialize gate/up**: `SilkLlamaLoRATrainer` forward does gate GEMM, up GEMM, `SwiGlu`, stores `act.Gate/act.Up` (`:902-904`); backward uses `SwiGluBackward(runtime, dMlpBuf, act.Gate, act.Up, dGateBuf, dUpBuf, ...)` then backward through up/gate (`:736-742`). Gate/up are saved activations (`:241-243`).

## Proposed changes

### A. Fused forward kernel: GEMM gate+up + SwiGLU (no gate/up materialization)

Add OpenCL C kernels and launcher methods that compute:

```
out[row, j] = silu(dot(x[row,:], Wgate[:,j])) * dot(x[row,:], Wup[:,j])
```

for `rows x intermediate`, reading `x [rows,hidden]`, `Wgate [hidden,intermediate]`, `Wup [hidden,intermediate]` in the same layout as existing GEMMs, writing `out [rows,intermediate]`. No intermediate gate/up global buffers.

Planned kernel/launcher surface (names TBD during implementation, follow existing conventions):

- `SilkKernels.GemmSwiGlu` (+ BF16 weight variant if needed by runner paths) — F32 activation, F32 or BF16 weights.
- `SilkLauncher.GemmSwiGlu(...)` wrapper.
- Register in `SilkKernels.All` / any kernel-group arrays as required.

Implementation note: follow existing GEMM tiling/style in `SilkKernels.cs`; keep kernel simple/correct first, then verify. BF16 weight variant needed because SmolLM/Qwen runners have bf16Weights paths.

### B. Fused backward: SwiGLU backward without materialized gate/up

Add a backward kernel that recomputes gate/up from inputs rather than reading saved buffers:

```
gate = dot(normed[row,:], Wgate[:,j])
up   = dot(normed[row,:], Wup[:,j])
siluGate = silu(gate); dSilu = silu'(gate)
dGate[row,j] = dy[row,j] * up * dSilu
dUp[row,j]   = dy[row,j] * siluGate
```

This removes the need to persist `act.Gate/act.Up` for the SwiGLU backward, at the cost of recomputing two dot-products per element in backward (compute-for-memory tradeoff; acceptable for LoRA training scope per issue note "Native-weights training comes later"). The existing elementwise `SwiGluBackward` remains for reference/parity and any callers that already have gate/up.

Planned kernel/launcher surface:

- `SilkKernels.GemmSwiGluBackward` (and needed variants) — takes dy, normed/x, Wgate, Wup, writes dGate, dUp.
- `SilkLauncher.GemmSwiGluBackward(...)`.

### C. Wire SmolLM/Qwen runner prefill forward

Replace prefill gate GEMM + up GEMM + elementwise SwiGlu with `GemmSwiGlu` in SmolLM and Qwen runners. Keep `gate`/`up` buffers only where still needed (LoRA fallback currently needs them for separate LoRA GEMMs; evaluate whether LoRA fallback can also use fused path by applying LoRA to projections — but LoRA changes Wgate/Wup outputs before SwiGLU, so fused base+LoRA path needs care). For the initial pass, fuse the no-LoRA prefill path; keep LoRA fallback correct (may still materialize if needed, but document).

### D. Wire LlamaLoRATrainer forward/backward

- Forward: replace gate GEMM, up GEMM, SwiGlu with fused forward. If backward uses recompute kernel, `act.Gate/act.Up` no longer needed for SwiGLU backward; confirm whether they are used elsewhere before removing.
- Backward: replace `SwiGluBackward(runtime, dMlpBuf, act.Gate, act.Up, ...)` with `GemmSwiGluBackward(runtime, dMlpBuf, act.Normed2, layer.GateW, layer.UpW, ...)` (or equivalent). Keep existing unfused path as reference in tests.

### E. Parity tests

Add GPU parity tests (category as appropriate for existing GPU test conventions) that compare fused forward and backward against unfused/reference path for SmolLM/Qwen-shaped cases. Cover:

- Forward: fused GemmSwiGlu vs separate gate GEMM + up GEMM + SwiGlu, F32 and BF16-weight cases as applicable.
- Backward: fused backward vs existing `SwiGluBackward` with saved gate/up, same shapes.
- Small deterministic shapes and at least one SmolLM/Qwen-relevant shape (hidden/intermediate/rows).
- Parity tolerance consistent with existing Silk GPU tests (exact/near-exact where deterministic; document tolerance if floating accumulation differs).

## Blast radius

| Area | Files/symbols | Risk |
|---|---|---|
| Silk kernels | `src/Nivara.Extensions/Silk/SilkKernels.cs` — new kernel consts, source, `All` registration | Medium: kernel string/registration errors caught by build/runtime; must match existing conventions |
| Silk launcher | `src/Nivara.Extensions/Silk/SilkLauncher.cs` — new launcher methods | Low-medium: argument/buffer binding bugs |
| SmolLM runner | `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` (+ Bf16 partial as needed) — prefill MLP, `MlpBlock`/LoRA fallback, buffer lifecycle | Medium: hot inference path; parity tests required |
| Qwen runner | `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (+ Bf16 partial as needed) — same | Medium |
| LoRA trainer | `src/Nivara.Extensions/Silk/SilkLlamaLoRATrainer.cs` — forward MLP, backward MLP, activation buffers | Medium-high: training correctness; must preserve LoRA gradients |
| Tests | new/updated GPU tests under `tests/Nivara.Tests/Gpu/` | Low |
| Docs | `docs/SILK.md` may need kernel inventory/update if it enumerates kernels; `docs/TODO.md` temporary | Low |

No public API changes expected in core `Nivara`. Silk is in `Nivara.Extensions`; runner/trainer types are public but method signatures should not change unless necessary.

## G1 grounding / red flags (resolve before implementation)

- [ ] **Scope ambiguity**: issue states "Fuse SwiGLU forward (`silu(gate) * up`) and its backward..." — elementwise SwiGlu/SwiGluBackward already exist. The real memory/launch win is fusing gate+up projection with SwiGLU (prefill/training) as done for decode in #1470. Confirm this is the intended scope.
- [ ] **Backward strategy**: recompute gate/up in backward (saves activation memory, adds compute) vs keep materialized gate/up (current). Recomputation fits "reduces memory traffic" but changes trainer buffer lifecycle. Confirm acceptable tradeoff for LoRA trainer.
- [ ] **LoRA fallback**: LoRA applies to gate/up projections before SwiGLU. Fused base-kernel path cannot directly include LoRA unless we add LoRA-aware fused variant. Initial plan: fuse no-LoRA prefill; keep LoRA fallback correct; evaluate LoRA-aware fusion as follow-up if needed.
- [ ] **BF16/F16/int8 variant coverage**: SmolLM/Qwen have F32/BF16/Int8 paths. Need to decide minimum variant set for #1459 (at least F32 + BF16 weight variants used by runners?).
- [ ] **microsoft-learn grounding**: ground OpenCL/kernel fusion and .NET/Silk.NET relevant API assumptions via microsoft-learn MCP before implementation.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before commit/PR).
- Targeted tests for changed area: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SwiGlu|FullyQualifiedName~SmolLM|FullyQualifiedName~Qwen|FullyQualifiedName~LlamaLoRA"` (adjust filter to actual new test names). Ask human before running.
- GPU parity tests require GPU-capable environment; if unavailable, mark clearly and rely on CI/human confirmation per existing GPU test conventions.
- Docs snippet gate if docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`.
- If `docs/SILK.md` or any gated doc changes, follow ADR-005 snippet gate rules.
- Before PR: confirm DocsCoveragePins not affected unless docs/citations added.

## Planned commits

1. `docs: plan #1459 SwiGLU forward/backward fusion in TODO.md`
2. `feat(silk): add fused GemmSwiGlu forward kernel and launcher` (kernels + launcher + registration + parity tests for forward)
3. `feat(silk): add fused GemmSwiGlu backward kernel and launcher` (backward kernel + launcher + parity tests)
4. `perf(silk): wire fused SwiGLU into SmolLM/Qwen prefill and trainer` (runner/trainer integration, buffer lifecycle cleanup)
5. `docs: remove TODO.md — plan executed` (only after G2 clears)

(Commits may be split/merged as logical units demand; keep one logical change per commit.)

## GitHub issues log

- [ ] #1459 — Silk: fuse SwiGLU forward+backward for SmolLM/Qwen (this work)

Reminder: as each task executes, if you find deferred work or a concern outside this plan, create a tracked issue immediately via `gh issue create --repo khurram-uworx/Nivara` and record its number here. Don't rely on memory or wait until the plan finishes.

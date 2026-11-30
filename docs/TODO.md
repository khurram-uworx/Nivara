# TODO: #1545 — Silk LoRA-aware decode fusions for SmolLM/Qwen

## Problem

Follow-up from #1462 / PR #1544. PR #1544 fused the LoRA epilogue inside `GemmWithLora` (`Scale+Add -> AddScaled`, and B GEMM + scaled accumulate -> `GemmGemvScaledAdd`/`GemmScaledAdd`) across Silk Qwen/SmolLM runners and `SilkLlamaLoRATrainer` forward. This reduces dispatches inside existing LoRA fallback paths but does not re-enable decode fusions that are currently bypassed when LoRA is active.

When any LoRA is present, Silk decode currently disables fused paths in both runners:

- `TryRmsNormGemvQkvRope` returns `false` if any LoRA is present (`SilkQwenGpuRunner.cs:1061-1107`, `SilkSmolLMGpuRunner.cs:1028-1074`), so RMSNorm+QKV GEMV+RoPE fusion is skipped and decode falls back to `RmsNormGemv(..., loras, ...)` + separate `RotaryQk`.
- `MlpBlock` takes the fused decode path only when gate/up/down LoRA are null (`SilkQwenGpuRunner.cs:1114-1140`, `SilkSmolLMGpuRunner.cs:1081-1107`); LoRA path falls back to `RmsNorm + 2x GemmWithLora + SwiGlu + GemmWithLora + Add`.
- `DecodeOproj` takes the fused decode path only when `oLora` is null (`SilkQwenGpuRunner.cs:1147-1191`, `SilkSmolLMGpuRunner.cs:1114-1158`, flash and non-flash splits); LoRA path falls back to `DecodeGqaAttention + GemmWithLora + Add`.

These bypasses can dominate LoRA-enabled decode cost more than the epilogue dispatches fixed in #1462.

Issue: https://github.com/khurram-uworx/Nivara/issues/1545
Branch: `khurram/1545`

## Grounding (G1)

- [ ] Ground via microsoft-learn MCP: OpenCL/Silk kernel composition patterns are internal; verify no BCL/Tensor API claims required. Confirm `dotnet` test/build patterns as needed.
- [ ] Ground via code-memory MCP: confirm symbol relationships for `GemmWithLora`, `TryRmsNormGemvQkvRope`, `MlpBlock`, `DecodeOproj`, `SilkLauncher` GEMV/Rope/SwiGlu/GemmGemvAdd/DecodeGqaAttentionOproj kernels, and runner call sites.
- [ ] Verify kernel signatures by reading `SilkLauncher.cs` / `SilkKernels.cs` before adding LoRA-aware composition.
- [ ] Identify blast radius (below). Escalate any decision/red flag to human before implementation.

## Blast radius

| Area | Files | Risk | Notes |
|---|---|---|---|
| SmolLM decode runner | `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` | High | Decode hot path; LoRA-active and no-LoRA paths must preserve parity. |
| Qwen decode runner | `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` | High | Parallel structure to SmolLM; same fusions/bypasses. |
| Shared LoRA/decode helper (new) | `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` (planned) | Medium | Internal helper extracting duplicated LoRA-aware decode composition. |
| Silk launcher/kernels | `src/Nivara.Extensions/Silk/SilkLauncher.cs`, `SilkKernels.cs` | Medium/Low | Only if a missing composition primitive is needed; prefer composition over kernel explosion. |
| Tests | `tests/Nivara.Tests/Gpu/*`, possibly `tests/Nivara.PerformanceTests/*` | Medium | Add CPU/GPU parity coverage for touched LoRA-active decode paths. Existing `SilkGemmScaledAddTests.cs` is precedent. |
| Docs/pins | `docs/TODO.md` (removed at G2), `DocsCoveragePins` only if docs/citations change | Low | No reader-facing docs planned unless needed; verify pins before PR. |

**Public API surface:** `SilkSmolLMGpuRunner.LoraPair`, `SilkQwenGpuRunner.LoraPair` are public nested types today; no external usages found by grep. Plan keeps them in place to avoid unnecessary breaking change. Any public signature change requires escalation.

## Proposed changes

### A. Deduplicate SmolLM/Qwen LoRA decode composition

- [x] Extracted shared LoRA-aware decode logic into internal `SilkLoraDecodeOps`.
- [x] Kept model-specific orchestration in runners (weight layout, dims, qkv bias behavior, rotary/cache, profiling, buffer ownership).
- [x] Shared: `GemmWithLora`, `AddLoraDelta`, `RmsNormGemvWithLora`, `DecodeOproj`, `MlpBlock`.
- [x] No fat base class; no public nested `LoraPair` breaking change.

### B. Re-enable/replace LoRA-disabled decode fusions

1. **Decode O-proj (done):** when `oLora` is present, keep base fused attention+oproj+residual path (`DecodeGqaAttentionOproj` / flash split + `GemmGemvAdd*`) and apply LoRA delta on `contextScratch` into output via `GemmGemvScaledAdd/ScaledAdd`. Forces 2-step path when `DecodeGqaAttentionOprojFused` cannot expose contextScratch.
2. **MLP block (done):** gate/up LoRA deltas applied pre-SwiGLU (`silu(gate+Δgate)*(up+Δup)`). Gate/up-null/down-LoRA keeps `RmsNormGemvSwiGlu*` fused. Down LoRA uses fused `GemmGemvAddSubgroup*` base + `AddLoraDelta` on mlp. INT8+LoRA guarded as explicit unsupported.
3. **QKV+RoPE (fallback kept):** `TryRmsNormGemvQkvRope` still returns false when any LoRA is present. Existing `RmsNormGemv(..., loras, ...)` fallback is preserved. Full fusion needs a pre-normed GemvRope variant or linearity-based delta composition with careful RoPE ordering; deferred as profiling/follow-up candidate (not blocking #1545 "at least one" criterion).

### C. bf16/int8 follow-up (not in this PR)

- [x] Created #1553 — Silk: bf16/int8 LoRA-aware decode composition before int4 quantization.

## Verification

- [x] `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (passed)
- [x] Targeted build: `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release` (passed)
- [x] `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release` (passed)
- [ ] Targeted tests (ask before running): GPU/parity tests touching Silk LoRA decode paths; add new coverage.
- [ ] Targeted tests (ask before running): existing `SilkGemmScaledAddTests` and nearby Silk runner tests.
- [ ] Review branch as whole + against TODO (G2) before deleting TODO.
- [x] Check DocsCoveragePins / doc gates if any docs/citations changed (no docs/citations changed; TODO excluded).

## Planned commits

1. `docs: plan #1545 LoRA-aware decode fusions in TODO.md`
2. `refactor(silk): extract shared LoRA decode composition for SmolLM/Qwen`
3. `perf(silk): re-enable LoRA-aware decode oproj fusion for SmolLM/Qwen`
4. `perf(silk): re-enable LoRA-aware decode MLP fusion for SmolLM/Qwen`
5. `perf(silk): re-enable LoRA-aware decode QKV+RoPE composition for SmolLM/Qwen` (if parity-safe; may merge with 4 depending on shape)
6. `test(silk): add LoRA-active decode parity coverage for SmolLM/Qwen`
7. `docs: remove TODO.md — plan executed` (only after G2 clears)

## GitHub issues log

- [ ] #1545 — Silk: re-enable LoRA-aware decode fusions for SmolLM/Qwen (this work)
- [x] #1553 — Silk: bf16/int8 LoRA-aware decode composition before int4 quantization (created during execution)

## Decisions / red flags

- Qwen int8 no-LoRA MLP/DecodeOproj caller guards remain in place; shared helper throws `NotSupportedException` for INT8 paths to avoid silent wrong f32 math on INT8 weights. INT8+LoRA is documented as unsupported/guarded; #1553 tracks proper bf16/int8 composition before int4.
- Gate/up LoRA delta applied pre-SwiGLU for correctness (`silu(gate+Δgate)*(up+Δup)`). No post-SwiGLU delta.
- QKV+RoPE LoRA fusion not re-enabled: `TryRmsNormGemvQkvRope` still returns false when LoRA active. Base fused norm+gemv+rope does not expose normed and RoPE is inside kernel; correct LoRA composition needs pre-normed/rope-delta strategy. Fallback remains correct. #1545 acceptance requires at least one LoRA-disabled fusion re-enabled; oproj and MLP are done.
- Public nested `LoraPair` types unchanged (no external usages found). No fat base class introduced.

## Execution notes

- As each task executes, if deferred work or concern is found, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
- Ask before running `dotnet test` or long-running verification.
- Do not push until human confirms (user has already given explicit direction to push/create PR after implementation; still report clearly before push).

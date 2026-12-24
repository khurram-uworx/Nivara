# Issue #2037 — Silk INT4 kernel/LoRA parity gaps vs INT8

## GitHub issues log

- [ ] (none yet — record any deferred/follow-up issue created during execution here)

## Problem

#2032 / PR #2035 added CPU INT4 block-32 reference + real-checkpoint INT4 parity gates (SmolLM/Qwen) and fixed Silk INT4 kernel indexing/quantization issues (#2034). The supported SmolLM/Qwen no-LoRA INT4 decode/prefill path is covered, but the INT4 Silk surface is narrower than INT8.

Confirmed gaps (code-memory SQL + source read):

1. **INT4 + LoRA not supported/fused**
   - `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs:21-77` `GemmWithLora` takes `int4Weights` and throws when LoRA is active (:47-48).
   - `SilkLoraDecodeOps.MlpBlock` throws on `int4Weights && anyLora` (:338-339); no-LoRA INT4 path exists (:306-318).
   - INT8 has fused LoRA GEMV kernels/launchers (`GemmGemvLoraInt8`, `GemmGemvAddLoraInt8`); INT4 has no equivalents.
   - `MlpBlock` gate/up LoRA calls `GemmWithLora(...)` without `int4Weights` (:367-368) — harmless today because of the :338 guard, but must be fixed when adding INT4 LoRA.
   - `SilkLoraDecodeOps.DecodeOproj` has no `int4Weights` parameter and no INT4 branch (:139+). SmolLM/Qwen runners bypass it for INT4 no-LoRA and throw on INT4+LoRA (`SilkSmolLMGpuRunner.DecodeOproj` ~:1262-1305, `SilkQwenGpuRunner.DecodeOproj` ~:1828-1885).
   - `SilkLlamaLoRATrainer.QuantizedMatrix` carries only `Int8` flag (no INT4) and trainer has no INT4 LoRA path — out of this LLM-decode LoRA slice (no consumer).

2. **Missing INT4 kernel/launcher parity with INT8 (non-LLM / specialized)**
   - INT8-only (no INT4 equivalent): `GemmBiasInt8`, `GemmReluInt8`, `GemmAddInt8`, `GemmNtInt8`, `GemmNtResidualInt8`, `GemmEpilogueInt8` (launcher dispatcher), `Conv2dInt8`, `Conv2dBackwardInputInt8`.
   - Not required by current SmolLM/Qwen INT4 decode/prefill path; no in-tree INT4 conv/NT/epilogue consumers.

Surface counts (confirmed): INT8 kernel name constants 20 / INT4 11; INT8 launcher methods 19 / INT4 11.

## Decision (needs human clearance before implementation — G1)

**Recommended support matrix (proposed):**
- **INT4 LLM decode/prefill, no-LoRA:** keep supported (current).
- **INT4 LLM decode/prefill + LoRA:** implement now (real gap; mirrors INT8 fused LoRA GEMV path used by SmolLM/Qwen decode). This is the minimum change that makes INT4 feature-comparable to INT8 for the LLM path.
- **INT4 conv/NT/epilogue kernels:** document as intentionally unsupported for now (no in-tree consumer; no model path exercises them). Add a follow-up issue only if/when a consumer appears. (Alternative: add kernels mechanically now — lower risk but speculative surface / no tests beyond compile.)

**Human decision requested:** confirm the matrix above (implement INT4 LoRA for LLM decode; defer conv/NT/epilogue INT4 as intentionally unsupported). If you want conv/NT/epilogue INT4 added in this PR too, say so and I will extend the plan.

## Proposed changes (assuming recommended matrix)

1. `src/Nivara.Extensions/Silk/SilkKernels.cs`
   - Add kernel name constants: `GemmGemvLoraInt4`, `GemmGemvAddLoraInt4`.
   - Add OpenCL kernel implementations mirroring `gemm_gemv_lora_int8` / `gemm_gemv_add_lora_int8`, but using INT4 packed-weight reads (`read_int4x4_scaled` / `read_int4_scaled`, `uchar*` base, block-32 scale indexing via `numBlocks` like existing INT4 GEMV kernels).

2. `src/Nivara.Extensions/Silk/SilkLauncher.cs`
   - Add `GemmGemvLoraInt4(...)` and `GemmGemvAddLoraInt4(...)` launchers mirroring INT8 signatures/validation (aCols/bCols/loraRank/numBlocks checks, same arg layout but INT4 kernel names).

3. `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs`
   - `GemmWithLora`: when `int4Weights && loraA != 0 && rows==1 && rank in range`, dispatch to `SilkLauncher.GemmGemvLoraInt4(...)` (mirror INT8 branch); remove/replace the blanket INT4+LoRA throw with supported fused path (keep throw only for unsupported shapes if any).
   - Pass `int4Weights` through MlpBlock gate/up GemmWithLora calls (:367-368) and any other internal GemmWithLora call missing it.
   - `MlpBlock`: support INT4+LoRA (remove blanket throw at :338-339). For down-LoRA-only path use INT4 base SwiGLU + `GemmGemvAddLoraInt4` (or unfused fallback only where needed); for gate/up LoRA path use GemmWithLora (now INT4-aware) + SwiGLU + down projection with INT4 LoRA handling. Follow INT8 structure.
   - `DecodeOproj`: add `int4Weights` parameter (or equivalent) and INT4 no-LoRA/LoRA handling consistent with runners/INT8 path. Keep behavior bit-compatible for existing callers.

4. `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` and `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`
   - Update INT4 DecodeOproj branches: when LoRA is active, route through fused INT4 LoRA path (via `SilkLoraDecodeOps.DecodeOproj` / fused launcher) instead of throwing; keep no-LoRA fast path.
   - Ensure MlpBlock/RmsNormGemvWithLora call sites pass int4Weights (already mostly do).

5. Tests (Gpu category, existing Silk LoRA parity patterns)
   - Extend `tests/Nivara.Tests/Gpu/SilkGemmGemvLoraTests.cs` with INT4 fused-vs-unfused parity (mirror INT8 F32/BF16 tests, using `SilkInt4Quantizer` for base weights; assert bitwise/close parity as appropriate for INT4 quantization path).
   - Extend `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` with INT4 LoRA-active cases (DecodeOproj / MlpBlock gate-up-down / down-only) mirroring INT8 cases.
   - Keep/confirm existing INT4 no-LoRA parity tests still pass.

6. Docs
   - Update `docs/SILK.md` (and any INT4 support note) to state INT4+LoRA supported for SmolLM/Qwen decode path; conv/NT/epilogue INT4 intentionally unsupported (no consumer).
   - If counts/pins affected, revise `DocsCoveragePins` as needed (only if doc/citation counts change).

## Blast radius

- Code: `SilkKernels.cs` (add 2 kernels/constants), `SilkLauncher.cs` (add 2 methods), `SilkLoraDecodeOps.cs` (signature/wiring), `SilkSmolLMGpuRunner.cs`, `SilkQwenGpuRunner.cs` (INT4 LoRA decode branches).
- Tests: `SilkGemmGemvLoraTests.cs`, `SilkLoraDecodeFusionParityTests.cs` (new INT4 cases).
- No public API change expected (Silk types are internal; runners are internal extensions surface). No storage/AutoDiff/query changes.
- Risk: INT4 kernel correctness (nibble unpack + block scale indexing) and LoRA accumulation order; mitigated by mirroring INT8 kernel structure and existing fused-vs-unfused parity test pattern.

## Verification

- Ask before running tests (long-running / GPU).
- Targeted: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkGemmGemvLoraTests|FullyQualifiedName~SilkLoraDecodeFusionParityTests|FullyQualifiedName~SilkInt4KernelParityTests|FullyQualifiedName~SilkInt4ConstructionParityTests"`
- Real-checkpoint INT4 parity (if GPU/model available): existing SmolLM/Qwen INT4 parity tests.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Docs snippet gate if docs touched: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan INT4 LoRA parity work in TODO.md`
2. `silk: add INT4 fused LoRA GEMV kernels and launchers`
3. `silk: wire INT4 LoRA through decode ops and runners`
4. `test: cover INT4 LoRA fusion parity`
5. `docs: record INT4 LoRA support matrix` (if needed) / `docs: remove TODO.md — plan executed`
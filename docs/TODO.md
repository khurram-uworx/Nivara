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

## Decision (cleared by human — G1)

**Confirmed support matrix (complete INT4 <-> INT8 parity):**
- **INT4 LLM decode/prefill, no-LoRA:** keep supported (current).
- **INT4 LLM decode/prefill + LoRA:** implement (mirrors INT8 fused LoRA GEMV path used by SmolLM/Qwen decode).
- **INT4 conv/NT/epilogue kernels/launchers:** implement now as well (full parity with INT8; no in-tree consumer today, but issue is the last INT4 parity ticket and we want complete surface).

Human direction: "include conv/NT/epilogue as well; lets get over with it by having a complete INT4 <-> INT8 parity; this ticket/issue should be the last one so have proper / complete engineering approach".

## Proposed changes (confirmed matrix)

1. `src/Nivara.Extensions/Silk/SilkKernels.cs`
   - Add kernel name constants: `GemmGemvLoraInt4`, `GemmGemvAddLoraInt4`, `GemmBiasInt4`, `GemmReluInt4`, `GemmAddInt4`, `GemmNtInt4`, `GemmNtResidualInt4`, `Conv2dInt4`, `Conv2dBackwardInputInt4` (full INT8 parity).
   - Add OpenCL kernels mirroring INT8 counterparts:
     - LoRA GEMV: mirror `gemm_gemv_lora_int8` / `gemm_gemv_add_lora_int8` using INT4 packed-weight reads (`read_int4x4_scaled` / `read_int4_scaled`, `uchar*` base, block-32 scale indexing).
     - Row4 epilogue GEMM: add `GEMM_ROW4_ACCUMULATE_INT4` macro (mirror INT8 macro, nibble unpack) and kernels `gemm_row4_bias_int4`/`relu_int4`/`add_int4`.
     - NT GEMM: add `GEMM_NT_ACCUMULATE_INT4` macro and kernels `gemm_row4_nt_int4`/`gemm_row4_nt_residual_int4`.
     - Conv: add `conv2d_int4` and `conv2d_backward_input_int4` (scalar `read_int4_scaled` per weight element, same indexing as INT8 conv).

2. `src/Nivara.Extensions/Silk/SilkLauncher.cs`
   - Add launchers: `GemmGemvLoraInt4`, `GemmGemvAddLoraInt4`, `GemmBiasInt4`/`GemmReluInt4`/`GemmAddInt4` (or dispatch via `GemmEpilogueInt4`), `GemmNtInt4`, `GemmNtResidualInt4`, `Conv2dInt4`, `Conv2dBackwardInputInt4` (mirror INT8 signatures/validation).

3. `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs`
   - `GemmWithLora`: when `int4Weights && loraA != 0 && rows==1 && rank in range`, dispatch to `SilkLauncher.GemmGemvLoraInt4(...)`; remove blanket INT4+LoRA throw.
   - Pass `int4Weights` through MlpBlock gate/up GemmWithLora calls (:367-368) and any internal GemmWithLora call missing it.
   - `MlpBlock`: support INT4+LoRA (remove blanket throw). Mirror INT8 structure for down-LoRA-only / gate-up-LoRA branches using INT4 fused kernels.
   - `DecodeOproj`: add `int4Weights` parameter and INT4 no-LoRA/LoRA handling consistent with runners/INT8 path; keep behavior bit-compatible for existing callers.

4. `src/Nivara.Extensions/Silk/SilkSmolLMGpuRunner.cs` and `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs`
   - Update INT4 DecodeOproj branches: when LoRA is active, route through fused INT4 LoRA path (via `SilkLoraDecodeOps.DecodeOproj` / fused launcher) instead of throwing; keep no-LoRA fast path.

5. Tests (Gpu category, existing Silk parity patterns)
   - Extend `tests/Nivara.Tests/Gpu/SilkGemmGemvLoraTests.cs` with INT4 fused-vs-unfused parity (mirror INT8 tests, quantize base with `SilkInt4Quantizer`).
   - Extend `tests/Nivara.Tests/Gpu/SilkLoraDecodeFusionParityTests.cs` with INT4 LoRA-active cases (DecodeOproj / MlpBlock gate-up-down / down-only).
   - Add INT4 parity tests for new conv/NT/epilogue kernels mirroring existing INT8 coverage patterns (or add focused parity tests in a new/existing Silk INT4 test file).
   - Keep existing INT4 no-LoRA parity tests passing.

6. Docs
   - Update `docs/SILK.md` (and any INT4 support note) to state full INT4<->INT8 parity including LoRA + conv/NT/epilogue.
   - If counts/pins affected, revise `DocsCoveragePins` as needed.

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
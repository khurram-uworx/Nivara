# Plan: #2032 — Add Silk INT4 real-checkpoint parity gates for SmolLM/Qwen

## GitHub issues log

- [ ] #2032 — Add Silk INT4 real-checkpoint parity gates for SmolLM/Qwen (this plan)

> Reminder (execution): as each task executes, if you find deferred work or a concern outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number in this log. Do not rely on memory or wait until the end of the plan.

## Problem

PR #2031 fixed Silk SmolLM/Qwen prefill to use the native quantized matmul buffer for INT8/INT4 `GemmWithLora`/`GemmBase` dispatch and fixed SmolLM INT4 fused-rope/bias F32-dequant selection (#1975). Real-checkpoint CPU<->Silk parity gates exist for F32/BF16/flash-decode and INT8 greedy decode (`SilkSmolLMRealCheckpointParityTests`, `SilkQwenRealCheckpointParityTests`), but there is no equivalent INT4 real-checkpoint parity gate.

Gap (from #2032): INT8 parity compares against CPU `QuantizeWeightsToInt8()` on `LlamaForCausalLM`. There is no equivalent CPU-side `QuantizeWeightsToInt4()` API in the same model path. The test shape/contract needs a decision.

## Decision (acceptance criterion 1)

**Chosen contract: CPU INT4 reference, mirroring INT8 (Option 1).**

- Add a CPU INT4 execution path (`Int4Block32Weight`, `Int4Block32Kernels`, `LlamaForCausalLM.QuantizeWeightsToInt4()` + embed/projection slots + forward/decode wiring) mirroring the existing INT8 path, then add the same-shaped real-checkpoint greedy-decode gate (`cpuModel.QuantizeWeightsToInt4()` vs Silk `SilkWeightQuantization.Int4Block32`) for SmolLM and Qwen.
- Rationale: preserves the established "CPU<->Silk parity" meaning used by INT8 (exact token equality, same quantization format/kernel contract). `Int4Block32Quantizer` already exists in core (`Nivara.AutoDiff.Nn`) with tests; Silk already has the full INT4 runtime. The dequantized-F32 alternative would be a weaker/different contract and risks non-exact token equality.
- Scope note: this adds a small public API surface mirroring INT8 (`Int4Block32Weight` type, `EmbedInt4`, `QuantizeWeightsToInt4()`). PublicAPI.Unshipped must be updated.

## Proposed changes

### 1. CPU INT4 runtime (mirror INT8)

- `src/Nivara/AutoDiff/Nn/Int4Block32Weight.cs` (new): mirror `Int8Block32Weight` but for packed INT4. `Data` is `byte[]` (nibble-packed, length `InCols * OutCols / 2`), `Scales` `float[]` length `OutCols * NumBlocks`, layout/BlockSize/NumBlocks/Validate match `SilkInt4Block32 v1` (`Int4Block32Quantizer`: low nibble = even linear index, high nibble = odd, signed [-8,7], scale maxAbs/7, transposed `[inCols,outCols]`).
- `src/Nivara/AutoDiff/Nn/Int4Block32Kernels.cs` (new, internal): mirror `Int8Block32Kernels.MatMulTransposedB` signature/behavior but unpack INT4 nibbles per block (same layout as quantizer dequant) into a dequant buffer, then `TensorsHelper.MultiplyCore<float>` accumulate (same per-block fused-dequant pattern as INT8 kernel).
- `src/Nivara/AutoDiff/Nn/LlamaCausalAttention.cs`: add `QProjInt4/KProjInt4/VProjInt4/OProjInt4` (`Int4Block32Weight?`) mirroring the existing `*Int8` slots.
- `src/Nivara/AutoDiff/Nn/LlamaDecoderBlock.cs`: add `GateProjInt4/UpProjInt4/DownProjInt4` slots mirroring `*Int8`; wire INT4 dispatch in both fused paths (single-token decode ~L291-338 and batched prefill ~L406-463) with the same guard shape as INT8 (`typeof(TModel)==typeof(float) && ...Int4 is { } w && Adapter is null && !GradientUtils.IsGradEnabled`) calling `Int4Block32Kernels.MatMulTransposedB`. Precedence: check INT8 first, then INT4, then dense fallback (only one quantization is set in practice; explicit order keeps behavior deterministic).
- `src/Nivara/AutoDiff/Nn/LlamaForCausalLM.cs`: add `EmbedInt4` property (mirrors `EmbedInt8`), `QuantizeWeightsToInt4()` (mirrors `QuantizeWeightsToInt8()`), `QuantizeLinearInt4`/`QuantizeEmbeddingInt4` helpers (mirror INT8 helpers but use `Int4Block32Quantizer` + `Int4Block32Weight`). Wire embed/logits INT4 dispatch at the two existing INT8 embed sites (~L762, ~L796) with the same precedence (INT8 first, then INT4).
- `src/Nivara/PublicAPI.Unshipped.txt`: add `Int4Block32Weight` members + `LlamaForCausalLM.EmbedInt4` get/set + `LlamaForCausalLM.QuantizeWeightsToInt4()` (mirroring shipped INT8 entries).

### 2. Unit tests (CPU INT4 path)

- `tests/Nivara.Tests/AutoDiff/Int4Block32KernelsTests.cs` (new): small deterministic tests that quantize with `Int4Block32Quantizer`, run `Int4Block32Kernels.MatMulTransposedB`, and compare against dequantized-F32 reference matmul (exact/very tight tolerance consistent with INT8 kernel behavior). Covers the kernel contract independent of the model.
- `tests/Nivara.Tests/AutoDiff/LlamaInt4QuantizationTests.cs` (new): mirror `LlamaInt8QuantizationTests` shape (F32 weights and BF16 weights cases) asserting quantization sets `EmbedInt4` and prefill/decode stay close to the dense model (same tolerance style as INT8 test).

### 3. Real-checkpoint Silk INT4 parity gates (#2032 acceptance)

- `tests/Nivara.Tests/SmolLM/SilkSmolLMRealCheckpointParityTests.cs`: add `RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk()` mirroring INT8 test: `cpuModel.QuantizeWeightsToInt4()`; Silk `new SilkSmolLMSession(ToSilkConfig(config), tensors, enableQueueProfiling: false, SilkWeightQuantization.Int4Block32, SilkFlashDecodeMode.Off, 256)`; assert exact token equality `"INT4 real-checkpoint SmolLM greedy tokens CPU<->Silk"`. Keep GPU+checkpoint gating.
- `tests/Nivara.Tests/Qwen/SilkQwenRealCheckpointParityTests.cs`: add `RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk()` mirroring INT8 test with Qwen ctor/named args and Qwen helpers.

## Blast radius

- **New files (core):** `Int4Block32Weight.cs`, `Int4Block32Kernels.cs` — additive, no existing callers.
- **Modified core model files:** `LlamaForCausalLM.cs` (new public method/property + two embed dispatch sites), `LlamaCausalAttention.cs` (4 new internal slots), `LlamaDecoderBlock.cs` (3 new internal slots + 14 dispatch sites across two fused methods). All additive; existing INT8/F32/BF16 paths unchanged (INT8 checked first / only one quantization set).
- **Public API:** adds `Int4Block32Weight` (public type) + `EmbedInt4` + `QuantizeWeightsToInt4()` on public `LlamaForCausalLM` — mirrored after shipped INT8 surface; requires `PublicAPI.Unshipped.txt` update. No breaking changes.
- **Tests:** two new test classes + two new test methods in existing GPU-gated real-checkpoint fixtures. Existing F32/BF16/INT8/flash-decode parity gates untouched.
- **Silk runtime:** no changes (INT4 path already present; #2031 fixed it).
- **Downstream:** only code that reflects over public `LlamaForCausalLM` members or depends on PublicAPI baselines is affected; no behavior change to existing execution.

## Verification

- Ask before running any `dotnet test`.
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore` (before committing / before PR).
- `dotnet build src/Nivara/Nivara.csproj -c Release` and `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`.
- Targeted unit tests (ask first): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Int4Block32QuantizerTests|FullyQualifiedName~Int4Block32KernelsTests|FullyQualifiedName~LlamaInt4QuantizationTests"`.
- Real-checkpoint INT4 gates on OpenCL+checkpoint machine (ask first): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMRealCheckpointParityTests.RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk|FullyQualifiedName~SilkQwenRealCheckpointParityTests.RealCheckpoint_Int4_GreedyDecode_CpuMatchesSilk"`.
- Regression (ask first, OpenCL+checkpoint machine): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkSmolLMRealCheckpointParityTests|FullyQualifiedName~SilkQwenRealCheckpointParityTests"` (same 12-test set as #2031).
- Review `DocsCoveragePins` revision only if `docs/*.md` or citation-bearing doc text changes (none planned; confirm during branch review).

## Planned commits

1. `docs: plan #2032 INT4 real-checkpoint parity gates in TODO.md`
2. `feat(autodiff): add CPU INT4 block-32 weight/kernel path mirroring INT8`
3. `feat(autodiff): wire Llama INT4 quantization and fused decode dispatch`
4. `test: add Silk INT4 real-checkpoint parity gates for SmolLM/Qwen`
5. (if needed) fix/test follow-up commits from review/verification
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## Grounding (G1)

- Code-memory MCP used to locate INT8 reference path (`QuantizeWeightsToInt8`, `Int8Block32Weight`, `Int8Block32Kernels`, `EmbedInt8` usage sites, attention/block slots, real-checkpoint parity tests) and confirm INT4 gaps (only `Int4Block32Quantizer` exists; no weight/kernel/model wiring).
- Microsoft-learn MCP: not required for new .NET Tensor/Vector API usage (no new Tensor/Vector APIs introduced; mirrors existing span/ArrayPool/TensorPrimitives/MemoryMarshal patterns already in tree). No new unstable .NET type members assumed.
- No API prescription to runtime-probe beyond existing in-repo patterns; INT4 layout is defined by existing `Int4Block32Quantizer` + Silk quantizer/kernel contract.

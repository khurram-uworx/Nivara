# TODO: Evaluate native Silk execution for non-Q4K GGUF types (#2140)

## GitHub issues log

- [ ] #2140 — evaluate native Silk execution for F16/BF16/Q4_0 GGUF tensors currently dequantized to F32 (this plan)
- Proposed, not filed (human OK required before `gh issue create`): native F16 GGUF execution would need a new unfused decode composition on existing `gemm_row4_f16` / `RmsNormLmHeadF16` kernels, proven against the local fp16 witness. Not in this issue: fused F16 decode kernels do not exist, and the issue forbids speculative kernel paths.

## Problem

#2134 / PR #2137 generalized the Silk GGUF raw-load API (`OpenGguf`) for decoder-supported tensor types. The runner keeps native quantized buffers for Q4_K/Q5_0/Q6_K/Q8_0 and dequantizes other supported types (F16/BF16/Q4_0, plus F32 uploaded as F32) to F32 for execution. #2140 asks to confirm real witnesses and either add native execution with correctness evidence or document the dequantized-F32 fallback as intentional.

## Decision (G1)

Do **not** add native F16/BF16/Q4_0 kernel dispatch in this issue. Document and pin the dequantized-F32 fallback as the intentional Silk raw-path contract.

Evidence:

- Real local witnesses (`D:\models\Qwen2.5-0.5B-Instruct-GGUF`, arch `qwen2`, 291 tensors):
  - `qwen2.5-0.5b-instruct-fp16.gguf` (`general.file_type` 1): 170 F16 (all projection weights, `token_embd`, `output`) + 121 F32 (norms and biases). No BF16.
  - `qwen2.5-0.5b-instruct-q4_0.gguf` (`general.file_type` 2): 169 Q4_0 projections/embedding + 1 Q8_0 `output.weight` (already native) + 121 F32 norms/biases.
  - Same directory has Q5_0/Q6_K/Q8_0. No BF16 file. The official `Qwen/Qwen2.5-0.5B-Instruct-GGUF` set does not ship BF16 (file_type 1 is F16).
- Native Silk kernel families (`SilkKernels` / `SilkLauncher`):
  - Q4_K/Q5_0/Q6_K/Q8_0: prefill GEMM and fused decode GEMV/RoPE/SwiGLU/LM-head. Already used by the GGUF raw path.
  - F16: `gemm_row4_f16` and some epilogues plus `RmsNormLmHeadF16` exist and expect transposed `ushort` half bits (same layout as `UploadTHalf`). There is no `RmsNormGemvF16`, `GemmGemvAddF16`, or `RmsNormGemvSwiGluF16`. The safetensors F16 runner is a whole-model `f16Weights` flag; its fused decode path falls through to the F32 subgroup kernel and must not be flipped on for mixed GGUF files.
  - BF16: a fuller safetensors whole-model family exists (`gemm_row4_bf16`, `RmsNormGemvBf16`, rope, SwiGLU, gemv-add, LM head). No real GGUF witness in the supported baseline, so wiring it into per-tensor GGUF dispatch would be speculative.
  - Q4_0: no Silk kernel family. Silk INT4 block-32 is a different format.
- Issue constraints: Silk-only, no silent fallback, no new runtime semantics, no speculative kernel paths without correctness evidence. A partial F16 composition would be a new execution path on the working fp16 witness, not a reuse of a proven decode path.

Grounding (microsoft-learn, .NET 11): `BitConverter.HalfToUInt16Bits` / `UInt16BitsToHalf` and `BitConverter.BFloat16ToUInt16Bits` / `UInt16BitsToBFloat16` exist and are bit-preserving. That would be the upload conversion if a later issue adds native F16/BF16 buffers. It does not by itself prove OpenCL kernel layout or driver correctness (AGENTS.md: F16/BF16 OpenCL kernels are driver-sensitive). Not used in this change.

## Blast radius

- `src/Nivara.Extensions/Silk/GgufRawWeightPolicy.cs` (new internal policy; single source of truth).
- Call sites that currently inline the Q4_K/Q5_0/Q6_K/Q8_0 set: GGUF ctor embedding/LM-head branches and `LayerWeights.UploadQuantizedProjection` in `SilkQwenGpuRunner.cs`. Behavior for current decoder types must stay the same: those four stay native; F32 stays F32; F16/BF16/Q4_0 still decode to transposed F32 and are stored as `GgmlType.F32`.
- Unknown types must still fail loudly (decoder `NotSupportedException`, or the policy if a decoder-supported type is missing from the policy). No silent dequant of a new type.
- Docs/CLI wording that currently calls the F32 copies a fallback "for unsupported types" is wrong: F16/BF16/Q4_0 are supported and intentionally dequantized. Fix `docs/QWEN.md`, `docs/plan/GGUF-CHAT.md`, `samples/NivaraChat/README.md`, the two `NivaraInference` console notes, and the `UsesF32PrefillFallback` XML docs. Do not change `UsesF32PrefillFallback` semantics (it is true for every GGUF raw session).
- Tests: policy matrix (always runs) plus header-only classification of the real F16 and Q4_0 witnesses (Ignore when the file is absent; not Category Gpu). No GPU execution change, so existing GPU smokes stay valid.
- No public API signature change. No `PublicAPI.*.txt` edit expected. `docs/TODO.md` is scan-excluded. Plan docs are not in the document-count pin. No new `File.cs::symbol` citations, so DocsCoveragePins should not move. Confirm at G2.

Downstream: `SilkQwenSession.OpenGguf`, `LocalSilkChatLoader`, `NivaraInference` GGUF Silk path. They keep calling the same constructor. Dispatch (`GemmQuant`, `RmsNormGemvQuant`, and the other quant switches) still sees only F32 or the four native quant types after upload.

## Proposed changes

1. Add an internal `GgufRawWeightPolicy` with `KeepsNativeQuantizedBuffer` (Q4_K/Q5_0/Q6_K/Q8_0) and `ExecutesAsDequantizedF32` (F16/BF16/Q4_0). F32 is neither. A decoder-supported type that matches neither is a contract bug and must throw, not fall through.
2. Use that policy in the three GGUF upload branches. Keep the existing upload bytes and returned `GgmlType` values.
3. Pin the policy with unit tests, and classify every tensor in the real F16 and Q4_0 witnesses when those files are present.
4. Correct the docs and CLI note so "unsupported" means decoder-rejected types, and name F16/BF16/Q4_0 as the intentional dequantized-F32 execution set. Update the GGUF-CHAT tracker.

## Verification

- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~GgufRawWeightPolicy|FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests|FullyQualifiedName~GgufTensorDecoderTests"`
- Witness classification test is in the same filter when named under the policy fixture; it must not be Category Gpu.
- If `docs/` or a gated sample README fence changes: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Do not run the full suite. Do not run the 1.2 GB F16 GPU smoke unless the PR test plan explicitly includes it after the PR exists (user authorized PR-test-plan execution).

## Planned commits

1. `docs: plan #2140 GGUF dequantized-F32 fallback`
2. `Make GGUF raw F16/BF16/Q4_0 dequant-to-F32 an explicit policy`
3. `docs: record intentional F16/BF16/Q4_0 GGUF F32 execution`
4. `docs: remove TODO.md — plan executed` (after G2)

## Notes

- As each task executes, if deferred work or a concern is found outside this plan, record it here. Follow-up issues are shared with the human before `gh issue create` (explicit instruction on this task). Do not file the native-F16 follow-up unless the human OKs it.
- No execution-path change. A green policy test does not prove a new kernel; there is no new kernel.

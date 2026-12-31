# TODO: Native Silk execution for F16, BF16, and Q4_0 GGUF weights (#2140 follow-ups)

## GitHub issues log

- [x] #2140 — dequantized-F32 policy landed on this branch; these follow-ups are now in-scope on the same PR by human request
- No new issue numbers. The three follow-ups are implemented here, not filed separately.

## Problem

PR #2145 documented F16/BF16/Q4_0 as intentional dequantized-F32 execution because a native path was not proven. The human asked to address the follow-ups on this branch:

1. Native F16 GGUF execution on existing `gemm_row4_f16` / `RmsNormLmHeadF16`.
2. Native BF16 GGUF execution on existing BF16 GEMM/LM-head kernels. No real BF16 GGUF in `Qwen/Qwen2.5-0.5B-Instruct-GGUF`; prove with a synthetic GGUF, not a pretended witness.
3. Native Q4_0 execution. No kernel family exists; add a scalar `read_q4_0` + `gemm_q4_0` cloned from the Q8_0 tile path, and compose decode epilogues from that GEMM. Do not invent a fused RoPE/SwiGLU family in this change.

## Decision

- F16/BF16 projections and LM heads are uploaded as transposed little-endian `ushort` bit patterns (same index order as `WeightLayout.Transposed` / `gemm_row4_f16`: `b[k * outDim + n]`). Raw GGUF order is `[out, in]` with `ne0` contiguous. No float round-trip. No F32 projection copy.
- Gather of F16/BF16/Q4_0 embeddings stays the existing F32 table. Gather is not the GEMM layout. LM head uses the native buffer when the embedding or `lm_head` is one of these types.
- Q4_0 projections and LM heads keep raw GGUF bytes (same `[out, in]` linear order as Q8_0). `read_q4_0` matches `GgufTensorDecoder.DequantizeQ4_0`: block 32, 18 bytes, low nibble then high nibble, `(nibble - 8) * half_scale`.
- Decode for these types is unfused: RMSNorm, then `GemmF16`/`GemmBf16`/`GemmQ4_0` (`aRows == 1`), then bias/RoPE/SwiGLU/Add as existing F32 kernels. `TryRmsNormGemvQkvRope` keeps returning false so the existing separate `RotaryQk` runs. Do not add fused F16/Q4_0 decode kernels.
- Unsupported types still throw. Q4_K/Q5_0/Q6_K/Q8_0 upload and dispatch stay as they are, including their F32 prefill copies.
- BF16 has no real witness file. Synthetic parity is the proof. Do not claim a real BF16 GGUF was run.

## Grounding (G1)

- microsoft-learn (.NET 11): `BitConverter.HalfToUInt16Bits` / `UInt16BitsToHalf` and `BitConverter.BFloat16ToUInt16Bits` exist and are bit-preserving. This change does not need them for the upload path: GGUF F16/BF16 payload bytes are already the 16-bit patterns, transposed with `BinaryPrimitives.ReadUInt16LittleEndian`.
- OpenCL `F16_TO_F32` / `BF16_TO_F32` already ship inside `SilkKernels` and are what `gemm_row4_f16` / `gemm_row4_bf16` use. No new half vector load. Q4_0 uses scalar byte loads, the pattern AGENTS.md prefers over `vload` half paths.
- Blast radius: `GgufRawWeightPolicy`, GGUF ctor embedding/LM-head branches, `UploadQuantizedProjection`, `GemmQuant`, `RmsNormGemvQuant`, `GemmGemvAddQuant`, `RmsNormGemvSwiGluQuant`, `RmsNormLmHeadQuant`, one new kernel name in `SilkKernels.KernelNames` (built at every SilkRuntime start), `SilkLauncher.GemmQ4_0`, policy tests, new GPU parity tests. Downstream `OpenGguf` callers keep the same signature. Existing Q4_K/Q5_0/Q6_K/Q8_0 tests must stay green.

## Proposed changes

1. Add `read_q4_0`, `GEMM_ROW4_ACCUMULATE_Q4_0`, `gemm_q4_0`, `SilkKernels.GemmQ4_0`, and `SilkLauncher.GemmQ4_0`.
2. Split the policy: native K-quants unchanged; Q4_0 is native raw; F16/BF16 are native transposed narrow. `ExecutesAsDequantizedF32` is no longer true for those three.
3. Upload and dispatch as decided above. `projected` is the scratch for GEMM-add so the residual is not overwritten.
4. Tests: Q4_0/F16/BF16 GEMM-vs-CPU on a tiny matrix when OpenCL is available; policy partition updated; real F16/Q4_0 header tests expect native classification. Synthetic BF16 only.
5. Docs/CLI: say these three execute natively, gather of those embeddings remains F32, BF16 proof is synthetic.

## Verification

- Ask is already granted for this continuation: targeted tests, not the full suite.
- `dotnet build tests/Nivara.Tests/Nivara.Tests.csproj -c Release`
- `dotnet test ... --filter "FullyQualifiedName~GgufRawWeightPolicyTests|FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests|FullyQualifiedName~GgufRawNativeExecutionTests|FullyQualifiedName~GgufTensorDecoderTests"`
- GPU filter is inside those fixtures (`Category=Gpu` tests ignore if OpenCL is down). Run them; they are the correctness evidence.
- `dotnet test ... --filter "FullyQualifiedName~Nivara.Tests.Docs"` after doc edits
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Do not run the 1.2 GB F16 end-to-end smoke unless the small GPU parity tests pass and time remains. It is optional confirmation, not the unit of proof.

## Planned commits

1. `docs: plan native F16/BF16/Q4_0 GGUF execution`
2. `Add scalar Q4_0 GEMM for the Silk GGUF raw path`
3. `Execute F16, BF16, and Q4_0 GGUF weights natively`
4. `docs: record native F16/BF16/Q4_0 GGUF execution`
5. `docs: remove TODO.md — plan executed` after G2

## Notes

- Deferred fused F16/Q4_0 decode kernels are an optimization, not a correctness gap, once unfused GEMM matches the CPU reference. Do not file that unless the human asks.
- A real BF16 GGUF smoke remains impossible until a file exists. Say so in the PR. Do not file a duplicate issue unless the human asks.

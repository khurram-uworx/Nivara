# TODO: Issue #1817 — Qwen Q4_K_M Silk prefill GEMM + end-to-end GGUF integration

Branch: `khurram/1817`
Issue: https://github.com/khurram-uworx/Nivara/issues/1817
Plan source of truth: `docs/plan/QWEN-Q4KM.md` (Task 7)

## Problem

Task 7 requires a complete Q4_K_M Silk path for Qwen2.5 (prefill + cached decode) end to end from a GGUF file.

Code reality (grounded before implementation):
- Decode/native quant plumbing is already landed for mixed GGUF types (Q4_K/Q5_0/Q6_K/Q8_0): `SilkKernels.cs` has GEMV kernels; `SilkLauncher.cs` has dispatch; `SilkQwenGpuRunner` has typed quant dispatch (`RmsNormGemvQuant`/`RmsNormGemvSwiGluQuant`/`GemmGemvAddQuant`/`RmsNormLmHeadQuant`) and GGUF Q4K constructor that stores native quant buffers + F32 dequantized/transposed prefill copies.
- Prefill has NO native quantized GEMM kernels. `ForwardPrefill`/`ForwardPrefillArgmax` use F32/BF16 matmul path (`Gemm`, `GemmBias`, `GemmSwiGlu`, `GemmAdd`, `ProjectQkvPrefill`, `GemmWithLora`) which works only because `UploadQuantizedProjection` stores `W*F32` prefill copies (silent bounded fallback). This is not explicit/measured and not native-preferred.
- `SilkQwenSession.OpenGgufQ4K` XML remark is stale ("no dequant-to-F32 requantization; Execution kernels land in #1816").
- `ThrowIfQ4KExecutionNotImplemented()` is dead code.
- `Forward()` / `ForwardLastLogits()` / `ForwardArgmax()` use `tokEmbTransposed` LM-head GEMM path; GGUF quantized-embedding ctor sets `tokEmbTransposed = 0` (uses `tokEmbQuantBuf` instead) so these public APIs can misbehave for GGUF quant mode (GenerateSilk uses ForwardPrefillArgmax/ForwardCachedArgmax and is unaffected).
- CLI already routes `--gguf --silk` to `Qwen.Run*SilkFromGguf*` (Program.cs + Qwen.cs). `docs/QWEN.md` is stale (says `--gguf --silk` rejected until #1816).
- No synthetic end-to-end prefill+decode parity test for mixed GGUF Q4_K_M types on Silk; no real-checkpoint smoke gate for Silk GGUF path.

Acceptance criteria (issue): agreed CLI command runs Qwen2.5 Q4_K_M on Silk end to end and produces coherent output; synthetic parity and real-checkpoint smoke gates exist (device/artifact gated as appropriate); CPU reference path remains available for comparison.

Constraints: no regressions to existing Qwen Silk/CPU paths; no silent fallback; unsupported modes fail clearly; real-checkpoint tests skip with explicit reason when artifact unavailable.

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` — add native prefill GEMM kernel constants + OpenCL kernel bodies for Q4_K/Q5_0/Q6_K/Q8_0 (and any required fused variants). Additive.
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` — add launcher methods for new GEMM kernels. Additive.
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` — wire prefill dispatch for q4k/quantized weights (GemmBase/Gemm/GemmBias/GemmAdd/GemmSwiGlu/ProjectQkvPrefill/RmsNormLmHead/Forward/ForwardArgmax as needed); make fallback explicit; fix dead throw; guard Forward() quant-emb case.
- `src/Nivara.Extensions/Silk/SilkQwenSession.cs` — update stale XML remark on OpenGgufQ4K.
- `samples/NivaraInference/Qwen.cs` — only if CLI/doc-facing message needs clarification (likely minimal/no-op).
- `samples/NivaraInference/Program.cs` — only if help text needs tightening (already routes --gguf --silk).
- `docs/QWEN.md` — update stale GGUF+Silk status/command.
- `docs/plan/QWEN-Q4KM.md` — handoff update before session end (do not mark unrelated tasks done).
- `tests/Nivara.Tests/AutoDiff/SilkQwenGgufQ4KPlumbingTests.cs` (or sibling) — add synthetic parity + real-checkpoint smoke gate.

No changes to CPU GGUF loader, GGUF LoRA IO, existing BF16/F16/INT8/INT4Block32 Qwen paths, or public non-Silk APIs except clarifying stale remarks.

## Proposed changes

### A. Make F32 prefill fallback explicit (and safe)
- Remove dead `ThrowIfQ4KExecutionNotImplemented()`.
- In GGUF quantized ctor path, keep F32 dequantized prefill copies as bounded fallback but make status explicit (XML/docs and/or a single stderr/console note when session is opened / when fallback path is used) — no silent "native prefill" claim.
- Fix `OpenGgufQ4K` XML remark to match reality.
- Make `Forward()`/`ForwardLastLogits()`/`ForwardArgmax()` explicitly safe for quantized-embedding GGUF mode (route LM head through quant path or throw NotSupportedException with clear message) to avoid silent wrong behavior; GenerateSilk path remains unchanged.

### B. Native prefill GEMM kernels for GGUF quant types (preferred)
- Add OpenCL prefill GEMM kernels for Q4_K, Q5_0, Q6_K, Q8_0 following existing `gemm_int8`/quant-decode patterns (reuse existing `read_q4_k`/`read_q5_0`/`read_q6_k`/`read_q8_0` helpers). Start with plain GEMM (`gemm_q4_k` etc.) needed by projection matmuls; add fused bias/add/swiglu variants only if needed by the actual prefill call graph.
- Add SilkLauncher methods.
- Wire dispatch in runner prefill methods so that when `q4kWeights`/quantized projection type is active and native kernel exists, use native quant GEMM; otherwise use explicit F32 fallback (bounded, documented). Handle mixed types per tensor (`WqType` etc.), not only Q4_K.
- Keep layout consistent with existing GGUF storage (native row/block layout [outDim,inDim]) — confirm against existing GEMV kernel layout before coding.

### C. End-to-end integration + tests
- Add synthetic Silk GGUF end-to-end parity test (fixed seed/shape) covering mixed types present in Q4_K_M artifact (Q4_K/Q5_0/Q6_K/Q8_0/F32). Compare Silk prefill+cached decode output against CPU GGUF/dequantized reference. GPU-gated (`[Category("Gpu")]`) with Assert.Ignore when OpenCL unavailable.
- Add real-checkpoint smoke gate (skipped when artifact absent) using locked Ollama blob path from plan: `%USERPROFILE%\\.ollama\\models\\blobs\\sha256-c5396e06af294bd101b30dce59131a76d2b773e76950acc870eda801d3ab0515`. Assert.Ignore with explicit reason when missing. Run load->prefill->cached decode small prompt and assert non-empty/coherent token generation (no crash).
- Confirm CLI path is explicit and documented (`qwen --gguf <path> --silk --plain --text "..."`).

### D. Docs / handoff
- Update `docs/QWEN.md` GGUF section to reflect actual `--gguf --silk` support and the prefill strategy (native/fallback as implemented).
- Update `docs/plan/QWEN-Q4KM.md` Task 7 tracking + handoff.

## Verification

- User gave explicit go-ahead in-session to run targeted tests as part of requested flow (noted for AGENTS/skill rule 6).
- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- Targeted tests (Release): `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~SilkQwenGgufQ4KPlumbingTests|FullyQualifiedName~GgufTensorDecoderTests|FullyQualifiedName~GgufQwenModelReaderTests|FullyQualifiedName~GgufLoraAdapterIOTests|FullyQualifiedName~QwenInstructParityTests"`
- GPU-gated synthetic/real smoke tests run when OpenCL/device available; real-checkpoint skips with explicit reason when artifact absent.
- Build: `dotnet build Nivara.slnx -c Release`
- Docs snippet gate when docs change: `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Nivara.Tests.Docs"`

## Planned commits

1. `docs: plan issue #1817 Qwen GGUF Q4_K Silk prefill/e2e`
2. `fix: make Qwen GGUF Q4K prefill fallback explicit and safe`
3. `feat: add native GGUF quant prefill GEMM kernels for Silk Qwen`
4. `test: add Silk GGUF Q4K synthetic parity and smoke gates`
5. `docs: document Qwen GGUF Silk path and update Q4KM handoff`
6. `docs: remove TODO.md — plan executed` (only after G2 reviews clear)

## GitHub issues log

- (none yet)

## Grounding / G1 notes (to complete after plan commit)

- Use microsoft-learn MCP to confirm OpenCL/.NET/Silk.NET API assumptions only where relevant (kernel launch/buffer patterns); Silk is local codebase API.
- Use code-memory MCP for symbol/relationship navigation before edits.
- Verify kernel layout assumption against existing Q4K GEMV kernel and GGUF decode layout (runtime probe / code read) before implementing native prefill GEMM.
- Escalate any red flag/decision to human before implementation.

## Review gate (G2, before deleting TODO)

- (a) Review branch work as a whole against issue #1817 acceptance criteria.
- (b) Review branch work against this TODO item-by-item.
- Fix issues found; only delete TODO when both clear.

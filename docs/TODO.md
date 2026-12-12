# TODO — #1816 Qwen Q4_K_M: Silk Q4_K decode GEMV kernels (hot path)

## Problem / goal

Issue #1816: implement fast native Q4_K decode GEMV kernels for Qwen on Silk; wire Qwen cached decode to use Q4_K kernels; GPU-gated correctness tests vs CPU Q4_K dequant reference.

Plan: `docs/plan/QWEN-Q4KM.md` (D1 native Q4_K dequant-in-kernel, D3 support tensor types actually present in selected Q4_K_M artifact, D4 reference-vector correctness, D5 no silent fallback).

## Grounding / evidence (G1)

- Code-memory: mirrored INT4 family (`SilkKernels` Int4 names at ~186-199/342-343; `SilkLauncher` RmsNormGemvInt4/Rope/GemmGemvInt4/GemmGemvAddInt4/RmsNormGemvSwiGluInt4/RmsNormLmHeadInt4 etc.; runner dispatch in `SilkQwenGpuRunner` uses `int4Weights` + per-proj packed weight+scale+F32 prefill copy; `SilkLoraDecodeOps` has int4 flags). #1815 added `SilkWeightQuantization.Q4K`, GGUF raw mapped load (`GgufQwenModelReader.LoadRawMapped`), and a raw-buffer-only `FromGgufQ4K` runner constructor that stores native Q4_K bytes but does NOT build runnable layers/caches; execution guarded by `ThrowIfQ4KExecutionNotImplemented()`.
- Q4_K reference layout confirmed in `GgufTensorDecoder.DequantizeQ4_K` / `ReadQ4KScalesMins` (`src/Nivara.Extensions/AI/GgufTensorDecoder.cs:185+`): GGUF block_q4_K = 256 values / 144 bytes; fp16 d (0-1), fp16 dmin (2-3), 12-byte packed scales/mins sc[8]/m[8] (4-15), 128-byte qs (16-143) = 4 chunks*32 bytes, each chunk => 2 subblocks (low/high nibbles) = 8 subblocks*32 values. Dequant: `val = (d * sc[sb]) * qnibble - (dmin * m[sb])`.
- **Real artifact inspection (locked Qwen2.5 0.5B Q4_K_M GGUF, 290 tensors):** types present Q4_K(12)=type12, Q5_0(132)=type6, Q6_K(12)=type14, Q8_0(13)=type8, F32(121)=type0. Role mapping: `attn_q/k/v/o` and `ffn_gate/up` are Q5_0; `ffn_down` is mixed Q6_K/Q4_K (12 Q4_K, 12 Q6_K); `token_embd.weight` is Q8_0; some `attn_v` are Q8_0; norms/biases F32; no `output.weight` (tied embeddings). Only 12 tensors are Q4_K.

## Decision / red flag (needs human confirmation before implementation)

**Scope mismatch:** issue #1816 acceptance says "Qwen Silk cached decode runs end-to-end using Q4_K kernels" and "profiling shows Q4_K GEMV kernels on the decode hot path". The locked Q4_K_M artifact contains only 12 Q4_K tensors (some `ffn_down` only); most hot-path projections are Q5_0 and embeddings/LM head are Q8_0. D3 requires supporting tensor types actually present in the selected artifact; D5 forbids silent fallback.

**Proposed resolution (default unless human overrides):**
- Implement native Q4_K decode GEMV kernels and wire them for tensors whose GGUF type is Q4_K (real native dequant-in-kernel, no fallback for Q4K tensors). This satisfies D1 for Q4K.
- Make the GGUF Silk runner runnable end-to-end for the real mixed Q4_K_M artifact by handling all present types explicitly: Q4_K native; Q8_0/Q5_0/Q6_K dequantized to F32 at load time (explicit, one-time load cost) and executed via existing F32 decode path; F32 uploaded directly. No silent fallback — non-Q4K quantized types are explicitly dequantized because no native kernel exists for them yet (not a Q4K perf-path fallback).
- Mark Q5_0/Q6_K/Q8_0 native-kernel support as follow-up issues (created immediately) so the hot path can become fully native later.
- Acceptance interpreted as: Q4_K kernels exist, are correct vs CPU reference, are used on the decode hot path for Q4_K tensors, and cached decode runs end-to-end for the real Q4_K_M artifact.

**Alternative B (larger, riskier):** implement native kernels for Q5_0/Q6_K/Q8_0 too in this same issue. Higher scope/risk; may delay #1816.

## Planned changes (assuming proposed resolution)

1. **Kernels (`SilkKernels.cs`)** — add Q4_K decode kernels mirroring INT4 family names/signatures where practical:
   - `rms_norm_gemv_q4k` (+ rope variant) for fused norm+QKV decode GEMV.
   - `gemm_gemv_add_q4k` for O-proj add residual.
   - `rms_norm_gemv_swiglu_q4k` for MLP gate/up SwiGLU decode.
   - `rms_norm_lm_head_q4k` for LM head (needed if lm_head is Q4K; artifact lm head is tied to Q8_0 embd so F32 path will be used there, but kernel is small/symmetric to add).
   - Subgroup variants only if justified; default to non-subgroup (INT4 subgroup currently falls back).
2. **Launcher (`SilkLauncher.cs`)** — add Q4K launch methods mirroring INT4 (raw Q4K block buffer + aCols/bCols; super-block count derived as aCols/256). No separate scale buffer (scales/mins are inside Q4K super-block).
3. **Runner (`SilkQwenGpuRunner.cs`)** — make GGUF Q4K runner executable:
   - Build real runnable model from raw GGUF tensor map: tokEmb/finalNorm/layers/rotary/KV caches/workspace.
   - `LayerWeights` gains native Q4K storage (raw device buffer handle + metadata) for projections whose GGUF type is Q4_K; F32 path for F32 and for explicitly-dequantized Q5_0/Q6_K/Q8_0 tensors.
   - Wire dispatch: `GemmBase`/`RmsNormGemv`/fused QKV+RoPE/`DecodeOproj`/`MlpBlock`/LM head select Q4K kernel when projection is Q4K.
   - Remove blanket execution guard; keep guard only for unsupported paths if any remain (prefill full-path may use F32 prefill weights / existing path where available).
4. **Lora decode ops (`SilkLoraDecodeOps.cs`)** — extend signatures/dispatch only as needed for Q4K (no LoRA+Q4K required now).
5. **Tests** — GPU-gated correctness test comparing Q4K GEMV kernel output vs CPU reference dequant+dot product (synthetic small tensor, skip when no OpenCL). Unit test for runner construction/mixed-type handling where possible (no GPU).
6. **CLI** — keep `--gguf --silk` explicit behavior; do not silently fall back.

## Verification

- `dotnet format Nivara.slnx whitespace --verify-no-changes --no-restore`
- `dotnet build src/Nivara.Extensions/Nivara.Extensions.csproj -c Release`
- `dotnet test tests/Nivara.Tests/Nivara.Tests.csproj -c Release --filter "FullyQualifiedName~Gguf|FullyQualifiedName~SilkQwen|FullyQualifiedName~InferenceCliArgumentTests.Gguf"`
- GPU-gated Q4K kernel parity test (skips when no OpenCL device)
- `dotnet pack src/Nivara.Extensions/Nivara.Extensions.csproj -c Release --no-build -o artifacts/packages -p:PackageVersion=0.0.0-ci`

## Blast radius

- `src/Nivara.Extensions/Silk/SilkKernels.cs` (new kernel names/CL source)
- `src/Nivara.Extensions/Silk/SilkLauncher.cs` (new launch methods)
- `src/Nivara.Extensions/Silk/SilkQwenGpuRunner.cs` (major: runnable GGUF Q4K construction + dispatch)
- `src/Nivara.Extensions/Silk/SilkLoraDecodeOps.cs` (possible signature/dispatch touch)
- `src/Nivara.Extensions/AI/GgufQwenModelReader.cs` (reuse LoadRawMapped)
- tests (new GPU-gated parity + any runner/unit tests)
- no public API expected beyond existing Q4K session/enum already added in #1815

## Planned commits

1. `docs: plan #1816 Silk Q4_K decode GEMV kernels`
2. `feat: add Silk Q4_K decode GEMV kernels and launcher` 
3. `feat: wire Qwen GGUF Q4_K runner for mixed-artifact cached decode`
4. `test: add GPU-gated Q4_K GEMV parity coverage`
5. `docs: remove TODO.md — plan executed`

## GitHub issues log

- [ ] #1816 — Silk Q4_K decode GEMV kernels (this task)
- [ ] (create if deferred) native Q5_0/Q6_K/Q8_0 Silk GEMV kernels for Q4_K_M mixed artifact hot path

Reminder: as each task executes, if deferred work or a concern is found outside this plan, create a GitHub issue immediately (`gh issue create --repo khurram-uworx/Nivara`) and record its number here.
